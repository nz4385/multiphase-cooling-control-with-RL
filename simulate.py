"""Fast evaluation: many seeded episodes of BoilingChamberEnv simulated together with NumPy.

A critical-heat-flux (CHF) event ends roughly 1 episode in 100, so telling controllers apart takes
about 1000 episodes. This module steps all of them at once (over 10x faster than looping over the
Gymnasium environment). Initial states, chambers and workloads come from BoilingChamberEnv.reset(), and
tests/test_env.py checks that both implementations give the same trajectories.

Policy interface:  policy.reset(n)  before the episodes start, then every step
                   policy(obs, state) -> n actions in [-1, 1]
with obs of shape (n, n_obs) and state a namespace of arrays (Ts = chip temperature, Tin_set, Tin_eff, q).
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from boiling_chamber_env import _BREAKS, _COEFS, TIN_MAX, TIN_MIN, BoilingChamberEnv

_BREAKS_ARR = np.array(_BREAKS[1:-1])                                  # inner breakpoints
_STARTS = np.array(_BREAKS[:-1])
_COEF_ARR = np.array(_COEFS).transpose(2, 1, 0)                        # [power][parameter][interval]


def boiling_params_batch(Tin):
    """Vectorised boiling_params(): array (4, n) with the rows T0, n, Tchf, q_chf."""
    Tin = np.clip(Tin, TIN_MIN, TIN_MAX)
    i = np.searchsorted(_BREAKS_ARR, Tin, side="right")
    x = Tin - _STARTS[i]
    c3, c2, c1, c0 = (c[:, i] for c in _COEF_ARR)
    return ((c3 * x + c2) * x + c1) * x + c0


@lru_cache(maxsize=2)
def _initial_states(seeds: tuple, env_kwargs: tuple) -> SimpleNamespace:
    """Chamber, workload and initial state of every episode, taken from the Gymnasium environment."""
    env = BoilingChamberEnv(**dict(env_kwargs))
    rows = []
    for s in seeds:
        env.reset(seed=int(s))
        rows.append((env._C, env._tau, env._R_tim, env._q, env._Tin_set, env._Ts, env._T_chip, env._load))
    names = ("C", "tau", "R_tim", "q0", "Tin0", "Ts0", "T_chip0", "load")
    return SimpleNamespace(env=env, **{k: np.array(v) for k, v in zip(names, zip(*rows))})


def _observe(env, st):
    """Vectorised BoilingChamberEnv._obs()."""
    _, _, Tchf, qchf = boiling_params_batch(st.Tin_eff)
    obs = [(st.q - 95) / 75, (st.Ts - 45) / 20, st.dTs / 2, (st.Tin_eff - 30) / 10,
           (st.Tin_set - st.Tin_eff) / st.tau, (st.Tin_set - 30) / 10]
    if env.observe_margin:
        obs.append(np.clip((Tchf - st.Ts) / 10, -1, 3))
    if env.observe_headroom:
        obs += [1 - st.q / qchf, 1 - st.q / boiling_params_batch(st.Tin_set)[3]]
    obs.append(np.clip((st.q - st.q_prev) / 5, -5, 5))
    return np.stack(obs, axis=1).astype(np.float32)


def run_episodes(policy, seeds, trace: bool = False, **env_kwargs) -> dict:
    """One episode per seed. The same seed gives the same workload and chamber for every policy.

    Returns arrays with one entry per episode:
        ret         undiscounted return
        cool_ratio  cooling energy / compute energy
        over_limit  % of the episode with the chip above T_max (65 degC)
        chf         1 if the episode ended in critical heat flux
        length      number of steps
        T_mean      mean chip temperature before any CHF event
        T_peak      highest chip temperature before any CHF event
    With trace=True also arrays (n, max_steps) of q, T_chip, Tin_eff, Tin_set, margin and reward (NaN after CHF).
    """
    init = _initial_states(tuple(seeds), tuple(sorted(env_kwargs.items())))
    env, n = init.env, len(init.C)
    st = SimpleNamespace(q=init.q0.copy(), q_prev=init.q0.copy(), Ts=init.T_chip0.copy(), dTs=np.zeros(n),
                         Tin_eff=init.Tin0.copy(), Tin_set=init.Tin0.copy(), tau=init.tau)
    Ts, Tin = init.Ts0.copy(), init.Tin0.copy()
    alive, film = np.ones(n, bool), np.zeros(n, bool)
    h = env.dt / env.n_sub
    lag = 1.0 - np.exp(-h / init.tau)
    out = {k: np.zeros(n) for k in ("ret", "over_limit", "chf", "length", "T_mean", "T_peak")}
    E_cool, E_comp = np.zeros(n), np.zeros(n)
    tr = {k: np.full((n, env.max_steps), np.nan) for k in ("q", "T_chip", "Tin_eff", "Tin_set", "margin", "reward")} \
        if trace else None

    policy.reset(n)
    for k in range(env.max_steps):
        a = np.clip(np.asarray(policy(_observe(env, st), st), dtype=float).reshape(-1), -1, 1)
        st.Tin_set = np.clip(st.Tin_set + a * env.dTin_max, TIN_MIN, TIN_MAX)
        q = init.load[:, k]
        chf_event = np.zeros(n, bool)
        for _ in range(env.n_sub):
            T0, m, Tchf, qchf = boiling_params_batch(Tin)
            crossed = ~film & (Ts > Tchf)
            film = (film | crossed) & ~(film & (Ts < Tchf - env.film_exit_margin))
            chf_event |= crossed
            q_out = np.where(film, env.film_frac * qchf, qchf * np.maximum(0.0, (Ts - T0) / (Tchf - T0)) ** m)
            dTs = (q - q_out) / init.C
            Ts = np.clip(Ts + h * dTs, Tin, 300.0)
            Tin = Tin + (st.Tin_set - Tin) * lag

        T_chip = Ts + init.R_tim * q
        factor = 1 + env.alpha * (env.T_ref - Tin) + env.gamma * (env.T_amb - env.T_amb_ref)
        P_cool = q / env.COP_ref * np.maximum(0.1, factor)
        margin = boiling_params_batch(Tin)[2] - Ts
        R_T = np.minimum(10, (np.maximum(0, T_chip - env.T_target) / (env.T_max - env.T_target)) ** 2)
        R_m = np.minimum(10, (np.maximum(0, env.margin_width - margin) / env.margin_width) ** 2)
        reward = (env.w_eff * q / (q + P_cool) + env.w_temp * np.exp(-R_T) + env.w_margin * np.exp(-R_m)
                  - env.w_chf * (film | chf_event) + env.reward_offset)

        out["ret"] += alive * reward
        out["over_limit"] += alive * (T_chip > env.T_max)
        out["length"] += alive
        E_cool += alive * P_cool
        E_comp += alive * q
        if trace:
            for key, val in dict(q=q, T_chip=T_chip, Tin_eff=Tin, Tin_set=st.Tin_set, margin=margin, reward=reward).items():
                tr[key][alive, k] = val[alive]
        out["chf"] += alive & chf_event
        alive = alive & ~chf_event
        out["T_mean"] += alive * T_chip
        out["T_peak"] = np.where(alive, np.maximum(out["T_peak"], T_chip), out["T_peak"])
        st.q_prev, st.q, st.dTs, st.Tin_eff, st.Ts = st.q, q, dTs, Tin, T_chip
        if not alive.any():
            break

    out["over_limit"] *= 100.0 / out["length"]
    out["T_mean"] /= np.maximum(1, out["length"] - out["chf"])      # the step that ends in CHF is not counted
    out["cool_ratio"] = E_cool / E_comp
    if trace:
        out["traces"] = tr
    return out
