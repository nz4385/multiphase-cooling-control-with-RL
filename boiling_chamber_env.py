"""Gymnasium environment for a boiling-chamber (multiphase) electronics cooler.

Chamber
    C dTs/dt         = q - q_out(Ts, Tin_eff)                      surface energy balance
    q_out            = q_chf ((Ts - T0) / (Tchf - T0))^n           boiling curve fitted to experiments
    tau dTin_eff/dt  = Tin_set - Tin_eff                           lag of the coolant inlet temperature

    (T0, n, Tchf, q_chf) are PCHIP-interpolated over the inlet temperature. If Ts exceeds Tchf the
    surface goes into film boiling (critical heat flux, CHF) and the episode terminates.

Action       a in [-1, 1]: change of the inlet set-point, dTin = 2a degC per 1 s step, 20-40 degC range.
Observation  10 normalised features; see _obs().
Reward       w_eff R_eff + w_temp exp(-R_T) + w_margin exp(-R_m) - w_chf R_cat; see _reward().

Units: temperature [degC], heat flux [W/cm^2], time [s], areal heat capacity C [J/(cm^2 K)].
C, tau and the cooling-power model are assumptions, not measurements.
"""
from __future__ import annotations

import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.interpolate import PchipInterpolator

# ---------------------------------------------------------------------------------------------
# Boiling curves: fits to measurements at four inlet temperatures
# ---------------------------------------------------------------------------------------------
TIN_GRID = np.array([20.0, 30.0, 35.0, 40.0])
FIT_PARAMS = np.array([  # T0,     n,     Tchf,   q_chf
    [26.528, 0.964, 50.400, 152.006],
    [31.471, 1.069, 63.529, 194.649],
    [40.921, 1.063, 67.089, 200.377],
    [43.891, 0.951, 73.855, 210.698],
])
TIN_MIN, TIN_MAX = float(TIN_GRID[0]), float(TIN_GRID[-1])

# boiling_params() runs ten times per environment step, so the PCHIP polynomials are stored as plain
# Python floats, which is about 10x faster than calling scipy.  [interval][parameter] -> (c3, c2, c1, c0)
_PCHIP = PchipInterpolator(TIN_GRID, FIT_PARAMS)
_BREAKS = [float(x) for x in _PCHIP.x]
_COEFS = [[tuple(float(_PCHIP.c[k, i, j]) for k in range(4)) for j in range(4)]
          for i in range(len(_BREAKS) - 1)]


def boiling_params(Tin: float) -> tuple[float, float, float, float]:
    """(T0, n, Tchf, q_chf) at an inlet temperature, clipped to the measured 20-40 degC range."""
    Tin = min(max(float(Tin), TIN_MIN), TIN_MAX)
    i = 0
    while i < len(_COEFS) - 1 and Tin >= _BREAKS[i + 1]:
        i += 1
    x = Tin - _BREAKS[i]
    return tuple(((a * x + b) * x + c) * x + d for a, b, c, d in _COEFS[i])


def steady_state_Ts(q: float, Tin: float) -> float:
    """Surface temperature at which the chamber removes exactly q (boiling curve, inverted)."""
    T0, n, Tchf, qchf = boiling_params(Tin)
    return T0 + (Tchf - T0) * (min(q, qchf) / qchf) ** (1.0 / n)


def coldest_safe_inlet(q: float, load_fraction: float = 0.95) -> float:
    """Coldest inlet temperature with q <= load_fraction * q_chf (q_chf rises with Tin); TIN_MAX if none."""
    if q <= load_fraction * boiling_params(TIN_MIN)[3]:
        return TIN_MIN
    if q >= load_fraction * boiling_params(TIN_MAX)[3]:
        return TIN_MAX
    lo, hi = TIN_MIN, TIN_MAX
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if q <= load_fraction * boiling_params(mid)[3] else (mid, hi)
    return hi


# ---------------------------------------------------------------------------------------------
# Workloads: heat flux of every step of an episode, drawn at reset
# ---------------------------------------------------------------------------------------------
RAMP_TIME = 5.0    # [s] first-order ramp toward a new load level
LOAD_NOISE = 2.0   # [W/cm^2] noise added at every step


def random_levels(rng, n, q0, q_lo, q_hi, dt, changes=None):
    """Training workload: uniformly random levels, each held for 30-150 steps.

    If a list is passed as `changes`, the step and value of every new level are appended to it
    (analyze_failures.py uses this to find the load jump before a CHF event)."""
    a = 1.0 - math.exp(-dt / RAMP_TIME)
    q, level, hold, load = q0, q0, 0, np.empty(n)
    for k in range(n):
        if hold <= 0:
            level = float(rng.uniform(q_lo, q_hi))
            hold = int(rng.integers(30, 150))
            if changes is not None:
                changes.append((k, level))
        hold -= 1
        q = min(max(q + a * (level - q) + float(rng.normal(0.0, LOAD_NOISE)), q_lo), q_hi)
        load[k] = q
    return load


def constant(rng, n, q0, q_lo, q_hi, dt):
    """Noise-free constant load: the simpler problem that the failed curriculum starts with."""
    return np.full(n, q0)


WORKLOADS = {"random": random_levels, "constant": constant}


# ---------------------------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------------------------
class BoilingChamberEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        # time
        dt: float = 1.0,                 # control step [s]
        n_sub: int = 10,                 # physics sub-steps per control step
        max_steps: int = 600,            # episode length (time limit -> truncation)
        # chamber (C and tau are assumed values)
        C: float = 10.0,
        tau: float = 15.0,
        randomize: bool = False,         # draw C and tau within +/- randomize_frac at every reset
        randomize_frac: float = 0.3,
        film_frac: float = 0.3,          # film-boiling heat removal as a fraction of q_chf
        film_exit_margin: float = 10.0,  # degC below Tchf needed to leave film boiling
        tim_range: tuple[float, float] = (0.0, 0.0),  # extra chip-to-surface resistance [degC cm^2/W], drawn at reset
        # workload
        workload: str = "random",        # key of WORKLOADS
        q_range: tuple[float, float] = (20.0, 200.0),
        safe_start: bool = True,         # never start an episode with the load already above 95% of CHF
        # action and observation
        dTin_max: float = 2.0,           # set-point rate limit [degC per step]
        observe_margin: bool = True,     # include the CHF margin in the observation (ablation)
        observe_headroom: bool = True,   # include the two heat-flux headrooms in the observation (ablation)
        # reward
        T_target: float = 55.0,
        T_max: float = 65.0,
        COP_ref: float = 4.0,
        alpha: float = 0.03,             # extra cooling power per degC of inlet below T_ref
        gamma: float = 0.02,             # extra cooling power per degC of ambient above T_amb_ref
        T_ref: float = 30.0,
        T_amb: float = 25.0,
        T_amb_ref: float = 25.0,
        w_eff: float = 13.0,
        w_temp: float = 10.0,
        w_margin: float = 4.0,
        margin_width: float = 5.0,
        w_chf: float = 1000.0,
        reward_offset: float = 0.0,      # constant added to every step's reward (reward-sign experiment)
    ):
        super().__init__()
        self.dt, self.n_sub, self.max_steps = dt, n_sub, max_steps
        self.C0, self.tau0 = C, tau
        self.randomize, self.randomize_frac = randomize, randomize_frac
        self.film_frac, self.film_exit_margin = film_frac, film_exit_margin
        self.tim_range = tim_range
        self.workload = WORKLOADS[workload]
        self.q_lo, self.q_hi = q_range
        self.safe_start, self.dTin_max = safe_start, dTin_max
        self.observe_margin, self.observe_headroom = observe_margin, observe_headroom
        self.T_target, self.T_max = T_target, T_max
        self.COP_ref, self.alpha, self.gamma = COP_ref, alpha, gamma
        self.T_ref, self.T_amb, self.T_amb_ref = T_ref, T_amb, T_amb_ref
        self.w_eff, self.w_temp, self.w_margin, self.w_chf = w_eff, w_temp, w_margin, w_chf
        self.margin_width, self.reward_offset = margin_width, reward_offset

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        n_obs = 7 + int(observe_margin) + 2 * int(observe_headroom)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

    # ------------------------------------------------------------------ observation and reward
    def _obs(self) -> np.ndarray:
        q, Ts, Tin, Tset = self._q, self._T_chip, self._Tin_eff, self._Tin_set
        _, _, Tchf, qchf = boiling_params(Tin)
        obs = [
            (q - 95.0) / 75.0,                                  # applied heat flux
            (Ts - 45.0) / 20.0,                                 # chip temperature
            self._dTs / 2.0,                                    # its rate of change
            (Tin - 30.0) / 10.0,                                # effective inlet temperature
            (Tset - Tin) / self._tau,                           # its rate of change
            (Tset - 30.0) / 10.0,                               # inlet set-point
        ]
        if self.observe_margin:
            obs.append(min(max((Tchf - Ts) / 10.0, -1.0), 3.0)) # CHF margin: degrees left before CHF
        if self.observe_headroom:
            obs += [1.0 - q / qchf,                             # share of the critical heat flux still unused
                    1.0 - q / boiling_params(Tset)[3]]          # ... once the inlet reaches its set-point
        obs.append(min(max((q - self._q_prev) / 5.0, -5.0), 5.0))   # dq/dt
        return np.array(obs, dtype=np.float32)

    def cooling_power(self, q: float, Tin_eff: float) -> float:
        """Colder inlet and hotter ambient both cost more power."""
        factor = 1.0 + self.alpha * (self.T_ref - Tin_eff) + self.gamma * (self.T_amb - self.T_amb_ref)
        return q / self.COP_ref * max(0.1, factor)

    def _reward(self, q: float, P_cool: float, T_chip: float, margin: float, chf: bool) -> float:
        R_eff = q / (q + P_cool)
        R_T = min(10.0, (max(0.0, T_chip - self.T_target) / (self.T_max - self.T_target)) ** 2)
        R_m = min(10.0, (max(0.0, self.margin_width - margin) / self.margin_width) ** 2)
        return (self.w_eff * R_eff + self.w_temp * math.exp(-R_T) + self.w_margin * math.exp(-R_m)
                - self.w_chf * float(chf) + self.reward_offset)

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        rng, f = self.np_random, self.randomize_frac
        aux_rng = rng.spawn(1)[0]       # separate stream, so that aging never changes the workload
        self._C = self.C0 * (rng.uniform(1 - f, 1 + f) if self.randomize else 1.0)
        self._tau = self.tau0 * (rng.uniform(1 - f, 1 + f) if self.randomize else 1.0)
        self._R_tim = float(aux_rng.uniform(*self.tim_range))

        # Start at the steady state of a random load and a random inlet temperature.
        self._q = self._q_prev = float(rng.uniform(self.q_lo, self.q_hi))
        Tin = float(rng.uniform(26.0, TIN_MAX))
        if self.safe_start:
            Tin = max(Tin, coldest_safe_inlet(self._q))
        self._load = self.workload(rng, self.max_steps, self._q, self.q_lo, self.q_hi, self.dt)

        self._Tin_set = self._Tin_eff = Tin
        self._Ts, self._dTs, self._film = steady_state_Ts(self._q, Tin), 0.0, False
        self._steps = self._steps_over_limit = self._n_chf = 0
        self._E_cool = self._E_comp = 0.0
        self._T_chip = self._Ts + self._R_tim * self._q     # the sensor sits on the chip side of the interface
        return self._obs(), self._info()

    def step(self, action):
        a = min(max(float(np.asarray(action).reshape(-1)[0]), -1.0), 1.0)
        self._Tin_set = min(max(self._Tin_set + a * self.dTin_max, TIN_MIN), TIN_MAX)
        self._q_prev, self._q = self._q, float(self._load[self._steps])
        q = self._q

        # Physics: explicit Euler for Ts, exact solution for the first-order inlet lag.
        h = self.dt / self.n_sub
        lag = 1.0 - math.exp(-h / self._tau)
        Ts, Tin, film, dTs, chf_event = self._Ts, self._Tin_eff, self._film, self._dTs, False
        for _ in range(self.n_sub):
            T0, n, Tchf, qchf = boiling_params(Tin)
            if not film and Ts > Tchf:
                film = chf_event = True
            elif film and Ts < Tchf - self.film_exit_margin:
                film = False
            q_out = self.film_frac * qchf if film else qchf * max(0.0, (Ts - T0) / (Tchf - T0)) ** n
            dTs = (q - q_out) / self._C
            Ts = min(max(Ts + h * dTs, Tin), 300.0)
            Tin += (self._Tin_set - Tin) * lag
        self._Ts, self._Tin_eff, self._film, self._dTs = Ts, Tin, film, dTs
        self._steps += 1
        self._n_chf += int(chf_event)
        self._T_chip = Ts + self._R_tim * q

        P_cool = self.cooling_power(q, Tin)
        reward = self._reward(q, P_cool, self._T_chip, boiling_params(Tin)[2] - Ts, film or chf_event)
        self._steps_over_limit += int(self._T_chip > self.T_max)
        self._E_cool += P_cool * self.dt
        self._E_comp += q * self.dt

        terminated = chf_event                          # CHF really ends the task
        truncated = self._steps >= self.max_steps       # the time limit does not
        return self._obs(), reward, terminated, truncated, self._info()

    def _info(self) -> dict:
        return dict(q=self._q, T_chip=self._T_chip, dTs=self._dTs,
                    Tin_set=self._Tin_set, Tin_eff=self._Tin_eff,
                    margin=boiling_params(self._Tin_eff)[2] - self._Ts,
                    chf_events=self._n_chf, steps_over_limit=self._steps_over_limit,
                    E_cool=self._E_cool, E_comp=self._E_comp)
