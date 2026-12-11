"""Checks of the environment that were run before any training.   Run with:  python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).parents[1]))
from boiling_chamber_env import (TIN_MAX, TIN_MIN, BoilingChamberEnv, boiling_params, coldest_safe_inlet,
                                 steady_state_Ts)
from controllers import PID
from simulate import run_episodes


def constant_load_env(q, **kwargs):
    """q_range=(q, q) removes the load noise, so the chamber can be compared with analytic results."""
    return BoilingChamberEnv(q_range=(q, q), **kwargs)


@pytest.mark.filterwarnings("ignore")
def test_gymnasium_interface():
    check_env(BoilingChamberEnv(), skip_render_check=True)


def test_boiling_params_match_the_measured_fits():
    assert boiling_params(20.0) == pytest.approx((26.528, 0.964, 50.400, 152.006))
    assert boiling_params(40.0) == pytest.approx((43.891, 0.951, 73.855, 210.698))
    assert boiling_params(10.0) == boiling_params(TIN_MIN) and boiling_params(50.0) == boiling_params(TIN_MAX)


@pytest.mark.parametrize("q", [40.0, 100.0, 150.0])
def test_surface_settles_on_the_boiling_curve(q):
    env = constant_load_env(q)
    env.reset(seed=0)
    env._Tin_set = env._Tin_eff = 32.0
    env._Ts = 60.0 if q < 100 else 45.0                       # start away from equilibrium
    for _ in range(60):
        env.step([0.0])
    assert env._Ts == pytest.approx(steady_state_Ts(q, 32.0), abs=0.01)


def test_inlet_follows_a_first_order_lag():
    env = constant_load_env(60.0)
    env.reset(seed=0)
    env._Tin_set = env._Tin_eff = 30.0
    env.step([1.0])                                           # set-point 30 -> 32 degC
    for _ in range(14):
        env.step([0.0])
    assert env._Tin_eff == pytest.approx(32.0 - 2.0 * math.exp(-15.0 / env._tau), abs=1e-6)


def test_cold_inlet_at_high_load_ends_in_chf_and_warm_inlet_does_not():
    for action, expect_chf in ((-1.0, True), (1.0, False)):
        env = constant_load_env(190.0)
        env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            *_, terminated, truncated, info = env.step([action])
        assert terminated == expect_chf and truncated != expect_chf


def test_every_episode_starts_below_chf():
    env = BoilingChamberEnv()
    for seed in range(500):
        env.reset(seed=seed)
        assert env._Tin_set >= coldest_safe_inlet(env._q) - 1e-9
        assert env._q < boiling_params(env._Tin_set)[3]


def test_workload_depends_on_the_seed_only():
    a, b = BoilingChamberEnv(), BoilingChamberEnv(tim_range=(0.0, 0.05), observe_margin=False)
    a.reset(seed=7)
    b.reset(seed=7)
    np.testing.assert_array_equal(a._load, b._load)


class Replay:
    """Open-loop actions, for comparing the two simulators."""

    def __init__(self, actions):
        self.actions = actions

    def reset(self, n):
        self.k, self.obs = -1, []

    def __call__(self, obs, st):
        self.k += 1
        self.obs.append(obs)
        return self.actions[self.k]


@pytest.mark.parametrize("kwargs", [{}, {"randomize": True, "tim_range": (0.0, 0.05)},
                                    {"workload": "constant", "observe_margin": False}, {"observe_headroom": False}])
def test_fast_simulator_matches_the_gymnasium_environment(kwargs):
    seeds = range(1000, 1006)
    rng, actions = np.random.default_rng(0), np.zeros((600, len(seeds)))
    for k in range(1, 600):
        actions[k] = 0.9 * actions[k - 1] + 0.3 * rng.normal(size=len(seeds))
    replay = Replay(actions)
    fast = run_episodes(replay, seeds, trace=True, **kwargs)
    for i, seed in enumerate(seeds):
        env = BoilingChamberEnv(**kwargs)
        obs, _ = env.reset(seed=seed)
        total = 0.0
        for k in range(600):
            np.testing.assert_allclose(obs, replay.obs[k][i], atol=1e-5)
            obs, reward, terminated, truncated, info = env.step([actions[k, i]])
            total += reward
            assert info["T_chip"] == pytest.approx(fast["traces"]["T_chip"][i, k], abs=1e-8)
            if terminated or truncated:
                break
        assert total == pytest.approx(fast["ret"][i], abs=1e-6)
        assert terminated == bool(fast["chf"][i])


def test_guard_prevents_most_chf():
    plain = run_episodes(PID(guard=False), range(100))["chf"].mean()
    guarded = run_episodes(PID(guard=True), range(100))["chf"].mean()
    assert guarded < 0.05 < plain
