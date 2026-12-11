"""Evaluate every controller on the test workloads (writes results/*.csv).

    python evaluate.py

    evaluation.csv   one row per controller, training seed and scenario
    policy_map.csv   inlet temperature each controller settles at under a constant load
    pid_guard_margin.csv   tuned PID with other minimum CHF margins in its guard
    trace.npz        one episode of the main controllers, for the time-series figure
    validation_baselines.json   the PID on the validation workloads, for the learning curves
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC

from boiling_chamber_env import TIN_MAX, TIN_MIN, BoilingChamberEnv
from config import AGED, EXPERIMENTS, SCENARIOS, TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS
from controllers import PID, Agent
from simulate import boiling_params_batch, run_episodes

RESULTS = Path("results")
# Training-only functions stored in the model files. Replacing them lets any Python version load the agents.
NOT_FOR_INFERENCE = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
METRICS = ("ret", "cool_ratio", "over_limit", "chf", "T_mean", "T_peak")
TRACE_SEED = 1000                      # episode shown in the time-series figure


# ------------------------------------------------------------------------------- controllers
def make_controller(name: str, seed: int | None):
    """A baseline by name, or the agent of one experiment and training seed."""
    gains = json.loads((RESULTS / "pid_gains.json").read_text())
    baselines = {
        "PID, no guard": PID(**gains["no_guard"]), "PID + guard": PID(**gains["guard"]),
        "PID + guard, retuned": PID(**gains["aged"]),
    }
    if name in baselines:
        return baselines[name]
    torch.set_num_threads(1)
    cls = {"PPO": PPO, "SAC": SAC}[EXPERIMENTS[name]["algo"]]
    path = Path("runs") / name / f"seed_{seed}" / "best.zip"
    return Agent(cls.load(path, device="cpu", custom_objects=NOT_FOR_INFERENCE))


# ------------------------------------------------------------------------------- tasks
def evaluation_tasks():
    """(controller, training seed, scenario name, environment kwargs) for evaluation.csv."""
    tasks = []

    def add(name, scenarios, extra=None):
        seeds = TRAIN_SEEDS if name in EXPERIMENTS else [None]
        tasks.extend((name, s, sc, {**kw, **(extra or {})}) for s in seeds for sc, kw in scenarios.items())

    for name in ("PID, no guard", "PID + guard", "final/PPO", "final/SAC"):
        add(name, SCENARIOS)
    for name, exp in EXPERIMENTS.items():
        if name.startswith(("ablation", "failed")):                    # tested with the standard reward
            add(name, SCENARIOS, {k: v for k, v in exp["env"].items() if k.startswith("observe")})
    for name in ("PID + guard", "PID + guard, retuned", "final/PPO", "final/SAC", "aged/PPO", "aged/SAC"):
        add(name, {"aging": {"randomize": True, **AGED}})
    return sorted(tasks, key=lambda t: str(sorted(t[3].items())))       # same workloads together: they are cached


def run_task(task):
    name, seed, scenario, env_kwargs = task
    m = run_episodes(make_controller(name, seed), TEST_SEEDS, **env_kwargs)
    return [name, "" if seed is None else seed, scenario] + [float(m[k].mean()) for k in METRICS]


def reference_return(scenario_kwargs: dict) -> float:
    """Steady-state reference: at every step, the best reward that any constant inlet temperature would
    give at that step's load, as if the chamber were always already there (no lag, no CHF risk)."""
    env = BoilingChamberEnv(**scenario_kwargs)
    tin = np.arange(TIN_MIN, TIN_MAX + 1e-9, 0.02)
    T0, n, Tchf, qchf = boiling_params_batch(tin)
    q = np.arange(env.q_lo, env.q_hi + 0.1, 0.1)[:, None]
    Ts = T0 + (Tchf - T0) * (np.minimum(q, qchf) / qchf) ** (1 / n)
    R_eff = 1 / (1 + (1 + env.alpha * (env.T_ref - tin)) / env.COP_ref)
    R_T = (np.maximum(0, Ts - env.T_target) / (env.T_max - env.T_target)) ** 2
    R_m = (np.maximum(0, env.margin_width - (Tchf - Ts)) / env.margin_width) ** 2
    r = env.w_eff * R_eff + env.w_temp * np.exp(-R_T) + env.w_margin * np.exp(-R_m)
    best = np.where(q < qchf, r, -np.inf).max(axis=1)
    total = 0.0
    for s in TEST_SEEDS:
        env.reset(seed=s)
        total += np.interp(env._load, q[:, 0], best).sum()
    return total / len(TEST_SEEDS)


def optimal_inlet(q: float) -> float:
    """Reward-optimal inlet temperature for a constant, noise-free load (brute force)."""
    env = BoilingChamberEnv()
    best, best_tin = -np.inf, TIN_MAX
    for tin in np.arange(TIN_MIN, TIN_MAX + 1e-9, 0.05):
        T0, n, Tchf, qchf = boiling_params_batch(np.array([tin]))[:, 0]
        if q < qchf:
            Ts = T0 + (Tchf - T0) * (q / qchf) ** (1 / n)
            r = env._reward(q, env.cooling_power(q, tin), Ts, Tchf - Ts, False)
            if r > best:
                best, best_tin = r, tin
    return best_tin


def policy_map_task(task):
    """Inlet temperature a controller settles at under a constant load (mean of the last 50 s)."""
    name, seed, q = task
    if name == "Optimum":
        return [name, "", q, optimal_inlet(q)]
    m = run_episodes(make_controller(name, seed), range(8), trace=True, q_range=(q, q), max_steps=200)
    return [name, "" if seed is None else seed, q, float(np.nanmean(m["traces"]["Tin_eff"][:, -50:]))]


def guard_margin_task(task):
    """Tuned PID whose guard keeps another minimum CHF margin (the tuned value is 2.1 degC)."""
    margin_min, scenario = task
    gains = json.loads((RESULTS / "pid_gains.json").read_text())["guard"]
    m = run_episodes(PID(**{**gains, "margin_min": margin_min}), TEST_SEEDS, **SCENARIOS[scenario])
    return [margin_min, scenario] + [float(m[k].mean()) for k in METRICS]


def write_csv(filename, header, rows):
    with open(RESULTS / filename, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"wrote results/{filename} ({len(rows)} rows)", flush=True)


def main():
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(run_task, evaluation_tasks()))
        rows += [["Steady-state reference", "", sc, reference_return(SCENARIOS[sc])] + [""] * (len(METRICS) - 1)
                 for sc in SCENARIOS]
        write_csv("evaluation.csv", ["controller", "seed", "scenario", *METRICS], rows)

        loads = [float(q) for q in range(20, 201, 5)]
        tasks = [("Optimum", None, q) for q in loads] + [("PID + guard", None, q) for q in loads]
        tasks += [(f"final/{algo}", s, q) for algo in ("PPO", "SAC") for s in TRAIN_SEEDS for q in loads]
        write_csv("policy_map.csv", ["controller", "seed", "q", "Tin"], list(pool.map(policy_map_task, tasks)))

        tasks = [(m, sc) for sc in SCENARIOS for m in (3.0, 4.0)]
        write_csv("pid_guard_margin.csv", ["margin_min", "scenario", *METRICS],
                  list(pool.map(guard_margin_task, tasks)))

    m = run_episodes(make_controller("PID + guard", None), VALIDATION_SEEDS, randomize=True)
    (RESULTS / "validation_baselines.json").write_text(
        json.dumps({"PID + guard": {k: float(m[k].mean()) for k in METRICS}}, indent=2))

    traces = {}
    for name, seed in [("PID + guard", None)] + [(f"final/{a}", s) for a in ("PPO", "SAC") for s in TRAIN_SEEDS]:
        t = run_episodes(make_controller(name, seed), [TRACE_SEED], trace=True)["traces"]
        traces.update({f"{name}|{'' if seed is None else seed}|{k}": v[0] for k, v in t.items()})
    np.savez_compressed(RESULTS / "trace.npz", **traces)
    print("wrote results/trace.npz")


if __name__ == "__main__":
    main()
