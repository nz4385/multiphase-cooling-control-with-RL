"""Tune the PID baselines with Optuna on the validation workloads (writes results/pid_gains.json).

    python tune_pid.py

The score is the mean return of the environment's own reward on the same 1000 validation workloads that
select the RL checkpoints, so the PID is optimised for exactly what the agents are rewarded for.
Three variants are tuned:
    guard       PID with the CHF guard (the baseline of the paper)
    no_guard    plain PID on the chip temperature
    aged        PID with guard, tuned on chambers with an aged thermal interface
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import optuna

from config import AGED, VALIDATION_SEEDS
from controllers import PID
from simulate import run_episodes

N_TRIALS = 400
VARIANTS = {"guard": {}, "no_guard": {}, "aged": AGED}


def tune(variant: str) -> tuple[str, dict]:
    guard = variant != "no_guard"
    env_kwargs = {"randomize": True, **VARIANTS[variant]}

    def objective(trial):
        gains = dict(Ts_set=trial.suggest_float("Ts_set", 45.0, 75.0),
                     Kp=trial.suggest_float("Kp", 0.1, 10.0, log=True),
                     Ki=trial.suggest_float("Ki", 1e-3, 0.5, log=True),
                     Kd=trial.suggest_float("Kd", 0.0, 4.0))
        if guard:
            gains.update(margin_min=trial.suggest_float("margin_min", -10.0, 15.0),
                         Kg=trial.suggest_float("Kg", 0.5, 10.0))
        return float(run_episodes(PID(guard=guard, **gains), VALIDATION_SEEDS, **env_kwargs)["ret"].mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    hand_set = dict(Ts_set=55.0, Kp=1.0, Ki=0.05, Kd=0.0)           # starting point: gains chosen by hand
    study.enqueue_trial({**hand_set, **(dict(margin_min=8.0, Kg=2.0) if guard else {})})
    study.optimize(objective, n_trials=N_TRIALS)
    print(f"{variant}: validation return {study.trials[0].value:.0f} (hand-set) -> {study.best_value:.0f} (tuned)",
          flush=True)
    return variant, {"guard": guard, **study.best_params}


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(len(VARIANTS), os.cpu_count()), mp_context=mp.get_context("spawn")) as pool:
        gains = dict(pool.map(tune, VARIANTS))
    with open("results/pid_gains.json", "w") as f:
        json.dump(gains, f, indent=2)
    print("wrote results/pid_gains.json")
