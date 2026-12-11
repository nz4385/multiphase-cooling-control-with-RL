"""Train the agents defined in config.EXPERIMENTS, one process per run.

    python train.py final                 # every experiment whose name starts with "final"
    python train.py final ablation        # several groups
    python train.py final --workers 4     # number of parallel runs (default: all CPU cores)

Each run writes to runs/<experiment>/seed_<n>/:
    validation.csv   return, cooling ratio, time over limit and CHF rate on the validation workloads
    best.zip         checkpoint with the highest validation return (Stable-Baselines3 format)
    progress.csv     Stable-Baselines3 training log (losses, entropy, action std)
Finished runs are skipped, so an interrupted command can simply be repeated.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from boiling_chamber_env import WORKLOADS, BoilingChamberEnv
from config import BASE, EXPERIMENTS, N_ENVS, N_EVALS, REWARD_SCALE, VALIDATION_SEEDS
from controllers import Agent
from simulate import run_episodes

RUNS = Path("runs")
REWARD_KEYS = ("w_margin", "w_chf", "reward_offset")      # reward changes apply to training only


class ScaleReward(gym.RewardWrapper):
    """Training only: keeps the value targets at a moderate size. All reported returns are unscaled."""

    def reward(self, reward):
        return REWARD_SCALE * float(reward)


class ValidationCallback(BaseCallback):
    """Scores the deterministic policy on the fixed validation workloads and keeps the best checkpoint."""

    def __init__(self, run_dir: Path, every: int, env_kwargs: dict):
        super().__init__()
        self.run_dir, self.every, self.env_kwargs = run_dir, every, env_kwargs
        self.rows, self.next_eval = [], every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            m = run_episodes(Agent(self.model), VALIDATION_SEEDS, **self.env_kwargs)
            row = [self.num_timesteps] + [m[k].mean() for k in ("ret", "cool_ratio", "over_limit", "chf")]
            if not self.rows or row[1] > max(r[1] for r in self.rows):
                self.model.save(self.run_dir / "best")
            self.rows.append(row)
        return True

    def save_log(self):
        np.savetxt(self.run_dir / "validation.csv", self.rows, delimiter=",", fmt="%.6g", comments="",
                   header="timesteps,ret,cool_ratio,over_limit,chf")


class CurriculumCallback(BaseCallback):
    """Switches the training environments from a simplified workload to the random one at a given step."""

    def __init__(self, switch_at: int):
        super().__init__()
        self.switch_at = switch_at

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.switch_at:
            for env in self.training_env.envs:
                env.unwrapped.workload = WORKLOADS["random"]      # used from the next reset on
        return True


def make_model(algo: str, params: dict, env, seed: int):
    """Build a Stable-Baselines3 model from a flat dict of hyperparameters."""
    params = dict(params)
    lr, net = params.pop("learning_rate"), params.pop("net")
    schedule = (lambda remaining: lr * remaining) if params.pop("lr_decay") else lr
    policy_kwargs = dict(net_arch=[net, net])
    if algo == "PPO":
        policy_kwargs.update(activation_fn=nn.Tanh, log_std_init=params.pop("log_std_init"))
    cls = {"PPO": PPO, "SAC": SAC}[algo]
    return cls("MlpPolicy", env, learning_rate=schedule, policy_kwargs=policy_kwargs, seed=seed,
               device="cpu", **params)


def train(name: str, seed: int) -> str:
    """Train one seed of one experiment."""
    run_dir = RUNS / name / f"seed_{seed}"
    if (run_dir / "validation.csv").exists():
        return f"{name} seed {seed}: already done"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    exp = EXPERIMENTS[name]
    params = {**BASE[exp["algo"]], **exp["params"]}
    steps = params.pop("steps")

    # The chamber (C, tau) is randomised by +/-30% at every reset unless the experiment says otherwise.
    env_kwargs = {"randomize": True, **exp["env"]}
    if exp["curriculum"]:
        env_kwargs["workload"] = exp["curriculum"]
    venv = DummyVecEnv([lambda: ScaleReward(Monitor(BoilingChamberEnv(**env_kwargs)))] * N_ENVS)
    model = make_model(exp["algo"], params, venv, seed)
    model.set_logger(configure(str(run_dir), ["csv"]))

    # Validation always uses the randomised chamber, the random workload and the standard reward.
    val_kwargs = {"randomize": True, **{k: v for k, v in exp["env"].items() if k not in REWARD_KEYS}}
    callback = ValidationCallback(run_dir, steps // N_EVALS, val_kwargs)
    callbacks = [callback, CurriculumCallback(steps // 2)] if exp["curriculum"] else [callback]
    start = time.time()
    model.learn(steps, callback=callbacks)
    callback.save_log()                     # written last: marks the run as finished
    best = max(callback.rows, key=lambda r: r[1])
    return (f"{name} seed {seed}: best validation return {best[1]:.0f} "
            f"(CHF {100 * best[4]:.1f}%) at {best[0]:,} steps, {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", help="experiment names or prefixes, e.g. final ablation sweep/SAC")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    jobs = [(name, seed) for name, exp in EXPERIMENTS.items() for seed in exp["seeds"]
            if any(name.startswith(g) for g in args.groups)]
    if not jobs:
        parser.error(f"no experiment starts with {args.groups}; choose from {sorted(EXPERIMENTS)}")
    print(f"{len(jobs)} runs on {args.workers} processes", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(train, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] {future.result()}", flush=True)


if __name__ == "__main__":
    main()
