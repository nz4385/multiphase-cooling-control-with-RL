"""Why do the controllers still reach CHF? (writes results/failures.csv and prints a summary)

    python analyze_failures.py

Every CHF episode on the 5000 test workloads of the randomized environment is looked at again. If CHF follows
a load jump (a new load level more than 30 W/cm^2 above the load before it, and CHF within 40 s of the jump),
the episode is run again with the warmest action (+1: the inlet set-point rises 2 degC per second) forced
from d seconds after the jump. A controller can see the load rise 1 s after the jump at the earliest.
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from boiling_chamber_env import BoilingChamberEnv, random_levels
from config import TEST_SEEDS, TRAIN_SEEDS
from evaluate import make_controller
from simulate import run_episodes

DELAYS = (1, 3, 5, 10)        # seconds between the jump and the start of full warming
CONTROLLERS = [("PID + guard", None)] + [(f"final/{a}", s) for a in ("PPO", "SAC") for s in TRAIN_SEEDS]


class WarmFrom:
    """The controller's own actions, then the warmest action from step `start` on (one start per episode)."""

    def __init__(self, controller, start):
        self.controller, self.start = controller, np.asarray(start)

    def reset(self, n):
        self.controller.reset(n)
        self.k = 0

    def __call__(self, obs, st):
        action = np.where(self.k >= self.start, 1.0, self.controller(obs, st))
        self.k += 1
        return action


def last_jump(seed: int, step: int):
    """Step and value of the last load level drawn at or before `step`, and the load just before it."""
    changes = []
    env = BoilingChamberEnv(randomize=True)
    env.workload = partial(random_levels, changes=changes)    # same random numbers, so the same workload
    env.reset(seed=seed)
    k, level = max(c for c in changes if c[0] <= step)
    return k, level, (env._load[k - 1] if k > 0 else env._q)


def analyze(task):
    name, seed = task
    seeds = np.array(TEST_SEEDS)
    controller = make_controller(name, seed)
    m = run_episodes(controller, seeds, randomize=True, trace=True)
    tr, rows = m["traces"], []
    for i in np.flatnonzero(m["chf"]):
        end = int(m["length"][i]) - 1                                   # step of the CHF event
        k, level, before = last_jump(int(seeds[i]), end)
        jump = bool(level > before + 30 and end - k <= 40)
        inlet_before = tr["Tin_eff"][i, k - 1] if k > 0 else np.nan
        own_action = np.nanmean(np.diff(tr["Tin_set"][i, max(k - 1, 0):k + 6])) / 2.0   # first 6 s after the jump
        saved = [""] * len(DELAYS)
        if jump:
            saved = [int(run_episodes(WarmFrom(controller, [k + d]), [int(seeds[i])], randomize=True)["chf"][0] == 0)
                     for d in DELAYS]
        rows.append([name, "" if seed is None else seed, int(seeds[i]), end, k, before, level, int(jump),
                     inlet_before, own_action, *saved])
    return rows


def main():
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("spawn")) as pool:
        rows = [row for rows in pool.map(analyze, CONTROLLERS) for row in rows]
    header = ["controller", "seed", "test_seed", "chf_step", "jump_step", "load_before", "new_level", "after_jump",
              "inlet_before", "mean_action_after_jump", *[f"saved_if_warmed_{d}s_after" for d in DELAYS]]
    with open("results/failures.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"wrote results/failures.csv ({len(rows)} rows)")

    for name in ("PID + guard", "final/PPO", "final/SAC"):
        all_ = [r for r in rows if r[0] == name]
        jumps = [r for r in all_ if r[7]]
        print(f"{name}: {len(all_)} CHF episodes, {len(jumps)} right after a load jump "
              f"(median load {np.median([r[5] for r in jumps]):.0f} -> {np.median([r[6] for r in jumps]):.0f} W/cm2, "
              f"inlet {np.nanmedian([r[8] for r in jumps]):.1f} degC). Mean action in the 6 s after the jump: "
              f"{np.nanmean([r[9] for r in jumps]):+.2f}. Saved by the warmest action from "
              + ", ".join(f"{d} s after the jump: {sum(r[10 + j] for r in jumps)}" for j, d in enumerate(DELAYS)))


if __name__ == "__main__":
    main()
