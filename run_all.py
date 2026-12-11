"""Reproduce the whole study with one command.

    python run_all.py               # everything: tests, PID tuning, sweep, training, evaluation, figures, tables
    python run_all.py --eval-only   # reuse the trained agents in runs/ and redo the evaluation, figures and tables
"""
import argparse
import subprocess
import sys
import time


def run(*args):
    print(f"\n=== python {' '.join(args)} ===", flush=True)
    start = time.time()
    subprocess.run([sys.executable, *args], check=True)
    print(f"--- {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-only", action="store_true", help="skip PID tuning and training")
    args = parser.parse_args()

    run("-m", "pytest", "-q", "tests")
    if not args.eval_only:
        run("tune_pid.py")
        run("train.py", "sweep", "final", "aged", "ablation", "failed")
    run("evaluate.py")
    run("analyze_failures.py")
    run("report.py")
