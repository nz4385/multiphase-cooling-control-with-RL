# RL control of a boiling-chamber cooler

Code for the paper "Efficient Control of a Multiphase Electronics Cooling Solution for Data Centers": a Gymnasium environment of the boiling chamber, a PID baseline with a CHF guard, and PPO and SAC agents (Stable-Baselines3).

## Run

```bash
pip install -r requirements.txt
python run_all.py --eval-only   # tests, then evaluates the trained agents in runs/ and makes every figure and table (~20 core-minutes)
python run_all.py               # everything from scratch, including PID tuning and training (~6.5 core-hours)
```

Results are written to `results/`, figures and tables to `paper/figures` and `paper/tables`. Python 3.13, no GPU needed.
