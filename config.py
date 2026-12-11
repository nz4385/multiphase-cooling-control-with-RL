"""Every setting that defines an experiment. Nothing is chosen on the test workloads."""

# ---------------------------------------------------------------------------------------------
# Seeds. One environment seed fixes the workload, the chamber (C, tau, age) and the initial state of an episode.
# ---------------------------------------------------------------------------------------------
TRAIN_SEEDS = [0, 1, 2, 3, 4]               # every agent except those of the hyperparameter sweep
SWEEP_SEEDS = [100, 101, 102]               # hyperparameter sweep only
VALIDATION_SEEDS = range(50_000, 51_000)    # PID gains, hyperparameters and checkpoints are chosen on these
TEST_SEEDS = range(1_000, 6_000)            # reported results only

# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
N_ENVS = 8              # parallel environments per training run
N_EVALS = 20            # validation rounds per training run; the best checkpoint is kept
REWARD_SCALE = 0.02     # training only: returns of ~2500 (discounted) would swamp the critic's loss

BASE = {
    "PPO": dict(
        steps=1_000_000, learning_rate=3e-4, lr_decay=False, gamma=0.99, n_steps=1024, batch_size=256,
        n_epochs=10, gae_lambda=0.95, clip_range=0.2, ent_coef=0.001, log_std_init=-1.0, net=64),
    "SAC": dict(
        steps=200_000, learning_rate=3e-4, lr_decay=False, gamma=0.99, batch_size=256, buffer_size=200_000,
        learning_starts=5_000, train_freq=1, gradient_steps=1, tau=0.005, net=64),
}

# Hyperparameter sweep: one factor at a time around BASE.
SWEEP = {
    "PPO": dict(learning_rate=[1e-4, 1e-3], lr_decay=[True], gamma=[0.98, 0.995],
                log_std_init=[-2.0, 0.0], ent_coef=[0.0, 0.01]),
    "SAC": dict(learning_rate=[1e-4, 1e-3], lr_decay=[True], gamma=[0.98, 0.995]),
}
# Changes that beat BASE in the sweep, combined ("sweep/<algo>/combined" checks the combination).
COMBINED = {
    "PPO": dict(ent_coef=0.01, gamma=0.98, lr_decay=True),
    "SAC": dict(learning_rate=1e-3, gamma=0.98),
}
# Final settings: for SAC the learning rate alone did better than the combination.
TUNED = {"PPO": COMBINED["PPO"], "SAC": dict(learning_rate=1e-3)}

# ---------------------------------------------------------------------------------------------
# Test environments. The agents are trained, and the PID is tuned, on "randomized" only.
# ---------------------------------------------------------------------------------------------
SCENARIOS = {
    "nominal": {},                                  # C = 10 J/(cm^2 K), tau = 15 s
    "randomized": dict(randomize=True),             # C and tau within +/-30%
}
AGED = dict(tim_range=(0.0, 0.05))                  # every episode is a chamber of a different, unknown age

# ---------------------------------------------------------------------------------------------
# Experiments: name -> algorithm, hyperparameter changes, environment changes, workload of the first half of
# training (if different), seeds
# ---------------------------------------------------------------------------------------------
EXPERIMENTS = {}


def _add(name, algo, params=None, env=None, curriculum=None, seeds=TRAIN_SEEDS):
    EXPERIMENTS[name] = dict(algo=algo, params=params or {}, env=env or {}, curriculum=curriculum, seeds=seeds)


for _algo, _factors in SWEEP.items():
    _add(f"sweep/{_algo}/base", _algo, seeds=SWEEP_SEEDS)
    for _key, _values in _factors.items():
        for _value in _values:
            _add(f"sweep/{_algo}/{_key}={_value}", _algo, params={_key: _value}, seeds=SWEEP_SEEDS)
    _add(f"sweep/{_algo}/combined", _algo, params=COMBINED[_algo], seeds=SWEEP_SEEDS)

for _algo in ("PPO", "SAC"):
    _tuned = TUNED[_algo]
    _add(f"final/{_algo}", _algo, _tuned)
    _add(f"aged/{_algo}", _algo, _tuned, env=AGED)
    # Ablations: what the agent sees of CHF, and what the reward says about it
    _add(f"ablation/{_algo}/no margin feature", _algo, _tuned, env=dict(observe_margin=False))
    _add(f"ablation/{_algo}/no headroom features", _algo, _tuned, env=dict(observe_headroom=False))
    _add(f"ablation/{_algo}/neither feature", _algo, _tuned, env=dict(observe_margin=False, observe_headroom=False))
    _add(f"ablation/{_algo}/no margin reward", _algo, _tuned, env=dict(w_margin=0.0))
    _add(f"ablation/{_algo}/strong margin reward", _algo, _tuned, env=dict(w_margin=12.0))
    _add(f"ablation/{_algo}/high CHF penalty", _algo, _tuned, env=dict(w_chf=10_000.0))
    # Ideas that did not work
    _add(f"failed/{_algo}/constant-load curriculum", _algo, _tuned, curriculum="constant")

# Sign of the reward: the best possible step earns 25.1, so an offset of -25.1 turns every step into a cost.
_add("failed/PPO/low CHF penalty", "PPO", TUNED["PPO"], env=dict(w_chf=100.0))
_add("failed/PPO/low CHF penalty, all-negative reward", "PPO", TUNED["PPO"],
     env=dict(w_chf=100.0, reward_offset=-25.1))
