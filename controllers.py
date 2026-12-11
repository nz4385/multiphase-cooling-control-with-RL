"""Non-learning controllers and the wrapper for trained agents, all with the interface of simulate.py."""
from __future__ import annotations

import numpy as np

from boiling_chamber_env import TIN_MAX, TIN_MIN
from simulate import boiling_params_batch

DTIN_MAX = 2.0     # set-point rate limit [degC per step], the same for every controller
TIN_NOM = 30.0     # PID operating point: middle of the 20-40 degC range


class PID:
    """PID on the chip temperature with a critical-heat-flux (CHF) guard.

        Tin_cmd = Tin_nom + Kp e + Ki sum(e dt) + Kd de/dt,     e = Ts_set - Ts

    A warm inlet costs less cooling power, so holding Ts at a high set-point is the efficient behaviour.
    A warm inlet also RAISES the critical heat flux of this chamber, so a PID that only sees Ts cools a
    hot chip straight into CHF. The guard watches  margin = Tchf(Tin_eff) - Ts  and warms the inlet when
    the margin gets small:

        Tin_cmd = max(Tin_cmd, Tin_nom + Kg (margin_min - margin))
    """

    def __init__(self, Ts_set=55.0, Kp=1.0, Ki=0.0, Kd=0.0, guard=True, margin_min=8.0, Kg=2.0):
        self.Ts_set, self.Kp, self.Ki, self.Kd = Ts_set, Kp, Ki, Kd
        self.guard, self.margin_min, self.Kg = guard, margin_min, Kg

    def reset(self, n):
        self.integral, self.e_prev = np.zeros(n), None

    def __call__(self, obs, st):
        e = self.Ts_set - st.Ts
        d = 0.0 if self.e_prev is None else e - self.e_prev            # control step is 1 s
        self.e_prev = e
        I_lim = 0.5 * (TIN_MAX - TIN_MIN)
        I_new = np.clip(self.integral + self.Ki * e, -I_lim, I_lim)
        raw = TIN_NOM + self.Kp * e + I_new + self.Kd * d
        cmd = np.clip(raw, TIN_MIN, TIN_MAX)
        # Anti-windup: stop integrating while saturated, unless the error drives out of saturation.
        integrate = (cmd == raw) | ((raw > TIN_MAX) & (e < 0)) | ((raw < TIN_MIN) & (e > 0))
        self.integral = np.where(integrate, I_new, self.integral)
        if self.guard:
            cmd = np.maximum(cmd, guard_floor(st, self.margin_min, self.Kg))
        return np.clip((cmd - st.Tin_set) / DTIN_MAX, -1, 1)


def guard_floor(st, margin_min, Kg):
    """Lowest inlet set-point the CHF guard allows."""
    margin = boiling_params_batch(st.Tin_eff)[2] - st.Ts
    return np.minimum(TIN_NOM + Kg * (margin_min - margin), TIN_MAX)


class Agent:
    """Deterministic policy of a trained Stable-Baselines3 model."""

    def __init__(self, model):
        self.model = model

    def reset(self, n):
        pass

    def __call__(self, obs, st):
        return self.model.predict(obs, deterministic=True)[0].reshape(-1)
