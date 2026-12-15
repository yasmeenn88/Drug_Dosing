from collections import deque

import numpy as np

from src.patient.pk_model import PKPatient
from src.utils.config import PKParams, SafetyConfig, SimConfig


class SafetyLayer:
    def __init__(self, controller, sim: SimConfig = SimConfig(), cfg: SafetyConfig = SafetyConfig(),
                 nominal: PKParams = PKParams()):
        self.controller, self.sim, self.cfg = controller, sim, cfg
        self.model = PKPatient(nominal, sim.dt)
        H = cfg.horizon_steps
        Ad, Bd = self.model.Ad, self.model.Bd
        self.AdH = np.linalg.matrix_power(Ad, H)
        S = sum(np.linalg.matrix_power(Ad, k) @ Bd for k in range(H))
        self.g = float(S[0, 0] / nominal.V1)
        self.V1 = nominal.V1
        self.reset()

    def reset(self):
        self.controller.reset()
        self.model.reset()
        self.ys = deque(maxlen=self.cfg.stuck_window)
        self.y_f, self.s_ema, self.s_hold = None, 1.0, 1.0
        self.faulty = False
        self.n_interventions = 0

    def step(self, setpoint, y):
        c = self.cfg
        u_cmd = self.controller.step(setpoint, y)

        self.y_f = y if self.y_f is None else c.y_filter * self.y_f + (1 - c.y_filter) * y
        self.ys.append(y)
        c_model = self.model.concentration
        stuck = (len(self.ys) == self.ys.maxlen) and (np.ptp(self.ys) < 1e-6) and (c_model > 0.5)
        if stuck and not self.faulty:
            self.s_hold = self.s_ema
        self.faulty = bool(stuck)

        if self.faulty:
            s = max(self.s_hold * c.fault_margin, c.fault_s_min)
        else:
            if c_model > 1.0:
                s_inst = self.y_f / c_model
                self.s_ema += c.scale_alpha * (s_inst - self.s_ema)
                s = s_inst
            else:
                s = 1.0
        s = float(np.clip(s, 0.3, 4.0))

        c_free = float((self.AdH @ self.model.x)[0] / self.V1)
        u_limit = max(0.0, (c.c_cap / s - c_free) / self.g)
        u_safe = float(np.clip(min(u_cmd, u_limit), self.sim.u_min, self.sim.u_max))
        if u_safe < u_cmd - 1e-9:
            self.n_interventions += 1

        self.model.step(u_safe)
        return u_safe