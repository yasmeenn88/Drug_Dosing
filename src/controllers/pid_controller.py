import numpy as np


class PID:
    def __init__(self, Kp, Ki, Kd, u_min, u_max, dt, d_filter=0.3, Kaw=None):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.u_min, self.u_max, self.dt = u_min, u_max, dt
        self.alpha = d_filter
        self.Kaw = Kaw if Kaw is not None else (1.0 / Kp if Kp > 0 else 1.0)
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.y_prev = None
        self.d_f = 0.0

    def step(self, setpoint: float, y: float) -> float:
        e = setpoint - y

        if self.y_prev is None:
            self.y_prev = y
        d_raw = -(y - self.y_prev) / self.dt
        self.d_f = self.alpha * self.d_f + (1 - self.alpha) * d_raw
        self.y_prev = y

        u_unsat = self.Kp * e + self.integral + self.Kd * self.d_f
        u = float(np.clip(u_unsat, self.u_min, self.u_max))

        self.integral += (self.Ki * e + self.Kaw * (u - u_unsat)) * self.dt
        return u