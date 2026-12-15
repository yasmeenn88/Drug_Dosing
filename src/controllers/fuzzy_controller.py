import numpy as np

LABELS = ["NB", "NS", "ZE", "PS", "PB"]
CENTERS = np.linspace(-1.0, 1.0, 5)
WIDTH = 0.5

RULES = np.clip(np.add.outer(np.arange(5), np.arange(5)) - 4, -2, 2) + 2

_U = np.linspace(-1.0, 1.0, 201)
_OUT_MF = np.clip(1 - np.abs(_U[None, :] - CENTERS[:, None]) / WIDTH, 0, 1)


def _mu(x):
    return np.clip(1 - np.abs(np.clip(x, -1, 1) - CENTERS) / WIDTH, 0, 1)


class FuzzyPI:
    def __init__(self, u_min, u_max, dt, e_max=3.0, de_max=1.0, u_step=0.3, y_filter=0.8):
        self.u_min, self.u_max, self.dt = u_min, u_max, dt
        self.e_max, self.de_max, self.u_step, self.a = e_max, de_max, u_step, y_filter
        self.reset()

    def reset(self):
        self.u = 0.0
        self.y_f = None
        self.y_f_prev = None

    def infer(self, e_n, de_n):
        """e_n, de_n مطبّعين (-1..1) -> delta_u مطبّع (-1..1)، Mamdani + centroid."""
        fire = np.minimum.outer(_mu(e_n), _mu(de_n))
        out = np.zeros(5)
        np.maximum.at(out, RULES.ravel(), fire.ravel())
        agg = np.max(np.minimum(out[:, None], _OUT_MF), axis=0)
        s = agg.sum()
        return float((agg * _U).sum() / s) if s > 1e-12 else 0.0

    def step(self, setpoint, y):
        if self.y_f is None:
            self.y_f = self.y_f_prev = y
        self.y_f_prev = self.y_f
        self.y_f = self.a * self.y_f + (1 - self.a) * y
        e = setpoint - self.y_f
        de = -(self.y_f - self.y_f_prev) / self.dt
        du = self.infer(e / self.e_max, de / self.de_max)
        self.u = float(np.clip(self.u + du * self.u_step, self.u_min, self.u_max))
        return self.u