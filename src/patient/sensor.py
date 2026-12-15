"""السنسور: بيضيف تأخير + noise (+ تعطّل اختياري) على التركيز الحقيقي.

الكنترولر عمره ما بيشوف التركيز الحقيقي، بيشوف القياس بس.
"""
from collections import deque

import numpy as np

from src.utils.config import SensorConfig


class Sensor:
    def __init__(self, cfg: SensorConfig = SensorConfig(), dt: float = 0.1,
                 rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.dt = dt
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_delay = int(round(cfg.delay / dt))   # التأخير بعدد الخطوات
        self.reset()

    def reset(self, c0: float = 0.0):
        # الـ buffer بيبدأ مليان بالتركيز الابتدائي
        self._buf = deque([c0] * (self.n_delay + 1), maxlen=self.n_delay + 1)
        self._k = 0
        self._last = c0

    def measure(self, c_true: float) -> float:
        """بياخد التركيز الحقيقي الحالي ويرجّع القياس (متأخر + noisy، أو متجمّد لو السنسور معطّل)."""
        t = self._k * self.dt
        self._k += 1
        self._buf.append(c_true)
        c = self.cfg
        if c.dropout_start >= 0 and c.dropout_start <= t < c.dropout_end:
            return self._last                         # السنسور متجمّد على آخر قراءة سليمة
        delayed = self._buf[0]                        # أقدم قيمة = من n_delay خطوة فاتت
        noisy = max(delayed + self.rng.normal(0.0, c.noise_std), 0.0)  # التركيز مش بيبقى سالب
        self._last = noisy
        return noisy