"""نموذج المريض: غرفتين (دم + أنسجة).

   dA1/dt = -(k10 + k12)*A1 + k21*A2 + u
   dA2/dt =  k12*A1 - k21*A2
   C = A1 / V1

بنحل المعادلات بشكل دقيق (exact discretization) باستخدام matrix exponential،
وده أسرع بكتير من solve_ivp جوا حلقة المحاكاة، وده مهم جداً للـ RL.
"""
import numpy as np
from scipy.linalg import expm

from src.utils.config import PKParams


class PKPatient:
    def __init__(self, params: PKParams = PKParams(), dt: float = 0.1):
        self.p = params
        self.dt = dt
        self._build_discrete_model()
        self.reset()

    def _build_discrete_model(self):
        p = self.p
        A = np.array([[-(p.k10 + p.k12), p.k21],
                      [p.k12,            -p.k21]])
        B = np.array([[1.0], [0.0]])

        # Zero-order hold: الجرعة ثابتة طول الخطوة الواحدة
        # Ad = e^(A*dt) ،  Bd = A^-1 (Ad - I) B
        self.Ad = expm(A * self.dt)
        self.Bd = np.linalg.solve(A, (self.Ad - np.eye(2)) @ B)

    def reset(self):
        self.x = np.zeros(2)   # [A1, A2] بالـ mg، المريض بيبدأ من غير دواء
        return self.concentration

    @property
    def concentration(self) -> float:
        """التركيز الحقيقي في الدم (µg/mL)."""
        return float(self.x[0] / self.p.V1)

    def step(self, u: float) -> float:
        """ينفّذ خطوة واحدة بمعدل ضخ u (mg/min) ويرجّع التركيز الحقيقي."""
        u = max(u, 0.0)
        self.x = self.Ad @ self.x + (self.Bd * u).ravel()
        return self.concentration

    def steady_state_rate(self, c_target: float) -> float:
        """معدل الضخ اللي يثبّت التركيز عند c_target (مفيد كمرجع ولتجربة النموذج)."""
        return c_target * self.p.V1 * self.p.k10