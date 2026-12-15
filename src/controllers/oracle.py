
import numpy as np

from src.patient.pk_model import PKPatient


class Oracle:
    def __init__(self, patient: PKPatient, u_max: float, horizon_steps: int = 15):
        self.patient, self.u_max = patient, u_max
        Ad, Bd = patient.Ad, patient.Bd
        self.AdH = np.linalg.matrix_power(Ad, horizon_steps)
        S = sum(np.linalg.matrix_power(Ad, k) @ Bd for k in range(horizon_steps))
        self.g = float(S[0, 0] / patient.p.V1)
        self.V1 = patient.p.V1

    def act(self, setpoint: float) -> float:
        c_free = float((self.AdH @ self.patient.x)[0] / self.V1)
        return float(np.clip((setpoint - c_free) / self.g, 0.0, self.u_max))