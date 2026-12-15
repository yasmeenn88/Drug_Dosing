"""حلقة المحاكاة المقفولة: مريض + سنسور + كنترولر.

أي كنترولر (PID / Fuzzy / NN / RL) لازم يبقى عنده:
    reset()
    step(setpoint, y_measured) -> u
"""
from dataclasses import dataclass

import numpy as np

from src.patient.pk_model import PKPatient
from src.patient.sensor import Sensor
from src.utils.config import PKParams, SimConfig, SensorConfig


@dataclass
class SimResult:
    t: np.ndarray
    setpoint: np.ndarray
    c_true: np.ndarray    # التركيز الحقيقي (للتقييم والرسم بس)
    c_meas: np.ndarray    # اللي الكنترولر شافه فعلاً
    u: np.ndarray         # الجرعة (mg/min)


def simulate(controller,
             patient_params: PKParams = PKParams(),
             setpoint=None,
             sim: SimConfig = SimConfig(),
             sensor_cfg: SensorConfig = SensorConfig(),
             seed: int = 0) -> SimResult:
    """setpoint: رقم ثابت، أو function(t) لو الهدف بيتغير، أو None (ياخد القيمة من SimConfig)."""
    if callable(setpoint):
        sp_fn = setpoint
    else:
        sp_value = sim.setpoint if setpoint is None else setpoint
        sp_fn = lambda t: sp_value

    n = int(round(sim.t_end / sim.dt))
    patient = PKPatient(patient_params, sim.dt)
    sensor = Sensor(sensor_cfg, sim.dt, np.random.default_rng(seed))
    controller.reset()
    sensor.reset(patient.concentration)

    t = np.arange(n) * sim.dt
    sp, c_true, c_meas, u = (np.zeros(n) for _ in range(4))

    for k in range(n):
        c_true[k] = patient.concentration
        c_meas[k] = sensor.measure(c_true[k])
        sp[k] = sp_fn(t[k])
        u[k] = float(np.clip(controller.step(sp[k], c_meas[k]), sim.u_min, sim.u_max))
        patient.step(u[k])

    return SimResult(t, sp, c_true, c_meas, u)