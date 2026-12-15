"""سيناريوهات الاختبار: نفس الحالات بالظبط لكل الكنترولرز."""
from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.patient.patient_variability import sample_cohort, scaled_params
from src.utils.config import PKParams, SEED, SensorConfig, SimConfig
from src.utils.simulation import simulate


@dataclass(frozen=True)
class Scenario:
    name: str
    params: PKParams
    sensor: SensorConfig
    setpoint: Optional[Callable] = None


SCENARIOS = [
    Scenario("1_nominal_clean", PKParams(), SensorConfig(noise_std=0.0, delay=0.0)),
    Scenario("2_slow_clearance", scaled_params(k10=0.6), SensorConfig()),
    Scenario("3_fast_clearance", scaled_params(k10=1.4), SensorConfig()),
    Scenario("4_noise_and_delay", PKParams(), SensorConfig(noise_std=0.3, delay=1.0)),
    Scenario("5_setpoint_change", PKParams(), SensorConfig(),
             setpoint=lambda t: 3.0 if t < 30 else 4.0),
]

# سيناريوهات الضغط: حالات متطرفة بتختبر الأمان فعلاً
STRESS_SCENARIOS = [
    # أخطر مريض: حجم دم صغير + إخراج بطيء (±50%)
    Scenario("S1_sensitive_patient", scaled_params(V1=0.5, k10=0.5), SensorConfig()),
    # مريض "مقاوم": حجم كبير + إخراج سريع (خطر إن الدوا ما يوصلش)
    Scenario("S2_resistant_patient", scaled_params(V1=1.5, k10=1.5), SensorConfig()),
    # السنسور بيتجمّد من الدقيقة 3 لـ 13 (وإحنا لسه في مرحلة رفع التركيز)
    Scenario("S3_sensor_freeze", PKParams(), SensorConfig(dropout_start=3.0, dropout_end=13.0)),
    # noise عالي + تأخير كبير
    Scenario("S4_heavy_noise_delay", PKParams(), SensorConfig(noise_std=0.5, delay=2.0)),
    # هدف قريب من الحد السام (خطأ في الإدخال مثلاً)
    Scenario("S5_near_toxic_target", PKParams(), SensorConfig(),
             setpoint=lambda t: 5.5),
]


def run_scenarios(controller, sim: SimConfig = SimConfig(), seed: int = SEED, scenarios=None):
    """يرجّع (DataFrame للمقاييس، dict للنتايج عشان الرسم)."""
    rows, raw = [], {}
    for sc in (SCENARIOS if scenarios is None else scenarios):
        r = simulate(controller, sc.params, sc.setpoint, sim, sc.sensor, seed=seed)
        raw[sc.name] = r
        rows.append({"Scenario": sc.name, **compute_metrics(r, sim)})
    return pd.DataFrame(rows).set_index("Scenario"), raw


def run_monte_carlo(controller, n: int = 100, sim: SimConfig = SimConfig(),
                    sensor: SensorConfig = SensorConfig(), seed: int = SEED) -> pd.DataFrame:
    """n مريض عشوائي (نفس الـ cohort لكل الكنترولرز لأن الـ seed ثابت). صف لكل مريض."""
    rows = []
    for i, params in enumerate(sample_cohort(n, seed)):
        r = simulate(controller, params, None, sim, sensor, seed=seed + i)
        rows.append(compute_metrics(r, sim))
    return pd.DataFrame(rows)