import numpy as np
from src.patient.sensor import Sensor
from src.patient.patient_variability import sample_cohort, scaled_params
from src.utils.config import SensorConfig, VariabilityConfig, PKParams


def test_sensor_delay():
    s = Sensor(SensorConfig(noise_std=0.0, delay=0.5), dt=0.1)   # 5 خطوات
    out = [s.measure(float(i)) for i in range(1, 11)]
    # أول 5 قياسات لسه شايفة القيمة الابتدائية (0)، وبعدها القيم بتظهر متأخرة 5 خطوات
    assert out[:5] == [0.0] * 5
    assert out[5] == 1.0


def test_sensor_no_delay_no_noise_is_identity():
    s = Sensor(SensorConfig(noise_std=0.0, delay=0.0), dt=0.1)
    assert s.measure(2.5) == 2.5


def test_sensor_noise_statistics():
    s = Sensor(SensorConfig(noise_std=0.1, delay=0.0), dt=0.1, rng=np.random.default_rng(0))
    x = np.array([s.measure(3.0) for _ in range(5000)])
    assert abs(x.mean() - 3.0) < 0.01
    assert abs(x.std() - 0.1) < 0.01


def test_cohort_within_bounds_and_reproducible():
    base, spread = PKParams(), 0.30
    a = sample_cohort(50, seed=1, base=base, cfg=VariabilityConfig(spread))
    b = sample_cohort(50, seed=1, base=base, cfg=VariabilityConfig(spread))
    assert a == b                                           # نفس الـ seed = نفس المرضى
    for p in a:
        assert 0.7 * base.k10 <= p.k10 <= 1.3 * base.k10


def test_scaled_params():
    p = scaled_params(k10=0.6)
    assert np.isclose(p.k10, 0.6 * PKParams().k10)
    assert p.V1 == PKParams().V1


def test_sensor_dropout_freezes_reading():
    s = Sensor(SensorConfig(noise_std=0.0, delay=0.0, dropout_start=0.25, dropout_end=0.55), dt=0.1)
    out = [s.measure(float(i)) for i in range(1, 11)]
    assert out[:3] == [1.0, 2.0, 3.0]        # قبل التعطّل
    assert out[3:6] == [3.0, 3.0, 3.0]       # متجمّد على آخر قراءة
    assert out[6] == 7.0                      # رجع يشتغل