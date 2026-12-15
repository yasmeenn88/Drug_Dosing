import numpy as np
from src.patient.pk_model import PKPatient


def test_no_drug_stays_zero():
    p = PKPatient()
    for _ in range(100):
        assert p.step(0.0) == 0.0


def test_concentration_never_negative():
    p = PKPatient()
    for _ in range(500):
        assert p.step(5.0) >= 0.0


def test_steady_state_infusion_reaches_target():
    """لو ضخينا بمعدل الـ steady-state، التركيز لازم يقرب من الهدف مع الوقت."""
    p = PKPatient()
    u = p.steady_state_rate(3.0)
    c = 0.0
    for _ in range(int(2000 / p.dt)):   # وقت طويل
        c = p.step(u)
    assert np.isclose(c, 3.0, rtol=0.01)


def test_drug_clears_after_stop():
    p = PKPatient()
    for _ in range(100):
        p.step(5.0)
    peak = p.concentration
    for _ in range(int(300 / p.dt)):
        p.step(0.0)
    assert p.concentration < 0.05 * peak