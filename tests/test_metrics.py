import numpy as np
from src.evaluation.metrics import compute_metrics
from src.utils.config import SimConfig
from src.utils.simulation import SimResult

sim = SimConfig()


def fake(c, u=None, sp=3.0):
    n = len(c)
    t = np.arange(n) * sim.dt
    return SimResult(t, np.full(n, sp), np.array(c, float), np.array(c, float),
                     np.zeros(n) if u is None else np.array(u, float))


def test_perfect_tracking():
    m = compute_metrics(fake([3.0] * 600), sim)
    assert m["RMSE"] == 0 and m["Overshoot_%"] == 0 and m["Time_toxic"] == 0


def test_time_toxic_and_max():
    c = [3.0] * 590 + [7.0] * 10
    m = compute_metrics(fake(c), sim)
    assert np.isclose(m["Time_toxic"], 1.0) and m["Max_conc"] == 7.0


def test_overshoot_percent():
    c = [3.0] * 300 + [3.6] * 300
    assert np.isclose(compute_metrics(fake(c), sim)["Overshoot_%"], 20.0)


def test_noise_does_not_count_as_oscillation():
    c = 3.0 + 0.01 * np.where(np.arange(600) % 2 == 0, 1, -1)
    assert compute_metrics(fake(c), sim)["Oscillations"] == 0


def test_warning_time_and_safety_margin():
    c = [3.0] * 590 + [5.0] * 10
    m = compute_metrics(fake(c), sim)
    assert np.isclose(m["Time_warning"], 1.0)
    assert np.isclose(m["Safety_margin"], 1.0)    # 6 - 5