import numpy as np
from src.controllers.fuzzy_controller import FuzzyPI
from src.utils.config import SimConfig, FuzzyParams
from src.utils.simulation import simulate

sim, f = SimConfig(), FuzzyParams()


def make():
    return FuzzyPI(sim.u_min, sim.u_max, sim.dt, f.e_max, f.de_max, f.u_step, f.y_filter)


def test_infer_direction():
    c = make()
    assert c.infer(1.0, 0.0) > 0.5       # تحت الهدف بكتير -> زوّد
    assert c.infer(-1.0, 0.0) < -0.5     # فوق الهدف بكتير -> قلّل
    assert abs(c.infer(0.0, 0.0)) < 1e-9  # على الهدف -> ماتغيّرش


def test_output_within_pump_limits():
    c, rng = make(), np.random.default_rng(0)
    for _ in range(500):
        u = c.step(3.0, rng.uniform(0, 8))
        assert sim.u_min <= u <= sim.u_max


def test_closed_loop_safe_and_accurate():
    r = simulate(make(), sim=sim, seed=1)
    n = len(r.c_true)
    assert r.c_true.max() < sim.c_toxic
    assert abs(r.c_true[-n // 10:].mean() - sim.setpoint) < 0.15