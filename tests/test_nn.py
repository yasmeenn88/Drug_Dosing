import numpy as np

from src.controllers.nn_controller import FeatureBuilder, MLP, NNController
from src.controllers.oracle import Oracle
from src.patient.pk_model import PKPatient
from src.utils.config import SimConfig

sim = SimConfig()


def test_mlp_learns_simple_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (2000, 2))
    Y = (0.5 * X[:, :1] + 0.3 * X[:, 1:])           # دالة خطية بسيطة
    net = MLP([2, 16, 1], seed=0)
    net.fit(X, Y, epochs=60, lr=5e-3, batch=128)
    assert np.mean((net.forward(X) - Y) ** 2) < 1e-3


def test_mlp_save_load_roundtrip(tmp_path):
    net = MLP([4, 8, 1], seed=1)
    p = tmp_path / "w.npz"
    net.save(p)
    x = np.random.default_rng(0).normal(size=(5, 4))
    assert np.allclose(net.forward(x), MLP.load(p).forward(x))


def test_feature_builder_dimension_and_history():
    fb = FeatureBuilder(u_max=10.0, dt=0.1, history=30)
    x = fb.build(3.0, 1.0)
    assert x.shape == (fb.dim,) == (62,)
    fb.push_action(5.0)
    assert np.isclose(fb.dose, 0.5)


def test_nn_controller_output_within_pump_limits():
    c = NNController(MLP([62, 16, 1], seed=0), sim.u_min, sim.u_max, sim.dt)
    rng = np.random.default_rng(0)
    for _ in range(300):
        assert sim.u_min <= c.step(3.0, rng.uniform(0, 8)) <= sim.u_max


def test_oracle_reaches_setpoint_without_overshoot():
    pt = PKPatient(dt=sim.dt)
    o = Oracle(pt, sim.u_max)
    c = [pt.step(o.act(3.0)) for _ in range(600)]
    assert max(c) < 3.05 and abs(c[-1] - 3.0) < 0.05