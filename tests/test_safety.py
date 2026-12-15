import numpy as np

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.pid_controller import PID
from src.controllers.safety_layer import SafetyLayer
from src.utils.config import FUZZY_TUNED, PID_TUNED, SafetyConfig, SensorConfig, SimConfig
from src.utils.simulation import simulate

sim, cfg = SimConfig(), SafetyConfig()


def pid():
    return PID(PID_TUNED.Kp, PID_TUNED.Ki, PID_TUNED.Kd, sim.u_min, sim.u_max, sim.dt)


def fuzzy():
    return FuzzyPI(sim.u_min, sim.u_max, sim.dt, FUZZY_TUNED.e_max, FUZZY_TUNED.de_max,
                   FUZZY_TUNED.u_step, FUZZY_TUNED.y_filter)


class _Always:
    """كنترولر "خايب": دايماً بيطلب أقصى جرعة."""
    def reset(self): pass
    def step(self, sp, y): return 10.0


def test_layer_caps_dangerous_controller():
    r = simulate(SafetyLayer(_Always(), sim, cfg), sim=sim, seed=1)
    assert r.c_true.max() < sim.c_toxic
    assert r.u.min() >= 0.0 and r.u.max() <= sim.u_max


def test_layer_does_not_interfere_in_normal_operation():
    plain = simulate(pid(), sim=sim, seed=1)
    wrapped_ctrl = SafetyLayer(pid(), sim, cfg)
    wrapped = simulate(wrapped_ctrl, sim=sim, seed=1)
    assert wrapped_ctrl.n_interventions == 0
    assert np.allclose(plain.u, wrapped.u)


def test_layer_prevents_toxicity_when_sensor_freezes():
    freeze = SensorConfig(dropout_start=3.0, dropout_end=13.0)
    without = simulate(fuzzy(), sensor_cfg=freeze, sim=sim, seed=1)
    with_layer = simulate(SafetyLayer(fuzzy(), sim, cfg), sensor_cfg=freeze, sim=sim, seed=1)
    assert without.c_true.max() > sim.c_toxic          # من غير الـ Layer: سُمّية
    assert with_layer.c_true.max() < sim.c_toxic       # معاه: آمن


def test_stuck_sensor_is_detected():
    layer = SafetyLayer(_Always(), sim, cfg)
    layer.reset()
    for _ in range(40):
        layer.step(3.0, 1.0)                           # قراءة ثابتة بالظبط مع جرعات شغّالة
    assert layer.faulty