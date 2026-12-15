import numpy as np
from src.controllers.pid_controller import PID
from src.utils.simulation import simulate
from src.utils.config import SimConfig, PIDGains

sim = SimConfig()
g = PIDGains()


def make_pid():
    return PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt)


def test_output_within_limits():
    pid = make_pid()
    for _ in range(200):
        u = pid.step(3.0, 0.0)
        assert sim.u_min <= u <= sim.u_max


def test_anti_windup_keeps_integral_bounded():
    pid = make_pid()
    for _ in range(500):          # الخطأ كبير ومستمر والمضخة مشبّعة
        pid.step(3.0, 0.0)
    assert pid.integral < 5.0     # من غير anti-windup كانت هتعدي 30


def test_closed_loop_reaches_setpoint_safely():
    r = simulate(make_pid(), sim=sim, seed=1)
    n = len(r.c_true)
    assert abs(r.c_true[-n // 10:].mean() - sim.setpoint) < 0.15
    assert r.c_true.max() < sim.c_toxic


def test_setpoint_can_be_a_function():
    r = simulate(make_pid(), setpoint=lambda t: 3.0 if t < 30 else 4.0, sim=sim, seed=1)
    assert r.setpoint[0] == 3.0 and r.setpoint[-1] == 4.0