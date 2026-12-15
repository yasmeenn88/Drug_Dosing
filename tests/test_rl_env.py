import numpy as np

from src.controllers.nn_controller import MLP
from src.controllers.rl_controller import RLController, augment_obs
from src.controllers.rl_env import DrugDosingEnv, step_reward
from src.utils.config import SimConfig

sim = SimConfig()


def test_env_reset_and_step_shapes():
    env = DrugDosingEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (64,) and obs.dtype == np.float32
    obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
    assert obs.shape == (64,) and np.isfinite(r) and not term and not trunc
    assert np.isclose(info["u"], sim.u_max / 2)          # action=0 -> نص أقصى جرعة


def test_env_reproducible_with_seed():
    a, b = DrugDosingEnv(), DrugDosingEnv()
    assert np.allclose(a.reset(seed=3)[0], b.reset(seed=3)[0])
    act = np.array([0.5], dtype=np.float32)
    assert np.allclose(a.step(act)[0], b.step(act)[0])


def test_episode_ends_by_truncation():
    env = DrugDosingEnv()
    env.reset(seed=1)
    for _ in range(env.n_steps):
        _, _, term, trunc, _ = env.step(np.array([-1.0], dtype=np.float32))
    assert trunc and not term


def test_reward_orders_safety_above_accuracy():
    ok = step_reward(c=2.5, sp=3.0, u=2.0, u_prev=2.0)           # قريب من الهدف وآمن
    warn = step_reward(c=5.0, sp=3.0, u=2.0, u_prev=2.0)         # في منطقة التحذير
    toxic = step_reward(c=7.0, sp=3.0, u=2.0, u_prev=2.0)        # سام
    assert ok > warn > toxic
    assert toxic < -10                                            # السُمّية عقوبتها ضخمة
    assert step_reward(3.0, 3.0, 5.0, 5.0) > step_reward(3.0, 3.0, 5.0, 0.0)   # هدوء المضخة بيكسب


def test_augment_obs_adds_relative_error():
    obs = np.zeros(62)
    obs[:30] = 2.4 / 6.0           # كل القياسات 2.4
    obs[60] = 3.0 / 6.0            # الهدف 3
    out = augment_obs(obs)
    assert out.shape == (64,) and np.isclose(out[62], 0.6) and np.isclose(out[63], 0.6)   # (3-2.4)/3*3


def _const_policy(a):
    net = MLP([64, 1])
    net.W[0][:] = 0.0
    net.b[0][:] = a
    return net


def test_rl_controller_maps_action_to_pump_range():
    for a, expected in [(-1.0, 0.0), (0.0, 5.0), (1.0, 10.0), (5.0, 10.0)]:   # الأخير: بره المدى -> بيتقص
        c = RLController(_const_policy(a), sim.u_min, sim.u_max, sim.dt)
        assert np.isclose(c.step(3.0, 1.0), expected)