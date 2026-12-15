import numpy as np

from src.controllers.ppo_numpy import PPOAgent, RunningStd
from src.controllers.rl_env import DrugDosingEnv


def test_running_std_matches_numpy():
    x = np.random.default_rng(0).normal(5.0, 2.0, 5000)
    r = RunningStd()
    for chunk in np.array_split(x, 10):
        r.update(chunk)
    assert abs(r.var - x.var()) < 0.05 and abs(r.mean - x.mean()) < 0.01


def test_gae_matches_manual_calculation():
    a = PPOAgent(64, seed=0, gamma=0.9, lam=0.5)
    B = {"r": np.array([[1.0], [2.0]]), "v": np.array([[0.5], [1.0]]),
         "done": np.zeros((2, 1)), "last_v": np.array([2.0])}
    adv, ret = a._gae(B)
    d1 = 2.0 + 0.9 * 2.0 - 1.0          # t=1
    d0 = 1.0 + 0.9 * 1.0 - 0.5          # t=0
    assert np.isclose(adv[1, 0], d1) and np.isclose(adv[0, 0], d0 + 0.9 * 0.5 * d1)
    assert np.allclose(ret, adv + B["v"])


def test_one_ppo_update_runs_and_changes_weights():
    envs = [DrugDosingEnv() for _ in range(2)]
    agent = PPOAgent(64, seed=1)
    w_before = agent.pi.W[0].copy()
    agent.learn(envs, total_steps=2 * 64, n_steps=64, seed=1)
    assert np.all(np.isfinite(agent.pi.W[0])) and np.isfinite(agent.log_std).all()
    assert not np.allclose(w_before, agent.pi.W[0])
    assert agent.timesteps == 128