import numpy as np

from src.controllers.nn_controller import FeatureBuilder, MLP, SP_SCALE, Y_SCALE

HISTORY = 30


def augment_obs(obs, history=HISTORY):
    y = obs[:history] * Y_SCALE
    sp = obs[2 * history] * SP_SCALE
    e1 = (sp - y[-1]) / sp * 3.0
    e5 = (sp - y[-5:].mean()) / sp * 3.0
    return np.concatenate([obs, [e1, e5]]).astype(np.float32)


class RLController:
    def __init__(self, policy: MLP, u_min, u_max, dt, history=HISTORY):
        self.policy, self.u_min, self.u_max = policy, u_min, u_max
        self.fb = FeatureBuilder(u_max, dt, history)

    @classmethod
    def from_file(cls, path, u_min, u_max, dt, history=HISTORY):
        return cls(MLP.load(path), u_min, u_max, dt, history)

    def reset(self):
        self.fb.reset()

    def step(self, setpoint, y):
        x = augment_obs(self.fb.build(setpoint, y), self.fb.N)
        a = float(np.clip(self.policy.forward(x[None, :])[0, 0], -1.0, 1.0))
        u = float(np.clip((a + 1.0) / 2.0 * self.u_max, self.u_min, self.u_max))
        self.fb.push_action(u)
        return u