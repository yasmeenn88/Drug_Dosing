import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.controllers.nn_controller import FeatureBuilder
from src.controllers.rl_controller import augment_obs
from src.patient.patient_variability import scaled_params
from src.patient.pk_model import PKPatient
from src.patient.sensor import Sensor
from src.utils.config import SensorConfig, SimConfig

HISTORY = 30
SPREAD = 0.40
SP_RANGE = (2.0, 4.5)

W_ERR = 1.0
W_WARN = 5.0
W_TOXIC = 10.0
W_TOXIC_EXCESS = 5.0
W_JITTER = 1.0


def step_reward(c, sp, u, u_prev, sim: SimConfig = SimConfig()):
    r = -W_ERR * abs(c - sp) / sp
    r -= W_WARN * max(0.0, c - sim.c_warn) / (sim.c_toxic - sim.c_warn)
    if c > sim.c_toxic:
        r -= W_TOXIC + W_TOXIC_EXCESS * min(c - sim.c_toxic, 6.0)
    r -= W_JITTER * abs(u - u_prev) / sim.u_max
    return float(r)


class DrugDosingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim: SimConfig = SimConfig()):
        super().__init__()
        self.sim = sim
        self.n_steps = int(round(sim.t_end / sim.dt))
        self.fb = FeatureBuilder(sim.u_max, sim.dt, HISTORY)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.fb.dim + 2,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def _setpoint(self, k):
        return self.sp0 if k * self.sim.dt < self.t_step else self.sp1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        f = rng.uniform(1 - SPREAD, 1 + SPREAD, size=4)
        self.patient = PKPatient(scaled_params(V1=f[0], k10=f[1], k12=f[2], k21=f[3]), self.sim.dt)
        self.sensor = Sensor(SensorConfig(noise_std=float(rng.uniform(0.02, 0.4)),
                                          delay=float(rng.uniform(0.0, 1.5))),
                             self.sim.dt, np.random.default_rng(int(rng.integers(1 << 30))))
        self.sp0, self.sp1 = (float(rng.uniform(*SP_RANGE)) for _ in range(2))
        self.t_step = float(rng.uniform(15, 45)) if rng.random() < 0.4 else 1e9
        self.fb.reset()
        self.sensor.reset(0.0)
        self.k, self.u_prev = 0, 0.0
        y = self.sensor.measure(self.patient.concentration)
        return augment_obs(self.fb.build(self._setpoint(0), y), HISTORY), {}

    def step(self, action):
        u = float(np.clip((float(np.asarray(action).ravel()[0]) + 1.0) / 2.0, 0.0, 1.0) * self.sim.u_max)
        self.fb.push_action(u)
        c = self.patient.step(u)
        self.k += 1
        sp = self._setpoint(self.k)
        reward = step_reward(c, sp, u, self.u_prev, self.sim)
        self.u_prev = u
        y = self.sensor.measure(c)
        obs = augment_obs(self.fb.build(sp, y), HISTORY)
        truncated = self.k >= self.n_steps
        return obs, reward, False, truncated, {"c_true": c, "u": u}