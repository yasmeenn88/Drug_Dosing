import os
import pickle
import sys
import time

import numpy as np

from src.controllers.ppo_numpy import PPOAgent
from src.controllers.rl_env import DrugDosingEnv

TRAIN_SEED = 888
N_ENVS = 8
N_STEPS = 256
TOTAL_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
OBS_DIM = 64
CKPT = "models/rl_checkpoint.pkl"
OUT = "models/rl_ppo.npz"


def make_logger(t0):
    def log(agent, upd, done):
        if upd % 50 == 0 and done:
            last = done[-24:]
            print(f"Update {upd:4d} | Steps {agent.timesteps:>9,} | Reward {np.mean([d[0] for d in last]):8.1f} | "
                  f"Max Concentration {np.mean([d[1] for d in last]):.2f} | Exploration (std) {np.exp(agent.log_std[0]):.2f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
    return log


def checkpoint(agent, upd):
    if upd % 100 == 0:
        with open(CKPT, "wb") as f:
            pickle.dump(agent, f)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    if os.path.exists(CKPT):
        with open(CKPT, "rb") as f:
            agent = pickle.load(f)
        print(f"Resumed from checkpoint at {agent.timesteps:,} steps")
    else:
        agent = PPOAgent(OBS_DIM, seed=TRAIN_SEED)
    envs = [DrugDosingEnv() for _ in range(N_ENVS)]
    t0 = time.time()
    agent.learn(envs, TOTAL_STEPS, n_steps=N_STEPS, seed=TRAIN_SEED, log=make_logger(t0), checkpoint=checkpoint)
    agent.save_policy(OUT)
    if os.path.exists(CKPT):
        os.remove(CKPT)
    print(f"Saved: {OUT}   ({time.time() - t0:.0f}s)")