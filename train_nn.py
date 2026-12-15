import time

import numpy as np

from src.controllers.nn_controller import FeatureBuilder, MLP
from src.controllers.oracle import Oracle
from src.patient.patient_variability import sample_cohort
from src.patient.pk_model import PKPatient
from src.patient.sensor import Sensor
from src.utils.config import SensorConfig, SimConfig, VariabilityConfig

TRAIN_SEED = 777
HISTORY = 30
EPISODES_PER_ROUND = 120
ROUNDS = 4
sim = SimConfig()


def collect(n_eps, seed, student=None, p_student=0.7):
    rng = np.random.default_rng(seed)
    cohort = sample_cohort(n_eps, seed, cfg=VariabilityConfig(0.4))
    X, Y = [], []
    for params in cohort:
        sensor = Sensor(SensorConfig(noise_std=rng.uniform(0.02, 0.4), delay=rng.uniform(0.0, 1.5)),
                        sim.dt, np.random.default_rng(int(rng.integers(1 << 30))))
        patient = PKPatient(params, sim.dt)
        oracle = Oracle(patient, sim.u_max)
        fb = FeatureBuilder(sim.u_max, sim.dt, HISTORY)
        sp0, sp1, t_step = rng.uniform(2, 5), rng.uniform(2, 5), (rng.uniform(15, 45) if rng.random() < 0.4 else 1e9)
        use_student = student is not None and rng.random() < p_student
        sensor.reset(0.0)
        for k in range(int(sim.t_end / sim.dt)):
            sp = sp0 if k * sim.dt < t_step else sp1
            y = sensor.measure(patient.concentration)
            x = fb.build(sp, y)
            u_teacher = oracle.act(sp)
            X.append(x); Y.append(u_teacher / sim.u_max)
            u = float(np.clip(student.forward(x[None, :])[0, 0], 0, 1) * sim.u_max) if use_student else u_teacher
            fb.push_action(u)
            patient.step(u)
    return np.array(X), np.array(Y)[:, None]


if __name__ == "__main__":
    net = MLP([2 * HISTORY + 2, 64, 64, 1], seed=0)
    Xs, Ys = [], []
    for r in range(ROUNDS):
        t = time.time()
        X, Y = collect(EPISODES_PER_ROUND, TRAIN_SEED + r, student=None if r == 0 else net)
        Xs.append(X); Ys.append(Y)
        net.fit(np.vstack(Xs), np.vstack(Ys), epochs=12, lr=1e-3 if r == 0 else 5e-4)
        mse = float(np.mean((net.forward(np.vstack(Xs)) - np.vstack(Ys)) ** 2))
        print(f"Round {r}: samples={sum(len(x) for x in Xs):,}  mse={mse:.5f}  ({time.time() - t:.0f}s)")
    net.save("models/nn_controller.npz", history=HISTORY)
    print("Saved: models/nn_controller.npz")