import csv
import os

import numpy as np

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.nn_controller import NNController
from src.controllers.pid_controller import PID
from src.controllers.rl_controller import RLController
from src.controllers.safety_layer import SafetyLayer
from src.patient.patient_variability import sample_cohort
from src.utils.config import FUZZY_TUNED, PID_TUNED, SafetyConfig, SensorConfig, SimConfig, VariabilityConfig
from src.utils.simulation import simulate

sim, cfg = SimConfig(), SafetyConfig()
N_CASES, PATIENT_SEED, TIMING_SEED = 40, 555, 2024


def build():
    c = {
        "PID_tuned": PID(PID_TUNED.Kp, PID_TUNED.Ki, PID_TUNED.Kd, sim.u_min, sim.u_max, sim.dt),
        "Fuzzy_tuned": FuzzyPI(sim.u_min, sim.u_max, sim.dt, FUZZY_TUNED.e_max, FUZZY_TUNED.de_max,
                               FUZZY_TUNED.u_step, FUZZY_TUNED.y_filter),
        "NN": NNController.from_file("models/nn_controller.npz", sim.u_min, sim.u_max, sim.dt),
    }
    if os.path.exists("models/rl_ppo.npz"):
        c["RL"] = RLController.from_file("models/rl_ppo.npz", sim.u_min, sim.u_max, sim.dt)
    return c


rng = np.random.default_rng(TIMING_SEED)
cases = []
for p in sample_cohort(N_CASES, PATIENT_SEED, cfg=VariabilityConfig(0.45)):
    start = float(rng.uniform(0.5, 30))
    cases.append((p, start, start + float(rng.uniform(3, 15))))

rows = []
print(f"\n=== Sensor Freeze: {N_CASES} New Cases ===")
print(f"{'Controller':12s} | {'Without Layer: Toxic Cases':>24s} {'Max Concentration':>11s} | {'With Layer: Toxic Cases':>22s} {'Max Concentration':>11s}")
for name in build():
    res = {}
    for mode in ["base", "safe"]:
        mx, tx = [], []
        for i, (patient, a, b) in enumerate(cases):
            ctrl = build()[name]
            ctrl = SafetyLayer(ctrl, sim, cfg) if mode == "safe" else ctrl
            r = simulate(ctrl, patient, sim=sim, seed=100 + i,
                         sensor_cfg=SensorConfig(noise_std=0.1, delay=0.5, dropout_start=a, dropout_end=b))
            mx.append(float(r.c_true.max()))
            tx.append(float((r.c_true > sim.c_toxic).sum() * sim.dt))
            rows.append([name, mode, i, round(a, 2), round(b, 2), round(mx[-1], 3), round(tx[-1], 2)])
        res[mode] = (sum(t > 0 for t in tx), max(mx))
    print(f"{name:12s} | {res['base'][0]:>20d}/{N_CASES} {res['base'][1]:>11.2f} | {res['safe'][0]:>18d}/{N_CASES} {res['safe'][1]:>11.2f}")

os.makedirs("results/tables", exist_ok=True)
with open("results/tables/safety_generalization.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["controller", "mode", "case", "freeze_start", "freeze_end", "max_conc", "time_toxic_min"])
    w.writerows(rows)
print("Saved: results/tables/safety_generalization.csv")