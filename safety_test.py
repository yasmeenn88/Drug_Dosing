import os

import matplotlib.pyplot as plt
import pandas as pd

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.nn_controller import NNController
from src.controllers.pid_controller import PID
from src.controllers.rl_controller import RLController
from src.controllers.safety_layer import SafetyLayer
from src.utils.config import FUZZY_TUNED, PID_TUNED, SafetyConfig, SimConfig
from scenarios.scenarios import STRESS_SCENARIOS, run_monte_carlo, run_scenarios

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

sim, cfg = SimConfig(), SafetyConfig()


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


base = build()
safe = {name: SafetyLayer(ctrl, sim, cfg) for name, ctrl in build().items()}

rows = {}
for name in base:
    a, b = run_monte_carlo(base[name], sim=sim), run_monte_carlo(safe[name], sim=sim)
    for m in ["RMSE", "Settling_time", "Overshoot_%", "Max_conc", "Control_jitter"]:
        rows[(name, m)] = {"Without": a[m].mean(), "With Layer": b[m].mean()}
print("\n=== Monte Carlo (100 Patients): Does the Layer Affect Normal Conditions? ===")
print(pd.DataFrame(rows).T.round(3))

raw, table = {}, {}
for name in base:
    a, raw[(name, "base")] = run_scenarios(base[name], sim, scenarios=STRESS_SCENARIOS)
    b, raw[(name, "safe")] = run_scenarios(safe[name], sim, scenarios=STRESS_SCENARIOS)
    for sc in a.index:
        for m in ["Max_conc", "Time_toxic", "Safety_margin", "RMSE"]:
            table[(name, sc, m)] = {"Without": a.loc[sc, m], "With Layer": b.loc[sc, m]}
out = pd.DataFrame(table).T.round(2)
out.to_csv("results/tables/safety_layer_comparison.csv")
for m in ["Max_conc", "Time_toxic", "RMSE"]:
    print(f"\n=== Stress Scenarios: {m} ===")
    print(out.xs(m, level=2).unstack(0).swaplevel(axis=1).sort_index(axis=1))

colors = {"PID_tuned": "tab:blue", "Fuzzy_tuned": "tab:orange", "NN": "tab:green", "RL": "tab:red"}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for j, sc in enumerate(["S3_sensor_freeze", "S5_near_toxic_target"]):
    for name in base:
        ax[j].plot(raw[(name, "base")][sc].t, raw[(name, "base")][sc].c_true, color=colors[name], ls=":", lw=1)
        ax[j].plot(raw[(name, "safe")][sc].t, raw[(name, "safe")][sc].c_true, color=colors[name], lw=1.6, label=name)
    ax[j].axhline(sim.c_toxic, c="r", ls="--", lw=1)
    ax[j].axhline(cfg.c_cap, c="orange", ls="--", lw=1)
    ax[j].set_title(f"{sc}  (dotted = no layer, solid = with layer)", fontsize=9)
    ax[j].set_xlabel("Time (min)"); ax[j].set_ylabel("µg/mL"); ax[j].grid()
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/figures/safety_layer_comparison.png", dpi=150)
plt.savefig("results/figures/safety_layer_comparison.png", dpi=150)