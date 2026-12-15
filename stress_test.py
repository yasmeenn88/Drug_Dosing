import matplotlib.pyplot as plt
import pandas as pd
from src.controllers.rl_controller import RLController
import os
from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.pid_controller import PID
from src.utils.config import FUZZY_TUNED, PID_TUNED, SimConfig
from scenarios.scenarios import STRESS_SCENARIOS, run_scenarios

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

sim = SimConfig()
make_pid = lambda g: PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt)
make_fuzzy = lambda f: FuzzyPI(sim.u_min, sim.u_max, sim.dt, f.e_max, f.de_max, f.u_step, f.y_filter)
controllers = {
    "PID_tuned": make_pid(PID_TUNED),
    "Fuzzy_tuned": make_fuzzy(FUZZY_TUNED),
}

if os.path.exists("models/rl_ppo.npz"):
    controllers["RL"] = RLController.from_file("models/rl_ppo.npz", sim.u_min, sim.u_max, sim.dt)

SAFETY_COLS = ["Max_conc", "Time_toxic", "Time_warning", "Safety_margin", "Time_subtherapeutic"]
raw = {}
for name, ctrl in controllers.items():
    df, raw[name] = run_scenarios(ctrl, sim, scenarios=STRESS_SCENARIOS)
    df.round(3).to_csv(f"results/tables/stress_{name}.csv")
    print(f"\n=== {name}: Stress Scenarios ===")
    print(df[SAFETY_COLS + ["RMSE", "Settling_time", "Overshoot_%"]].round(2).T)

fig, ax = plt.subplots(2, len(STRESS_SCENARIOS), figsize=(4 * len(STRESS_SCENARIOS), 6), sharex=True)
for j, sc in enumerate(STRESS_SCENARIOS):
    for name in controllers:
        r = raw[name][sc.name]
        ax[0, j].plot(r.t, r.c_true, label=name)
        ax[1, j].plot(r.t, r.u, lw=0.8)
    ax[0, j].plot(r.t, r.setpoint, "g--", lw=1)
    ax[0, j].axhline(sim.c_warn, c="orange", ls=":", lw=1)
    ax[0, j].axhline(sim.c_toxic, c="r", ls="--", lw=1)
    ax[0, j].set_title(sc.name, fontsize=9)
    ax[1, j].set_xlabel("Time (min)")
    ax[0, j].grid(); ax[1, j].grid()
ax[0, 0].set_ylabel("µg/mL"); ax[1, 0].set_ylabel("mg/min"); ax[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/figures/stress_comparison.png", dpi=150)
plt.show()