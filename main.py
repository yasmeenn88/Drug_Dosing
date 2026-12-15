import matplotlib.pyplot as plt
import pandas as pd
import os
from src.controllers.rl_controller import RLController
from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.nn_controller import NNController
from src.controllers.pid_controller import PID
from src.utils.config import FUZZY_TUNED, FuzzyParams, PID_TUNED, PIDGains, SimConfig
from scenarios.scenarios import SCENARIOS, run_monte_carlo, run_scenarios

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

sim = SimConfig()


def make_pid(g):
    return PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt)


def make_fuzzy(f):
    return FuzzyPI(sim.u_min, sim.u_max, sim.dt, f.e_max, f.de_max, f.u_step, f.y_filter)


controllers = {
    "PID_default": make_pid(PIDGains()),
    "PID_tuned": make_pid(PID_TUNED),
    "Fuzzy_default": make_fuzzy(FuzzyParams()),
    "Fuzzy_tuned": make_fuzzy(FUZZY_TUNED),
    "NN": NNController.from_file("models/nn_controller.npz", sim.u_min, sim.u_max, sim.dt),
}

if os.path.exists("models/rl_ppo.npz"):
    controllers["RL"] = RLController.from_file("models/rl_ppo.npz", sim.u_min, sim.u_max, sim.dt)
raw, mc_mean = {}, {}
for name, ctrl in controllers.items():
    df, raw[name] = run_scenarios(ctrl, sim)
    df.round(3).to_csv(f"results/tables/scenarios_{name}.csv")
    mc = run_monte_carlo(ctrl, n=100, sim=sim)
    mc.to_csv(f"results/tables/montecarlo_{name}.csv", index=False)
    mc_mean[name] = mc.agg(["mean", "std"]).T
    print(f"\n=== {name}: السيناريوهات ===")
    print(df.round(2).T)

summary = pd.concat(mc_mean, axis=1).round(2)
print("\n=== Monte Carlo (100 مريض): mean / std ===")
print(summary)
summary.to_csv("results/tables/montecarlo_summary.csv")

styles = {"PID_default": ("tab:blue", ":"), "PID_tuned": ("tab:blue", "-"),
          "Fuzzy_default": ("tab:orange", ":"), "Fuzzy_tuned": ("tab:orange", "-"),
          "NN": ("tab:green", "-"), "RL": ("tab:red", "-")}
fig, ax = plt.subplots(2, len(SCENARIOS), figsize=(4 * len(SCENARIOS), 6), sharex=True)
for j, sc in enumerate(SCENARIOS):
    for name, (color, ls) in styles.items():
        if name not in raw:
            continue
        r = raw[name][sc.name]
        ax[0, j].plot(r.t, r.c_true, color=color, ls=ls, label=name)
        ax[1, j].plot(r.t, r.u, color=color, ls=ls, lw=0.8)
    ax[0, j].plot(r.t, r.setpoint, "g--", lw=1)
    ax[0, j].axhline(sim.c_toxic, c="r", ls="--", lw=1)
    ax[0, j].set_title(sc.name, fontsize=9)
    ax[1, j].set_xlabel("Time (min)")
    ax[0, j].grid(); ax[1, j].grid()
ax[0, 0].set_ylabel("µg/mL"); ax[1, 0].set_ylabel("mg/min"); ax[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/figures/scenarios_comparison.png", dpi=150)
plt.show()

# import matplotlib.pyplot as plt
# import pandas as pd
#
# from src.controllers.fuzzy_controller import FuzzyPI
# from src.controllers.pid_controller import PID
# from src.utils.config import FuzzyParams, PIDGains, SimConfig
# from scenarios.scenarios import SCENARIOS, run_monte_carlo, run_scenarios
#
# pd.set_option("display.width", 250)
# pd.set_option("display.max_columns", 20)
#
# sim, g, f = SimConfig(), PIDGains(), FuzzyParams()
# controllers = {
#     "PID": PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt),
#     "Fuzzy": FuzzyPI(sim.u_min, sim.u_max, sim.dt, f.e_max, f.de_max, f.u_step, f.y_filter),
# }
#
# raw, mc_mean = {}, {}
# for name, ctrl in controllers.items():
#     df, raw[name] = run_scenarios(ctrl, sim)
#     df.round(3).to_csv(f"results/tables/scenarios_{name}.csv")
#     mc = run_monte_carlo(ctrl, n=100, sim=sim)
#     mc.to_csv(f"results/tables/montecarlo_{name}.csv", index=False)
#     mc_mean[name] = mc.agg(["mean", "std"]).T
#     print(f"\n=== {name}: السيناريوهات ===")
#     print(df.round(2).T)
#
# summary = pd.concat(mc_mean, axis=1).round(2)
# print("\n=== Monte Carlo (100 مريض): mean / std ===")
# print(summary)
# summary.to_csv("results/tables/montecarlo_summary.csv")
#
# # رسم: التركيز والجرعة لكل سيناريو، الكنترولرين على نفس الرسمة
# fig, ax = plt.subplots(2, len(SCENARIOS), figsize=(4 * len(SCENARIOS), 6), sharex=True)
# for j, sc in enumerate(SCENARIOS):
#     for name in controllers:
#         r = raw[name][sc.name]
#         ax[0, j].plot(r.t, r.c_true, label=name)
#         ax[1, j].plot(r.t, r.u, label=name)
#     ax[0, j].plot(r.t, r.setpoint, "g--", lw=1)
#     ax[0, j].axhline(sim.c_toxic, c="r", ls="--", lw=1)
#     ax[0, j].set_title(sc.name, fontsize=9)
#     ax[1, j].set_xlabel("Time (min)")
#     ax[0, j].grid(); ax[1, j].grid()
# ax[0, 0].set_ylabel("µg/mL"); ax[1, 0].set_ylabel("mg/min"); ax[0, 0].legend()
# plt.tight_layout()
# plt.savefig("results/figures/scenarios_comparison.png", dpi=150)
# plt.show()




# import pandas as pd
# from src.controllers.pid_controller import PID
# from src.utils.config import SimConfig, PIDGains
# from scenarios.scenarios import run_scenarios, run_monte_carlo
#
# pd.set_option("display.width", 250)
# pd.set_option("display.max_columns", 20)
#
# sim, g = SimConfig(), PIDGains()
# pid = PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt)
#
# df, raw = run_scenarios(pid)
# print("\n=== PID: السيناريوهات ===")
# print(df.round(2).T)
#
# mc = run_monte_carlo(pid, n=100)
# print("\n=== PID: Monte Carlo (100 مريض) ===")
# print(mc.agg(["mean", "std", "max"]).round(2).T)

# import matplotlib.pyplot as plt
# from src.controllers.pid_controller import PID
# from src.utils.simulation import simulate
# from src.utils.config import SimConfig, PIDGains
#
# sim, g = SimConfig(), PIDGains()
# pid = PID(g.Kp, g.Ki, g.Kd, sim.u_min, sim.u_max, sim.dt)
# r = simulate(pid, sim=sim, seed=1)
#
# fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
# ax[0].plot(r.t, r.c_meas, alpha=0.4, label="Measured")
# ax[0].plot(r.t, r.c_true, lw=2, label="True")
# ax[0].axhline(sim.setpoint, ls="--", c="g", label="Setpoint")
# ax[0].axhline(sim.c_toxic, ls="--", c="r", label="Toxic")
# ax[0].set_ylabel("µg/mL"); ax[0].legend(); ax[0].grid()
# ax[1].plot(r.t, r.u); ax[1].axhline(sim.u_max, ls="--", c="gray")
# ax[1].set_ylabel("Infusion (mg/min)"); ax[1].set_xlabel("Time (min)"); ax[1].grid()
# plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
# from src.patient.pk_model import PKPatient
# from src.patient.sensor import Sensor
# from src.patient.patient_variability import sample_cohort
# from src.utils.config import SEED
#
# dt = 0.1
# t = np.arange(0, 60, dt)
#
# # 10 مرضى عشوائيين، نفس الجرعة الثابتة
# plt.figure(figsize=(10, 4))
# for params in sample_cohort(10, seed=SEED):
#     pt = PKPatient(params, dt)
#     plt.plot(t, [pt.step(2.0) for _ in t], alpha=0.6)
# plt.title("10 مرضى مختلفين، نفس الجرعة (2 mg/min)")
# plt.xlabel("Time (min)"); plt.ylabel("True concentration (µg/mL)"); plt.grid()
#
# # الحقيقي vs اللي السنسور بيشوفه
# pt, sensor = PKPatient(dt=dt), Sensor(dt=dt, rng=np.random.default_rng(SEED))
# true_c, meas_c = [], []
# for _ in t:
#     c = pt.step(2.0)
#     true_c.append(c); meas_c.append(sensor.measure(c))
# plt.figure(figsize=(10, 4))
# plt.plot(t, meas_c, label="Measured (noise + delay)", alpha=0.7)
# plt.plot(t, true_c, label="True", lw=2)
# plt.legend(); plt.grid(); plt.xlabel("Time (min)"); plt.ylabel("µg/mL")
# plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
# from src.patient.pk_model import PKPatient
#
# p = PKPatient()
# t = np.arange(0, 60, p.dt)
# c = [p.step(2.0) for _ in t]       # ضخ ثابت 2 mg/min
#
# plt.plot(t, c)
# plt.axhline(3.0, ls="--", color="g", label="Setpoint")
# plt.axhline(6.0, ls="--", color="r", label="Toxic")
# plt.xlabel("Time (min)"); plt.ylabel("Concentration (µg/mL)")
# plt.legend(); plt.grid(); plt.show()