import os

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.nn_controller import NNController
from src.controllers.pid_controller import PID
from src.controllers.rl_controller import RLController
from src.controllers.safety_layer import SafetyLayer
from src.evaluation import plots
from src.utils.config import FUZZY_TUNED, PID_TUNED, SafetyConfig, SimConfig
from scenarios.scenarios import SCENARIOS, STRESS_SCENARIOS, run_monte_carlo, run_scenarios
import matplotlib
matplotlib.use("Agg")

sim, cfg = SimConfig(), SafetyConfig()
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)


def build():
    c = {"PID_tuned": PID(PID_TUNED.Kp, PID_TUNED.Ki, PID_TUNED.Kd, sim.u_min, sim.u_max, sim.dt),
         "Fuzzy_tuned": FuzzyPI(sim.u_min, sim.u_max, sim.dt, FUZZY_TUNED.e_max, FUZZY_TUNED.de_max,
                                FUZZY_TUNED.u_step, FUZZY_TUNED.y_filter),
         "NN": NNController.from_file("models/nn_controller.npz", sim.u_min, sim.u_max, sim.dt)}
    if os.path.exists("models/rl_ppo.npz"):
        c["RL"] = RLController.from_file("models/rl_ppo.npz", sim.u_min, sim.u_max, sim.dt)
    return c


ctrls = build()

raw = {k: run_scenarios(v, sim)[1] for k, v in ctrls.items()}
plots.plot_scenarios(raw, SCENARIOS, sim, f"{OUT}/fig1_scenarios.png")

mc = {k: run_monte_carlo(v, n=100, sim=sim) for k, v in ctrls.items()}
plots.plot_boxplots(mc, f"{OUT}/fig2_montecarlo_boxplots.png")

table = {}
raw_freeze = {}
for k in ctrls:
    base = run_scenarios(build()[k], sim, scenarios=STRESS_SCENARIOS)
    safe = run_scenarios(SafetyLayer(build()[k], sim, cfg), sim, scenarios=STRESS_SCENARIOS)
    table[k] = {"base": list(base[0]["Max_conc"]), "safe": list(safe[0]["Max_conc"])}
    raw_freeze[k] = {"base": base[1]["S3_sensor_freeze"], "safe": safe[1]["S3_sensor_freeze"]}
plots.plot_stress_bars(table, [s.name for s in STRESS_SCENARIOS], sim, cfg.c_cap, f"{OUT}/fig3_stress_maxconc.png")

plots.plot_freeze(raw_freeze, sim, cfg.c_cap, (3, 13), f"{OUT}/fig4_sensor_freeze.png")

print("اتحفظوا في", OUT, ":", ", ".join(sorted(os.listdir(OUT))))