import time

from src.controllers.fuzzy_controller import FuzzyPI
from src.controllers.pid_controller import PID
from src.utils.config import SimConfig
from src.utils.tuning import tune

sim = SimConfig()
mk_pid = lambda x: PID(x[0], x[1], x[2], sim.u_min, sim.u_max, sim.dt)
mk_fuzzy = lambda x: FuzzyPI(sim.u_min, sim.u_max, sim.dt, e_max=3.0, de_max=x[0], u_step=x[1], y_filter=x[2])

t = time.time()
x, J = tune(mk_pid, [(0.1, 8.0), (0.0, 1.0), (0.0, 3.0)], maxiter=25)
print(f"PID   : Kp={x[0]:.3f}  Ki={x[1]:.3f}  Kd={x[2]:.3f}   cost={J:.3f}   ({time.time() - t:.0f}s)")

t = time.time()
x, J = tune(mk_fuzzy, [(0.2, 3.0), (0.05, 1.0), (0.3, 0.95)], maxiter=20)
print(f"Fuzzy : de_max={x[0]:.3f}  u_step={x[1]:.3f}  y_filter={x[2]:.3f}   cost={J:.3f}   ({time.time() - t:.0f}s)")