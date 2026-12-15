"""Tuning عادل: نفس الدالة (cost)، نفس مرضى التدريب، نفس الـ optimizer لكل الكنترولرز."""
import numpy as np

from src.evaluation.metrics import compute_metrics
from src.patient.patient_variability import sample_cohort
from src.utils.config import SensorConfig, SimConfig
from src.utils.simulation import simulate

TUNE_SEED = 1234          # مختلف عن SEED=42 بتاع الاختبار -> مفيش تسريب (data leakage)
N_TUNE_PATIENTS = 20
# أوزان الـ cost (قرار تصميم، لازم تذكريه في الورقة)
W = dict(RMSE=1.0, Settling=0.02, Overshoot=0.05, Jitter=1.0, Toxic=100.0)


def cost_fn(make_controller, sim=SimConfig(), sensor=SensorConfig(), n=N_TUNE_PATIENTS):
    cohort = sample_cohort(n, TUNE_SEED)

    def cost(x):
        ctrl = make_controller(x)
        total = 0.0
        for i, p in enumerate(cohort):
            m = compute_metrics(simulate(ctrl, p, None, sim, sensor, seed=TUNE_SEED + i), sim)
            settle = sim.t_end if np.isnan(m["Settling_time"]) else m["Settling_time"]
            total += (W["RMSE"] * m["RMSE"] + W["Settling"] * settle +
                      W["Overshoot"] * m["Overshoot_%"] + W["Jitter"] * m["Control_jitter"] +
                      W["Toxic"] * m["Time_toxic"])
        return total / len(cohort)
    return cost


def differential_evolution(cost, bounds, maxiter=20, popsize=8, seed=0, F=(0.5, 1.0), CR=0.7):
    """Differential Evolution (best/1/bin) بـ numpy بس.

    بدل scipy.optimize عشان ويندوز (Application Control) بيمنع scipy.spatial.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds, dtype=float).T
    d = len(lo)
    n = popsize * d
    # Latin-hypercube init: كل عمود متقسّم لـ n شريحة ومتخلّط
    strata = rng.permuted(np.tile(np.arange(n)[:, None], (1, d)), axis=0)
    pop = lo + (hi - lo) * (strata + rng.random((n, d))) / n
    fit = np.array([cost(x) for x in pop])

    for _ in range(maxiter):
        best = pop[np.argmin(fit)].copy()
        for i in range(n):
            r1, r2 = rng.choice([j for j in range(n) if j != i], size=2, replace=False)
            mutant = np.clip(best + rng.uniform(*F) * (pop[r1] - pop[r2]), lo, hi)
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            trial = np.where(cross, mutant, pop[i])
            f_trial = cost(trial)
            if f_trial <= fit[i]:
                pop[i], fit[i] = trial, f_trial
    k = int(np.argmin(fit))
    return pop[k], float(fit[k])


def tune(make_controller, bounds, maxiter=12, popsize=8, seed=0, **kw):
    cost = cost_fn(make_controller, **kw)
    return differential_evolution(cost, bounds, maxiter=maxiter, popsize=popsize, seed=seed)