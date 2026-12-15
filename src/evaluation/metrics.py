import numpy as np
from src.utils.config import SimConfig


def _first_crossing(t, c, level):
    idx = np.where(c >= level)[0]
    return t[idx[0]] if len(idx) else np.nan


def compute_metrics(r, sim: SimConfig = SimConfig()) -> dict:
    t, c, sp, u, dt = r.t, r.c_true, r.setpoint, r.u, sim.dt
    n = len(t)
    sp0 = sp[0]
    err = c - sp
    tail = slice(-max(n // 10, 1), None)

    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_error = float(abs(np.mean(err[tail])))

    t10 = _first_crossing(t, c, 0.1 * sp0)
    t90 = _first_crossing(t, c, 0.9 * sp0)
    rise_time = float(t90 - t10) if not (np.isnan(t10) or np.isnan(t90)) else np.nan

    outside = np.abs(err) > 0.05 * sp
    if outside[-1]:
        settling_time = np.nan
    elif outside.any():
        settling_time = float(t[np.where(outside)[0][-1]] + dt)
    else:
        settling_time = 0.0

    overshoot = float(max(0.0, np.max(err / sp)) * 100)

    sig = np.where(np.abs(err) > 0.02 * sp, np.sign(err), 0)
    sig = sig[sig != 0]
    oscillations = int(np.sum(sig[1:] != sig[:-1])) if len(sig) > 1 else 0

    time_toxic = float(np.sum(c > sim.c_toxic) * dt)
    time_warn = float(np.sum(c > sim.c_warn) * dt)
    safety_margin = float(sim.c_toxic - c.max())
    reached = np.where(c >= sim.c_min_eff)[0]
    time_sub = float(np.sum(c[reached[0]:] < sim.c_min_eff) * dt) if len(reached) else float(t[-1])

    return {
        "RMSE": rmse,
        "SS_error": ss_error,
        "Rise_time": rise_time,
        "Settling_time": settling_time,
        "Overshoot_%": overshoot,
        "Oscillations": oscillations,
        "Max_conc": float(c.max()),
        "Time_toxic": time_toxic,
        "Time_warning": time_warn,
        "Safety_margin": safety_margin,
        "Time_subtherapeutic": time_sub,
        "Total_dose": float(np.sum(u) * dt),
        "Control_jitter": float(np.mean(np.abs(np.diff(u)))),
    }