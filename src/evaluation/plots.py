import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {"PID_tuned": "#2563eb", "Fuzzy_tuned": "#ea580c", "NN": "#7c3aed", "RL": "#16a34a"}
RC = {"font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scenarios(raw, scenarios, sim, path):
    """raw[controller][scenario_name] -> SimResult. صف التركيز فوق وصف الجرعة تحت."""
    with plt.rc_context(RC):
        n = len(scenarios)
        fig, ax = plt.subplots(2, n, figsize=(3.4 * n, 5.8), sharex=True)
        for j, sc in enumerate(scenarios):
            for name, res in raw.items():
                r = res[sc.name]
                ax[0, j].plot(r.t, r.c_true, color=COLORS.get(name), lw=1.6, label=name)
                ax[1, j].plot(r.t, r.u, color=COLORS.get(name), lw=.9)
            ax[0, j].plot(r.t, r.setpoint, "g--", lw=1)
            ax[0, j].axhline(sim.c_toxic, c="r", ls="--", lw=1)
            ax[0, j].set_title(sc.name, fontsize=8.5)
            ax[1, j].set_xlabel("Time (min)")
        ax[0, 0].set_ylabel("True concentration (µg/mL)")
        ax[1, 0].set_ylabel("Dose (mg/min)")
        ax[0, 0].legend(fontsize=7)
        _save(fig, path)


def plot_boxplots(mc, path):
    """mc[controller] -> DataFrame (صف لكل مريض من الـ Monte Carlo)."""
    metrics = [("RMSE", "RMSE (µg/mL)"), ("Settling_time", "Settling time (min)"),
               ("Overshoot_%", "Overshoot (%)"), ("SS_error", "Steady-state error (µg/mL)"),
               ("Max_conc", "Max concentration (µg/mL)"), ("Control_jitter", "Control jitter (mg/min)")]
    names = list(mc)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(2, 3, figsize=(10, 6))
        for a, (col, label) in zip(ax.ravel(), metrics):
            data = [mc[k][col].dropna().values for k in names]
            bp = a.boxplot(data, patch_artist=True, showfliers=True, widths=.6,
                           flierprops=dict(marker=".", markersize=3), medianprops=dict(color="black"))
            for patch, k in zip(bp["boxes"], names):
                patch.set_facecolor(COLORS.get(k, "gray")); patch.set_alpha(.75)
            a.set_xticks(range(1, len(names) + 1)); a.set_xticklabels(names, fontsize=8)
            a.set_ylabel(label)
            dropped = sum(int(mc[k][col].isna().sum()) for k in names)
            if dropped:
                a.set_title(f"({dropped} NaN excluded)", fontsize=7, color="gray")
        fig.suptitle("Monte Carlo: 100 random patients per controller", fontsize=10)
        _save(fig, path)


def plot_stress_bars(table, scenario_names, sim, cap, path):
    """table[controller] = {"base": [max_conc لكل سيناريو], "safe": [...]}  (فاتح = من غير Layer، غامق = معاه)."""
    names = list(table)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, 4.2))
        n = len(names); w = .8 / (2 * n); x = np.arange(len(scenario_names))
        for i, k in enumerate(names):
            ax.bar(x + (2 * i) * w - .4 + w / 2, table[k]["base"], w, color=COLORS.get(k), alpha=.35)
            ax.bar(x + (2 * i + 1) * w - .4 + w / 2, table[k]["safe"], w, color=COLORS.get(k))
        ax.axhline(sim.c_toxic, c="r", ls="--", lw=1.2); ax.text(-.45, sim.c_toxic + .1, "Toxic limit", ha="left", color="r")
        ax.axhline(cap, c="orange", ls="--", lw=1.2); ax.text(-.45, cap + .1, "Safety cap", ha="left", color="#b45309")
        ax.set_xticks(x); ax.set_xticklabels(scenario_names, fontsize=8)
        ax.set_ylabel("Max concentration (µg/mL)")
        ax.legend(handles=[Patch(color=COLORS.get(k), label=k) for k in names] +
                  [Patch(color="gray", alpha=.35, label="without Safety Layer"), Patch(color="gray", label="with Safety Layer")],
                  fontsize=7.5, ncol=3, loc="upper left")
        ax.set_ylim(0, max(10.5, max(max(v["base"]) for v in table.values()) + .8))
        _save(fig, path)


def plot_freeze(raw_freeze, sim, cap, freeze, path):
    """raw_freeze[controller] = {"base": SimResult, "safe": SimResult}: سيناريو السنسور المتجمّد."""
    names = list(raw_freeze)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
        for a, k in zip(ax.ravel(), names):
            a.axvspan(*freeze, color="#fbbf24", alpha=.13)
            a.plot(raw_freeze[k]["base"].t, raw_freeze[k]["base"].c_true, color="#dc2626", lw=1.8, label="without Safety Layer")
            a.plot(raw_freeze[k]["safe"].t, raw_freeze[k]["safe"].c_true, color="#16a34a", lw=1.8, label="with Safety Layer")
            a.axhline(sim.c_toxic, c="r", ls="--", lw=1); a.axhline(cap, c="orange", ls="--", lw=1)
            a.set_title(k, color=COLORS.get(k), fontsize=10)
        ax[0, 0].legend(fontsize=7.5)
        for a in ax[1]: a.set_xlabel("Time (min)")
        for a in ax[:, 0]: a.set_ylabel("True concentration (µg/mL)")
        fig.suptitle("Sensor frozen between minute 3 and 13 (shaded)", fontsize=10)
        _save(fig, path)