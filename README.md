# Drug_Dosing: AI-Assisted Closed-Loop Drug Dosing

Comparison of a classical **PID** controller with three AI-based controllers (**fuzzy logic**, a **neural network**, and **reinforcement learning / PPO**) for automated Propofol infusion in a simulated patient, plus an independent **Safety Layer** that can wrap any controller.

> **Simulation only.** The patient model is a simplified two-compartment model with assumed parameters. Nothing here is validated for clinical use.

## What it does

The goal is to hold the blood concentration at **3 µg/mL** (toxic limit **6**, warning **4.5**, minimum effective **1.5**). The controller never sees the true concentration, only a measurement with **noise and delay**. Patients vary by ±30%, and the pump is limited to 0–10 mg/min.

| Controller | Idea |
|---|---|
| PID | Anti-windup, filtered derivative; tuned with differential evolution (the optimizer chose Kd = 0) |
| Fuzzy | Mamdani, 25 rules, incremental output; tuned with the same optimizer and cost |
| NN | MLP imitating an oracle teacher that sees the true state (DAgger), randomized noise/delay/patients |
| RL | PPO (actor-critic, GAE), safety-first reward |
| Safety Layer | Nominal-model prediction caps the concentration at 5.0, detects a frozen sensor |

The neural network and PPO are implemented from scratch in **NumPy** (no PyTorch), so inference is fast and there are no heavy dependencies.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # or: uv add numpy scipy matplotlib pandas gymnasium && uv add --dev pytest
uv run python -m pytest -v   # 40 tests
```

Runtime dependencies: `numpy`, `scipy` (only `scipy.linalg.expm`), `matplotlib`, `pandas`, `gymnasium` (training environment only).

## Reproducing the results

```bash
uv run tune_controllers.py       # optional: tuned values are already in src/utils/config.py
uv run train_nn.py               # ~11 s  -> models/nn_controller.npz
uv run train_rl.py               # ~3-9 min -> models/rl_ppo.npz
uv run main.py                   # 5 scenarios + 100-patient Monte Carlo, all controllers
uv run stress_test.py            # 5 stress scenarios
uv run safety_test.py            # with vs without the Safety Layer
uv run safety_generalization.py  # 40 unseen sensor-freeze cases
uv run make_figures.py           # paper figures -> results/figures/
```

Tables are saved to `results/tables/` and figures to `results/figures/`.

### Dashboard

```bash
uv run app/server.py          # http://127.0.0.1:8765
uv run app/server.py 8123     # custom port
```

A local web UI (Python standard library only) where the controller, target, patient parameters, sensor noise/delay/freeze, pump limit, and the Safety Layer can be changed. Every simulation runs live (8–54 ms each). Requested vs delivered dose needs the `log` in `SafetyLayer`.

## Results (100-patient Monte Carlo, mean)

| Metric | PID (tuned) | Fuzzy (tuned) | NN | RL |
|---|---|---|---|---|
| RMSE (µg/mL) | 0.31 | 0.48 | 0.31 | 0.52 |
| Settling time (min) | 3.2 | 5.5 | 3.3 | 22.7 |
| Overshoot (%) | 3.8 | 3.5 | 2.8 | 2.3 |
| Max concentration | 3.11 | 3.11 | 3.08 | 3.03 |
| Time above toxic limit (min) | 0 | 0 | 0 | 0 |
| Control jitter (mg/min) | 0.32 | 0.09 | 0.04 | 0.10 |

Max concentration in the stress scenarios, without → with the Safety Layer:

| Scenario | PID | Fuzzy | NN | RL |
|---|---|---|---|---|
| S3 sensor freeze (min 3–13) | 4.39 → 3.42 | **9.90 → 4.58** | 4.12 → 3.42 | 3.99 → 3.02 |
| S5 target 5.5 (unsafe) | 5.65 → 5.13 | 5.60 → 5.19 | 5.65 → 5.27 | 4.84 → 4.84 |

The Safety Layer changes **nothing** in normal operation (identical metrics with and without it), and removed all toxic cases in the 40 unseen freeze scenarios (`safety_generalization.py`) for PID, Fuzzy and NN. The RL result depends on the trained model, so run the script with your own model.

### Findings worth knowing

- **Fair tuning changed the conclusion.** Before tuning, Fuzzy looked about twice as fast as PID; after tuning both with the same optimizer and cost, PID was faster and more accurate.
- **The NN combines PID-level accuracy with about 8x smoother dosing**, and handles heavy noise best among the non-RL controllers.
- **Safety differs between controllers only under stress.** A frozen sensor drove the Fuzzy controller above the toxic limit (windup).
- **A learned controller's safety is not guaranteed by training.** The same RL code and seed produced a model that failed the frozen-sensor test on one machine and passed it on another.
- **Input representation matters for RL.** Adding two explicit error features improved RMSE and settling time substantially.

## Evaluation design

| Purpose | Seed |
|---|---|
| Test patients (Monte Carlo, scenarios) | 42 |
| PID / Fuzzy tuning | 1234 |
| NN training | 777 |
| RL training | 888 |
| Safety generalization | 555 / 2024 |

Tuning and training patients never overlap with test patients. Scenarios: 5 standard (nominal, slow/fast clearance, noise + delay, setpoint change) and 5 stress (sensitive patient, resistant patient, sensor freeze, heavy noise + delay, near-toxic target).

## Limitations

- Simplified PK model and assumed Propofol parameters; no patient covariates.
- The Safety Layer detects one fault type (a frozen reading); it does not detect drift or bias, and it cannot remove delay-driven overshoot (S4).
- After an intervention the controller is not told its request was reduced, so integrators can wind up.
- The NN and RL were trained on a limited range (patients ±40%, targets 2–5 / 2–4.5, pump max 10 mg/min); behaviour outside it degrades.
- RL results come from a single training run per machine; averaging several seeds is recommended.
- Cost-function and reward weights are design choices.

## Layout

```
Drug_Dosing/
├── main.py  stress_test.py  safety_test.py  safety_generalization.py  make_figures.py
├── tune_controllers.py  train_nn.py  train_rl.py
├── app/                      # dashboard (server.py + static/index.html)
├── src/
│   ├── patient/              # pk_model, patient_variability, sensor
│   ├── controllers/          # pid, fuzzy, nn, oracle, ppo_numpy, rl_env, rl_controller, safety_layer
│   ├── evaluation/           # metrics, plots
│   └── utils/                # config, simulation, tuning
├── scenarios/scenarios.py
├── models/                   # nn_controller.npz, rl_ppo.npz
├── results/                  # tables/, figures/
└── tests/
```

Every controller exposes the same interface: `reset()` and `step(setpoint, measured) -> dose`, so any of them (and the Safety Layer wrapper) plugs into `simulate()`.