# AI-Assisted Closed-Loop Propofol Dosing

PID vs. Fuzzy Logic, Neural Network and Reinforcement Learning (PPO) on a simulated patient, with an independent **Safety Layer**.

> ⚠️ **Simulation only. Not for clinical use.** The patient model is simplified, its parameters are assumed, and all patients are synthetic.

## Demo

[![Dashboard demo](demo.gif)](UI.mp4)

*Click the preview to open the full video.*

## Poster

[![Project poster](poster.png)](poster.pdf)

*Click the poster to open the PDF.*

## Paper

📄 [Read the full paper (PDF)](paper.pdf)

## How it works

```
Target → Controller → [Safety Layer] → Pump (0–10 mg/min) → Patient (2-compartment PK)
              ↑                                                   │
              └──── Sensor (noise + delay + optional freeze) ←────┘
```

The goal is to hold blood concentration at **3 µg/mL** (toxic limit: **6**). The controller never sees the true concentration, only a noisy, delayed measurement.

| Controller | Description |
|---|---|
| PID | Anti-windup and filtered derivative, tuned with differential evolution |
| Fuzzy | Incremental Mamdani, 25 rules, tuned with the same optimizer and cost |
| Neural Network | MLP trained by imitating a privileged teacher (DAgger) |
| RL | PPO agent with a safety-first reward |
| Safety Layer | Model-based dose cap and frozen-sensor detection, wraps any controller |

The fuzzy controller, neural network, PPO and differential evolution are written from scratch in NumPy.

## Results

### Normal operation (100 random patients, ±30%)

| Controller (tuned / trained) | RMSE (µg/mL) | Settling time (min) | Overshoot (%) | Control jitter (mg/min) |
|---|---|---|---|---|
| PID | **0.31** | **3.18** | 3.80 | 0.32 |
| Fuzzy | 0.48 | 5.50 | 3.52 | 0.09 |
| Neural Network | **0.31** | 3.27 | 2.80 | **0.04** |
| RL (PPO) | 0.52 | 22.71 | **2.28** | 0.10 |

No controller exceeded the toxic limit.

### Sensor freeze (40 unseen cases)

| Controller | Toxic cases without → with layer | Worst concentration without → with layer |
|---|---|---|
| PID | 3 → 0 | 9.49 → 4.35 |
| Fuzzy | 8 → 0 | 10.16 → 5.55 |
| Neural Network | 3 → 0 | 8.76 → 4.10 |
| RL (PPO) | 0 → 0 | 4.47 → 4.03 |

The Safety Layer left the normal-operation metrics unchanged.

## Getting started

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/). Run all commands from the project root.

```bash
git clone https://github.com/yasmeenn88/Drug_Dosing.git
cd Drug_Dosing
uv sync
uv run app/server.py          # dashboard at http://127.0.0.1:8765
```

To use another port: `uv run app/server.py 8123`

### Reproduce the experiments

Trained models are included in `models/`, so training is optional.

```bash
uv run main.py                      # 5 scenarios + Monte Carlo
uv run stress_test.py               # stress scenarios
uv run safety_test.py               # with vs. without the Safety Layer
uv run safety_generalization.py     # 40 unseen sensor-freeze cases
uv run make_figures.py              # figures
uv run python -m pytest -v          # tests
```

Retraining overwrites the files in `models/`:

```bash
uv run tune_controllers.py
uv run train_nn.py
uv run train_rl.py
```

## Project structure

```
app/          dashboard (Python standard library + HTML/JS)
src/          patient model, controllers, evaluation, utilities
scenarios/    standard and stress scenarios
models/       trained NN and RL weights
tests/        unit tests
```

## Limitations

- Safety Layer settings were chosen after observing failures, which is why it was also tested on unseen cases.
- The layer detects only a frozen sensor, not drift or bias, and cannot prevent delay-driven overshoot.
- NN and RL were trained on randomized conditions, while PID and Fuzzy were tuned on fixed sensor conditions.
- RL results vary between training runs and machines.
