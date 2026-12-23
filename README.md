# Hamiltonian PINN Codebase

This repository contains PyTorch implementations of physics-informed neural networks (PINNs) for two Hamiltonian dynamical systems:

1. A **two-particle coupled oscillator** with a spring parameter $k$.
2. A **planar anharmonic O-C-O triatomic chain** with parameterized bond stiffness $k$.

The studies combine automatic differentiation with Hamiltonian equations of motion, initial-condition constraints, conservation laws, frequency-aware network inputs, Optuna hyperparameter searches, and comparisons against energy-momentum numerical integrators.

## Key Features

- **Parameterized PINN training:** The input includes time $t$ and spring constant $k$, allowing one network to predict trajectories across many parameter values.
- **Hamiltonian loss terms:** Training residuals enforce the canonical equations of motion and conserve the numerical Hamiltonian.
- **Conservation constraints:** Models can enforce total linear momentum exactly through their output construction and add soft penalties for angular momentum and/or Hamiltonian drift.
- **Hard initial conditions:** Trial functions encode the initial state with a factor based on $1-\exp(-t)$, so the initial state is satisfied structurally.
- **Frequency-embedded inputs:** Selected triatomic and coupled-oscillator PINNs use sinusoidal phase features derived from system normal-mode frequencies.
- **Energy-momentum reference solutions:** The coupled-oscillator and triatomic-chain solvers provide discrete-gradient reference trajectories for validation and plotting.
- **Hyperparameter optimization:** Optuna studies search network width, depth, activation, learning rate, gradient clipping, loss weights, and L-BFGS settings.
- **Diagnostics:** Scripts produce trajectory plots, conservation plots, prediction errors, and optimization history.

## Dependencies and Installation

The core implementation uses:

- Python 3
- NumPy
- SciPy
- PyTorch
- Matplotlib

Some optimization and plotting workflows also use Optuna and Plotly.

No package manifest is currently included. Install the required packages manually, for example:

```bash
pip install numpy scipy torch matplotlib optuna plotly
```

Run commands from the repository root.

## Problem 1: Coupled Two-Particle Oscillator

The coupled-oscillator problem is a planar two-particle Hamiltonian system.

The state is

```text
z = [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
```

and the Hamiltonian is
```math
H(z,k) = \frac{1}{2}\lVert p_1 \rVert^{2}
+ \frac{1}{2}\lVert p_2 \rVert^{2}
+ \frac{k}{2}\lVert q_1 - q_2 \rVert^{2}.
```

The spring constant is sampled in $[1,10]$, with a fixed 70/30 random train/test split over 500 values. Training points are evaluated over $t\in[0,10]$.

Available coupled-oscillator implementations include:

| Script | Model characteristic |
|---|---|
| [`soft_pinn.py`](coupled_oscillator/scripts/soft_pinn.py) | Soft-penalized equations, Hamiltonian, and parameterized state |
| [`hard_linear_soft_angular_pinn.py`](coupled_oscillator/scripts/hard_linear_soft_angular_pinn.py) | Hard linear-momentum construction with soft angular-momentum penalty |
| [`freq_embeded_Train_trial48.py`](coupled_oscillator/scripts/freq_embeded_Train_trial48.py) | Frequency-embedded Optuna-adopted parameterized model |
| [`siren parametric hard linear soft angular pinn.py`](coupled_oscillator/scripts/siren%20parametric%20hard%20linear%20soft%20angular%20pinn.py) | SIREN-style parameterized hard/soft conservation model |

### Quick Start

Run the soft-penalized coupled-oscillator PINN:

```bash
python coupled_oscillator/scripts/soft_pinn.py
```

Run the frequency-embedded coupled-oscillator model:

```bash
python coupled_oscillator/scripts/freq_embeded_Train_trial48.py
```

## Problem 2: Anharmonic Triatomic O-C-O Chain

The second problem is a planar three-particle O-C-O chain. It uses outer masses $m=1$, center mass $M=10$, and a scalar bond rest length $r_0=1$.

The 12-component state is

```text
z = [q1x, q1y, q2x, q2y, q3x, q3y,
     p1x, p1y, p2x, p2y, p3x, p3y]
```

For bond displacement $d=q_{i+1}-q_i$, bond stretch $s=\lVert d\rVert-r_0$, and coefficients $\alpha$ and $\beta$, the bond potential is

$$
V(s;k)=\frac{k}{2}s^{2}+\frac{\alpha}{3}s^{3}+\frac{\beta}{4}s^{4}.
$$

The PINN enforces total linear momentum algebraically, with

```math
p_3 = P_{0} - p_1 - p_2,
```

and can additionally include angular-momentum and Hamiltonian residual terms in the loss. The frequency-embedded model adds sine and cosine features based on the two normal-mode frequencies.

### Quick Start

Train the triatomic-chain PINN:

```bash
python anharmonic_triatomic_chain/scripts/triatomic_freq_embeded_training.py
```

## Hyperparameter Studies

The Optuna study scripts are collected in `optuna_trial_studies/`.

| Script | Model variant |
|---|---|
| [`Optuna freq input hard linear soft angular parametric pinn.py`](optuna_trial_studies/Optuna%20freq%20input%20hard%20linear%20soft%20angular%20parametric%20pinn.py) | Parameterized model with frequency inputs, hard linear momentum, and soft angular momentum |
| [`Optuna hard linear soft angular pinn.py`](optuna_trial_studies/Optuna%20hard%20linear%20soft%20angular%20pinn.py) | Hard linear and soft angular momentum |
| [`Optuna siren parametric hard linear soft angular pinn.py`](optuna_trial_studies/Optuna%20siren%20parametric%20hard%20linear%20soft%20angular%20pinn.py) | Parameterized SIREN with hard linear and soft angular momentum |
| [`optuna_freq_input_hard_linear_anharmonic_triatomic_angular_objective_pinn.py`](optuna_trial_studies/optuna_freq_input_hard_linear_anharmonic_triatomic_angular_objective_pinn.py) | Anharmonic triatomic chain with frequency inputs, hard linear momentum, and an angular-momentum objective |
| [`optuna_soft_penalized_parametric_pinn.py`](optuna_trial_studies/optuna_soft_penalized_parametric_pinn.py) | Parameterized model with soft penalties |

## Runtime Benchmark

`runtime_benchmark_triatomic.py` times a trained triatomic-chain PINN against the Gonzalez discrete-gradient solver. It does not train a model, but it requires a saved weights file whose architecture matches `triatomic_freq_embeded_training.py`:

```bash
python runtime_benchmark_triatomic.py path/to/model.pt
```

Results are written to `results/runtime_triatomic/`.

## Package Layout

```text
.
├── README.md
├── coupled_oscillator/
│   ├── scripts/
│   │   ├── soft_pinn.py
│   │   ├── hard_linear_soft_angular_pinn.py
│   │   ├── freq_embeded_Train_trial48.py
│   │   └── siren parametric hard linear soft angular pinn.py
│   └── src/
│       ├── mechanics.py
│       ├── em_scheme.py
│       ├── diagnostics.py
│       ├── experiment_logger.py
│       ├── plot.py
│       └── plotpinn.py
├── anharmonic_triatomic_chain/
│   ├── scripts/
│   │   └── triatomic_freq_embeded_training.py
│   └── src/
│       ├── tri_mech_scalar_r0.py
│       ├── tri_em_scalar_r0.py
│       ├── diagnostics.py
│       ├── experiment_logger.py
│       ├── plotpinn_triatomic.py
│       ├── fpu_1d.py
│       └── plot_fpu_1d.py
├── optuna_trial_studies/
│   ├── Optuna freq input hard linear soft angular parametric pinn.py
│   ├── Optuna hard linear soft angular pinn.py
│   ├── Optuna siren parametric hard linear soft angular pinn.py
│   ├── optuna_freq_input_hard_linear_anharmonic_triatomic_angular_objective_pinn.py
│   └── optuna_soft_penalized_parametric_pinn.py
├── runtime_benchmark_triatomic.py
└── .gitignore
```

`coupled_oscillator/src/` contains the Hamiltonian, equations of motion, momentum diagnostics, energy-momentum reference solver, plotting, and experiment logging shared by the coupled-oscillator scripts.

`anharmonic_triatomic_chain/src/` contains the triatomic Hamiltonian and forces, normal-mode frequencies, Gonzalez-type reference solver, diagnostics, plotting, and experiment logging.

## Training and Evaluation

Training scripts generally perform the following steps:

1. Generate a fixed 70/30 parameter split.
2. Build the PINN and encode the initial conditions.
3. Minimize equation, Hamiltonian, and conservation losses with Adam.
4. Refine the best checkpoint with L-BFGS.
5. Evaluate trajectories on unseen spring constants.
6. Compare predictions with energy-momentum reference solutions.
7. Save models, configuration files, plots, and experiment logs.

The Optuna study scripts are included in the repository. Optuna databases, trial exports, and experiment outputs are generated locally.
## Problem 3: Scaled 1D FPU alpha-beta Chain

This is a separate study from the planar O-C-O chain. It uses a 1D chain of `N` moving particles (unit masses) with fixed ends, `q_0 = q_{N+1} = 0`, to study how PINN accuracy changes with system size (`N = 2, 4, 8`).

```math
H = \sum_{i=1}^{N} \frac{p_i^2}{2} + \sum_{i=0}^{N} V(q_{i+1}-q_i), \qquad
V(r) = \frac{k}{2}r^2 + \frac{\alpha}{3}r^3 + \frac{\beta}{4}r^4
```

Energy is conserved. Linear momentum is not, because the ends are fixed.

### Cases

| Case | alpha | beta | Reference solution |
|---|---|---|---|
| `linear` | 0 | 0 | Exact normal modes |
| `alpha` | 0.5 | 0 | Discrete-gradient integrator |
| `beta` | 0 | 0.5 | Discrete-gradient integrator |
| `full` | 0.5 | 0.5 | Discrete-gradient integrator |

### Method

- One model is trained for each `N` and case. Inputs are `t`, `k`, and sine/cosine of the `N` linear mode frequencies. Outputs are `q` and `p`.
- The network has 3 hidden layers of 256 units with GELU. Initial conditions are imposed through the factor `1 - exp(-t)`.
- The loss is `0.537 * equation residual + 0.463 * energy drift` (mean squared values).
- Training uses 7000 Adam epochs, then 80 L-BFGS steps, with 1000 collocation points.
- Time is `t` in [0, 10]. There are 500 values of `k` in [1, 10]: 350 for training and 150 unseen for testing. Validation uses 70 of the training values.
- The test loss is recorded for plotting only. The best model is chosen by validation loss.
- The initial state is at rest in the lowest `min(3, N)` modes, with harmonic energy 0.05 per particle (at `k = 1`).

### Run

From `anharmonic_triatomic_chain/`:

```bash
for n in 2 4 8; do
for c in linear alpha beta full; do
  out=results_fpu1d_v2/N$n/$c
  run=$out/${c}_N${n}_seed0
  python src/fpu_1d.py --case $c --N $n --out $out &&
  mv $out/summary.csv $out/log.txt $run/ &&
  python src/plot_fpu_1d.py $run
done
done
```

For a quick installation check only (not for results):

```bash
python src/fpu_1d.py --quick --out /tmp/check
```

### Outputs

Each run is saved in `results_fpu1d_v2/N<n>/<case>/<case>_N<n>_seed0/`:

| File | Content |
|---|---|
| `metrics.json`, `summary.csv` | Test errors and energy drift |
| `config.json`, `log.txt` | Settings and training log |
| `model.pt` | Best model weights |
| `history.csv` | Training, validation and test loss |
| `per_k.csv`, `time_curves.csv` | Errors against `k` and `t` |
| `trajectories.npz`, `all_data.pickle` | Predicted and reference data |
| `diagnostics.png`, `figures/` | Plots |

`rel_error_q` and `rel_error_p` are RMS errors on the unseen `k` values. The `q` error is relative to the RMS displacement from the initial state.

### Scope

Generalization is tested only for unseen `k` within [1, 10]. It is not tested for other initial conditions, `t > 10`, or a different `N`.
