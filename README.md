# Hamiltonian PINN Codebase

This repository contains PyTorch implementations of physics-informed neural networks (PINNs) for Hamiltonian dynamical systems:

1. A **two-particle coupled oscillator** with a spring parameter $k$.
2. A **planar anharmonic O-C-O triatomic chain** with parameterized bond stiffness $k$.
3. A **1D FPU alpha-beta chain** with fixed ends, used to study scaling with system size.
4. A **planar N-particle FPU-type chain** with free ends and alternating masses.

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
│       ├── plot_fpu_1d.py
│       └── fpu_chain2D.py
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

### Scope

Generalization is tested only for unseen `k` within [1, 10]. It is not tested for other initial conditions, `t > 10`, or a different `N`.


## Problem 4: Planar N-Particle FPU-Type Chain

This study extends the planar O-C-O chain to `N` particles with free ends, to examine how PINN performance changes with system size (`N = 2, 4, 6, 8, 9` by default). Masses alternate between `m = 1` (odd-numbered particles) and `M = 10` (even-numbered particles), so `N = 3` corresponds to the triatomic O-C-O problem.

```math
H = \sum_{i=1}^{N} \frac{\lVert p_i \rVert^{2}}{2m_i} + \sum_{i=1}^{N-1} V(\lVert q_{i+1}-q_i \rVert - r_0), \qquad
V(s) = \frac{k}{2}s^{2} + \frac{\alpha}{3}s^{3} + \frac{\beta}{4}s^{4}
```

The rest length is `r0 = 1`. The state is `[q_1, ..., q_N, p_1, ..., p_N]`, where each entry is a 2-vector.

### Cases

| Case | alpha | beta |
|---|---|---|
| `harmonic` | 0 | 0 |
| `alpha` | 0.5 | 0 |
| `beta` | 0 | 0.5 |
| `full` | 0.5 | 0.5 |

Because `r0` is nonzero, the `harmonic` case is **not** a linear system: the bond length depends nonlinearly on the particle positions.

### Method

- One model is trained for each `N` and case. The six inputs are `t`, `k`, and sine/cosine of two frequencies. By default, these are the two normal-mode frequencies of the triatomic chain for every `N`.
- The network has 3 hidden layers of 256 units with GELU and `4N - 2` outputs. The last momentum is computed as `p_N = P0 - (p_1 + ... + p_{N-1})`, which imposes conservation of total linear momentum as a hard constraint.
- Initial conditions are imposed through the factor `1 - exp(-t)`.
- The loss combines the mean squared equation residual, energy drift and angular momentum drift with weights 0.4339, 0.3738 and 0.1923.
- The hyperparameters are those of the triatomic study and are the same for every `N`.
- Training uses 7000 Adam epochs, followed by 80 L-BFGS steps (up to 300 iterations each), with 1000 collocation points.
- Time is `t` in [0, 10]. There are 500 values of `k` in [1, 10]: 350 for training and 150 for testing. Validation uses 50 separately sampled values.
- The test loss is recorded for monitoring only. The best model is chosen by validation loss.
- Initially, the particles lie on the x-axis with unit spacing. The momenta are obtained by carrying the triatomic momenta over to `N` particles using the two lowest non-constant cosine modes. The total momentum is zero.
- The reference solution uses a Gonzalez-type radial discrete-gradient integrator.

## Plan: High-Leverage Scaled 2D Chain Study (Superseding Problems 1 and 2)

This section records the experimental plan to upgrade Problem 4 (`anharmonic_triatomic_chain/src/fpu_chain2D.py`) into a rigorous, scaled planar study for `N` up to `100` that supplants Problems 1 and 2 to the largest extent possible.

### What It Supersedes (and the One Exception)

- **Problem 2 (planar O-C-O triatomic chain, `N = 3`)** is strictly the `N = 3`, `full` case of Problem 4, with the same Hamiltonian, free ends, alternating masses (`m = 1`, `M = 10`, `r0 = 1`), hard linear-momentum closure, and soft energy/angular-momentum penalties. A successful upgraded Problem 4 run (including runtime/amortization benchmarking) supersedes Problem 2 completely while also eliminating test-set leakage into checkpoint selection.
- **Problem 1 (coupled two-particle oscillator, `N = 2`, quadratic)** is superseded as the **architectural ablation** once Models A-D are benchmarked on Problem 4 at a small size (`N = 3`). The only unique role Problem 1 retains is as an **exact linear baseline** where the frequency embedding is exact (not linearized), the closed-form solution is known, and the Gonzalez discrete gradient reduces identically to the implicit midpoint rule (since Problem 4's `harmonic` case still has nonlinear bond lengths for `r0 = 1`).
- **Problem 3 (scaled 1D FPU chain)** remains a complementary fixed-end 1D study (`H` conserved, no linear or angular momentum invariants) demonstrating clean `N`-scaling when all `N` exact linear modes are embedded.

### Why the Initial 20-Run Problem 4 Baseline Was Not Sufficient

In the initial Problem 4 sweep (`N = 2, 4, 6, 8, 9` x `{harmonic, alpha, beta, full}`, `seed = 0`, `--embedding triatomic`, `--norm total`, `val_every = 1`, `val_times = 500`), exact linear-momentum closure held to machine precision (`0.0` at `N = 2`, `2.5e-17` to `1.5e-16` at `N = 4..9`), `test_loss / val_loss` stayed between `0.98` and `1.05`, and soft invariants stayed small (`~6e-4` to `3.8e-3` relative `H` drift, `~3.3e-4` to `7.6e-4` absolute `L` drift). However, the run revealed four concrete bottlenecks that this plan fixes:

1. **Frozen `N = 3` frequency embedding missed most of the chain's modal energy.** Within each `N` in `{2, 4, 6, 8}`, `harmonic`, `alpha`, `beta`, and `full` gave virtually identical errors, showing that spectral mismatch—not cubic/quartic anharmonicity—dominated. The fraction of initial modal kinetic energy inside the triatomic frequency band `[0.95, 1.15]` (at `k = 1`) tracks the measured `full`-case `rel_error_p` directly:
   - `N = 2`: `100.0%` -> `4.3%` (`rel_error_q = 1.6%`)
   - `N = 3`: `100.0%` -> `~5%` mean relative `L_2` error (Problem 2 reference)
   - `N = 4`: `45.6%` -> `19.2%` (`rel_error_q = 7.7%`)
   - `N = 6`: `17.7%` -> `44.0%` (`rel_error_q = 29.7%`; rises smoothly across `k` from `5.8%` at `k in [1.87, 2.74]` to `62.5%` at `k in [8.81, 9.97]`)
   - `N = 8`: `11.6%` -> `45.4%` (`rel_error_q = 43.5%`)
   - `N = 9`: `44.7%` -> `22.6%` (`rel_error_q = 15.9%`; rebounds because odd `N = 9` has a doublet near `omega = 1.049`, yet interior particles still reach `41%-71%` momentum error)
   - For `N = 10, 50, 100`, only `8.7%`, `1.5%`, and `0.7%` of initial kinetic energy lies in the triatomic band; `~65%` sits in the optical band near `omega_max = sqrt(2(1/m + 1/M)) ≈ 1.4832` (because smooth `p_0` divided by alternating `sqrt(m)` excites opposite-sign motion on adjacent atoms) and `~33%` sits in slow acoustic modes.
2. **Severe loss imbalance.** With `--norm total` and trial-37 weights transferred unchanged, `test_eq` (`3.2e-6` to `5.6e-5`) accounted for `92.5%-98.6%` of `test_loss`, while `test_H` and `test_L` were already `1.3e-7` to `1.7e-6`.
3. **Excessive training time.** Evaluating `val_every = 1` on `val_times = 500` ran `10^5` validation/test points at every Adam epoch, consuming `~50-54 min` per run (`16.97 h` for 20 runs), ~20x slower than Problem 3 (`~2.5 min` per run with `val_every = 100, val_times = 200`).
4. **Metric and validation traps.** Raw phase-space accuracy on uncentered `q_i(0) = (i - 1) r0` read `90.3%` at `N = 8` even though displacement and momentum accuracies were `56.5%` and `55.0%`. In addition, `N = 2 beta` exhibited a late-Adam spike above `10^4` near epoch `7000` (recovered by checkpoint rollback and L-BFGS), and in Problem 3 (`Scaled_FPU_1D`), `K_val` (`[1.0663, 9.7076]`) omitted the upper tail of `K_test` (`[1.0489, 9.9733]`), causing boundary spikes at `k = 1.05` and `k = 9.97`.

### Design Changes and Rationale

1. **Chain-specific modal-energy cutoff + phase-resolution deduplication (`--embedding energy99`)**
   - Compute all `N - 1` nonzero longitudinal normal-mode frequencies `omega_j` (at `k = 1`) from `A^T A` with `A = D / sqrt(m)` and their initial modal kinetic energies `E_j = 0.5 * ||v_j^T (p_0 / sqrt(m))||^2`.
   - Keep the highest-energy modes accounting for **99%** of total initial modal kinetic energy.
   - Cluster/deduplicate kept modes whose maximum phase separation over the training domain satisfies `Delta_omega * sqrt(k_max) * t_end <= 0.2 rad` (`Delta_omega <= 0.0063` for `k_max = 10, t_end = 10`), keeping one energy-weighted representative per cluster. Because optical modes accumulate tightly near `omega_max ≈ 1.4832`, near-degenerate modes otherwise inject collinear `sin`/`cos` features without adding useful spectral resolution.
   - Compression achieved on the current alternating-mass initial condition:
     - `N = 10`: `7 / 9` modes for 99% energy -> **`7`** distinct clusters
     - `N = 50`: `16 / 49` modes for 99% energy -> **`5`** distinct clusters
     - `N = 100`: `23 / 99` modes for 99% energy -> **`4`** distinct clusters
   - *Note:* Also fix `--embedding chain` to expose all `N - 1` longitudinal modes (currently it takes only `[[0, -1]]` and duplicates the single mode at `N = 2`). Validate `energy99` against all `N - 1` modes at `N = 10` before relying on the cutoff at `N = 50, 100`, and state explicitly that an initial-energy cutoff omits modes starting near zero energy (including nonlinearly excited harmonics and transverse bending).
2. **Centered equilibrium coordinates**
   - Initialize `q_{i,x}(0) = (i - (N + 1) / 2) r0` instead of `(i - 1) r0`. Centering prevents `O(N)` position offsets from inflating `RMS(q)` and keeps angular momentum `L_z = sum(q_x p_y - q_y p_x)` balanced across the chain at `N = 50, 100`.
3. **Size-normalized soft losses (`--norm site`)**
   - Default to `--norm site` rather than `--norm total` so energy and angular-momentum residuals (sums over `N` particles) remain commensurable with the per-DOF equation residual as `N` grows by an order of magnitude.
4. **Fast validation schedule**
   - Switch defaults to `--val-every 100 --val-times 200` (matching Problem 3). This cuts per-run wall-clock time by roughly `10-15x`, making per-`N` Optuna searches, multi-seed runs, and A-D ablations feasible on a single GPU.
5. **Leak-free, endpoint-covering validation set (`K_val`)**
   - Never use `K_test` for checkpointing, early stopping, L-BFGS rollback, or Optuna trial ranking. Draw a separate `K_val` (e.g., `50-70` values) that explicitly spans the training endpoints near `k = 1` and `k = 10` (or stratified quantiles across `K_train`) to avoid the boundary-`k` spikes seen in Problem 3 while keeping `K_test` strictly held out.
6. **Per-`N` Optuna architecture, optimizer, and loss-weight search**
   - Do not freeze `3 x 256` across `N = 10, 50, 100`: `N = 100` has `4N - 2 = 398` outputs, which bottlenecks through width `256`.
   - Run a separate Optuna study (TPE + MedianPruner, ranking on **unweighted** normalized residuals over `K_val`) for each target `N`, expanding hidden-width choices to `{64, 128, 256, 512, 1024}` (depth `1-4`, activation in `{GELU, Swish, Tanh}`, learning rate, gradient clip, collocation count, L-BFGS steps/history, and normalized loss weights `(lambda_eq, lambda_H, lambda_L)`).
   - Add an optional learning-rate decay schedule in Stage 1 (or keep best-checkpoint rollback) to suppress late-Adam spikes like `N = 2 beta`.
   - Log full Optuna wall-clock time **and** final retraining wall-clock time for accurate amortization bounds.
7. **Unambiguous evaluation and reporting metrics**
   - Primary trajectory metrics: displacement-relative `rel_error_q` (normalized by `ref_q - q_0`) and `rel_error_p`, reported as **both** pooled values and per-`k` distributions (median, 95th percentile, max, and worst `k`), plus per-particle error checks (to detect interior-atom failures or heavy-end elimination effects).
   - Invariant metrics: machine-precision checks for initial conditions and `|P - P_0|`, plus both relative (`|H - H_0| / H_0`) and absolute (`|H - H_0|`, `|L - L_0|`) mean/median-max/max drifts (relative energy drift alone shrinks artificially as `H_0` grows with `N`).
   - Do **not** report raw phase-space accuracy on uncentered `q` as a headline metric.
   - Check mass-parity sensitivity (odd `N = 3` vs. even `N = 10, 50, 100`, where `p_N` eliminates a light `m = 1` vs. heavy `M = 10` atom) and track error growth across both `k` and `t`.

### Staged Execution Plan

1. **Phase 0 — Code upgrades and verification**
   - Update `anharmonic_triatomic_chain/src/fpu_chain2D.py` to add: `--embedding all` (all `N - 1` modes), `--embedding energy99` (99% modal KE + phase-dedup, printing kept frequencies and energy fraction), `--center` (origin-centered `q_i(0)`), `--norm site` default, `--val-every 100 --val-times 200`, endpoint-covering `K_val`, and architecture/mode flags for Models A-D (`--no-closure`, `--no-angular`, `--activation`, `--omega0`).
   - Add an Optuna driver script (mirroring `optuna_trial_studies/`, strictly ranked on `K_val`) and a multi-`N` runtime benchmark script.
   - Verify with `python anharmonic_triatomic_chain/src/fpu_chain2D.py --selftest` and `--check` (matching `tri_mech_scalar_r0.py` at `N = 3`).
2. **Phase 1 — Small-`N` A-D ablation (`N = 3`, replacing Problem 1's ablation)**
   - Tune and run Models A (unconstrained MLP), B (hard `P`, soft `L` MLP), C (SIREN), and D (normal-mode embedding + hard `P`, soft `L`) on `N = 3` (`harmonic` and `full`).
   - Explicitly plot Model A's secular linear-momentum drift against machine-precision zero for Models B-D alongside `rel_error_q`, `rel_error_p`, energy drift, and angular-momentum drift.
3. **Phase 2 — Embedding validation A/B (`N = 10`, linking to the 20-run baseline)**
   - On `N = 10` (`full`), compare `--embedding triatomic`, `--embedding all`, and `--embedding energy99` with fixed baseline hyperparameters (`3 x 256`, fast validation) to isolate the embedding gain and confirm that `energy99` matches `all` (quantifying any accuracy loss from dropping the remaining 1% of modes).
   - Optionally spot-check `N = 4, 6, 8, 9` with `energy99` for a direct before/after comparison against the initial 20-run sweep.
4. **Phase 3 — Per-`N` Optuna and scaled training (`N in {10, 50, 100}`)**
   - Run one Optuna study per `N` (start on `full` to test the hardest case, then optionally transfer or re-tune for `harmonic`, `alpha`, `beta` ablations).
   - Retrain best configurations over the full two-stage Adam + L-BFGS schedule across `3` seeds for headline cases (`N = 3, 10, 50, 100`, `full`) to separate architectural/parity effects from seed variance.
   - Monitor storage: uncompressed `trajectories.npz` at `N = 100` (`150` `k` x `500` `t` x `400` floats, `pred` + `ref`) is `~480 MB` per run (`~1.9 GB` for 4 cases); consider saving compressed or float32 diagnostics if disk space is tight.
   - Keep `N = 1000` out of scope for the monolithic dense MLP (`4N - 2 = 3998` outputs, `~4.8 GB`/run uncompressed); revisit only with a particle-shared/local architecture.
5. **Phase 4 — Runtime and amortization benchmark across `N`**
   - Time trained Model D inference against the discrete-gradient reference solver (both `1`-substep and reference `15`-substep settings) across `N in {3, 10, 50, 100}` on the same `150` held-out `k` values (`500` output times).
   - Report both **GPU-vs-CPU** and **same-device** timings (CPU-vs-CPU or GPU-vs-GPU) alongside relative `L_2` / `rel_error_q` / `rel_error_p` errors.
   - Compute exact break-even evaluation counts `N*(N)` using `T_offline = T_optuna + T_retrain` (recording final retraining time explicitly, unlike Problem 2).

### Reproducibility Checklist

For every run, retain `config.json`, `metrics.json`, `history.csv`, `per_k.csv`, `time_curves.csv`, `model.pt`, `summary.csv`, and `trajectories.npz` (or compressed arrays), with fixed random seeds for parameter splitting (`K_train`, `K_val`, `K_test`) and model initialization, plus exact wall-clock timings for Optuna search, final retraining, and online evaluation.

## Sharing Result Folders Over the LAN (`fist-workstation`)

Avoid loosening permissions inside personal home directories. Instead, share results through a neutral shared directory (such as `/srv/shared/` or `/data/shared/`).

### 1. Sender: Copy Results to the Shared Folder (on `fist-workstation`)

Use `rsync -a` (rather than `mv`) if scripts still reference the original path:

```bash
rsync -a /path/to/results_folder/ /srv/shared/<project_folder>/
chgrp -R <shared-group> /srv/shared/<project_folder>
chmod -R g+rX /srv/shared/<project_folder>
```

Check which group both users share by running `groups` and `groups <other-user>` (typically `users`, or a lab/group name shown by `ls -ld /srv/shared`). Send the recipient the absolute path (e.g., `/srv/shared/<project_folder>/`).

