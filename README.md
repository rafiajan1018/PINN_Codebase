# Physics-Informed Neural Network for Parameterized Hamiltonian Systems
## Experiment 1 (Version 1.0) – Frozen Baseline

---

## Overview

This repository contains the baseline implementation of a Physics-Informed Neural Network (PINN) for learning the dynamics of a parameterized Hamiltonian system.

The physical system considered is a two-particle coupled harmonic oscillator, where the spring constant is treated as an additional network input. Instead of training a separate PINN for each spring constant, a single neural network learns the solution family over a range of spring constants.

This repository corresponds to the **frozen baseline implementation (Experiment 1, Version 1.0)**. No further modifications should be made to this version. Future developments will continue in Experiment 2.

---

# Research Objective

The objective of this work is to investigate whether a parameterized Physics-Informed Neural Network can accurately predict the dynamics of Hamiltonian systems for previously unseen spring constants while preserving the underlying physical structure.

The study focuses on

- trajectory prediction,
- Hamiltonian conservation,
- linear momentum conservation,
- angular momentum conservation,
- generalization across different physical parameters.

---

# Physical Model

The physical system consists of two unit-mass particles connected by a linear spring.

The Hamiltonian is

\[
H(q,p)
=
\frac12||p_1||^2
+
\frac12||p_2||^2
+
\frac{k}{2}||q_1-q_2||^2
\]

where

- \(q_1,q_2\) are particle positions,
- \(p_1,p_2\) are particle momenta,
- \(k\) denotes the spring constant.

The network predicts the complete eight-dimensional Hamiltonian state.

---

# PINN Architecture

The neural network uses

- Fully-connected neural network
- SIREN (Sinusoidal) activation function
- Time-gating function for exact initial conditions
- Hard linear momentum constraint
- Parameterized input

Network input

```
(t, k)
```

Network output

```
(q1, q2, p1)
```

The second particle momentum is reconstructed analytically as

```
p2 = P0 − p1
```

thereby enforcing exact conservation of total linear momentum.

---

# Physical Constraints

## Hard Constraints

The following constraints are satisfied exactly by construction.

- Initial conditions
- Linear momentum conservation

---

## Soft Constraints

The optimization minimizes

- Hamiltonian residual
- Hamiltonian conservation loss
- Angular momentum conservation loss

Linear momentum is not included in the optimization objective because it is enforced exactly through the network architecture.

---

# Loss Function

The total optimization objective is

```
Loss
=
λeq Leq
+
λH LH
+
λL LL
```

where

- Leq : Hamiltonian residual
- LH : Hamiltonian conservation loss
- LL : Angular momentum conservation loss

---

# Training Configuration

Optimizer

- Adam
- L-BFGS refinement

Activation

- SIREN

Random seed

- Fixed

Training ratio

```
70 %
```

Testing ratio

```
30 %
```

Parameter range

```
k = {1,2,3,4,5,6,7,8,9,10}
```

---

# Generalization Experiment

The parameter space consists of

```
k = {1,2,3,4,5,6,7,8,9,10}
```

The experiment proceeds as follows.

1. Randomly shuffle all spring constants.
2. Select 70% for training.
3. Select the remaining 30% as unseen testing spring constants.
4. Train one PINN.
5. Freeze the trained network.
6. Evaluate the frozen model on unseen spring constants.

The evaluation is repeated using

```
20 independent random train/test splits
```

to reduce dependence on a single random partition.

**Important:** The network is trained once and then evaluated over multiple random train/test partitions. The model is **not retrained** for each split. The multi-split analysis is therefore intended to assess the prediction performance of the frozen model across different subsets of spring constants rather than estimate retraining variability.

---

# Evaluation Metrics

The following quantities are evaluated.

- Trajectory RMS error
- Trajectory maximum error
- Hamiltonian residual
- Hamiltonian conservation error
- Linear momentum conservation error
- Angular momentum conservation error
- PINN evaluation loss

---

# Sampling Strategy

Two different sampling strategies are intentionally used.

The following quantities are evaluated at every time step and pooled across all trajectories.

- Trajectory error
- Hamiltonian conservation error
- Linear momentum error
- Angular momentum error

The following quantities are computed once per spring constant.

- Hamiltonian residual
- PINN evaluation loss

Consequently,

- trajectory-based quantities contain one sample per evaluation time,
- Hamiltonian residual and evaluation loss contain one sample per spring constant.

This sampling strategy defines the baseline implementation and will be revised in Experiment 2.

---

# Generated Results

The code automatically generates

- Training loss history
- Validation loss history
- Individual loss component histories
- PINN trajectory plots
- Energy-Momentum reference trajectories
- Hamiltonian conservation plots
- Linear momentum conservation plots
- Angular momentum conservation plots
- Best optimization loss vs PINN evaluation loss
- Prediction performance boxplots
- Experiment log files

---

# Repository Structure

```
scripts/
    train_pinn_hybrid.py

results/
    experiment folders
    training curves
    trajectory plots
    conservation plots
    boxplots
    logs

README.md
```

---

# Current Version

Experiment

```
Experiment 1
```

Version

```
Version 1.0
```

Status

```
Frozen
```

Purpose

```
Baseline parameterized PINN for spring-constant generalization.
```

No further modifications should be made to this version.

---

# Planned Future Work

Experiment 2 will modify only the evaluation methodology.

Instead of computing one Hamiltonian residual and one evaluation loss per spring constant, the next version will compute these quantities at every evaluation time step, enabling a fully pointwise comparison across all metrics.

The network architecture, optimizer, and physical constraints will remain unchanged.

---

# Author

**Rafia**

Physics-Informed Neural Networks for Hamiltonian Systems

2026

---

## Notes

This repository represents the frozen baseline implementation used for the first parameterized generalization study. All figures, statistics, and reported results correspond exclusively to **Experiment 1 (Version 1.0)**. Any future improvements, modifications, or additional experiments will be developed in separate branches or subsequent versions to preserve the reproducibility of this baseline.