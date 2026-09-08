"""

Lambda-mixture tuning for the hybrid PINN, rewritten around three papers
instead of a hand-rolled coarse-to-fine grid search:
 
  [Scheffe 1958]   "Experiments with Mixtures" -- (lambda_eq, lambda_H,
                    lambda_L) with lambda_eq+lambda_H+lambda_L=1 is exactly
                    a 3-component MIXTURE experiment, not a free 2D grid.
                    We use the PURE {3,3} simplex-lattice design (10
                    points: 3 vertices + 6 edge points + 1 centroid) and
                    Scheffe's EXACT general-cubic canonical polynomial
                    (his eq. 3.3_3, coefficients from eq. 4.1/4.5/4.6/4.9)
                    -- not the special cubic, not a least-squares fit --
                    instead of grid+zoom.
 
  [Smith 2018]      "A Disciplined Approach to Neural Network
                    Hyper-Parameters" -- the LR range test (Part A, kept
                    from the original script) and the general principle of
                    reading the validation-loss CURVE for a plateau
                    ("horizontal test loss" = Remark 2) rather than
                    guessing a fixed epoch count.
 
  [Li et al. 2018]  "Hyperband" -- SuccessiveHalving's resource-doubling
                    schedule (Algorithm 1) is adapted (without elimination)
                    in Part B to give each lambda-mixture design point as
                    many epochs as it actually needs before its validation
                    loss plateaus, since Scheffe's closed-form coefficients
                    need an honest converged response at EVERY design
                    point -- we can't discard any of them the way classic
                    Hyperband discards losing configs.
 
WHAT CHANGED vs. the old script
--------------------------------
- Part A (LR range test) now runs as Smith's true CONTINUOUS LR range
  test [Smith 2018 Sec 4.1]: one model, LR increased geometrically every
  iteration across a single sweep, held-out equation residual plotted
  against LR, and the training LR selected by backing off from the
  observed minimum by LR_SELECT_FACTOR -- instead of training a fixed
  candidate list to a flat epoch count. (An earlier draft of this
  rewrite used Hyperband's SuccessiveHalving here instead; this version
  follows Smith's own methodology, which is a single continuous sweep,
  not a bracket of discrete candidates.)
- Part B no longer does coarse -> zoom1 -> zoom2. Instead:
    1. The feasible region (lambda_eq >= LAMBDA_EQ_MIN, lambda_H/lambda_L
       >= MIN_LAMBDA_COMPONENT) is mapped to a standard simplex via a
       pseudocomponent transform (Scheffe Sec 8, generalized here to all
       three components having a lower bound simultaneously -- the
       standard extension of Scheffe's one-component version, see e.g.
       Cornell, "Experiments with Mixtures", for the multi-bound case).
    2. We train the 10-point PURE {3,3} SIMPLEX LATTICE (3 vertices,
       6 edge points -- the 2:1 and 1:2 mixtures on each edge -- and
       1 centroid -- Scheffe Sec 2, Fig 1) in that pseudocomponent
       space, each point trained with an adaptive Hyperband-style
       epoch schedule (rungs r, r*eta, r*eta^2, ...) that stops once
       the validation loss plateaus (Smith Remark 2 / IMPROVEMENT_TOL),
       rather than a fixed epoch count.
    3. Scheffe's EXACT general-cubic canonical-polynomial coefficients
       (paper eq. 4.1, 4.5, 4.6, 4.9 -- beta_i, beta_ij, gamma_ij,
       beta_123) are computed directly (closed-form, no regression)
       from those 10 trained responses and plugged into the canonical
       form (eq. 3.3_3) to get a full response SURFACE over the whole
       simplex -- no training needed to evaluate it anywhere. The
       gamma_ij terms (absent from the special cubic used in an earlier
       version of this script) let the surface be asymmetric between
       the 2:1 and 1:2 mixture of any pair of lambdas.
    4. That surface is minimized with a cheap (no-training) fine grid
       search over the simplex, and ONE confirmatory training run is
       done at the predicted optimum.
 
Everything in "Fixed problem setup" / PINN / evaluate_loss is unchanged
from the original script.
"""
 
from pathlib import Path
import sys
import os
import csv
import time
from datetime import datetime
 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
 
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
from src.mechanics import (
    hamiltonian_torch,
    linear_momentum_torch,
    angular_momentum_torch,
    grad_state,
    finite_diff_state_derivative,
)
 
torch.set_default_dtype(torch.float64)
 
# ===============================================================
# Fixed problem setup (identical to the original script)
# ===============================================================
 
grad_clip_max_norm = 1.0
t_end = 10.0
num_train_points = 1000
num_eval_points = 500
 
K_ALL = np.linspace(1.0, 10.0, 100)
TRAIN_RATIO = 0.70
RANDOM_SEED = 42
 
rng = np.random.default_rng(RANDOM_SEED)
perm = rng.permutation(len(K_ALL))
n_train = int(TRAIN_RATIO * len(K_ALL))
K_train = np.sort(K_ALL[perm[:n_train]])
K_test = np.sort(K_ALL[perm[n_train:]])
 
init_q1 = np.array([0.6, -0.2], dtype=np.float64)
init_q2 = np.array([-0.4, 0.1], dtype=np.float64)
init_p1 = np.array([0.3, 0.2], dtype=np.float64)
init_p2 = np.array([-0.1, 0.4], dtype=np.float64)
y0 = np.concatenate([init_q1, init_q2, init_p1, init_p2]).astype(np.float64)
 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
 
init_state_torch = torch.tensor(y0.reshape(1, -1), dtype=torch.float64, device=device)
 
train_k_np = rng.choice(K_train, size=num_train_points, replace=True)
train_k = torch.tensor(train_k_np, dtype=torch.float64, device=device).reshape(-1, 1)
 
H0_train_batch = hamiltonian_torch(
    init_state_torch.repeat(num_train_points, 1), train_k
).detach()
P0 = linear_momentum_torch(init_state_torch).detach()
L0 = angular_momentum_torch(init_state_torch).detach()
 
 
class Sine(nn.Module):
    def __init__(self, omega_0=1.0):
        super().__init__()
        self.omega_0 = omega_0
 
    def forward(self, x):
        return torch.sin(self.omega_0 * x)
 
 
class PINN(nn.Module):
    def __init__(self, init_state, omega_0=30.0):
        super().__init__()
        self.register_buffer("init_state", init_state)
        P0_local = init_state[:, 4:6] + init_state[:, 6:8]
        self.register_buffer("P0", P0_local)
 
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            Sine(omega_0),
            nn.Linear(128, 128),
            Sine(omega_0),
            nn.Linear(128, 6),
        )
        self._siren_init(omega_0)
 
    def _siren_init(self, omega_0):
        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        with torch.no_grad():
            first = linear_layers[0]
            in_dim = first.weight.size(-1)
            first.weight.uniform_(-1.0 / in_dim, 1.0 / in_dim)
            for layer in linear_layers[1:]:
                in_dim = layer.weight.size(-1)
                bound = np.sqrt(6.0 / in_dim) / omega_0
                layer.weight.uniform_(-bound, bound)
 
    def forward(self, t, k):
        f_t = 1.0 - torch.exp(-t)
        if not torch.is_tensor(k):
            k = torch.full_like(t, float(k))
        k = k.reshape(-1, 1)
        network_input = torch.cat([t, k], dim=1)
        raw = self.net(network_input)
        state6 = self.init_state[:, :6] + f_t * raw
        p1 = state6[:, 4:6]
        p2 = self.P0 - p1
        return torch.cat([state6, p2], dim=1)
 
 
# ===============================================================
# Held-out evaluation loss -- unchanged
# ===============================================================
 
def evaluate_loss(model, lam_eq, lam_H, lam_L, K_eval):
    t_eval = torch.linspace(
        0.0, t_end, num_eval_points, dtype=torch.float64, device=device
    ).reshape(-1, 1)
 
    eq_vals, ham_vals, ang_vals = [], [], []
    for k_val in K_eval:
        k_tensor = torch.full(
            (num_eval_points, 1), float(k_val), dtype=torch.float64, device=device
        )
        t_grad = t_eval.detach().clone().requires_grad_(True)
 
        state = model(t_grad, k_tensor)
        state_dt = finite_diff_state_derivative(state, t_grad)
 
        q1, q2 = state[:, :2], state[:, 2:4]
        p1, p2 = state[:, 4:6], state[:, 6:8]
        diff = q1 - q2
        rhs = torch.cat([p1, p2, -k_tensor * diff, k_tensor * diff], dim=1)
        eq_loss = ((state_dt - rhs) ** 2).mean()
 
        H = hamiltonian_torch(state, k_tensor)
        H0 = hamiltonian_torch(init_state_torch.repeat(num_eval_points, 1), k_tensor)
        ham_loss = ((H - H0) ** 2).mean()
 
        ang_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()
 
        eq_vals.append(eq_loss)
        ham_vals.append(ham_loss)
        ang_vals.append(ang_loss)
 
    eq_loss = torch.stack(eq_vals).mean()
    ham_loss = torch.stack(ham_vals).mean()
    ang_loss = torch.stack(ang_vals).mean()
    total = lam_eq * eq_loss + lam_H * ham_loss + lam_L * ang_loss
    return total.item(), eq_loss.item(), ham_loss.item(), ang_loss.item()
 
 
# ===============================================================
# Shared training primitives
# ===============================================================
 
def create_model_optimizer(lr, seed=0):
    torch.manual_seed(seed)
    model = PINN(init_state_torch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return model, optimizer
 
 
def run_epochs(model, optimizer, lam_eq, lam_H, lam_L, n_epochs):
    """Run n_epochs more optimizer steps on an already-created model
    (warm continuation, not from scratch) -- this is what lets the
    Hyperband-style rung schedules below reuse work across rungs instead
    of retraining from epoch 0 every time."""
    for _ in range(n_epochs):
        train_t = torch.rand(
            num_train_points, 1, dtype=torch.float64, device=device
        ) * t_end
        train_t.requires_grad_(True)
 
        state = model(train_t, train_k)
        state_dt = grad_state(state, train_t)
 
        q1, q2 = state[:, :2], state[:, 2:4]
        p1, p2 = state[:, 4:6], state[:, 6:8]
        diff = q1 - q2
        rhs = torch.cat([p1, p2, -train_k * diff, train_k * diff], dim=1)
        eq_loss = ((state_dt - rhs) ** 2).mean()
 
        H = hamiltonian_torch(state, train_k)
        ham_loss = ((H - H0_train_batch) ** 2).mean()
 
        ang_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()
 
        loss = lam_eq * eq_loss + lam_H * ham_loss + lam_L * ang_loss
 
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        optimizer.step()
 
 
# ===============================================================
# Output directory
# ===============================================================
 
EXPERIMENT_NAME = "mixture_results"   # <- EDIT this to whatever describes this run
RUN_ID = f"{EXPERIMENT_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "tuning_results", RUN_ID)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output dir: {OUTPUT_DIR}")
 
# Shared Hyperband-style knobs [Li et al. 2018, Sec 3.5/3.6]:
#   r_min = smallest per-rung epoch budget (one "unit of resource")
#   ETA   = elimination/growth factor between rungs (paper's eta, default 3)
r_min = 200
ETA = 3
 
# ===============================================================
# PART A -- Smith's LR RANGE TEST [Smith 2018 Sec 4.1], run as a true
# CONTINUOUS single sweep: one model, one optimizer, the learning rate
# increased geometrically every training iteration from LR_TEST_MIN to
# LR_TEST_MAX, with the held-out equation residual tracked throughout.
# lambda is fixed at (1,0,0) -- pure equation residual -- exactly as in
# the original script. The minimum of this curve is the largest usable
# LR (Smith Sec 4.1); we then back off by LR_SELECT_FACTOR (Smith's
# "factor of 3, 4, 10, or 20 less than the maximum bound" options, Sec
# 4.1) to get a safe constant training LR, since a constant LR needs a
# smaller value than the peak of a cyclical-LR schedule would.
# ===============================================================
 
LR_TEST_MIN, LR_TEST_MAX = 1e-9, 1e-1
NUM_LR_ITERS = 1500      # number of training iterations across the sweep
LR_EVAL_EVERY = 1        # evaluate held-out residual every N iterations
                          # (raise this if the sweep is too slow to run)
LR_SELECT_FACTOR = 10    # backoff factor from the LR at minimum residual
                          # (NOTE: Smith Sec 4.1 states this factor for
                          # choosing the MIN bound of a CYCLICAL LR range
                          # given a known max, not for picking a single
                          # constant LR from a range test -- using it here
                          # is a common, but not literally paper-specified,
                          # adaptation for the constant-LR case.)
LR_SCHEDULE_SCALE = "log"  # "log" (used below) or "linear" (Smith's Sec
                          # 4.1 literal recommendation). Linear is only
                          # practical over a narrow LR span -- over 8
                          # decades (1e-9 to 1e-1) a linear sweep spends
                          # ~90% of iterations in the last decade and
                          # barely samples anything below 1e-4, so "log"
                          # is used here by default; set "linear" (and
                          # narrow LR_TEST_MIN/MAX) to match Smith exactly.
 
print(f"\n=== PART A: Smith LR range test (continuous sweep, "
      f"{NUM_LR_ITERS} iterations, {LR_TEST_MIN:.0e} -> {LR_TEST_MAX:.0e}, "
      f"schedule={LR_SCHEDULE_SCALE}) ===")
 
 
def smith_lr_range_test(lr_min, lr_max, num_iters, eval_every=1, seed=0,
                         schedule="log"):
    """True Smith (2018) LR range test: ONE continuous training run,
    LR increased every iteration (log-spaced by default; set
    schedule='linear' to match Smith Sec 4.1's literal recommendation),
    held-out equation residual (lambda=(1,0,0)) recorded throughout.
    Returns (iterations, lr_used, residual) arrays for plotting, plus the
    LR at the observed minimum residual."""
    model, optimizer = create_model_optimizer(lr_min, seed=seed)
    log_lo, log_hi = np.log10(lr_min), np.log10(lr_max)
    iters_used, lrs_used, residuals = [], [], []
    for it in range(num_iters):
        frac = it / max(1, num_iters - 1)
        if schedule == "linear":
            lr_it = lr_min + frac * (lr_max - lr_min)
        else:
            lr_it = 10 ** (log_lo + frac * (log_hi - log_lo))
        for g in optimizer.param_groups:
            g["lr"] = lr_it
        run_epochs(model, optimizer, 1.0, 0.0, 0.0, 1)
        if it % eval_every == 0 or it == num_iters - 1:
            _, eq_raw, _, _ = evaluate_loss(model, 1.0, 0.0, 0.0, K_test)
            iters_used.append(it)
            lrs_used.append(lr_it)
            residuals.append(eq_raw)
    iters_used = np.array(iters_used)
    lrs_used = np.array(lrs_used)
    residuals = np.array(residuals)
    idx_min = int(np.argmin(residuals))
    return iters_used, lrs_used, residuals, lrs_used[idx_min]
 
 
lr_iters, lr_sweep, residual_sweep, lr_at_min = smith_lr_range_test(
    LR_TEST_MIN, LR_TEST_MAX, NUM_LR_ITERS, LR_EVAL_EVERY,
    schedule=LR_SCHEDULE_SCALE
)
FIXED_LR = float(lr_at_min / LR_SELECT_FACTOR)
print(f"LR at minimum residual = {lr_at_min:.4e}")
print(f"Selected LR (min / {LR_SELECT_FACTOR}) = {FIXED_LR:.4e}")
 
csv_path = os.path.join(OUTPUT_DIR, "lr_range_test_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["iteration", "lr", "eq_residual"])
    for it_i, lr_it, res_it in zip(lr_iters, lr_sweep, residual_sweep):
        writer.writerow([it_i, lr_it, res_it])
print(f"Saved LR range test sweep -> {csv_path}")
 
# Plot 1: the schedule itself -- LR vs iteration, showing how the sweep
# actually moved through the range (log-y since the range spans decades).
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(lr_iters, lr_sweep, color="tab:orange", linewidth=1.5)
ax.set_yscale("log")
ax.set_xlabel("Iteration")
ax.set_ylabel("Learning Rate")
ax.set_title(f"LR Range Test Schedule ({LR_SCHEDULE_SCALE}-spaced, "
             f"{LR_TEST_MIN:.0e} to {LR_TEST_MAX:.0e})")
ax.grid(True, which="both", ls="--", alpha=0.3)
fig.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "lr_schedule.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved LR schedule plot -> {fig_path}")
 
# Plot 2: the range-test result -- held-out residual vs LR.
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(lr_sweep, residual_sweep, color="tab:blue", linewidth=1.5)
ax.set_xscale("log")
ax.set_yscale("log")
ax.axvline(lr_at_min, color="tab:blue", linestyle="--",
           label=f"LR at minimum = {lr_at_min:.3e}")
ax.axvline(FIXED_LR, color="tab:blue", linestyle=":",
           label=f"Selected LR = {FIXED_LR:.3e}")
ax.set_xlabel("Learning Rate")
ax.set_ylabel("Held-out Equation Residual")
ax.set_title(r"Smith Learning-Rate Range Test "
             r"($\lambda_{eq}=1, \lambda_H=0, \lambda_L=0$)")
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.legend(loc="best", framealpha=0.9)
fig.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "smith_lr_range_test.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved LR range test plot -> {fig_path}")
 
# To override with a manually chosen value instead of the auto-picked one,
# just set FIXED_LR = <value>
 
# ===============================================================
# Reference scales for normalizing eq_raw/ham_raw/ang_raw before they're
# combined into combined_score. Uses equal weights so the reference
# model isn't itself biased toward one term. Given adaptive resources
# like everything else below, via the same rung schedule.
# ===============================================================
 
MAX_EPOCHS = 300        # ceiling on any single config's epoch budget
IMPROVEMENT_TOL = 0.02   # Smith's "horizontal test loss" plateau threshold
                          # [Smith 2018, Remark 2] between successive rungs
 
 
def adaptive_epoch_train(lr, lam_eq, lam_H, lam_L, r_min, max_epochs, eta,
                          improvement_tol, seed=0):
    """Train ONE config through increasing epoch rungs
    (r_min, r_min*eta, r_min*eta^2, ...) -- Hyperband's resource schedule
    [Li et al. 2018] -- but WITHOUT eliminating against other configs,
    since Scheffe's closed-form mixture coefficients need an honest
    response at every design point. Instead we stop a given point's own
    training once its own validation loss curve plateaus between rungs
    (relative improvement < improvement_tol), i.e. Smith's "horizontal
    test loss is the goal" diagnostic [Smith 2018, Remark 2], or once
    max_epochs is reached."""
    model, optimizer = create_model_optimizer(lr, seed=seed)
    epochs_done = 0
    r = r_min
    prev_loss = None
    final_loss = eq_raw = ham_raw = ang_raw = None
    while True:
        extra = r - epochs_done
        if extra > 0:
            run_epochs(model, optimizer, lam_eq, lam_H, lam_L, extra)
            epochs_done = r
        final_loss, eq_raw, ham_raw, ang_raw = evaluate_loss(
            model, lam_eq, lam_H, lam_L, K_test
        )
        if prev_loss is not None:
            denom = prev_loss if abs(prev_loss) > 1e-12 else 1e-12
            improvement = (prev_loss - final_loss) / denom
            if improvement < improvement_tol or r >= max_epochs:
                break
        elif r >= max_epochs:
            break
        prev_loss = final_loss
        r = min(max_epochs, int(round(r * eta)))
    return final_loss, eq_raw, ham_raw, ang_raw, epochs_done
 
 
print("\n=== REFERENCE SCALES (equal-weight config, adaptive epochs) ===")
_, eq_ref, ham_ref, ang_ref, ref_epochs = adaptive_epoch_train(
    FIXED_LR, 1 / 3, 1 / 3, 1 / 3, r_min, MAX_EPOCHS, ETA, IMPROVEMENT_TOL
)
print(f"eq_ref={eq_ref:.4e}  ham_ref={ham_ref:.4e}  ang_ref={ang_ref:.4e} "
      f"(trained {ref_epochs} epochs)\n")
 
# ===============================================================
# PART B -- Scheffe mixture-experiment design over
# (lambda_eq, lambda_H, lambda_L), lambda_eq+lambda_H+lambda_L=1
# ===============================================================
 
LAMBDA_EQ_MIN = 0.5          # hard floor on lambda_eq
MIN_LAMBDA_COMPONENT = 0.05  # hard floor on BOTH lambda_H and lambda_L
TARGET_EQ = 1e-3
TARGET_HAM = 1e-3
TARGET_ANG = 1e-3
 
# ---- Pseudocomponent transform [Scheffe 1958, Sec 8], generalized to
# all three components having a simultaneous lower bound (the standard
# extension of Scheffe's single-bound pseudocomponent, used throughout
# the later mixture-design literature, e.g. Cornell's "Experiments with
# Mixtures"). This maps the feasible sub-region of the simplex
# (lambda_eq>=LAMBDA_EQ_MIN, lambda_H/lambda_L>=MIN_LAMBDA_COMPONENT)
# affinely onto a full standard simplex in "z" (pseudocomponent) space,
# so Scheffe's lattice-design and canonical-polynomial machinery -- which
# assumes the FULL simplex -- applies directly. ----
BUDGET_R = 1.0 - LAMBDA_EQ_MIN - 2 * MIN_LAMBDA_COMPONENT
if BUDGET_R <= 0:
    raise RuntimeError(
        "LAMBDA_EQ_MIN + 2*MIN_LAMBDA_COMPONENT >= 1 -- no feasible region left."
    )
 
 
def z_to_lambda(z_eq, z_H, z_L):
    lam_eq = LAMBDA_EQ_MIN + BUDGET_R * z_eq
    lam_H = MIN_LAMBDA_COMPONENT + BUDGET_R * z_H
    lam_L = MIN_LAMBDA_COMPONENT + BUDGET_R * z_L
    return lam_eq, lam_H, lam_L
 
 
print(f"\n=== PART B: Scheffe mixture design at FIXED_LR={FIXED_LR:.4e} "
      f"(lambda_eq >= {LAMBDA_EQ_MIN}, lambda_H/lambda_L >= "
      f"{MIN_LAMBDA_COMPONENT}, pseudocomponent budget = {BUDGET_R:.4f}) ===")
 
# ---- Pure {3,3} simplex lattice [Scheffe 1958, Sec 2 & Fig 1]: 3
# vertices + 6 edge points (the 2:1 and 1:2 binary mixtures on each
# edge) + 1 centroid (the 1:1:1 ternary mixture) = C(3+3-1,3) = 10
# points. This is the design for the GENERAL CUBIC (eq. 3.3_3), not the
# special cubic -- it includes the gamma_ij "twist" terms Scheffe adds
# specifically to let the response be asymmetric between the 2:1 and
# 1:2 mixtures of each pair, which the special cubic (and the earlier
# augmented-{3,2} design) cannot represent. ----
LATTICE_Z = {
    "z_eq":      (1.0, 0.0, 0.0),          # eta_1
    "z_H":       (0.0, 1.0, 0.0),          # eta_2
    "z_L":       (0.0, 0.0, 1.0),          # eta_3
    "z_eq2_H1":  (2 / 3, 1 / 3, 0.0),      # eta_112 (2:1 eq:H)
    "z_eq1_H2":  (1 / 3, 2 / 3, 0.0),      # eta_122 (1:2 eq:H)
    "z_eq2_L1":  (2 / 3, 0.0, 1 / 3),      # eta_113 (2:1 eq:L)
    "z_eq1_L2":  (1 / 3, 0.0, 2 / 3),      # eta_133 (1:2 eq:L)
    "z_H2_L1":   (0.0, 2 / 3, 1 / 3),      # eta_223 (2:1 H:L)
    "z_H1_L2":   (0.0, 1 / 3, 2 / 3),      # eta_233 (1:2 H:L)
    "z_centroid": (1 / 3, 1 / 3, 1 / 3),   # eta_123
}
 
lattice_results = {}
for name, (ze, zh, zl) in LATTICE_Z.items():
    lam_eq, lam_H, lam_L = z_to_lambda(ze, zh, zl)
    final_loss, eq_raw, ham_raw, ang_raw, epochs_used = adaptive_epoch_train(
        FIXED_LR, lam_eq, lam_H, lam_L, r_min, MAX_EPOCHS, ETA, IMPROVEMENT_TOL
    )
    combined_score = (eq_raw / eq_ref) + (ham_raw / ham_ref) + (ang_raw / ang_ref)
    lattice_results[name] = {
        "z": (ze, zh, zl), "lambda_eq": lam_eq, "lambda_H": lam_H, "lambda_L": lam_L,
        "final_loss": final_loss, "eq_loss_raw": eq_raw, "ham_loss_raw": ham_raw,
        "ang_loss_raw": ang_raw, "combined_score": combined_score,
        "epochs_used": epochs_used,
    }
    print(f"  [{name:11s}] lambda=({lam_eq:.4f},{lam_H:.4f},{lam_L:.4f}) "
          f"-> combined_score={combined_score:.6e} (epochs={epochs_used}, "
          f"eq={eq_raw:.3e}, ham={ham_raw:.3e}, ang={ang_raw:.3e})")
 
csv_path = os.path.join(OUTPUT_DIR, "lattice_results.csv")
with open(csv_path, "w", newline="") as f:
    fieldnames = ["name", "z_eq", "z_H", "z_L", "lambda_eq", "lambda_H", "lambda_L",
                  "final_loss", "eq_loss_raw", "ham_loss_raw", "ang_loss_raw",
                  "combined_score", "epochs_used"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for name, r in lattice_results.items():
        row = {"name": name, "z_eq": r["z"][0], "z_H": r["z"][1], "z_L": r["z"][2]}
        row.update({k: v for k, v in r.items() if k != "z"})
        writer.writerow(row)
print(f"Saved lattice design results -> {csv_path}")
 
# ---- Requested diagnostic: lambda (pseudocomponent mixture) vs the
# literal training objective final_loss, in Scheffe's lattice order.
# NOTE this plots final_loss (the raw weighted objective), which is NOT
# the same quantity the response surface below is fit to -- the surface
# fit below uses combined_score (normalized by eq_ref/ham_ref/ang_ref)
# so that mixtures at very different lambda scales are compared fairly.
# final_loss changes scale with lambda by construction (e.g. it can't
# exceed max(eq_raw,ham_raw,ang_raw) whichever weight is largest), so
# treat this plot as a diagnostic of the raw objective, not as the
# quantity being optimized. ----
 
 
def _z_label(z):
    def fmt(v):
        if abs(v - 1 / 3) < 1e-9:
            return "1/3"
        if abs(v - 2 / 3) < 1e-9:
            return "2/3"
        return f"{v:g}"
    return f"({fmt(z[0])}, {fmt(z[1])}, {fmt(z[2])})"
 
 
lattice_order = list(LATTICE_Z.keys())
z_labels = [_z_label(lattice_results[name]["z"]) for name in lattice_order]
final_loss_vals = [lattice_results[name]["final_loss"] for name in lattice_order]
 
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(range(len(z_labels)), final_loss_vals, marker="o", color="tab:blue")
ax.set_xticks(range(len(z_labels)))
ax.set_xticklabels(z_labels, rotation=20, ha="right")
ax.set_xlabel(r"Mixture ($\lambda_{eq}, \lambda_H, \lambda_L$)")
ax.set_ylabel("Observed response")
ax.set_title("Scheffé Lambda Tuning -- {3,3} lattice")
ax.grid(True, ls="--", alpha=0.3)
fig.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "scheffe_lambda_tuning.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved lambda-vs-final_loss plot -> {fig_path}")
 
# ---- Scheffe's EXACT general-cubic canonical polynomial [1958, eq.
# 3.3_3, with coefficients from eq. 4.1, 4.5, 4.6, 4.9]. This is the
# literal canonical form
#     eta = sum_i beta_i x_i
#         + sum_{i<j} beta_ij x_i x_j
#         + sum_{i<j} gamma_ij x_i x_j (x_i - x_j)
#         + beta_123 x_1 x_2 x_3
# with coefficients computed directly (no least-squares/regression) from
# the 10 lattice responses via Scheffe's closed-form formulas. ----
R1 = lattice_results["z_eq"]["combined_score"]
R2 = lattice_results["z_H"]["combined_score"]
R3 = lattice_results["z_L"]["combined_score"]
R_112 = lattice_results["z_eq2_H1"]["combined_score"]   # eta_112 (2:1 eq:H)
R_122 = lattice_results["z_eq1_H2"]["combined_score"]   # eta_122 (1:2 eq:H)
R_113 = lattice_results["z_eq2_L1"]["combined_score"]   # eta_113 (2:1 eq:L)
R_133 = lattice_results["z_eq1_L2"]["combined_score"]   # eta_133 (1:2 eq:L)
R_223 = lattice_results["z_H2_L1"]["combined_score"]    # eta_223 (2:1 H:L)
R_233 = lattice_results["z_H1_L2"]["combined_score"]    # eta_233 (1:2 H:L)
R_123 = lattice_results["z_centroid"]["combined_score"]  # eta_123
 
# eq. 4.1
BETA_1, BETA_2, BETA_3 = R1, R2, R3
# eq. 4.5: beta_ij = (9/4)(eta_iij + eta_ijj - eta_i - eta_j)
BETA_12 = (9 / 4) * (R_112 + R_122 - R1 - R2)
BETA_13 = (9 / 4) * (R_113 + R_133 - R1 - R3)
BETA_23 = (9 / 4) * (R_223 + R_233 - R2 - R3)
# eq. 4.6: gamma_ij = (9/4)(3*eta_iij - 3*eta_ijj - eta_i + eta_j)
GAMMA_12 = (9 / 4) * (3 * R_112 - 3 * R_122 - R1 + R2)
GAMMA_13 = (9 / 4) * (3 * R_113 - 3 * R_133 - R1 + R3)
GAMMA_23 = (9 / 4) * (3 * R_223 - 3 * R_233 - R2 + R3)
# eq. 4.9: beta_123 = 27*eta_123 - (27/4)*sum(eta_iij,eta_ijj over all pairs)
#                     + (9/2)*(eta_1+eta_2+eta_3)
BETA_123 = (
    27 * R_123
    - (27 / 4) * (R_112 + R_122 + R_113 + R_133 + R_223 + R_233)
    + (9 / 2) * (R1 + R2 + R3)
)
 
print("\n=== Scheffe exact canonical general-cubic coefficients ===")
print(f"  beta_1={BETA_1:.6e}  beta_2={BETA_2:.6e}  beta_3={BETA_3:.6e}")
print(f"  beta_12={BETA_12:.6e}  beta_13={BETA_13:.6e}  beta_23={BETA_23:.6e}")
print(f"  gamma_12={GAMMA_12:.6e}  gamma_13={GAMMA_13:.6e}  gamma_23={GAMMA_23:.6e}")
print(f"  beta_123={BETA_123:.6e}")
 
 
def predict_response(z1, z2, z3):
    """Scheffe's canonical GENERAL CUBIC polynomial (eq. 3.3_3), evaluated
    directly from the exact coefficients above -- an exact interpolant
    at all 10 lattice points, extrapolated smoothly everywhere else on
    the simplex."""
    return (
        BETA_1 * z1 + BETA_2 * z2 + BETA_3 * z3
        + BETA_12 * z1 * z2 + BETA_13 * z1 * z3 + BETA_23 * z2 * z3
        + GAMMA_12 * z1 * z2 * (z1 - z2)
        + GAMMA_13 * z1 * z3 * (z1 - z3)
        + GAMMA_23 * z2 * z3 * (z2 - z3)
        + BETA_123 * z1 * z2 * z3
    )
 
 
# ---- Cheap (no-training) fine grid search of the fitted surface over
# the full simplex to find the predicted optimum. ----
N_GRID = 60
best_pred = None
best_z = None
grid_points = []
for i in range(N_GRID + 1):
    for j in range(N_GRID + 1 - i):
        k = N_GRID - i - j
        z1, z2, z3 = i / N_GRID, j / N_GRID, k / N_GRID
        pred = predict_response(z1, z2, z3)
        grid_points.append((z1, z2, z3, pred))
        if best_pred is None or pred < best_pred:
            best_pred, best_z = pred, (z1, z2, z3)
 
print(f"\nPredicted optimum on fitted surface: z={best_z}, "
      f"predicted combined_score={best_pred:.6e}")
 
# ---- One confirmatory training run at the predicted optimum. ----
opt_lam_eq, opt_lam_H, opt_lam_L = z_to_lambda(*best_z)
print(f"Confirmatory run at lambda=({opt_lam_eq:.4f}, {opt_lam_H:.4f}, "
      f"{opt_lam_L:.4f}) ...")
conf_final, conf_eq, conf_ham, conf_ang, conf_epochs = adaptive_epoch_train(
    FIXED_LR, opt_lam_eq, opt_lam_H, opt_lam_L, r_min, MAX_EPOCHS, ETA, IMPROVEMENT_TOL
)
conf_combined = (conf_eq / eq_ref) + (conf_ham / ham_ref) + (conf_ang / ang_ref)
print(f"Confirmatory result: combined_score={conf_combined:.6e} "
      f"(eq={conf_eq:.4e}, ham={conf_ham:.4e}, ang={conf_ang:.4e}, "
      f"epochs={conf_epochs}, predicted was {best_pred:.6e})")
 
if conf_eq < TARGET_EQ and conf_ham < TARGET_HAM and conf_ang < TARGET_ANG:
    print(f"   >> eq_loss_raw={conf_eq:.4e} < {TARGET_EQ:.1e}, "
          f"ham_loss_raw={conf_ham:.4e} < {TARGET_HAM:.1e}, and "
          f"ang_loss_raw={conf_ang:.4e} < {TARGET_ANG:.1e} -- targets met.")
else:
    print("   >> one or more raw residuals are still above target; consider "
          "raising MAX_EPOCHS, tightening IMPROVEMENT_TOL, or refitting a "
          "second-generation lattice centered on this confirmatory point.")
 
csv_path = os.path.join(OUTPUT_DIR, "confirmatory_result.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["lambda_eq", "lambda_H", "lambda_L", "final_loss",
                      "eq_loss_raw", "ham_loss_raw", "ang_loss_raw",
                      "combined_score", "predicted_combined_score", "epochs_used"])
    writer.writerow([opt_lam_eq, opt_lam_H, opt_lam_L, conf_final, conf_eq,
                      conf_ham, conf_ang, conf_combined, best_pred, conf_epochs])
print(f"Saved confirmatory result -> {csv_path}")
 
 
# ===============================================================
# Plot: response surface over the simplex (barycentric -> 2D triangle),
# design points, and the predicted/confirmed optimum.
# ===============================================================
 
def bary_to_xy(z1, z2, z3):
    # Equilateral-triangle mapping: z1 -> top vertex, z2 -> bottom-left,
    # z3 -> bottom-right.
    V1 = np.array([0.5, np.sqrt(3) / 2])
    V2 = np.array([0.0, 0.0])
    V3 = np.array([1.0, 0.0])
    p = z1 * V1 + z2 * V2 + z3 * V3
    return p[0], p[1]
 
 
gx = np.array([bary_to_xy(z1, z2, z3)[0] for z1, z2, z3, _ in grid_points])
gy = np.array([bary_to_xy(z1, z2, z3)[1] for z1, z2, z3, _ in grid_points])
gv = np.array([p for _, _, _, p in grid_points])
log_gv = np.log10(np.clip(gv, 1e-12, None))
 
fig, ax = plt.subplots(figsize=(8, 7))
cf = ax.tricontourf(gx, gy, log_gv, levels=20, cmap="viridis")
fig.colorbar(cf, ax=ax, label=r"$\log_{10}(\mathrm{predicted\ combined\_score})$")
 
for name, r in lattice_results.items():
    x, y = bary_to_xy(*r["z"])
    ax.scatter([x], [y], c="white", edgecolors="black", linewidths=1.5, s=90, zorder=5)
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=7)
 
ox, oy = bary_to_xy(*best_z)
ax.scatter([ox], [oy], marker="*", s=500, c="red", edgecolors="black",
           linewidths=1.2, zorder=6, label="Predicted optimum (confirmed)")
ax.annotate(
    f"$\\lambda_{{eq}}$={opt_lam_eq:.4f}\n$\\lambda_H$={opt_lam_H:.4f}\n"
    f"$\\lambda_L$={opt_lam_L:.4f}\ncombined={conf_combined:.3e}",
    xy=(ox, oy), xytext=(15, 15), textcoords="offset points", fontsize=9,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.9), zorder=7,
)
 
# Vertex labels for orientation.
for label, (vz1, vz2, vz3) in [("lambda_eq=1", (1, 0, 0)),
                                ("lambda_H=1", (0, 1, 0)),
                                ("lambda_L=1", (0, 0, 1))]:
    vx, vy = bary_to_xy(vz1, vz2, vz3)
    ax.annotate(label, (vx, vy), textcoords="offset points", xytext=(0, 10),
                fontsize=8, ha="center")
 
ax.set_title(f"Scheffe special-cubic response surface at fixed LR={FIXED_LR:.4e}\n"
             "(pseudocomponent simplex -- z-space)")
ax.axis("off")
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
fig.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "scheffe_response_surface.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Saved response-surface plot -> {fig_path}")
 
print("\n===== SUMMARY =====")
print(f"lr              = {FIXED_LR:.4e}")
print(f"lambda_eq       = {opt_lam_eq:.4f}")
print(f"lambda_H        = {opt_lam_H:.4f}")
print(f"lambda_L        = {opt_lam_L:.4f}")
print(f"combined_score  = {conf_combined:.6e}  (confirmatory, actual)")
print(f"predicted score = {best_pred:.6e}  (from Scheffe surface fit)")
print(f"final_loss      = {conf_final:.6e}  (weighted, diagnostic only)")
print(f"  (raw: eq={conf_eq:.4e}, ham={conf_ham:.4e}, ang={conf_ang:.4e})")
 