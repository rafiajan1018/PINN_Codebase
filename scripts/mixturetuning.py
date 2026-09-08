"""
tuning.py
=========

Two-part hyperparameter search for the hybrid PINN.

PART A -- LR range test:
    lambda fixed at (lambda_eq=1, lambda_H=0, lambda_L=0) (pure equation
    residual), sweep lr across a wide log-spaced grid, record final held-out
    loss for each. The largest lr before the curve blows back up is taken
    as FIXED_LR for Part B.

PART B -- lambda tuning at FIXED_LR:
    Coarse-to-fine search over (lambda_eq, lambda_H), with lambda_L =
    1 - lambda_eq - lambda_H:
        lambda_eq in [LAMBDA_EQ_MIN, 1.0]   <- hard floor, see note below
        lambda_H  in [0.0, 1.0]             <- full range; points where
                                                lambda_L < 0 are skipped
    Stage 0 is a coarse POINTS_PER_STAGE x POINTS_PER_STAGE grid over that
    full domain. Each subsequent stage re-centers a grid on the previous
    stage's best point with the window shrunk by ZOOM_FACTOR, still clipped
    to the lambda_eq floor. Stops on MAX_STAGES, a window below MIN_WINDOW,
    or stage-to-stage improvement below IMPROVEMENT_TOL.

Why LAMBDA_EQ_MIN: an earlier unconstrained version of this search walked
toward lambda_eq -> 0.03, i.e. "improved" mainly by turning off the
equation-residual term rather than fitting the physics better. The floor
keeps that corner out of reach, so any improvement found here reflects a
genuinely better balance between the three loss terms.

Every grid point also logs the three RAW, UNWEIGHTED residuals (eq_loss,
ham_loss, ang_loss) next to the weighted final_loss used for selection --
diagnostics only, not used to pick lambda.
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
# Fixed problem setup (identical to train_pinn_hybrid.py)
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
# Held-out evaluation loss -- returns weighted total AND the raw
# unweighted components (components are for diagnostics only)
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
# One (lambda triple, lr) training run, reduced epoch budget.
# Trains for the FULL tune_epochs (eval happens once, after the
# loop -- not per-epoch), returns all four values every time.
# ===============================================================
 
LBFGS_POLISH_STEPS = 3       # short L-BFGS polish after Adam, per candidate
LBFGS_POLISH_MAX_ITER = 30   # inner iters per step -- keeps this cheap x9 LRs
 
 
# ===============================================================
# One (lambda triple, lr) training run, reduced epoch budget.
# Trains for the FULL tune_epochs (eval happens once, after the
# loop -- not per-epoch), returns all four values every time.
# ===============================================================

def train_one_config(lr, lam_eq, lam_H, lam_L, tune_epochs, seed=0):
    torch.manual_seed(seed)  # identical init every single run

    model = PINN(init_state_torch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(tune_epochs):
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

    
    # -----------------------------------------------------------
    # Short L-BFGS polish, same idea as the second stage in
    # train_pinn_hybrid.py: deterministic (t, k) grid, strong-Wolfe
    # line search. Kept short (LBFGS_POLISH_STEPS x
    # LBFGS_POLISH_MAX_ITER) since this runs once per LR candidate.
    # If a step makes things worse (bad line search step / NaN),
    # roll back to the pre-step weights instead of keeping it --
    # a single bad L-BFGS step can otherwise wreck an LR candidate
    # that Adam had actually gotten to a reasonable place.
    # -----------------------------------------------------------
    lbfgs_t = torch.linspace(
        0.0, t_end, num_train_points, dtype=torch.float64, device=device
    ).reshape(-1, 1)
    lbfgs_t.requires_grad_(True)
    lbfgs_k = train_k  # same fixed, deterministic batch used for H0_train_batch
 
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=LBFGS_POLISH_MAX_ITER,
        history_size=10,
        line_search_fn="strong_wolfe",
    )
 
    def lbfgs_closure():
        optimizer_lbfgs.zero_grad(set_to_none=True)
        state = model(lbfgs_t, lbfgs_k)
        state_dt = grad_state(state, lbfgs_t)
 
        q1, q2 = state[:, :2], state[:, 2:4]
        p1, p2 = state[:, 4:6], state[:, 6:8]
        diff = q1 - q2
        rhs = torch.cat([p1, p2, -lbfgs_k * diff, lbfgs_k * diff], dim=1)
        eq_loss = ((state_dt - rhs) ** 2).mean()
 
        H = hamiltonian_torch(state, lbfgs_k)
        ham_loss = ((H - H0_train_batch) ** 2).mean()
        ang_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()
 
        loss = lam_eq * eq_loss + lam_H * ham_loss + lam_L * ang_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        return loss
 
    pre_lbfgs_loss = None
    for _ in range(LBFGS_POLISH_STEPS):
        pre_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        step_loss = optimizer_lbfgs.step(lbfgs_closure)
 
        if not torch.isfinite(step_loss):
            model.load_state_dict(pre_state)
            break
 
        if pre_lbfgs_loss is not None and step_loss.item() > pre_lbfgs_loss * 5:
            # diverged relative to before this step -- roll back and stop
            model.load_state_dict(pre_state)
            break
 
        pre_lbfgs_loss = step_loss.item()
 
    final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw = evaluate_loss(model, lam_eq, lam_H, lam_L, K_test)
    return final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw
    # final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw = evaluate_loss(model, lam_eq, lam_H, lam_L, K_test)
    # return final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw


# ===============================================================
# Single output directory for this whole run (both Part A and
# Part B write here -- no more duplicate run folders)
# ===============================================================

EXPERIMENT_NAME = "mixture_results"   # <- EDIT this to whatever describes this run
RUN_ID = f"{EXPERIMENT_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "tuning_results", RUN_ID)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output dir: {OUTPUT_DIR}")

TUNE_EPOCHS = 200  # shared per-config training budget for both Part A and B


# ===============================================================
# PART A -- LR range test at lambda_eq=1, lambda_H=0, lambda_L=0
# ===============================================================

lr_min, lr_max = 1e-9, 1e0
lr_grid = np.logspace(np.log10(lr_min), np.log10(lr_max), 9)

print(f"\n=== PART A: Discrete LR sweep test ({len(lr_grid)} lrs, "
      f"{TUNE_EPOCHS} epochs each) ===")

lr_test_results = []
for lr in lr_grid:
    final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw  = train_one_config(
        lr, 1.0, 0.0, 0.0, TUNE_EPOCHS, seed=0
    )
    lr_test_results.append({
        "lambda_eq": 1.0, "lambda_H": 0.0, "lambda_L": 0.0,
        "lr": lr, "final_loss": final_loss,
        "eq_loss_raw": eq_loss_raw, "ham_loss_raw": ham_loss_raw, "ang_loss_raw": ang_loss_raw,
    })
    print(f"lr={lr:.2e} -> final_loss={final_loss:.4e}")

lr_test_results.sort(key=lambda r: r["lr"])
lr_vals = np.array([r["lr"] for r in lr_test_results])
lr_losses = np.array([r["final_loss"] for r in lr_test_results])
best_idx = int(np.argmin(lr_losses))

csv_path = os.path.join(OUTPUT_DIR, "lr_range_test_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(lr_test_results[0].keys()))
    writer.writeheader()
    writer.writerows(lr_test_results)
print(f"Saved discrete LR sweep test results -> {csv_path}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(lr_vals, lr_losses, "o-", label="Measured")
ax.scatter(lr_vals[best_idx], lr_losses[best_idx], marker="*", s=200,
           c="red", zorder=5, label="Best measured")
ax.set_xlabel("Learning rate")
ax.set_ylabel("Final equation residual")
ax.set_title(r"LR range test at $\lambda_{eq}=1, \lambda_H=0, \lambda_L=0$")
ax.grid(True, which="both", ls="-", alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "discrete LR sweep_test.png"), dpi=150)
plt.close(fig)


# ===============================================================
# PART A -- LR tuning results grid
# ===============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.axis("off")

table_data = []

for i, (lr, loss) in enumerate(zip(lr_vals, lr_losses)):

    table_data.append([
        f"{lr:.4e}",
        f"{loss:.6e}"
    ])

table = ax.table(
    cellText=table_data,
    colLabels=["Learning Rate", "Final Equation Residual"],
    cellLoc="center",
    loc="center",
    colWidths=[0.35, 0.45]
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.8)

ax.set_title(
    r"LR Range Test at $\lambda_{eq}=1,\ \lambda_H=0,\ \lambda_L=0$"
    f"\n({TUNE_EPOCHS} epochs per learning rate)",
    fontsize=13,
    pad=20
)

# Highlight the best LR row
for col in range(2):
    cell = table.get_celld().get((best_idx + 1, col))
    if cell is not None:
        cell.set_text_props(weight="bold")

fig.tight_layout()

fig.savefig(
    os.path.join(OUTPUT_DIR, "lr_range_test_grid.png"),
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

FIXED_LR = float(lr_vals[best_idx])
print(f"Best measured LR = {FIXED_LR:.4e}")
print(f"Best measured residual = {lr_losses[best_idx]:.4e}")

# To override with a manually chosen value instead of the auto-picked one,
# just set FIXED_LR = <value> 

# Reference scales for normalizing eq_raw / ham_raw onto a
# comparable footing before they're combined into any ranking metric.
# Uses equal weights so the reference model isn't itself biased toward
# one term.
print("\n=== REFERENCE SCALES (for normalizing eq_raw / ham_raw / ang_raw) ===")
_, eq_ref, ham_ref, ang_ref = train_one_config(
    FIXED_LR, 1/3, 1/3, 1/3, TUNE_EPOCHS
)
print(f"eq_ref={eq_ref:.4e}  ham_ref={ham_ref:.4e}  ang_ref={ang_ref:.4e}\n")
# ===============================================================
# PART B -- lambda tuning at FIXED_LR
# ===============================================================
LAMBDA_EQ_MIN = 0.5         # hard floor -- lambda_eq never searched below this
MIN_LAMBDA_COMPONENT = 0.05  # hard floor for BOTH lambda_H and lambda_L --
                              # not just "nonzero": large enough that neither
                              # term can be trained as if it were switched off.
                              # (0.05 is a starting point -- raise it if we
                              # still see near-floor points behaving badly.)
POINTS_PER_STAGE = 4      # bumped from 3 so the (now wider) feasible region
                             # actually gets sampled in its interior
ZOOM_FACTOR = 3         # each zoom stage's window = previous window / this
MAX_STAGES = 3            # more, smaller steps to make up for less
                             # information per step (window shrink depends
                             # only on ZOOM_FACTOR^stages, not on grid
                             # density, so more stages recovers the same
                             # final resolution the old 5x5/4-stage 
MIN_WINDOW = 0.01           # stop zooming once a side's span drops below this
IMPROVEMENT_TOL = 0.02      # loosened from 1%: combined_score from only 4
                             # single-seed corner runs is noisier stage to
                             # stage than a 25-point grid's; 1% risked a false
                             # early stop right when 2x2 most needs 
TARGET_EQ = 1e-3            # stop once ALL THREE raw residuals drop below
TARGET_HAM = 1e-3           # their targets -- final_loss is no longer the
TARGET_ANG = 1e-3           # stopping criterion, since its scale moves with
                             # lambda. ang was previously left out of the
                             # stopping check even though combined_score (the
                             # metric the grid actually optimizes) already
                             # includes ang_ref -- without this, the search
                             # could report "converged" while angular
                             # momentum residual was still bad. Check the
                             # printed ang_ref against eq_ref/ham_ref above;
                             # if angular momentum sits at a very different
                             # raw scale than eq/ham, adjust this target to
                             # match rather than leaving it at 1e-3.
print(f"\n=== PART B: lambda tuning at FIXED_LR={FIXED_LR:.4e} "
      f"(lambda_eq >= {LAMBDA_EQ_MIN},lambda_H >= {MIN_LAMBDA_COMPONENT}, "
      f"lambda_L >= {MIN_LAMBDA_COMPONENT}) ===")

# NEW — run this once, before committing to a floor, to see whether
# lower lambda_eq is a genuine improvement or just a reweighting trick
print("\n=== FLOOR SENSITIVITY CHECK (raw residuals, not weighted total) ===")
for floor in [0.30, 0.40, 0.50, 0.60]:
    lh = 0.15
    ll = 1.0 - floor - lh
    if ll < MIN_LAMBDA_COMPONENT:
        continue
    final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw = train_one_config(
        FIXED_LR, floor, lh, ll, TUNE_EPOCHS
    )
    print(f"lambda_eq={floor:.2f}  lambda_H={lh:.2f}  lambda_L={ll:.2f}  "
          f"-> final_loss={final_loss:.4e}  "
          f"eq_raw={eq_loss_raw:.4e}  ham_raw={ham_loss_raw:.4e}  ang_raw={ang_loss_raw:.4e}")
print("=== END FLOOR SENSITIVITY CHECK ===\n")



def run_lambda_grid(lambda_eq_candidates, lambda_H_candidates, stage_name):
    results = []
    total = len(lambda_eq_candidates) * len(lambda_H_candidates)
    idx = 0
    for le in lambda_eq_candidates:
        for lh in lambda_H_candidates:
            idx += 1
            ll = 1.0 - le - lh
            # Every one of the three must clear MIN_LAMBDA_COMPONENT --
            # not just be non-negative. A point where any lambda is ~0
            # switches that whole loss term off, so it's rejected here,
            # the same way an invalid (lambda_L < 0) point already was.
            if (le < LAMBDA_EQ_MIN - 1e-9
                    or lh < MIN_LAMBDA_COMPONENT - 1e-9
                    or ll < MIN_LAMBDA_COMPONENT - 1e-9):
                continue
            final_loss, eq_loss_raw, ham_loss_raw, ang_loss_raw  = train_one_config(
                FIXED_LR, le, lh, ll, TUNE_EPOCHS
            )
            # combined_score is the ranking metric: raw eq + ham + ang
            # residuals, each normalized by its reference scale (eq_ref,
            # ham_ref, ang_ref) so no single term dominates just because
            # its raw units happen to be larger. All three are included --
            # none is excluded from the ranking.
            combined_score = (eq_loss_raw / eq_ref) + (ham_loss_raw / ham_ref) + (ang_loss_raw / ang_ref)
            results.append({
                "stage": stage_name, "lambda_eq": le, "lambda_H": lh,
                "lambda_L": ll, "lr": FIXED_LR, "final_loss": final_loss,
                "eq_loss_raw": eq_loss_raw, "ham_loss_raw": ham_loss_raw,
                "ang_loss_raw": ang_loss_raw, "combined_score": combined_score,
            })
            print(f"[{stage_name} {idx}/{total}] "
                  f"eq={le:.4f} H={lh:.4f} L={ll:.4f} "
                  f"-> combined_score(eq+ham+ang)={combined_score:.6e} "
                  f"(final_loss={final_loss:.6e})")
    if not results:
        raise RuntimeError(
            f"[{stage_name}] no valid (lambda_eq, lambda_H) pairs -- "
            f"check LAMBDA_EQ_MIN against the candidate ranges."
        )

    best = min(results, key=lambda r: r["combined_score"])
    best_final_loss_stage = min(results, key=lambda r: r["final_loss"])
    on_eq_edge = (
        abs(best["lambda_eq"] - min(lambda_eq_candidates)) < 1e-9
        or abs(best["lambda_eq"] - max(lambda_eq_candidates)) < 1e-9
    )
    on_H_edge = (
        abs(best["lambda_H"] - min(lambda_H_candidates)) < 1e-9
        or abs(best["lambda_H"] - max(lambda_H_candidates)) < 1e-9
    )
    on_edge = on_eq_edge or on_H_edge
    if on_edge:
        print(f"   !! [{stage_name}] best point is on the grid boundary "
              f"(eq_edge={on_eq_edge}, H_edge={on_H_edge}) -- interpret "
              f"the next zoom with that in mind.")

    csv_path = os.path.join(OUTPUT_DIR, f"lambda_grid_{stage_name}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved [{stage_name}] results -> {csv_path}")

    # plotting moved to the driver -- called once at the very end,
    # using data accumulated across ALL stages, not per-stage here
    return results, best, on_edge, best_final_loss_stage


def plot_stage(results, eq_candidates, H_candidates, best, stage_name):
    fig, ax = plt.subplots(figsize=(8, 7))
    eqs = np.array([r["lambda_eq"] for r in results])
    hs = np.array([r["lambda_H"] for r in results])
    scores = np.array([r["combined_score"] for r in results])
    log_scores = np.log10(np.clip(scores, 1e-12, None))

    if len(results) >= 4:
        try:
            cf = ax.tricontourf(eqs, hs, log_scores, levels=20, cmap="viridis")
            fig.colorbar(cf, ax=ax, label=r"$\log_{10}(\mathrm{eq\_raw}+\mathrm{ham\_raw}+\mathrm{ang\_raw})$")
        except Exception:
            pass

    # Always show the FULL simplex domain, not just this stage's narrow
    # search window, so we can always see where 0.5 and the current
    # zoom box sit relative to the whole [0,1] x [0,1] space.
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    # Reference lines: the simplex boundary (lambda_eq + lambda_H = 1,
    # i.e. lambda_L = 0) and the hard lambda_eq floor.
    boundary_x = np.linspace(0.0, 1.0, 200)
    ax.plot(boundary_x, 1.0 - boundary_x, "--", color="gray", linewidth=1.2,
             label=r"$\lambda_L=0$ boundary", zorder=3)
    ax.axvline(LAMBDA_EQ_MIN, color="crimson", linestyle=":", linewidth=1.5,
               label=fr"$\lambda_{{eq}}$ floor = {LAMBDA_EQ_MIN}", zorder=3)

    # Dashed box showing exactly which sub-region THIS stage searched,
    # drawn against the full-domain background above.
    eq_lo_s, eq_hi_s = min(eq_candidates), max(eq_candidates)
    H_lo_s, H_hi_s = min(H_candidates), max(H_candidates)
    ax.add_patch(plt.Rectangle(
        (eq_lo_s, H_lo_s), eq_hi_s - eq_lo_s, H_hi_s - H_lo_s,
        fill=False, edgecolor="black", linewidth=1.5, linestyle="-",
        zorder=4, label=f"{stage_name} search window"
    ))

    # Grid points actually trained this stage -- larger, high-contrast.
    ax.scatter(eqs, hs, c="white", edgecolors="black", linewidths=1.5,
               s=90, zorder=5)

    # The minimum: big, unmistakable, with its exact values labeled.
    ax.scatter([best["lambda_eq"]], [best["lambda_H"]], marker="*",
               s=600, c="red", edgecolors="black", linewidths=1.2,
               zorder=6, label="Grid minimum")
    ax.annotate(
        f"$\\lambda_{{eq}}$={best['lambda_eq']:.4f}\n"
        f"$\\lambda_H$={best['lambda_H']:.4f}\n"
        f"$\\lambda_L$={best['lambda_L']:.4f}\n"
        f"eq+ham+ang={best['combined_score']:.3e}\n"
        f"(eq={best['eq_loss_raw']:.2e}, ham={best['ham_loss_raw']:.2e}, ang={best['ang_loss_raw']:.2e})",
        xy=(best["lambda_eq"], best["lambda_H"]),
        xytext=(15, 15), textcoords="offset points",
        fontsize=9, color="black", zorder=7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.9),
    )

    ax.set_xlabel(r"$\lambda_{eq}$")
    ax.set_ylabel(r"$\lambda_H$")
    ax.set_title(f"Lambda loss surface [{stage_name}] at fixed LR={FIXED_LR:.4e}")
    ax.grid(True, which="both", ls="-", alpha=0.5,  zorder=0)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, f"lambda_surface_{stage_name}.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved [{stage_name}] contour -> {fig_path}")

    #  add this inside plot_stage, right after the existing
    # full-domain figure is saved (after plt.close(fig) for the overview plot)

    fig_zoom, ax_zoom = plt.subplots(figsize=(7, 6))
    eq_lo_s, eq_hi_s = min(eq_candidates), max(eq_candidates)
    H_lo_s, H_hi_s = min(H_candidates), max(H_candidates)

    if len(results) >= 4:
        try:
            cf_zoom = ax_zoom.tricontourf(eqs, hs, log_scores, levels=14, cmap="viridis")
            fig_zoom.colorbar(cf_zoom, ax=ax_zoom, label=r"$\log_{10}(\mathrm{eq\_raw}+\mathrm{ham\_raw}+\mathrm{ang\_raw})$")
        except Exception:
            pass

    ax_zoom.scatter(eqs, hs, c="white", edgecolors="black", linewidths=1.2, s=140, zorder=5)
    for r in results:
        ax_zoom.annotate(f"{r['combined_score']:.3f}", (r["lambda_eq"], r["lambda_H"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=6, zorder=6)
    ax_zoom.scatter([best["lambda_eq"]], [best["lambda_H"]], marker="*", s=400,
                    c="red", edgecolors="black", linewidths=1.0, zorder=7)

    #fixed pad -- constant margin regardless of how wide this window is
    ZOOM_PLOT_PAD = 0.02   # in lambda units; adjust to taste
    ax_zoom.set_xlim(eq_lo_s - ZOOM_PLOT_PAD, eq_hi_s + ZOOM_PLOT_PAD)
    ax_zoom.set_ylim(H_lo_s - ZOOM_PLOT_PAD, H_hi_s + ZOOM_PLOT_PAD)
    ax_zoom.set_xlabel(r"$\lambda_{eq}$")
    ax_zoom.set_ylabel(r"$\lambda_H$")
    ax_zoom.set_title(f"[{stage_name}] zoomed view of this stage's window")
    ax_zoom.grid(True, which="both", ls="-", alpha=0.5,  zorder=0)
    fig_zoom.tight_layout()
    fig_zoom.savefig(os.path.join(OUTPUT_DIR, f"lambda_surface_{stage_name}_zoomed.png"), dpi=150)
    plt.close(fig_zoom)
    print(f"Saved [{stage_name}] zoomed-in contour -> lambda_surface_{stage_name}_zoomed.png")
# ===============================================================
# Coarse-to-fine driver
# ===============================================================

# Initial window, already respecting the margin on every side:
#   lambda_eq in [LAMBDA_EQ_MIN, 1 - MIN_LAMBDA_COMPONENT]  (leaves room
#       for lambda_H + lambda_L to be at least MIN_LAMBDA_COMPONENT combined)
#   lambda_H  in [MIN_LAMBDA_COMPONENT, 1 - LAMBDA_EQ_MIN - MIN_LAMBDA_COMPONENT]
#       (upper bound = the most lambda_H can be while lambda_eq is at its
#       floor and lambda_L still clears the margin)
eq_lo, eq_hi = LAMBDA_EQ_MIN, 1.0 - 2 * MIN_LAMBDA_COMPONENT
H_lo, H_hi =  MIN_LAMBDA_COMPONENT, 1.0 - LAMBDA_EQ_MIN - MIN_LAMBDA_COMPONENT

stage_history = []
prev_best_score = None

# Track minimum final loss across ALL lambda-search stages
best_final_loss = float("inf")
best_final_loss_config = None
all_results = []          # accumulates every trained point across ALL stages
final_eq_candidates = None
final_H_candidates = None
final_stage_name = None
t_start = time.time()


for stage_idx in range(MAX_STAGES):
    stage_name = "coarse" if stage_idx == 0 else f"zoom{stage_idx}"
    eq_candidates = list(np.linspace(eq_lo, eq_hi, POINTS_PER_STAGE))
    H_candidates = list(np.linspace(H_lo, H_hi, POINTS_PER_STAGE))
 
    results, best, on_edge, best_final_loss_stage = run_lambda_grid(eq_candidates, H_candidates, stage_name)

    all_results.extend(results)   # keep old data AND this stage's new data together
    final_eq_candidates = eq_candidates
    final_H_candidates = H_candidates
    final_stage_name = stage_name

    if best_final_loss_stage["final_loss"] < best_final_loss:
        best_final_loss = best_final_loss_stage["final_loss"]
        best_final_loss_config = best_final_loss_stage.copy()
        best_final_loss_config["stage"] = stage_name

    stage_history.append((stage_name, best))

    if (best["eq_loss_raw"] < TARGET_EQ and best["ham_loss_raw"] < TARGET_HAM
        and best["ang_loss_raw"] < TARGET_ANG):
        print(f"   >> eq_loss_raw={best['eq_loss_raw']:.4e} < {TARGET_EQ:.1e}, "
            f"ham_loss_raw={best['ham_loss_raw']:.4e} < {TARGET_HAM:.1e}, and "
            f"ang_loss_raw={best['ang_loss_raw']:.4e} < {TARGET_ANG:.1e}, stopping.\n")
        break
 
    if prev_best_score is not None:
        improvement = (prev_best_score - best["combined_score"]) / prev_best_score
        print(f"   >> stage improvement over previous (eq+ham+ang): {improvement*100:.2f}%")
        if improvement < IMPROVEMENT_TOL:
            print(f"   >> improvement below {IMPROVEMENT_TOL*100:.1f}% tolerance, stopping.\n")
            break
    prev_best_score = best["combined_score"]
 
    if stage_idx == MAX_STAGES - 1:
        print("   >> reached MAX_STAGES, stopping.\n")
        break
 
    eq_span = (eq_hi - eq_lo) / ZOOM_FACTOR
    H_span = (H_hi - H_lo) / ZOOM_FACTOR
    if eq_span < MIN_WINDOW and H_span < MIN_WINDOW:
        print(f"   >> zoom window below MIN_WINDOW={MIN_WINDOW}, stopping.\n")
        break
 
    eq_lo = max(LAMBDA_EQ_MIN, best["lambda_eq"] - eq_span / 2)
    eq_hi = min(1.0 - 2 * MIN_LAMBDA_COMPONENT,best["lambda_eq"] + eq_span / 2)
    H_lo = max(MIN_LAMBDA_COMPONENT, best["lambda_H"] - H_span / 2)
    H_hi = min(1.0 - eq_lo - MIN_LAMBDA_COMPONENT, best["lambda_H"] + H_span / 2)
    print()
 
elapsed = time.time() - t_start
print(f"Total time: {elapsed/60:.1f} min\n")
 
# NEW — insert this right after:  elapsed = time.time() - t_start
#                                  print(f"Total time: {elapsed/60:.1f} min\n")
overall_best_stage, overall_best = min(stage_history, key=lambda s: s[1]["combined_score"])

# Plot ONCE: all points ever trained (coarse + every zoom stage combined),
# with the search-window rectangle drawn at the FINAL (most-zoomed) window,
# and the overall best point across every stage marked as the minimum.
plot_stage(all_results, final_eq_candidates, final_H_candidates,
           overall_best, f"final_{final_stage_name}")

print("===== OVERALL BEST ACROSS ALL STAGES =====")
print(f"stage           = {overall_best_stage}")
print(f"lambda_eq       = {overall_best['lambda_eq']:.4f}")
print(f"lambda_H        = {overall_best['lambda_H']:.4f}")
print(f"lambda_L        = {overall_best['lambda_L']:.4f}")
print(f"lr              = {FIXED_LR:.4e}")
print(f"combined_score  = {overall_best['combined_score']:.6e}  (eq_raw + ham_raw + ang_raw, normalized)")
print(f"final_loss      = {overall_best['final_loss']:.6e}  (weighted, diagnostic only)")
print(f"  (raw: eq={overall_best['eq_loss_raw']:.4e}, "
      f"ham={overall_best['ham_loss_raw']:.4e}, "
      f"ang={overall_best['ang_loss_raw']:.4e})")
print("\nStage-by-stage progression:")
for name, b in stage_history:
    print(f"  [{name}] lambda_eq={b['lambda_eq']:.4f} lambda_H={b['lambda_H']:.4f} "
          f"lambda_L={b['lambda_L']:.4f} combined_score={b['combined_score']:.6e} "
          f"(final_loss={b['final_loss']:.6e})")
print("\n===== MINIMUM FINAL LOSS ACROSS ALL STAGES =====")
print(f"stage           = {best_final_loss_config['stage']}")
print(f"lambda_eq       = {best_final_loss_config['lambda_eq']:.4f}")
print(f"lambda_H        = {best_final_loss_config['lambda_H']:.4f}")
print(f"lambda_L        = {best_final_loss_config['lambda_L']:.4f}")
print(f"lr              = {FIXED_LR:.4e}")
print(f"final_loss      = {best_final_loss_config['final_loss']:.6e}")
print(f"combined_score  = {best_final_loss_config['combined_score']:.6e}")
print(f"  (raw: eq={best_final_loss_config['eq_loss_raw']:.4e}, "
      f"ham={best_final_loss_config['ham_loss_raw']:.4e}, "
      f"ang={best_final_loss_config['ang_loss_raw']:.4e})")