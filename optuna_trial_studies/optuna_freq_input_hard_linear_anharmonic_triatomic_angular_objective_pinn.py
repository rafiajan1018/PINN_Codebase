"""
Optuna study for the planar anharmonic triatomic chain with the radial bond
potential and SCALAR equilibrium length r0 (Eqs. (22)-(23)):

    V(dq; k) = (k/2) s^2 + (alpha/3) s^3 + (beta/4) s^4,   s = ||dq|| - r0

All physical parameters (m, M, r0, alpha, beta) come from
src/triatomic_mechanics.py. The PINN follows the training script:

  * HARD linear-momentum constraint: the network predicts
    (q1, q2, q3, p1, p2) and returns p3 = P0 - p1 - p2 (Eq. (28)), so
    total linear momentum is exact by construction and has no loss term.
  * FREQUENCY AS INPUT: the network input is
    Phi(t, k) = (t, k, sin(w1 t), cos(w1 t), sin(w2 t), cos(w2 t)) with
    the linearized normal-mode frequencies w1 = sqrt(k/m) and
    w2 = sqrt(k (1 + 2m/M) / m) (Eqs. (25)-(27)).
  * f(t) = 1 - exp(-t) envelope enforcing the initial condition (fixed).
  * Time grid and k distribution are copied from the training script:
      - Adam collocation times: t ~ U(0, t_end), resampled every step
      - L-BFGS / eval grids: torch.linspace(0, t_end, N), t_end = 10
        (eval N = 500, L-BFGS N = num_train_points)
      - K_ALL = sort(uniform(1, 10, 500)) from default_rng(42), then
        the same 70/30 permutation split (350 train / 150 test)
      - train k's: drawn from K_train with replacement; L-BFGS k's:
        K_train tiled to num_train_points

Loss -- weighted training, UNWEIGHTED objective:
  training loss  = lambda_eq*eq_loss + lambda_H*ham_loss
                   [+ lambda_L*angular_loss  only if USE_ANGULAR_LOSS]
                   (lambda_* = w_* / sum of the w_ in use, each w_ in
                   [0.05, 1.0])
  Optuna objective (pruning signal + returned value, evaluate_test)
                 = eq_loss + ham_loss [+ angular_loss]  (plain sum,
                   averaged over every k in K_test)

Angular momentum: each bond force is parallel to its bond vector, so the
exact solution conserves L. USE_ANGULAR_LOSS = True adds (L - L0)^2 to the
training loss and to the Optuna objective, and searches w_L.

Search space:
  lr [1e-9, 1] log | w_eq, w_H, w_L [0.05, 1] (w_L only if USE_ANGULAR_LOSS)
  activation {gelu, swish, tanh} | hidden_dim {64, 128, 256}
  n_hidden_layers [1, 4] | grad_clip [0.1, 5] log
  num_train_points {100, 500, 1000} | lbfgs_steps [0, 150]
  lbfgs_history_size [20, 100]

L-BFGS stage mirrors the training script: it starts from the best Adam
checkpoint, and if the test loss after an L-BFGS step exceeds 5x the best
seen so far, the model is rolled back to the best L-BFGS state and the
optimizer is rebuilt.

Reproducibility: the sampler is seeded, and every trial draws its own
RNG/torch seed from (RANDOM_SEED + trial.number). Use a fresh .db for a
fresh study; load_if_exists=True otherwise continues whatever is on disk.

Run:
    python optuna_freq_input_hard_linear_anharmonic_triatomic_angular_objective_pinn.py --n-trials 100

Requires: optuna, plotly, pandas  (kaleido optional, for PNG export)
Place next to the training script so `src.*` imports resolve.
"""

import argparse
import os
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Must be set before CUDA initializes; reduces allocator fragmentation
# across trials with different hidden_dim / num_train_points.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.tri_mech_scalar_r0 import (
    hamiltonian_torch,
    angular_momentum_torch,
    grad_state,
    rhs_torch,
    normal_mode_frequencies_torch,
    M_OUTER,
    M_CENTER,
    R0,
    ALPHA,
    BETA,
)

torch.set_default_dtype(torch.float64)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================================================================
# Paths / study identity
# ===================================================================
OUTPUT_DIR = Path("optuna_results_new")
OUTPUT_DIR.mkdir(exist_ok=True)

# One name drives the .db, the study name, and every output file.
# New name: the potential changed, so trials from earlier studies must not be reused.
BASE_NAME = "optuna_freq_input_hard_linear_anharmonic_triatomic_scalar_r0_pinn_v3"
DB_PATH = OUTPUT_DIR / f"{BASE_NAME}.db"
STUDY_NAME = BASE_NAME
STORAGE_URL = f"sqlite:///{DB_PATH}"

# ===================================================================
# Fixed problem setup -- copied from the training script
# ===================================================================
# State ordering (12 components, d = 2):
# [q1x, q1y, q2x, q2y, q3x, q3y, p1x, p1y, p2x, p2y, p3x, p3y]
# MUST be identical to the initial state in the training script.
init_q1 = np.array([0.0, 0.0], dtype=np.float64)
init_q2 = np.array([1.0, 0.0], dtype=np.float64)
init_q3 = np.array([2.0, 0.0], dtype=np.float64)
init_p1 = np.array([0.3, 0.2], dtype=np.float64)
init_p2 = np.array([-0.1, 0.4], dtype=np.float64)
init_p3 = np.array([-0.2, -0.6], dtype=np.float64)
y0 = np.concatenate([init_q1, init_q2, init_q3, init_p1, init_p2, init_p3]).astype(np.float64)

# L is conserved by the radial bond potential; set to False to drop this term.
USE_ANGULAR_LOSS = True

t_end = 10.0
TRAIN_RATIO = 0.70
RANDOM_SEED = 42

# K distribution: exactly the training script's construction (same
# generator, same call order), so K_train / K_test are identical.
_split_rng = np.random.default_rng(RANDOM_SEED)
K_ALL = np.sort(_split_rng.uniform(1.0, 10.0, size=500))
_perm = _split_rng.permutation(len(K_ALL))
_n_train = int(TRAIN_RATIO * len(K_ALL))
K_train = K_ALL[_perm[:_n_train]]
K_test = K_ALL[_perm[_n_train:]]

init_state_torch = torch.tensor(y0.reshape(1, -1), dtype=torch.float64, device=device)
# Angular-momentum reference, used only when USE_ANGULAR_LOSS is True.
# (Linear momentum's reference lives inside the model as the
# hard-constraint buffer.)
L0 = angular_momentum_torch(init_state_torch).detach()

NUM_EVAL_POINTS = 500        # same as the training script's num_eval_points
LBFGS_MAX_ITER = 300         # same as the training script
SEARCH_EPOCHS = 1500         # reduced Adam budget for the search; retrain the winner in full
DIVERGENCE_FACTOR = 5.0      # L-BFGS rollback threshold, same as the training script
ACTIVATIONS = ["gelu", "swish", "tanh"]


# ===================================================================
# Model -- identical to the training script's PINN
# ===================================================================
class PINN(nn.Module):
    def __init__(self, init_state, activation="gelu", hidden_dim=128,
                 n_hidden_layers=2):
        super().__init__()
        self.register_buffer("init_state", init_state)

        # Hard linear-momentum constraint: P(t) = P0 for every t, k.
        P0 = init_state[:, 6:8] + init_state[:, 8:10] + init_state[:, 10:12]
        self.register_buffer("P0", P0)


        if activation == "gelu":
            make_act = lambda: nn.GELU()
        elif activation == "swish":
            make_act = lambda: nn.SiLU()
        elif activation == "tanh":
            make_act = lambda: nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        layers = [nn.Linear(6, hidden_dim), make_act()]      # Phi(t, k) in R^6
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), make_act()]
        layers.append(nn.Linear(hidden_dim, 10))             # q1,q2,q3,p1,p2; p3 is derived
        self.net = nn.Sequential(*layers)

    def forward(self, t, k):
        f_t = 1.0 - torch.exp(-t)
        if not torch.is_tensor(k):
            k = torch.full_like(t, float(k))
        k = k.reshape(-1, 1)
        # Frequency as input: linearized normal-mode frequencies, Eqs. (25)-(26).
        omega1, omega2 = normal_mode_frequencies_torch(k, m=M_OUTER, M=M_CENTER)
        network_input = torch.cat(
            [
                t,
                k,
                torch.sin(omega1 * t),
                torch.cos(omega1 * t),
                torch.sin(omega2 * t),
                torch.cos(omega2 * t),
            ],
            dim=1,
        )                                                    # Phi(t, k), Eq. (27)
        raw = self.net(network_input)                        # (N, 10)
        state10 = self.init_state[:, :10] + f_t * raw        # IC satisfied exactly
        p1 = state10[:, 6:8]
        p2 = state10[:, 8:10]
        p3 = self.P0 - p1 - p2                               # hard constraint, Eq. (28)
        return torch.cat([state10, p3], dim=1)               # (N, 12)


# ===================================================================
# Losses
# ===================================================================
def compute_losses(model, t, k, H0_ref):
    """eq, Hamiltonian and (optionally) angular-momentum residuals for a
    batch of (t, k). Linear momentum has no term: it's exact by
    construction. The angular term is zero unless USE_ANGULAR_LOSS."""
    state = model(t, k)
    state_dt = grad_state(state, t)

    rhs = rhs_torch(state, k)
    eq_loss = ((state_dt - rhs) ** 2).mean()

    H = hamiltonian_torch(state, k)
    ham_loss = ((H - H0_ref) ** 2).mean()

    if USE_ANGULAR_LOSS:
        angular_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()
    else:
        angular_loss = torch.zeros((), dtype=state.dtype, device=state.device)
    return eq_loss, ham_loss, angular_loss


def evaluate_test(model):
    """UNWEIGHTED objective: eq + ham (+ angular if enabled), averaged over every k in
    K_test on the fixed linspace(0, t_end, 500) grid.

    Each k's losses are pulled to Python floats immediately so only one
    autograd graph is alive at a time (holding all 150 at once is what
    caused CUDA OOM in the earlier parametric study)."""
    test_t = torch.linspace(0.0, t_end, NUM_EVAL_POINTS,
                            dtype=torch.float64, device=device).reshape(-1, 1)
    eq_sum = ham_sum = ang_sum = 0.0

    for k_val in K_test:
        k_tensor = torch.full((NUM_EVAL_POINTS, 1), float(k_val),
                              dtype=torch.float64, device=device)
        t_grad = test_t.detach().clone().requires_grad_(True)
        H0_eval = hamiltonian_torch(init_state_torch.repeat(NUM_EVAL_POINTS, 1), k_tensor)

        eq_loss, ham_loss, angular_loss = compute_losses(model, t_grad, k_tensor, H0_eval)
        eq_sum += eq_loss.item()
        ham_sum += ham_loss.item()
        ang_sum += angular_loss.item()

    n = len(K_test)
    return (eq_sum + ham_sum + ang_sum) / n


# ===================================================================
# Optuna objective
# ===================================================================
def objective(trial: optuna.Trial) -> float:
    # Per-trial seeds: independent of how many trials ran before.
    seed = RANDOM_SEED + trial.number
    torch.manual_seed(seed)
    trial_rng = np.random.default_rng(seed)

    # ---- Primary hyperparameters ----
    lr = trial.suggest_float("lr", 1e-9, 1e0, log=True)

    # WEIGHTED training loss; the objective itself is the plain sum.
    w_eq = trial.suggest_float("w_eq", 0.05, 1.0)
    w_H = trial.suggest_float("w_H", 0.05, 1.0)
    if USE_ANGULAR_LOSS:
        w_L = trial.suggest_float("w_L", 0.05, 1.0)
    else:
        w_L = 0.0
    w_sum = w_eq + w_H + w_L
    lambda_eq, lambda_H, lambda_L = w_eq / w_sum, w_H / w_sum, w_L / w_sum

    activation = trial.suggest_categorical("activation", ACTIVATIONS)

    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
    n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 4)
    grad_clip_max_norm = trial.suggest_float("grad_clip", 0.1, 5.0, log=True)
    num_train_points = trial.suggest_categorical("num_train_points", [100, 500, 1000])

    # ---- Secondary hyperparameters ----
    lbfgs_steps = trial.suggest_int("lbfgs_steps", 0, 150)
    lbfgs_history_size = trial.suggest_int("lbfgs_history_size", 20, 100)

    model = PINN(init_state_torch, activation=activation, hidden_dim=hidden_dim,
                 n_hidden_layers=n_hidden_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Fixed training k's for this trial: drawn from K_train with
    # replacement, once, like the training script.
    train_k_np = trial_rng.choice(K_train, size=num_train_points, replace=True)
    train_k = torch.tensor(train_k_np, dtype=torch.float64, device=device).reshape(-1, 1)
    H0_train_batch = hamiltonian_torch(init_state_torch.repeat(num_train_points, 1), train_k).detach()

    best_test_loss = float("inf")
    best_state = None
    best_lbfgs_state = None

    try:
        # ---- Stage 1: Adam, fresh t ~ U(0, t_end) every step ----
        for step in range(SEARCH_EPOCHS):
            train_t = torch.rand(num_train_points, 1, dtype=torch.float64, device=device) * t_end
            train_t.requires_grad_(True)

            eq_loss, ham_loss, angular_loss = compute_losses(model, train_t, train_k, H0_train_batch)
            train_loss = lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss

            optimizer.zero_grad(set_to_none=True)
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
            optimizer.step()

            if step % 50 == 0 or step == SEARCH_EPOCHS - 1:
                test_loss = evaluate_test(model)
                if test_loss < best_test_loss:
                    best_test_loss = test_loss
                    best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}

                trial.report(test_loss, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        # ---- Stage 2: L-BFGS from the best Adam checkpoint ----
        # As in the training script, the best checkpoint is restored first,
        # also when lbfgs_steps = 0.
        if best_state is not None:
            model.load_state_dict(best_state)

        if lbfgs_steps > 0 and best_state is not None:
            # Fixed grid and fixed (tiled) k's: L-BFGS needs a
            # deterministic objective.
            lbfgs_t = torch.linspace(0.0, t_end, num_train_points,
                                     dtype=torch.float64, device=device).reshape(-1, 1)
            lbfgs_t.requires_grad_(True)
            lbfgs_k_np = np.tile(K_train, int(np.ceil(num_train_points / len(K_train))))[:num_train_points]
            lbfgs_k = torch.tensor(lbfgs_k_np, dtype=torch.float64, device=device).reshape(-1, 1)
            H0_lbfgs = hamiltonian_torch(init_state_torch.repeat(num_train_points, 1), lbfgs_k).detach()

            def make_lbfgs():
                return torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=LBFGS_MAX_ITER,
                    history_size=lbfgs_history_size, line_search_fn="strong_wolfe",
                )

            optimizer_lbfgs = make_lbfgs()

            def lbfgs_closure():
                optimizer_lbfgs.zero_grad(set_to_none=True)
                eq_loss, ham_loss, angular_loss = compute_losses(model, lbfgs_t, lbfgs_k, H0_lbfgs)
                loss = lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
                return loss

            best_lbfgs_test = float("inf")
            for _ in range(lbfgs_steps):
                optimizer_lbfgs.step(lbfgs_closure)
                test_loss = evaluate_test(model)

                # Same divergence guard as the training script.
                if best_lbfgs_test != float("inf") and test_loss > best_lbfgs_test * DIVERGENCE_FACTOR:
                    model.load_state_dict(best_lbfgs_state)
                    optimizer_lbfgs = make_lbfgs()
                    continue

                if test_loss < best_lbfgs_test:
                    best_lbfgs_test = test_loss
                    best_lbfgs_state = {n: v.detach().clone() for n, v in model.state_dict().items()}

        # Objective: unweighted test residual of the model as it ends up.
        return evaluate_test(model)
    finally:
        del model, optimizer, best_state, best_lbfgs_state
        if device == "cuda":
            torch.cuda.empty_cache()


# ===================================================================
# Result plots
# ===================================================================
def save_plots(study: optuna.Study, out_dir: Path):
    try:
        import optuna.visualization as vis
    except ImportError:
        print("plotly not installed -- skipping plots (`pip install plotly`).")
        return

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    figs = {
        "optimization_history": vis.plot_optimization_history(study),
        "param_importances": vis.plot_param_importances(study),
        "parallel_coordinate": vis.plot_parallel_coordinate(study),
        "slice": vis.plot_slice(study),
        "activation_comparison": vis.plot_slice(study, params=["activation", "lr", "hidden_dim"]),
    }

    for name, fig in figs.items():
        html_path = plot_dir / f"{BASE_NAME}_{name}.html"
        fig.write_html(str(html_path))
        print(f"Saved {html_path}")
        try:  # PNG export needs kaleido; optional
            fig.write_image(str(plot_dir / f"{BASE_NAME}_{name}.png"), scale=2)
        except Exception:
            pass


# ===================================================================
# Result table
# ===================================================================
def save_and_print_table(study: optuna.Study, out_dir: Path, top_n: int = 15):
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "duration"))
    csv_path = out_dir / f"{BASE_NAME}_all_trials.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved full trial table -> {csv_path}")

    completed = df[df["state"] == "COMPLETE"].sort_values("value", ascending=True)
    top = completed.head(top_n)

    display_cols = [c for c in top.columns if c == "number" or c == "value" or c.startswith("params_")]
    top_display = top[display_cols].rename(columns=lambda c: c.replace("params_", ""))

    print(f"\n===== Top {min(top_n, len(top))} trials (unweighted: eq + Hamiltonian"
          f"{' + angular' if USE_ANGULAR_LOSS else ''}) =====")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(top_display.to_string(index=False))

    top_display.to_csv(out_dir / f"{BASE_NAME}_top_trials.csv", index=False)


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=100)
    args = parser.parse_args()

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE_URL,
        load_if_exists=True,
        direction="minimize",
        sampler=TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_warmup_steps=5, n_startup_trials=5),
    )

    # Record the physical setup in the .db alongside the trials.
    for name, value in {"m": M_OUTER, "M": M_CENTER, "r0": R0,
                        "alpha": ALPHA, "beta": BETA}.items():
        study.set_user_attr(name, float(value))

    study.optimize(objective, n_trials=args.n_trials)

    pruned = [t for t in study.trials if t.state == TrialState.PRUNED]
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    print(f"\nTotal trials so far: {len(study.trials)} | pruned: {len(pruned)} | complete: {len(complete)}")
    print("Best value:", study.best_value)
    print("Best params:", study.best_params)

    # Normalized weights, ready to copy into the training script.
    best = study.best_params
    w = [best["w_eq"], best["w_H"], best.get("w_L", 0.0)]
    print("lambda_eq = {:.4f}\nlambda_H  = {:.4f}\nlambda_L  = {:.4f}".format(
        *(v / sum(w) for v in w)))
    print(f"\nStudy DB saved at: {DB_PATH.resolve()}")
    print("  (re-open later with: optuna.load_study(study_name="
          f"'{STUDY_NAME}', storage='{STORAGE_URL}'))")

    save_plots(study, OUTPUT_DIR)
    save_and_print_table(study, OUTPUT_DIR)


if __name__ == "__main__":
    main()