"""
Optuna study for the parametric PINN with a HARD linear-momentum
constraint and a SOFT-PENALIZED angular-momentum regularizer.

What this does, end to end:
  1. Defines the full search space: primary hyperparameters (lr, loss
     weights, architecture, activation) AND secondary ones (L-BFGS
     refinement settings). Ranges are unchanged from the previous
     (no-momentum) study, with w_L added back at the same range as
     w_eq / w_H.
  2. Adds GELU, Swish (SiLU), and Tanh as alternative activations to
     the SIREN-style Sine layer -- `activation` is itself a search
     parameter.
  3. Draws k-values for the whole study from one FIXED pool,
     K_ALL = sort(uniform(1, 10, 500)), split once into a 70% train /
     30% test partition (K_train / K_test) identical across every trial.
  4. Physics setup (what changed vs. the previous study):
       * LINEAR MOMENTUM is a HARD constraint, built into the network:
         it predicts (q1, q2, p1) and returns p2 = P0 - p1, so total
         linear momentum equals its initial value P0 exactly, for every
         t and every k, by construction. It is therefore NOT part of
         any loss.
       * ANGULAR MOMENTUM is a SOFT penalty: angular_loss =
         mean((L - L0)^2) is added to the loss with its own weight.
  5. Weighted training, unweighted Optuna objective:
       training loss  = lambda_eq*eq_loss + lambda_H*ham_loss
                        + lambda_L*angular_loss
                        (lambda_* = w_* / (w_eq + w_H + w_L), with
                        w_eq / w_H / w_L each tuned in [0.05, 1.0])
       Optuna objective (pruning signal + returned value, computed by
                        evaluate_test) =
                        eq_loss + ham_loss + angular_loss
                        -- the plain UNWEIGHTED sum, no extra terms.
  6. Runs Optuna with a SQLite-backed study, so the study (and all
     trial history) is saved to a .db file on disk and can be resumed
     or re-analyzed later without re-running anything.
  7. After optimization, generates the standard Optuna diagnostic
     plots and saves them as self-contained HTML files.
  8. Tabulates every trial's params + result into a CSV, and prints a
     ranked table of the top trials to the console.

Weighted training vs. unweighted objective
-------------------------------------------
The MODEL is trained (both Adam and L-BFGS stages) on the WEIGHTED
loss, with w_eq/w_H/w_L tuned per-trial and normalized to sum to 1.
The OBJECTIVE Optuna itself optimizes (the value passed to
trial.report()/trial.should_prune(), and the value returned at the
end) is the plain, UNWEIGHTED sum of the three residuals
(eq_loss + ham_loss + angular_loss), regardless of which weights that
particular trial trained with.

  + Trials are compared on a common yardstick. Under a fully-weighted
    objective a trial could score well by training with e.g. w_H near
    0 -- not bothering to conserve energy, since the metric it was
    judged on discounted that term too. The unweighted objective can't
    be gamed that way: every trial is graded on all three residuals
    equally, whatever weighting it trained under.
  + Still lets Optuna search the *training* weighting (the relative
    emphasis you train with changes the solution the optimizer finds),
    while decoupling that search from the metric used to rank/prune.
  - Train and eval use different combination rules, so the "best"
    trial on the unweighted objective isn't necessarily the one whose
    weighted training loss converged the most.
  - Scale-mismatch caveat: eq_loss, ham_loss and angular_loss aren't on
    the same numeric scale, so the unweighted sum can be dominated by
    whichever residual is naturally largest.
  - Pruning fires on the unweighted metric even for trials trained
    under a very lopsided weighting (e.g. w_L near 0), which is a
    harsher, less training-aligned signal than what they optimized.

NOTE on the study/db name: this is a different objective than the
previous no-momentum study (angular_loss is in the objective again),
so it uses its own BASE_NAME / .db file. Reusing the old .db would mix
trials with incomparable objective values in one study.

Run:
    python optuna_study_final.py --n-trials 100

Resume a previous run (same db file, same study name):
    python optuna_study_final.py --n-trials 50   # just adds 50 more trials

Requires: optuna, plotly, pandas  (kaleido optional, for static PNG export)
Assumes this file lives next to train_pinn_hybridcheck.py so `src.*`
imports resolve the same way they do there.
"""

import argparse
import os
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Must be set before CUDA initializes (i.e. before `import torch` runs
# any CUDA code) to take effect. This is exactly what PyTorch's own
# CUDA-OOM message suggests -- it reduces allocator fragmentation from
# running many trials with different hidden_dim/num_train_points.
# setdefault so an env var the user already set (e.g. from the shell)
# is never overridden.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
from optuna.pruners import MedianPruner
from optuna.trial import TrialState

from src.mechanics import (
hamiltonian_torch,
    hamiltonian_numpy,
    linear_momentum_torch,
    linear_momentum_numpy,
    angular_momentum_torch,
    angular_momentum_numpy,
    grad_state,
    finite_diff_state_derivative,
    rhs_numpy,
)

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================================================================
# Paths / study identity
# ===================================================================
OUTPUT_DIR = Path("optuna_results_new")
OUTPUT_DIR.mkdir(exist_ok=True)

# Single name used everywhere below: the .db file, the Optuna study
# name (so `optuna.load_study(...)` matches the file it lives in), and
# every derived output file (all_trials.csv, top_trials.csv, plots).
# Change this one string to rename the whole study's outputs.
BASE_NAME = "optuna_hard_linear_soft_angular_parametric_pinn"

DB_PATH = OUTPUT_DIR / f"{BASE_NAME}.db"
STUDY_NAME = BASE_NAME
STORAGE_URL = f"sqlite:///{DB_PATH}"

# ===================================================================
# Fixed problem setup (identical across all trials)
# ===================================================================
init_q1 = np.array([0.6, -0.2], dtype=np.float64)
init_q2 = np.array([-0.4, 0.1], dtype=np.float64)
init_p1 = np.array([0.3, 0.2], dtype=np.float64)
init_p2 = np.array([-0.1, 0.4], dtype=np.float64)
y0 = np.concatenate([init_q1, init_q2, init_p1, init_p2]).astype(np.float64)

t_end = 10.0
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# Fixed pool of k-values for the whole study: 500 samples drawn once
# from Uniform(1, 10) and sorted (sorting is just for a tidy,
# reproducible K_ALL -- it has no bearing on the split below). The
# train/test split is a random 70/30 partition of this pool, drawn
# once here and then reused, unchanged, by every trial.
K_ALL = np.sort(rng.uniform(1.0, 10.0, size=500))
N_TEST = int(round(0.30 * len(K_ALL)))
K_train, K_test = np.split(rng.permutation(K_ALL), [len(K_ALL) - N_TEST])

init_state_torch = torch.tensor(y0.reshape(1, -1), dtype=torch.float64, device=device)
# Reference initial angular momentum for the soft angular-momentum
# penalty. (Total linear momentum P0 is NOT needed here: it's a hard
# constraint, stored as a buffer inside the model itself.)
L0 = angular_momentum_torch(init_state_torch).detach()

NUM_EVAL_POINTS = 500        # fixed: defines the eval protocol, not model capacity
LBFGS_MAX_ITER = 300         # fixed: convergence tolerance per L-BFGS call, not a real tuning knob
SEARCH_EPOCHS = 1500         # reduced Adam budget for search; re-train winner at full 7000 separately


# ===================================================================
# Model
# ===================================================================
class Sine(nn.Module):
    def __init__(self, omega_0=1.0):
        super().__init__()
        self.omega_0 = omega_0

    def forward(self, x):
        return torch.sin(self.omega_0 * x)


class PINN(nn.Module):
    def __init__(self, init_state, hidden_dim=128, n_hidden_layers=2,
                 activation="sine", omega_0=30.0):
        super().__init__()
        self.register_buffer("init_state", init_state)
        # Total initial linear momentum, fixed and not trainable. Used
        # to derive p2 algebraically so P(t) = P0 exactly for every t
        # and every k (HARD linear-momentum constraint).
        P0_local = init_state[:, 4:6] + init_state[:, 6:8]
        self.register_buffer("P0", P0_local)

        if activation == "sine":
            make_act = lambda: Sine(omega_0)
        elif activation == "gelu":
            make_act = lambda: nn.GELU()
        elif activation == "swish":
            make_act = lambda: nn.SiLU()   # SiLU == Swish (x * sigmoid(x))
        elif activation == "tanh":
            make_act = lambda: nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        layers = [nn.Linear(2, hidden_dim), make_act()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), make_act()]
        layers += [nn.Linear(hidden_dim, 6)]   # q1(2), q2(2), p1(2); p2 is derived, not learned
        self.net = nn.Sequential(*layers)

        # SIREN init only makes sense for the sine activation; every other
        # activation (GELU, Swish, Tanh) keeps PyTorch's default Linear
        # init (Kaiming-uniform), which is the standard choice for
        # ReLU/GELU-family activations and a reasonable default for
        # Swish/Tanh too.
        if activation == "sine":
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
        raw = self.net(network_input)                          # (N, 6)
        state6 = self.init_state[:, :6] + f_t * raw            # q1, q2, p1 satisfy the IC
        p1 = state6[:, 4:6]
        p2 = self.P0 - p1                                      # hard constraint: P(t) = P0, always
        return torch.cat([state6, p2], dim=1)                  # (N, 8): q1, q2, p1, p2


# ===================================================================
# Loss / evaluation helpers
# ===================================================================
def compute_losses(model, t, k, H0_ref):
    """Physics-residual losses for a batch of (t, k) pairs, given a
    reference initial-Hamiltonian tensor H0_ref matching t's shape.
    Three residuals: eq_loss (equations of motion), ham_loss
    (Hamiltonian/energy conservation) and angular_loss (soft angular-
    momentum penalty). Linear momentum has no loss term -- it's enforced
    exactly by the model's architecture (p2 = P0 - p1)."""
    state = model(t, k)
    state_dt = grad_state(state, t)

    q1, q2, p1, p2 = state[:, :2], state[:, 2:4], state[:, 4:6], state[:, 6:8]
    diff = q1 - q2
    rhs = torch.cat([p1, p2, -k * diff, k * diff], dim=1)
    eq_loss = ((state_dt - rhs) ** 2).mean()

    H = hamiltonian_torch(state, k)
    ham_loss = ((H - H0_ref) ** 2).mean()

    L = angular_momentum_torch(state)
    angular_loss = ((L - L0) ** 2).mean()

    return eq_loss, ham_loss, angular_loss


def evaluate_test(model):
    """Unweighted (residual) test loss: the three physics residuals are
    just summed as-is, with no relative weighting between them:
        eq_loss + ham_loss + angular_loss

    Pulls each k_val's losses out to plain Python floats (via .item())
    immediately, instead of collecting all 150 K_test tensors in a list
    and stacking them at the end. Evaluation never backprops through
    this, so there's no reason to keep every k_val's autograd graph
    alive simultaneously -- doing so was holding up to 150 full graphs
    (with create_graph buffers, via grad_state) in GPU memory at once,
    which is what was causing the CUDA OOM."""
    test_t = torch.linspace(0.0, t_end, NUM_EVAL_POINTS, dtype=torch.float64, device=device).reshape(-1, 1)
    eq_sum, ham_sum, ang_sum = 0.0, 0.0, 0.0

    for k_val in K_test:
        k_tensor = torch.full((NUM_EVAL_POINTS, 1), float(k_val), dtype=torch.float64, device=device)
        t_grad = test_t.detach().clone().requires_grad_(True)
        H0_eval = hamiltonian_torch(init_state_torch.repeat(NUM_EVAL_POINTS, 1), k_tensor)

        eq_loss, ham_loss, angular_loss = compute_losses(model, t_grad, k_tensor, H0_eval)
        eq_sum += eq_loss.item()
        ham_sum += ham_loss.item()
        ang_sum += angular_loss.item()
        # This k_val's whole graph goes out of scope here and is freed
        # before the next k_val starts.

    n = len(K_test)
    return (eq_sum / n) + (ham_sum / n) + (ang_sum / n)


# ===================================================================
# Optuna objective
# ===================================================================
def objective(trial: optuna.Trial) -> float:
    # ---- Primary hyperparameters ----
    lr = trial.suggest_float("lr", 1e-9, 1e0, log=True)

    # Training loss is WEIGHTED (tuned lambda_eq/lambda_H/lambda_L) --
    # only the Optuna objective itself (pruning signal + the final
    # returned value, via evaluate_test) is the unweighted/residual sum.
    # See the module docstring for why these are kept separate.
    w_eq = trial.suggest_float("w_eq", 0.05, 1.0)
    w_H = trial.suggest_float("w_H", 0.05, 1.0)
    w_L = trial.suggest_float("w_L", 0.05, 1.0)
    w_sum = w_eq + w_H + w_L
    lambda_eq, lambda_H, lambda_L = w_eq / w_sum, w_H / w_sum, w_L / w_sum

    activation = trial.suggest_categorical("activation", ["sine", "gelu", "swish", "tanh"])
    # omega_0 only means something for the Sine activation -- conditional
    # parameter, so GELU trials simply don't have it in trial.params.
    omega_0 = trial.suggest_float("omega_0", 5.0, 60.0) if activation == "sine" else 30.0

    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
    n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 4)
    grad_clip_max_norm = trial.suggest_float("grad_clip", 0.1, 5.0, log=True)
    num_train_points = trial.suggest_categorical("num_train_points", [500, 1000, 1500, 2000])

    # ---- Secondary hyperparameters (L-BFGS refinement stage) ----
    # lbfgs_steps == 0 disables stage 2 entirely -- lets the study tell
    # us whether L-BFGS refinement is even worth the extra cost.
    lbfgs_steps = trial.suggest_int("lbfgs_steps", 0, 150)
    lbfgs_history_size = trial.suggest_int("lbfgs_history_size", 20, 100)

    # ---- Build model/optimizer for this trial ----
    model = PINN(init_state_torch, hidden_dim=hidden_dim, n_hidden_layers=n_hidden_layers,
                 activation=activation, omega_0=omega_0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_k_np = rng.choice(K_train, size=num_train_points, replace=True)
    train_k = torch.tensor(train_k_np, dtype=torch.float64, device=device).reshape(-1, 1)
    H0_train_batch = hamiltonian_torch(init_state_torch.repeat(num_train_points, 1), train_k).detach()

    # ---- Stage 1: Adam ----
    best_test_loss = float("inf")
    best_state = None

    # Everything from here down is wrapped in try/finally so this
    # trial's model/optimizer/checkpoint tensors are always released --
    # and torch.cuda.empty_cache() called -- whether the trial finishes
    # normally, gets pruned (TrialPruned is an exception), or errors
    # out. Without this, GPU memory from earlier trials in the same
    # study can accumulate/fragment across many trials of varying
    # hidden_dim / num_train_points and eventually OOM.
    try:
        for step in range(SEARCH_EPOCHS):
            train_t = (torch.rand(num_train_points, 1, dtype=torch.float64, device=device) * t_end)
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
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

                trial.report(test_loss, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        # ---- Stage 2: L-BFGS refinement from the best Adam checkpoint ----
        if lbfgs_steps > 0 and best_state is not None:
            model.load_state_dict(best_state)

            lbfgs_t = torch.linspace(0.0, t_end, num_train_points, dtype=torch.float64, device=device).reshape(-1, 1)
            lbfgs_t.requires_grad_(True)

            lbfgs_k_np = np.tile(K_train, int(np.ceil(num_train_points / len(K_train))))[:num_train_points]
            lbfgs_k = torch.tensor(lbfgs_k_np, dtype=torch.float64, device=device).reshape(-1, 1)
            H0_lbfgs = hamiltonian_torch(init_state_torch.repeat(num_train_points, 1), lbfgs_k).detach()

            optimizer_lbfgs = torch.optim.LBFGS(
                model.parameters(), lr=1.0, max_iter=LBFGS_MAX_ITER,
                history_size=lbfgs_history_size, line_search_fn="strong_wolfe",
            )

            def lbfgs_closure():
                optimizer_lbfgs.zero_grad(set_to_none=True)
                eq_loss, ham_loss, angular_loss = compute_losses(model, lbfgs_t, lbfgs_k, H0_lbfgs)
                loss = lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
                return loss

            for _ in range(lbfgs_steps):
                optimizer_lbfgs.step(lbfgs_closure)

        final_test_loss = evaluate_test(model)
        return final_test_loss
    finally:
        del model, optimizer, best_state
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

        # PNG export is optional (needs kaleido); don't fail the run without it.
        try:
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

    print(f"\n===== Top {min(top_n, len(top))} trials (by unweighted residual sum: eq + Hamiltonian + angular) =====")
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
        pruner=MedianPruner(n_warmup_steps=5, n_startup_trials=5),
    )

    study.optimize(objective, n_trials=args.n_trials)

    pruned = [t for t in study.trials if t.state == TrialState.PRUNED]
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    print(f"\nTotal trials so far: {len(study.trials)} | pruned: {len(pruned)} | complete: {len(complete)}")
    print("Best value:", study.best_value)
    print("Best params:", study.best_params)
    print(f"\nStudy DB saved at: {DB_PATH.resolve()}")
    print("  (re-open later with: optuna.load_study(study_name="
          f"'{STUDY_NAME}', storage='{STORAGE_URL}'))")

    save_plots(study, OUTPUT_DIR)
    save_and_print_table(study, OUTPUT_DIR)


if __name__ == "__main__":
    main()