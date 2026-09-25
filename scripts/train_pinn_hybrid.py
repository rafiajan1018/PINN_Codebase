from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt


matplotlib.use("Agg")
from src import diagnostics
from src.em_scheme import energy_momentum_solver
from src.plot import *
from src.experiment_logger import append_experiment_log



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

# ===============================================================
# Configuration
# ===============================================================

# Training
num_epochs = 7000
learning_rate = 1.2123106012995187e-3

grad_clip_max_norm = 0.2083207352372745
# L-BFGS refinement (stage 2, starts from the best Adam checkpoint)
lbfgs_steps = 51
lbfgs_max_iter = 300
lbfgs_history_size = 62
# Loss weights
lambda_eq = 0.4348
lambda_H = 0.3043
lambda_L = 0.2609


# Causal weighting (Wang et al.) - forces early times to be fit
# before later times are allowed to dominate the loss
# causal_eps = 2.0

# -----------------------------
# Loss normalization constants (filled in at step 0)
# -----------------------------
# loss_norm = {"eq": None, "H": None, "P": None, "L": None}
# norm_eps = 1e-12  # avoid divide-by-zero if a term starts at ~0


# Time domain
t_end = 10.0            # final, full target domain
# t_end_start = 2.0        # training window width at epoch 0
# curriculum_epochs = 12000  # epoch at which window reaches t_end (then held fixed)
num_train_points = 2000  # collocation points (resampled uniformly at random each epoch)
num_eval_points = 500

# ===============================================================
# Parameter Space
# ===============================================================



TRAIN_RATIO = 0.70
# TEST_RATION = 0.30

USE_FIXED_SEED = True
RANDOM_SEED = 42

if USE_FIXED_SEED:
    rng = np.random.default_rng(RANDOM_SEED)
else:
   rng = np.random.default_rng()
K_ALL = np.sort(rng.uniform(1.0, 10.0,500))
# Random permutation (does NOT modify K_ALL)
perm = rng.permutation(len(K_ALL))

n_train = int(TRAIN_RATIO * len(K_ALL))

K_train = np.sort(K_ALL[perm[:n_train]])
K_test =  np.sort(K_ALL[perm[n_train:]])

print("Training spring constants :", K_train)
print("Testing spring constants  :", K_test)
print("Last training spring constants :", K_train[-1])
print("Last testing spring constants  :", K_test[-1])





# -----------------------------
# Problem setup
# -----------------------------
# State ordering:
# [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
# Hamiltonian:
# H(q, p) = 1/2 ||p1||^2 + 1/2 ||p2||^2 + (k/2) ||q1 - q2||^2
# This preserves total momentum because the force is internal.



init_q1 = np.array([0.6, -0.2], dtype=np.float64)
init_q2 = np.array([-0.4, 0.1], dtype=np.float64)
init_p1 = np.array([0.3, 0.2], dtype=np.float64)
init_p2 = np.array([-0.1, 0.4], dtype=np.float64)
y0 = np.concatenate([init_q1, init_q2, init_p1, init_p2]).astype(np.float64)

class Sine(nn.Module):
    def __init__(self, omega_0=1.0):
        super().__init__()
        self.omega_0 = omega_0

    def forward(self, x):
        return torch.sin(self.omega_0 * x)

    
# -----------------------------
# PINN
# -----------------------------
class PINN(nn.Module):
    def __init__(self,init_state,omega_0=30.0):
        super().__init__()

        # Fixed initial state, not trainable
        # Store the initial state inside the model
        self.register_buffer("init_state", init_state)

        # Total initial linear momentum, fixed and not trainable.
        # Used to derive p2 algebraically so P(t) = P0 exactly for every t
        # and every parameter value (hard momentum constraint).
        P0 = init_state[:, 4:6] + init_state[:, 6:8]
        self.register_buffer("P0", P0)

        self.net = nn.Sequential(
            nn.Linear(2,128),
            Sine(omega_0),

            nn.Linear(128,128),
            Sine(omega_0),

            nn.Linear(128,6)   # q1(2), q2(2), p1(2) -- p2 is derived, not learned
        )
        
        self._siren_init(omega_0)

    def _siren_init(self, omega_0):
        """SIREN-style initialization — critical for sine activations to train properly."""
        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]

        with torch.no_grad():
            first = linear_layers[0]
            in_dim = first.weight.size(-1)
            first.weight.uniform_(-1.0 / in_dim, 1.0 / in_dim)

            for layer in linear_layers[1:]:
                in_dim = layer.weight.size(-1)
                bound = np.sqrt(6.0 / in_dim) / omega_0
                layer.weight.uniform_(-bound, bound)
                
    def forward(self,t,k):
        f_t = 1.0 - torch.exp(-t)

        if not torch.is_tensor(k):
           k = torch.full_like(t, float(k))
        k = k.reshape(-1, 1)

        network_input = torch.cat([t, k], dim=1)
        raw = self.net(network_input)                              # (N, 6): q1, q2, p1 corrections

        state6 = self.init_state[:, :6] + f_t * raw     # q1, q2, p1 satisfy IC as before

        p1 = state6[:, 4:6]
        p2 = self.P0 - p1                                # hard constraint: P(t)=P0, always

        return torch.cat([state6, p2], dim=1)            # (N, 8): q1, q2, p1, p2

    
# ===============================================================
# Experiment Configuration
# ===============================================================
# NOTE: update "name" (and the k=... in the string) each time we
# change k_train below, so the training folder name stays accurate.




EXPERIMENT = {

    "name": "parameterized_pinn_random70_30_single_split",

    "description":
"Parameterized PINN trained on a single random 70% subset of spring constants and evaluated on the remaining unseen 30%. Training and prediction metrics are computed separately for every spring constant.",
    "epochs": num_epochs,

    "learning_rate": learning_rate,

    "lambda_eq": lambda_eq,
    "lambda_H": lambda_H,
    "lambda_L": lambda_L,

    "lbfgs_steps": lbfgs_steps,
    "lbfgs_max_iter": lbfgs_max_iter,
    "lbfgs_history_size": lbfgs_history_size,
    "num_train_points": num_train_points,
    "num_eval_points": num_eval_points,
   
    "t_max": t_end,
    "hidden_dimension": 128,
    "comments": "lock lambda values i.e 0.4348,0.3043,0.2609_fix_learning rate."

}

    



# -----------------------------
# Training
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

init_state_torch = torch.tensor( y0.reshape(1,-1), dtype=torch.float64, device=device)

model = PINN(init_state_torch).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# ===============================================================
# Fixed training/testing parameter tensors 
# ===============================================================

# Training parameter (used by BOTH Adam and L-BFGS)
train_k_np = rng.choice(
    K_train,
    size=num_train_points,
    replace=True
)

train_k = torch.tensor(
    train_k_np,
    dtype=torch.float64,
    device=device
).reshape(-1, 1)

# Testing parameter (used ONLY in evaluate_test)
# test_k_np = rng.choice(
#     K_test,
#     size=num_eval_points,
#     replace=True
# )

# test_k = torch.tensor(
#     test_k_np,
#     dtype=torch.float64,
#     device=device
# ).reshape(-1, 1)


# print("Unique training k values:")
# print(np.unique(train_k_np))

# print("Unique testing k values:")
# print(np.unique(test_k_np))
# ===============================================================
# Fixed reference quantities
# ===============================================================


H0_train_batch = hamiltonian_torch(init_state_torch.repeat(num_train_points, 1), train_k).detach()
# H0_test_batch = hamiltonian_torch(init_state_torch.repeat(num_eval_points, 1), test_k).detach()
P0 = linear_momentum_torch(init_state_torch).detach()
L0 = angular_momentum_torch(init_state_torch).detach()
# ===============================================================
# Loss histories
# ===============================================================

# Total  optimization losses
train_losses = []
test_losses = []

# Testing component histories
test_eq_losses = []
test_ham_losses = []
test_mom_losses = []
test_angular_losses = []

# Training component histories
train_eq_losses = []
train_ham_losses = []
train_mom_losses = []
train_angular_losses = []

# ===============================================================
# NEW:
# Epoch-wise Hamiltonian conservation error
#
# Each entry contains ONE scalar for the complete K_train set
# and ONE scalar for the complete K_test set.
# ===============================================================

train_ham_conservation_errors = []
test_ham_conservation_errors = []
def evaluate_test():
    """ Evaluate the parameterized PINN over:
        all evaluation times
        all unseen K_test values.

    Returns scalar losses averaged over the complete
    (t, k_test) evaluation domain.
    """
    
    test_t = torch.linspace(0.0, t_end, num_eval_points, dtype=torch.float64, device=device).reshape(-1, 1)
    
    eq_values = []
    ham_values = []
    mom_values = []
    angular_values = []
    for k_val in K_test:

        k_tensor = torch.full(
            (num_eval_points, 1),
            float(k_val),
            dtype=torch.float64,
            device=device
        )
        # -------------------------------------------------------
        # Important:
        # test_t must require gradients because the equation
        # residual contains dz/dt.
        # -------------------------------------------------------

        test_t_grad = test_t.detach().clone()
        test_t_grad.requires_grad_(True)

        state = model(
            test_t_grad,
            k_tensor
        )    
    # with torch.no_grad():
        # test_state = model(test_t, test_k)
        # test_state_dt = finite_diff_state_derivative(test_state, test_t)
        
        state_dt = finite_diff_state_derivative(
            state,
            test_t_grad
        )
        q1_t = state[:, :2]
        q2_t = state[:, 2:4]
        p1_t = state[:, 4:6]
        p2_t = state[:, 6:8]

        diff_t = q1_t - q2_t
        rhs_t = torch.cat([p1_t, p2_t, -k_tensor * diff_t, k_tensor * diff_t], dim=1)
        test_eq_loss = ((state_dt - rhs_t) ** 2).mean()
       

        test_H = hamiltonian_torch(state, k_tensor)
        H0 = hamiltonian_torch(
            init_state_torch.repeat(num_eval_points, 1),
            k_tensor
        )
        test_ham_loss = ((test_H-H0)**2).mean()

        test_mom_loss = ((linear_momentum_torch(state) - P0) ** 2).mean()
        test_angular_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()

        eq_values.append(test_eq_loss)
        ham_values.append(test_ham_loss)
        mom_values.append(test_mom_loss)
        angular_values.append(test_angular_loss)
    # -----------------------------------------------------------
    # Average over ALL unseen k values
    # -----------------------------------------------------------

    test_eq_loss = torch.stack(eq_values).mean()
    test_ham_loss = torch.stack(ham_values).mean()
    test_mom_loss = torch.stack(mom_values).mean()
    test_angular_loss = torch.stack(angular_values).mean()
    total_test_loss = (lambda_eq * test_eq_loss + lambda_H * test_ham_loss + lambda_L * test_angular_loss)

    return (total_test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss)

# ===============================================================
# Epoch-wise Hamiltonian conservation error over ALL k values
# ===============================================================
def evaluate_hamiltonian_conservation_error(K_values):
    """
    Compute ONE scalar Hamiltonian conservation error over the
    complete set of spring constants K_values.

    Mathematical definition:

        E_H(e,k) =
            (1/N_t) * sum_n
            | H_theta_e(t_n,k) - H_theta_e(0,k) |

        E_H(e) =
            (1/|K|) * sum_k E_H(e,k)

    Therefore this function returns exactly ONE scalar value
    for an entire K_train or K_test set.
    """

    # Fixed evaluation-time grid
    t_cons = torch.linspace(
        0.0,
        t_end,
        num_eval_points,
        dtype=torch.float64,
        device=device
    ).reshape(-1, 1)

    # Convert the complete K set to a tensor
    K_tensor = torch.tensor(
        K_values,
        dtype=torch.float64,
        device=device
    ).reshape(-1, 1)

    num_k = K_tensor.shape[0]
    num_t = t_cons.shape[0]

    # -----------------------------------------------------------
    # Construct the complete (k,t) evaluation domain.
    #
    # For every k, evaluate the network at ALL t values.
    # -----------------------------------------------------------

    t_all = t_cons.repeat(num_k, 1)

    k_all = torch.repeat_interleave(
        K_tensor,
        repeats=num_t,
        dim=0
    )

    # -----------------------------------------------------------
    # Evaluate the current network
    # -----------------------------------------------------------
    with torch.no_grad():

        state_all = model(
            t_all,
            k_all
        )

        # Hamiltonian H(t,k)
        H_all = hamiltonian_torch(
            state_all,
            k_all
        )

        # Reshape:
        # rows    -> k values
        # columns -> time values
        H_all = H_all.reshape(
            num_k,
            num_t
        )
         # -------------------------------------------------------
        # H(0,k)
        #
        # The initial state is identical for every k, but the
        # Hamiltonian depends on k, so calculate it for each k.
        # -------------------------------------------------------

        initial_states = init_state_torch.repeat(
            num_k,
            1
        )

        H0_all = hamiltonian_torch(
            initial_states,
            K_tensor
        ).reshape(
            num_k,
            1
        )

        # -------------------------------------------------------
        # |H(t,k) - H(0,k)|
        # -------------------------------------------------------

        H_error = torch.abs(
            H_all - H0_all
        )

        # -------------------------------------------------------
        # First average over time:
        #
        # E_H(e,k)
        # -------------------------------------------------------

        error_per_k = H_error.mean(
            dim=1
        )

        # -------------------------------------------------------
        # Then average over all k:
        #
        # E_H(e)
        # -------------------------------------------------------

        total_error = error_per_k.mean()

    return total_error.item()
def evaluate_prediction_metrics(k_eval):
    """
    Evaluate the averaged PINN prediction losses for one spring constant.
    No pointwise arrays are created or returned.
    """

    t_eval = torch.linspace(
        0.0,
        t_end,
        num_eval_points,
        dtype=torch.float64,
        device=device,
    ).reshape(-1, 1)

    with torch.no_grad():

        state = model(t_eval, k_eval)
        state_dt = finite_diff_state_derivative(state, t_eval)

        q1 = state[:, :2]
        q2 = state[:, 2:4]
        p1 = state[:, 4:6]
        p2 = state[:, 6:8]

        diff = q1 - q2

        rhs = torch.cat(
            [p1, p2, -k_eval * diff, k_eval * diff],
            dim=1,
        )

        # Equation residual
        eq_loss = ((state_dt - rhs) ** 2).mean()

        # Hamiltonian loss
        H = hamiltonian_torch(state, k_eval)
        # Initial Hamiltonian for this particular k_eval
        H0_eval = hamiltonian_torch(
            init_state_torch.repeat(num_eval_points, 1),
            k_eval
        )
        ham_loss = ((H - H0_eval) ** 2).mean()

        # Linear momentum loss
        mom_loss = (
            (linear_momentum_torch(state) - P0) ** 2
        ).mean()

        # Angular momentum loss
        angular_loss = (
            (angular_momentum_torch(state) - L0) ** 2
        ).mean()

        # Total evaluation loss
        eval_loss = (
            lambda_eq * eq_loss
            + lambda_H * ham_loss
            + lambda_L * angular_loss
        )

    return (
        eval_loss.item(),
        eq_loss.item(),
        ham_loss.item(),
        mom_loss.item(),
        angular_loss.item(),
    )
    
# ---- Track best Adam checkpoint ----
best_adam_train_loss = float("inf")
best_adam_test_loss = float("inf")
    
best_adam_train_step = -1
best_adam_test_step = -1

best_model_state = None



    

# train_t = None  # will be (re)sampled each epoch inside the loop, per the curriculum

for step in range(num_epochs):

# --------------------------------------------------
# Sample time
# --------------------------------------------------
    train_t = torch.rand(
        num_train_points,
        1,
        dtype=torch.float64,
        device=device
    ) * t_end

    train_t.requires_grad_(True)

    
    state = model(train_t, train_k)
    state_dt = grad_state(state, train_t)

     
    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    diff = q1 - q2
    rhs = torch.cat([p1, p2, -train_k * diff, train_k * diff], dim=1)
    
    eq_loss = ((state_dt - rhs) ** 2).mean()

    H = hamiltonian_torch(state, train_k)
    
    ham_loss = ((H - H0_train_batch) ** 2).mean()

    P = linear_momentum_torch(state)
    mom_loss = ((P - P0) ** 2).mean()

    L = angular_momentum_torch(state)
    angular_loss = ((L - L0)**2).mean()
   
   
    
    # mom_loss is intentionally excluded: momentum conservation is now a hard
    # architectural constraint (p2 = P0 - p1), not a penalized soft term.
    # Still computed above for logging/diagnostic purposes only.
    train_loss = (lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss)

    optimizer.zero_grad(set_to_none=True)
    train_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
    optimizer.step()
    
    

    test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss = evaluate_test()
    # ===============================================================
    # Hamiltonian conservation error over ALL k values
    # ===============================================================

    train_ham_conservation_error = evaluate_hamiltonian_conservation_error(
        K_train
    )

    test_ham_conservation_error = evaluate_hamiltonian_conservation_error(
        K_test
    )
    train_losses.append(train_loss.item())
    test_losses.append(test_loss.item())

    test_eq_losses.append(test_eq_loss.item())
    test_ham_losses.append(test_ham_loss.item())
    test_mom_losses.append(test_mom_loss.item())
    test_angular_losses.append(test_angular_loss.item())

    train_eq_losses.append(eq_loss.item())
    train_ham_losses.append(ham_loss.item())
    train_mom_losses.append(mom_loss.item())
    train_angular_losses.append(angular_loss.item())

    # ===============================================================
    # NEW:
    # One Hamiltonian conservation error per epoch
    # ===============================================================

    train_ham_conservation_errors.append(
        train_ham_conservation_error
    )

    test_ham_conservation_errors.append(
        test_ham_conservation_error
    )

    # ---- Save best model checkpoint (by test loss) ----
    if test_loss.item() < best_adam_test_loss:
        best_adam_test_loss = test_loss.item()
        best_adam_test_step = step
        best_adam_model_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    # ---- Track best training epoch (by train loss) ----
    if train_loss.item() < best_adam_train_loss:
        best_adam_train_loss = train_loss.item()
        best_adam_train_step = step


    if step % 500 == 0:
        print(
            f"step {step:4d} | train={train_loss.item():.4e} | test={test_loss.item():.4e}"
            # f"| raw eq={eq_loss.item():.3e} H={ham_loss.item():.3e} "
            # f"P={mom_loss.item():.3e} L={angular_loss.item():.3e}"
        )
        
print(f"\nBest Adam test loss = {best_adam_test_loss:.4e}" f"at step {best_adam_test_step}")
print(f"Best Adam train loss = {best_adam_train_loss:.4e}" f"at step {best_adam_train_step}")

# -----------------------------
# Stage 2: L-BFGS refinement from the best Adam checkpoint
# -----------------------------
model.load_state_dict(best_adam_model_state)

# ===============================================================
# Track BEST L-BFGS checkpoint
# ===============================================================

best_lbfgs_train_loss = float("inf")
best_lbfgs_test_loss = float("inf")

best_lbfgs_train_step = -1
best_lbfgs_test_step = -1

best_lbfgs_model_state = None

# ===============================================================
# Track FINAL L-BFGS iteration
# ===============================================================

final_train_loss = None
final_test_loss = None
final_step = None


# L-BFGS line search needs a deterministic objective, so use a fixed grid
lbfgs_t = torch.linspace(0.0, t_end, num_train_points, dtype=torch.float64, device=device).reshape(-1, 1)
lbfgs_t.requires_grad_(True)


# ===============================================================
# Fixed k batch for L-BFGS
# ===============================================================
# L-BFGS requires a deterministic objective.
# Use all 70 training k-values and repeat them as necessary
# to obtain num_train_points samples.
# ===============================================================

lbfgs_k_np = np.tile(
    K_train,
    int(np.ceil(num_train_points / len(K_train)))
)[:num_train_points]

lbfgs_k = torch.tensor(
    lbfgs_k_np,
    dtype=torch.float64,
    device=device
).reshape(-1, 1)

optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=lbfgs_max_iter,
    history_size=lbfgs_history_size,
    line_search_fn="strong_wolfe",
)

lbfgs_last = {}  # captures the closure's component losses for logging

def lbfgs_closure():
    optimizer_lbfgs.zero_grad(set_to_none=True)

    state = model(lbfgs_t, lbfgs_k)
    state_dt = grad_state(state, lbfgs_t)

    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    diff = q1 - q2

    rhs = torch.cat([p1, p2, -lbfgs_k* diff, lbfgs_k * diff], dim=1)
    
    eq_loss = ((state_dt - rhs) ** 2).mean()

   

    H = hamiltonian_torch(state, lbfgs_k)
    H0_lbfgs = hamiltonian_torch(
        init_state_torch.repeat(num_train_points, 1),
        lbfgs_k
        )
    ham_loss = ((H - H0_lbfgs) ** 2).mean()
    mom_loss = ((linear_momentum_torch(state) - P0) ** 2).mean()
    angular_loss = ((angular_momentum_torch(state) - L0) ** 2).mean()

    lbfgs_last["eq"] = eq_loss.item()
    lbfgs_last["ham"] = ham_loss.item()
    lbfgs_last["mom"] = mom_loss.item()
    lbfgs_last["ang"] = angular_loss.item()

    loss = (lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm) 
    
    loss.backward()
    return loss


for lbfgs_step in range(lbfgs_steps):
    train_loss = optimizer_lbfgs.step(lbfgs_closure)

    test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss = evaluate_test()
        # ===========================================================
    # Hamiltonian conservation error over ALL training/testing k
    # ===========================================================

    train_ham_conservation_error = evaluate_hamiltonian_conservation_error(
        K_train
    )

    test_ham_conservation_error = evaluate_hamiltonian_conservation_error(
        K_test
    )

    if (
    best_lbfgs_test_loss != float("inf")
    and test_loss.item() > best_lbfgs_test_loss * 5
    ):
        print(f"lbfgs {lbfgs_step:4d} | DIVERGED test={test_loss.item():.4e} -> rolling back")
        model.load_state_dict(best_lbfgs_model_state)
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_max_iter,
            history_size=lbfgs_history_size, line_search_fn="strong_wolfe",
        )
        continue
    
    step = num_epochs + lbfgs_step

# ===============================================================
# Track FINAL (latest) L-BFGS iteration
# ===============================================================
    final_train_loss = train_loss.item()
    final_test_loss = test_loss.item()
    final_step = step

    train_losses.append(train_loss.item())
    test_losses.append(test_loss.item())

    test_eq_losses.append(test_eq_loss.item())
    test_ham_losses.append(test_ham_loss.item())
    test_mom_losses.append(test_mom_loss.item())
    test_angular_losses.append(test_angular_loss.item())

    train_eq_losses.append(lbfgs_last["eq"])
    train_ham_losses.append(lbfgs_last["ham"])
    train_mom_losses.append(lbfgs_last["mom"])
    train_angular_losses.append(lbfgs_last["ang"])

    train_ham_conservation_errors.append(
        train_ham_conservation_error
    )

    test_ham_conservation_errors.append(
        test_ham_conservation_error
    )
    if test_loss.item() <best_lbfgs_test_loss:
        best_lbfgs_test_loss = test_loss.item()
        best_lbfgs_test_step = step
        best_lbfgs_model_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    if train_loss.item() < best_lbfgs_train_loss:
        best_lbfgs_train_loss = train_loss.item()
        best_lbfgs_train_step = step

print(f"lbfgs {lbfgs_step:4d} | train={train_loss.item():.4e} | test={test_loss.item():.4e}")

print("\n===== L-BFGS Summary =====")

print(f"Best L-BFGS test loss  = {best_lbfgs_test_loss:.4e} "
    f"at step {best_lbfgs_test_step}")

print(f"Best L-BFGS train loss = {best_lbfgs_train_loss:.4e} "
    f"at step {best_lbfgs_train_step}")

print(f"Final L-BFGS test loss = {final_test_loss:.4e} "
    f"at step {final_step}")

print(f"Final L-BFGS train loss = {final_train_loss:.4e} "
    f"at step {final_step}")


# ===============================================================
# Final optimizer state
# ===============================================================
final_step_value = final_step
final_train_loss_value = final_train_loss
final_test_loss_value = final_test_loss

# ===============================================================
# Best optimizer state
# ===============================================================
best_step = best_lbfgs_test_step

best_train_loss_value = best_lbfgs_train_loss
best_test_loss_value = best_lbfgs_test_loss

best_train_step_value = best_lbfgs_train_step
best_test_step_value = best_lbfgs_test_step


# Load best model weights before generating final comparison plots
#model.load_state_dict(best_lbfgs_model_state)

with torch.no_grad():
    # final_t = torch.linspace(0.0, t_end, num_eval_points, dtype=torch.float64, device=device).reshape(-1, 1)

    # final_state = model(final_t, train_k)
    # final_state_dt = finite_diff_state_derivative(final_state, final_t)
    final_state = model(lbfgs_t, lbfgs_k)
    final_state_dt = finite_diff_state_derivative(final_state, lbfgs_t)
    fq1, fq2, fp1, fp2 = final_state[:, :2], final_state[:, 2:4], final_state[:, 4:6], final_state[:, 6:8]

    fdiff = fq1 - fq2
    final_rhs = torch.cat([fp1, fp2, -lbfgs_k* fdiff, lbfgs_k * fdiff], dim=1)

    final_eq_loss = ((final_state_dt - final_rhs) ** 2).mean()

    H = hamiltonian_torch(final_state, lbfgs_k)
    H0_lbfgs = hamiltonian_torch(
    init_state_torch.repeat(num_train_points, 1),
    lbfgs_k
    )
    final_ham_loss =  ((H - H0_lbfgs) ** 2).mean()
    final_mom_loss = ((linear_momentum_torch(final_state) - P0) ** 2).mean()
    final_angular_loss = ((angular_momentum_torch(final_state) - L0) ** 2).mean()

print("Final raw loss magnitudes (final L-BFGS model):")
print(f"  eq_loss  = {final_eq_loss.item():.4e}")
print(f"  ham_loss = {final_ham_loss.item():.4e}")
print(f"  mom_loss = {final_mom_loss.item():.4e}")
print(f"  ang_loss = {final_angular_loss.item():.4e}")
# -----------------------------
# Numerical reference solution
# -----------------------------
 
 #===============================================================
# Evaluate the trained PINN separately for every training spring constant.
# ===============================================================
t_grid = np.linspace(0.0, t_end, num_eval_points)







# -----------------------------
# Compare PINN vs solver
# -----------------------------
# k_train_repr = float(np.mean(K_train))   #  float(np.mean(K_train)) 
with torch.no_grad():
    t_eval = torch.tensor(t_grid, dtype=torch.float64, device=device).reshape(-1, 1)
    # z_pinn_train = model(t_eval, k_train_repr).cpu().numpy()

# ============================================================
# Create experiment folder (once)
# ============================================================

output_dir = create_experiment_folder(EXPERIMENT)
write_description(output_dir, EXPERIMENT)
save_config(output_dir, EXPERIMENT)

# ============================================================
# Output subdirectories
# ============================================================

training_output_dir = output_dir / "training"
prediction_output_dir = output_dir / "prediction"
summary_output_dir = output_dir / "summary"

training_output_dir.mkdir(parents=True, exist_ok=True)
prediction_output_dir.mkdir(parents=True, exist_ok=True)
summary_output_dir.mkdir(parents=True, exist_ok=True)
# ===============================================================
# Hamiltonian conservation error vs epoch
#
# ONE train curve:
#     averaged over ALL K_train values
#
# ONE test curve:
#     averaged over ALL K_test values
# ===============================================================

epochs_all = np.arange(
    len(train_ham_conservation_errors)
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    epochs_all,
    train_ham_conservation_errors,
    label="Train k (70%)",
    linewidth=1.5
)

ax.plot(
    epochs_all,
    test_ham_conservation_errors,
    label="Test k (30%)",
    linewidth=1.5
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Hamiltonian conservation error")

ax.set_title(
    "Hamiltonian conservation error vs epoch"
)

ax.set_yscale("log")

ax.grid(
    True,
    which="both",
    alpha=0.3
)

ax.legend()

fig.tight_layout()

fig.savefig(
    training_output_dir /
    "hamiltonian_conservation_error_vs_epoch.png",
    dpi=150
)

plt.close(fig)

print(
    "Saved Hamiltonian conservation error vs epoch plot to:",
    training_output_dir /
    "hamiltonian_conservation_error_vs_epoch.png"
)
# ===============================================================
# BASELINE: one folder/plot PER ACTUAL k in K_train (no averaging,
# no single fake "representative" k). For each k, evaluate the
# frozen model at that k across the whole time grid, and compare
# against a fresh EM reference solved at that same k.
# ===============================================================
# for k_train_val in K_train:
#     with torch.no_grad():
#         z_pinn_k = model(t_eval, float(k_train_val)).cpu().numpy()




#     z_em_k = energy_momentum_solver(y0, t_grid, k_train_val)
#     H_pinn_k = hamiltonian_numpy(z_pinn_k, k_train_val)
#     H_em_k = hamiltonian_numpy(z_em_k, k_train_val)
#     P_pinn_k = linear_momentum_numpy(z_pinn_k)
#     P_em_k = linear_momentum_numpy(z_em_k)
#     L_pinn_k = angular_momentum_numpy(z_pinn_k)
#     L_em_kt = angular_momentum_numpy(z_em_k)


# # -----------------------------
# # Plotting
# # -----------------------------

#     plot_training_results(
#         train_losses,
#         test_losses,
#         best_step,

#         train_eq_losses,
#         train_ham_losses,
#         # train_mom_losses,
#         train_angular_losses,

#         test_eq_losses,
#         test_ham_losses,
#         # test_mom_losses,
#         test_angular_losses,

#         t_grid,
#         z_pinn_k,
#         training_output_dir,
#          k_train_val,
#     )    

    
#     plot_conservation_errors(
#         t_grid,
#         np.abs(H_pinn_k - H_pinn_k[0]), np.abs(H_em_k - H_em_k[0]),
#         np.abs(L_pinn_k - L_pinn_k[0]), np.abs(L_em_kt - L_em_kt[0]),
#         training_output_dir,
#          k_train_val,
#     )
    
#     append_experiment_log(
#         experiment=EXPERIMENT,
#         rms_error=diagnostics.rms_error(diagnostics.trajectory_error(z_pinn_k, z_em_k)),
#         max_error=diagnostics.max_error(diagnostics.trajectory_error(z_pinn_k, z_em_k)),
#         h_error=diagnostics.max_error(np.abs(H_pinn_k - H_pinn_k[0])),
#         # p_error=diagnostics.max_error(np.linalg.norm(P_pinn_k - P_pinn_k[0], axis=1)),
#         l_error=diagnostics.max_error(np.abs(L_pinn_k - L_pinn_k[0])),
#         best_train_loss=best_train_loss_value, best_test_loss=best_test_loss_value,
#         best_train_step=best_train_step_value, best_test_step=best_test_step_value,
#         folder_name=output_dir.name,
#     )



# ===============================================================
# CONSOLIDATED K-DOMAIN EVALUATION
#
# Treat k in the same way as t:
#   - all training k values are evaluated together
#   - all testing k values are evaluated together
#   - no separate plot is generated for individual k values
#
# For each k, the PINN and EM trajectories are evaluated over
# the complete time grid.
#
# The errors are then averaged over the complete k-set, producing
# ONE curve as a function of time.
# ===============================================================

def evaluate_k_group(k_values):

    k_values = np.asarray(k_values, dtype=np.float64)

    num_k = len(k_values)
    num_t = len(t_grid)

    # -----------------------------------------------------------
    # Construct the complete (t,k) evaluation grid
    #
    # Every k is evaluated at every t.
    # -----------------------------------------------------------

    t_group = np.tile(
        t_grid,
        num_k
    ).reshape(-1, 1)

    k_group = np.repeat(
        k_values,
        num_t
    ).reshape(-1, 1)

    t_group = torch.tensor(
        t_group,
        dtype=torch.float64,
        device=device
    )

    k_group = torch.tensor(
        k_group,
        dtype=torch.float64,
        device=device
    )

    # -----------------------------------------------------------
    # PINN prediction for ALL (t,k) pairs simultaneously
    # -----------------------------------------------------------

    with torch.no_grad():

        z_pinn_all = model(
            t_group,
            k_group
        ).cpu().numpy()

    # -----------------------------------------------------------
    # Reshape:
    #
    #     [number of k, number of t, state dimension]
    #
    # This is the important part:
    # the first dimension is k
    # the second dimension is t.
    # -----------------------------------------------------------

    z_pinn_all = z_pinn_all.reshape(
        num_k,
        num_t,
        -1
    )

    # -----------------------------------------------------------
    # Storage for EM reference trajectories
    # -----------------------------------------------------------

    z_em_all = np.empty_like(z_pinn_all)

    for i, k_val in enumerate(k_values):

        z_em_all[i] = energy_momentum_solver(
            y0,
            t_grid,
            float(k_val)
        )

    # ===========================================================
    # Hamiltonian
    # ===========================================================

    H_pinn_all = np.empty(
        (num_k, num_t)
    )

    H_em_all = np.empty(
        (num_k, num_t)
    )

    for i, k_val in enumerate(k_values):

        H_pinn_all[i] = hamiltonian_numpy(
            z_pinn_all[i],
            float(k_val)
        )

        H_em_all[i] = hamiltonian_numpy(
            z_em_all[i],
            float(k_val)
        )

    # ===========================================================
    # Linear momentum
    # ===========================================================

    P_pinn_all = np.array([
        linear_momentum_numpy(z)
        for z in z_pinn_all
    ])

    P_em_all = np.array([
        linear_momentum_numpy(z)
        for z in z_em_all
    ])

    # ===========================================================
    # Angular momentum
    # ===========================================================

    L_pinn_all = np.array([
        angular_momentum_numpy(z)
        for z in z_pinn_all
    ])

    L_em_all = np.array([
        angular_momentum_numpy(z)
        for z in z_em_all
    ])

    # ===========================================================
    # Conservation errors
    #
    # Shape before averaging:
    #
    #     [number of k, number of t]
    #
    # Then average over k.
    #
    # Result:
    #
    #     [number of t]
    #
    # Therefore ONE curve versus time.
    # ===========================================================

    H_err_pinn_all = np.abs(
        H_pinn_all - H_pinn_all[:, [0]]
    )

    H_err_em_all = np.abs(
        H_em_all - H_em_all[:, [0]]
    )

    P_err_pinn_all = np.linalg.norm(
        P_pinn_all - P_pinn_all[:, [0], :],
        axis=2
    )

    P_err_em_all = np.linalg.norm(
        P_em_all - P_em_all[:, [0], :],
        axis=2
    )

    L_err_pinn_all = np.abs(
        L_pinn_all - L_pinn_all[:, [0]]
    )

    L_err_em_all = np.abs(
        L_em_all - L_em_all[:, [0]]
    )

    # -----------------------------------------------------------
    # Average over ALL k values
    #
    # This gives one curve over time.
    # -----------------------------------------------------------

    H_err_pinn = np.mean(
        H_err_pinn_all,
        axis=0
    )

    H_err_em = np.mean(
        H_err_em_all,
        axis=0
    )

    P_err_pinn = np.mean(
        P_err_pinn_all,
        axis=0
    )

    P_err_em = np.mean(
        P_err_em_all,
        axis=0
    )

    L_err_pinn = np.mean(
        L_err_pinn_all,
        axis=0
    )

    L_err_em = np.mean(
        L_err_em_all,
        axis=0
    )

    # ===========================================================
    # Trajectory error
    # ===========================================================

    traj_err_all = np.linalg.norm(
        z_pinn_all - z_em_all,
        axis=2
    )

    traj_rms_all = np.sqrt(
        np.mean(
            traj_err_all ** 2,
            axis=1
        )
    )

    traj_max_all = np.max(
        traj_err_all,
        axis=1
    )
    

    # ===========================================================
    # Per-k scalar summaries (one value per k) — used by the
    # train-vs-test boxplot, which needs a distribution ACROSS k,
    # not a curve vs time.
    # ===========================================================
 
    per_k_rms = traj_rms_all
    per_k_max = traj_max_all
    per_k_herr = np.max(H_err_pinn_all, axis=1)
    per_k_lerr = np.max(L_err_pinn_all, axis=1)
 
    per_k_hres = []
    per_k_eval_loss = []
 
    for k_val in k_values:
        k_tensor = torch.full(
            (num_eval_points, 1), float(k_val), dtype=torch.float64, device=device
        )
        (
            eval_loss_k,
            eq_loss_k,
            ham_loss_k,
            mom_loss_k,
            ang_loss_k,
        ) = evaluate_prediction_metrics(k_tensor)
 
        per_k_hres.append(eq_loss_k)
        per_k_eval_loss.append(eval_loss_k)
 
    per_k_hres = np.array(per_k_hres)
    per_k_eval_loss = np.array(per_k_eval_loss)
  
    # ===========================================================
    # Return ONLY consolidated results
    # ===========================================================

    return {
        "H_err_pinn": H_err_pinn,
        "H_err_em": H_err_em,

        "P_err_pinn": P_err_pinn,
        "P_err_em": P_err_em,

        "L_err_pinn": L_err_pinn,
        "L_err_em": L_err_em,

        "traj_rms": np.mean(traj_rms_all),
        "traj_max": np.max(traj_max_all),

        
        "per_k_rms": per_k_rms,
        "per_k_max": per_k_max,
        "per_k_herr": per_k_herr,
        "per_k_lerr": per_k_lerr,
        "per_k_hres": per_k_hres,
        "per_k_eval_loss": per_k_eval_loss,
  
        "z_pinn": z_pinn_all,
        "z_em": z_em_all,
    }

# ===============================================================
# CONSOLIDATED PREDICTION SWEEP
# Runs the frozen model at every k in K_train ("seen") and every k
# in K_test ("unseen"/prediction) and pools per-timestep errors for
# each group. This replaces the old broken loops that referenced
# undefined z_pinn / z_pinn_test and undefined K_TEST_SET.
# ===============================================================
 
# def run_sweep(k_values):
#     """Evaluate the frozen model at each k in k_values (broadcast over
#     the full eval time grid) against a fresh EM reference computed at
#     that same k. Returns per-k scalar summaries AND pooled per-timestep
#     error arrays (concatenated across all k in k_values)."""
#     # Metrics for box-plot evaluation
#     per_k_hres = []       # Hamiltonian residual
#     per_k_herr = []       # Hamiltonian (energy) error
#     per_k_perr = []       # Linear momentum error
#     per_k_lerr = []       # Angular momentum error
#     per_k_eval_loss = []   # Total PINN evaluation loss
#     per_k_rms = []
#     per_k_max = []
#     per_k_trajectories = {}
#     #PINN evaluation loss for each spring constant
#     # per_k_loss = []
#     # per_k_trajectories = {}  # k -> (z_pinn_k, z_em_k), reused by the per-k plot loop below
 
#     with torch.no_grad():
#         for k_val in k_values:
#             k_tensor = torch.full((num_eval_points, 1), float(k_val),
#                                    dtype=torch.float64, device=device)
#             z_pinn_k = model(t_eval, k_tensor).cpu().numpy()
#             z_em_k = energy_momentum_solver(y0, t_grid, k_val)
#             per_k_trajectories[float(k_val)] = (z_pinn_k, z_em_k)
 
#             H_pinn_k = hamiltonian_numpy(z_pinn_k, k_val)
#             H_em_k = hamiltonian_numpy(z_em_k, k_val)
#             P_pinn_k = linear_momentum_numpy(z_pinn_k)
#             P_em_k = linear_momentum_numpy(z_em_k)
#             L_pinn_k = angular_momentum_numpy(z_pinn_k)
#             L_em_k = angular_momentum_numpy(z_em_k)
 
#             traj_err_k = diagnostics.trajectory_error(z_pinn_k, z_em_k)
#             h_err_k = np.abs(H_pinn_k - H_pinn_k[0])
#             p_err_k = np.linalg.norm(P_pinn_k - P_pinn_k[0], axis=1)
#             l_err_k = np.abs(L_pinn_k - L_pinn_k[0])

#             # PINN prediction metrics for this spring constant
#             k_tensor = torch.full( (num_eval_points, 1),float(k_val), dtype=torch.float64, device=device)
#             (
#                 eval_loss_k,
#                 eq_loss_k,
#                 ham_loss_k,
#                 mom_loss_k,
#                 ang_loss_k,
                
#             )  = evaluate_prediction_metrics(k_tensor)
#             per_k_hres.append(eq_loss_k)
#             per_k_eval_loss.append(eval_loss_k)
#             per_k_rms.append(diagnostics.rms_error(traj_err_k))
#             per_k_max.append(diagnostics.max_error(traj_err_k))
#             per_k_herr.append(diagnostics.max_error(h_err_k))
#             per_k_perr.append(diagnostics.max_error(p_err_k))
#             per_k_lerr.append(diagnostics.max_error(l_err_k))
 
            
#     result = {
#         "per_k_rms": np.array(per_k_rms),
#         "per_k_max": np.array(per_k_max),

#         "per_k_hres": np.array(per_k_hres),
#         "per_k_herr": np.array(per_k_herr),
#         "per_k_perr": np.array(per_k_perr),
#         "per_k_lerr": np.array(per_k_lerr),

#         "per_k_eval_loss": np.array(per_k_eval_loss),
#         "trajectories": per_k_trajectories,
        
#     }
#     return result
 
# ===============================================================
# Single train/test prediction sweep
# ===============================================================
train_sweep =evaluate_k_group(K_train)   # "seen" k's: the complete 70% k-domain evaluated over the complete t-domain.
test_sweep = evaluate_k_group(K_test)     # "unseen"/prediction k's:the complete unseen 30% k-domain evaluated over the complete t-domain.
print("\n===== Consolidated K-domain evaluation =====")
print(f"Number of K_train values : {len(K_train)}")
print(f"Number of K_test values  : {len(K_test)}")
print(f"Number of time points    : {len(t_grid)}")
# ===============================================================
# FINAL CONSOLIDATED PLOTS
#
# All K_train values are averaged into ONE training curve.
# All K_test values are averaged into ONE testing curve.
#
# No individual-k plots are generated.
#
# Subplots:
#   1. Hamiltonian conservation error
#   2. Angular momentum conservation error
#   3. Training vs testing loss history
#
# Linear momentum is NOT plotted because it is a hard constraint.
# ===============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

# ===============================================================
# 1. Hamiltonian conservation error
# ===============================================================

axes[0].semilogy(
    t_grid,
    train_sweep["H_err_pinn"],
    linewidth=1.8,
    label="PINN — train k (70%)"
)

axes[0].semilogy(
    t_grid,
    train_sweep["H_err_em"],
    "--",
    linewidth=1.5,
    label="González EM — train k (70%)"
)

axes[0].semilogy(
    t_grid,
    test_sweep["H_err_pinn"],
    linewidth=1.8,
    label="PINN — test k (30%)"
)

# axes[0].semilogy(
#     t_grid,
#     test_sweep["H_err_em"],
#     "--",
#     linewidth=1.5,
#     label="González EM — test k (30%)"
# )

axes[0].set_xlabel("Time")
axes[0].set_ylabel(r"$|H(t)-H(0)|$")
axes[0].set_title("Hamiltonian Conservation Error")
axes[0].grid(True, which="both", alpha=0.3)
axes[0].legend(fontsize=8)


# ===============================================================
# 2. Angular momentum conservation error
# ===============================================================

axes[1].semilogy(
    t_grid,
    train_sweep["L_err_pinn"],
    linewidth=1.8,
    label="PINN — train k (70%)"
)

axes[1].semilogy(
    t_grid,
    train_sweep["L_err_em"],
    "--",
    linewidth=1.5,
    label="González EM — train k (70%)"
)

axes[1].semilogy(
    t_grid,
    test_sweep["L_err_pinn"],
    linewidth=1.8,
    label="PINN — test k (30%)"
)

# axes[1].semilogy(
#     t_grid,
#     test_sweep["L_err_em"],
#     "--",
#     linewidth=1.5,
#     label="González EM — test k (30%)"
# )

axes[1].set_xlabel("Time")
axes[1].set_ylabel(r"$|L(t)-L(0)|$")
axes[1].set_title("Angular Momentum Conservation Error")
axes[1].grid(True, which="both", alpha=0.3)
axes[1].legend(fontsize=8)


# ===============================================================
# 3. Training history
# ===============================================================

axes[2].semilogy(
    train_losses,
    linewidth=1.8,
    label="Train k (70%)"
)

axes[2].semilogy(
    test_losses,
    linewidth=1.8,
    label="Test k (30%)"
)

# axes[2].axvline(
#     best_step,
#     linestyle="--",
#     linewidth=1.5,
#     label=f"Best @ step {best_step}"
# )

axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Loss")
axes[2].set_title("Training History")
axes[2].grid(True, which="both", alpha=0.3)
axes[2].legend(fontsize=8)


# ===============================================================
# Save
# ===============================================================

fig.suptitle(
    "Parameterized PINN: Random 70% Training k vs 30% Unseen k",
    fontsize=14
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig(
    training_output_dir /
    "consolidated_training_and_conservation.png",
    dpi=150
)

plt.close(fig)

print(
    "Saved consolidated training/conservation plot to:",
    training_output_dir /
    "consolidated_training_and_conservation.png"
)
# print("\n===== Sweep Metric Sizes =====")

# print("Train:")
# print("  H residual :", len(train_sweep["per_k_hres"]))
# print("  H error    :", len(train_sweep["per_k_herr"]))
# print("  P error    :", len(train_sweep["per_k_perr"]))
# print("  L error    :", len(train_sweep["per_k_lerr"]))
# print("  Eval loss  :", len(train_sweep["per_k_eval_loss"]))

# print("\nTest:")
# # print("  H residual :", len(test_sweep["per_k_hres"]))
# # print("  H error    :", len(test_sweep["per_k_herr"]))
# print("  P error    :", len(test_sweep["per_k_perr"]))
# print("  L error    :", len(test_sweep["per_k_lerr"]))
# print("   Eval loss   :", len(test_sweep["per_k_eval_loss"]))




# ===============================================================
# Per-k_test folders/plots, reuse trajectories already
# computed in the sweep instead of referencing undefined z_pinn)
# ===============================================================


# for k_test in K_test:
# # EM trajectory
#     z_pinn, z_em = test_sweep["trajectories"][float(k_test)]

#     # Hamiltonian
#     H_pinn = hamiltonian_numpy(z_pinn, k_test)
#     H_em = hamiltonian_numpy(z_em, k_test)
    

#     # Linear Momentum
#     P_pinn = linear_momentum_numpy(z_pinn)
#     P_em = linear_momentum_numpy(z_em)
    

#     # Angular Momentum
#     L_pinn = angular_momentum_numpy(z_pinn)
#     L_em = angular_momentum_numpy(z_em)
   

#     # Trajectory Errors
#     err_pinn = diagnostics.trajectory_error(z_pinn, z_em)
#     # err_em = diagnostics.trajectory_error(z_em, z_scipy)


#     print()
#     print("===================================================")
#     print(f"Trajectory Accuracy (test_k={k_test})")
#     print("===================================================")
    
#     rms_error = diagnostics.rms_error(err_pinn)
#     print("PINN RMS Error :", rms_error)
#     max_error = diagnostics.max_error(err_pinn)
#     print("PINN Max Error :", max_error)

    
# # print("EM RMS Error   :", diagnostics.rms_error(err_em))
# # print("EM Max Error   :", diagnostics.max_error(err_em))

   

#     print()
#     print("===================================================")
#     print("Hamiltonian Conservation")
#     print("===================================================")
   

#     ham_error = diagnostics.max_error(np.abs(H_pinn - H_pinn[0]))
#     print("PINN :", ham_error)
#     print("EM   :", diagnostics.max_error(np.abs(H_em - H_em[0])))
    

#     print()
#     print("===================================================")
#     print("Linear Momentum Conservation")
#     print("===================================================")
   

#     linear_error = diagnostics.max_error(
#         np.linalg.norm(P_pinn - P_pinn[0], axis=1)
#     )
#     print("PINN :", linear_error)
#     print("EM   :", diagnostics.max_error(np.linalg.norm(P_em - P_em[0], axis=1)))
    


#     print()
#     print("===================================================")
#     print("Angular Momentum Conservation")
#     print("===================================================")
   

#     angular_error = diagnostics.max_error(np.abs(L_pinn - L_pinn[0]))
#     print("PINN :", angular_error)
#     print("EM   :", diagnostics.max_error(np.abs(L_em - L_em[0])))

    
    
    
#     # ===============================================================
#     # Error Arrays for Plotting
#     # ===============================================================

#     # Hamiltonian errors
#     H_err_pinn = np.abs(H_pinn - H_pinn[0])
#     H_err_em = np.abs(H_em - H_em[0])
    
#     # Linear momentum errors
#     P_err_pinn = np.linalg.norm(P_pinn - P_pinn[0], axis=1)
#     P_err_em = np.linalg.norm(P_em - P_em[0], axis=1)
    

#     # Angular momentum errors
#     L_err_pinn = np.abs(L_pinn - L_pinn[0])
#     L_err_em = np.abs(L_em - L_em[0])
   
   
    
#     # BOTH plots, every folder
#     plot_training_results(
#         train_losses,
#         test_losses,
#         best_step, 

#         train_eq_losses,
#         train_ham_losses,
#         train_mom_losses,
#         train_angular_losses,

#         test_eq_losses,
#         test_ham_losses,
#         test_mom_losses,
#         test_angular_losses,

#         t_grid,
#         z_pinn,
#         prediction_output_dir,
#         k_test,
#     )
#     plot_conservation_errors(
#         t_grid,
#         H_err_pinn,
#         H_err_em,
#         P_err_pinn,
#         P_err_em,
#         L_err_pinn,
#         L_err_em,
#         prediction_output_dir,
#         k_test,
#     )

#     append_experiment_log(
#         experiment=EXPERIMENT,
#         rms_error=rms_error,
#         max_error=max_error,
#         h_error=ham_error,
#         p_error=linear_error,
#         l_error=angular_error,
#         best_train_loss=best_train_loss_value,
#         best_test_loss=best_test_loss_value,
#         best_train_step=best_train_step_value,
#         best_test_step=best_test_step_value,
#         folder_name=output_dir.name,
#     )

# ===============================================================
# Training-loss-vs-testing-loss summary plot, reuse sweep,
# no more undefined K_TEST_SET / z_pinn)
# ===============================================================
# fig, ax = plt.subplots(figsize=(7, 5))
# ax.axhline(best_train_loss_value, color="tab:blue", linestyle="--", label="Best training loss")
# ax.axhline(best_test_loss_value, color="tab:orange", linestyle="--", label="Best validation loss")
# ax.plot(
#     K_test,
#     test_sweep["per_k_eval_loss"],
#     marker="o",
#     color="tab:green",
#     label="PINN evaluation loss",
# )
# ax.set_yscale("log")
# # ax.set_yscale("linear")
# ax.set_xlabel("Testing spring constant")

# # ax.set_ylabel("Loss (linear scale)")
# ax.set_ylabel("Loss (log scale)")
# ax.set_title("Best optimization losses and PINN evaluation loss")
# ax.legend(fontsize=8)
# ax.grid(True, which="both", alpha=0.3)
# fig.tight_layout()
 
# loss_plot_dir = create_experiment_folder(dict(EXPERIMENT, name=f'{EXPERIMENT["name"]}_train_vs_test_loss'))
# fig.savefig(loss_plot_dir / "train_vs_test_loss.png", dpi=150)
# plt.close(fig)
# print(f"Saved Best optimization losses and PINN evaluation loss plot to {loss_plot_dir}")
 
 
# ===============================================================
# COMPARISON BOX PLOT
# Comparison of prediction errors on the training (70%) and
# testing (30%) spring-constant sets from a single random split.
# One subplot is shown for each error metric, with an independent
# logarithmic y-axis for improved readability.
# ===============================================================

def _approx_mode(arr, bins=50):
    """Continuous-data stand-in for a statistical mode: the center of
    the histogram bin with the highest count. A literal mode is not
    meaningful for continuous floating-point errors."""

   
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan
    hist, edges = np.histogram(arr, bins=bins)
    i = hist.argmax()
    return 0.5 * (edges[i] + edges[i + 1])
 
 
def plot_train_vs_test_error_boxplot( 
    train_sweep,
    test_sweep,
    boxplot_dir,):
    panels = [
        ("Trajectory RMS error", "per_k_rms"),
        ("Hamiltonian residual", "per_k_hres"),
        ("Hamiltonian error", "per_k_herr"),
        # ("Linear momentum error", "per_k_perr"),
        ("Angular momentum error", "per_k_lerr"),
        ("PINN evaluation loss", "per_k_eval_loss"),
        ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()
    stats_rows = []
 
    for ax, (title, key) in zip(axes, panels):
        tr_arr = train_sweep[key]
        te_arr = test_sweep[key]
 
        bp = ax.boxplot(
            [tr_arr, te_arr],
            positions=[1, 2],
            widths=0.5,
            showmeans=True,
            patch_artist=True,    
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["train k\n(70%)", "test k\n(30%)"])
        
        for patch, color in zip(bp["boxes"], ["tab:blue", "tab:orange"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
 
        #  Only use a log scale if the data is strictly positive and
        # spans more than ~2 orders of magnitude -- otherwise a log
        # axis on a near-constant array (e.g. momentum ~1e-17) just
        # produces a meaningless flat line.
        all_vals = np.concatenate([tr_arr, te_arr])
        all_vals = all_vals[np.isfinite(all_vals)]
        all_vals = all_vals[all_vals > 0]

        if all_vals.size > 0:
            ax.set_yscale("log")
        else:
            ax.set_yscale("linear")
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="both", axis="y", alpha=0.3)
 
        for arr, label in [(tr_arr, "train k"), (te_arr, "test k")]:
            stats_rows.append({
                "error_type": title,
                "group": label,
                "mean": np.mean(arr),
                "median": np.median(arr),
                "mode": _approx_mode(arr),
                "n": arr.shape[0],
            })
    
    # Hide any unused subplot slots (e.g. the 6th slot in a 2x3 grid
    # when only 5 panels are active — previously the "Linear momentum
    # error" panel, now removed).
    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(
        f" Prediction performance for a single random 70/30% train-test split"
        ,
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(boxplot_dir / "train_vs_test_error_boxplot.png", dpi=150)
    plt.close(fig)
 
    # Print a clean stats table instead of cramming mean/median/mode
    # as overlapping text onto the plot itself.
    print("\n===== Train-k vs Test-k error statistics =====")
    header = f"{'error_type':<24}{'group':<10}{'mean':>12}{'median':>12}{'mode':>12}{'n':>10}"
    print(header)
    print("-" * len(header))
    for row in stats_rows:
        print(f"{row['error_type']:<24}{row['group']:<10}"
              f"{row['mean']:>12.3e}{row['median']:>12.3e}{row['mode']:>12.3e}{row['n']:>10d}")
 
    return stats_rows
 
 
boxplot_dir = create_experiment_folder(dict(EXPERIMENT, name=f'{EXPERIMENT["name"]}_prediction_boxplot'))
write_description(boxplot_dir, EXPERIMENT)
save_config(boxplot_dir, EXPERIMENT)
boxplot_stats = plot_train_vs_test_error_boxplot( 
    train_sweep,
    test_sweep,
    boxplot_dir,)
print(f"Saved train-vs-test prediction error box plot to {boxplot_dir}")
 



 













