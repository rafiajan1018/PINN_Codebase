import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib

import diagnostics
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from em_scheme import energy_momentum_solver

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

# ===============================================================
# Configuration
# ===============================================================

# Training
num_epochs = 1000
learning_rate = 1e-3
grad_clip_max_norm = 1.0
# L-BFGS refinement (stage 2, starts from the best Adam checkpoint)
lbfgs_steps = 50
lbfgs_max_iter = 20
lbfgs_history_size = 50
# Loss weights
lambda_eq = 0.333
lambda_H = 0.222
lambda_P = 0.222
lambda_L = 0.222

# Causal weighting (Wang et al.) - forces early times to be fit
# before later times are allowed to dominate the loss
# causal_eps = 2.0

# -----------------------------
# Loss normalization constants (filled in at step 0)
# -----------------------------
# loss_norm = {"eq": None, "H": None, "P": None, "L": None}
# norm_eps = 1e-12  # avoid divide-by-zero if a term starts at ~0


# Time domain
t_end = 2.0            # final, full target domain
# t_end_start = 2.0        # training window width at epoch 0
# curriculum_epochs = 12000  # epoch at which window reaches t_end (then held fixed)
num_train_points = 250   # collocation points (resampled uniformly at random each epoch)
num_eval_points = 300

# Spring constant
k = 1.0

# SciPy Solver
solver_method = "DOP853"
solver_rtol = 1e-8
solver_atol = 1e-10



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
            nn.Linear(1,128),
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
                
    def forward(self,t):
        f_t = 1.0 - torch.exp(-t)

        raw = self.net(t)                              # (N, 6): q1, q2, p1 corrections
        state6 = self.init_state[:, :6] + f_t * raw     # q1, q2, p1 satisfy IC as before

        p1 = state6[:, 4:6]
        p2 = self.P0 - p1                                # hard constraint: P(t)=P0, always

        return torch.cat([state6, p2], dim=1)            # (N, 8): q1, q2, p1, p2

    

def grad_state(state, t):
    grads = []
    for i in range(state.shape[1]):
        g = torch.autograd.grad(
            state[:, i].sum(),
            t,
            create_graph=True,
            retain_graph=True,
        )[0]
        grads.append(g)
    return torch.cat(grads, dim=1)


def finite_diff_state_derivative(state, t):
    t = t.squeeze(-1)
    dt = torch.diff(t)
    ds = torch.diff(state, dim=0)
    deriv = torch.empty_like(state)
    deriv[0] = ds[0] / dt[0]
    deriv[-1] = ds[-1] / dt[-1]
    if state.shape[0] > 2:
        deriv[1:-1] = (state[2:] - state[:-2]) / (t[2:] - t[:-2]).unsqueeze(1)
    return deriv


def hamiltonian(state, k_val):
    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    kinetic = 0.5 * (p1.pow(2).sum(dim=1) + p2.pow(2).sum(dim=1))
    potential = 0.5 * k_val * ((q1 - q2).pow(2).sum(dim=1))
    return kinetic + potential

def linear_momentum(state):
    """
    Total linear momentum of the two-particle Hamiltonian system.

    Parameters
    ----------
    state : tensor of shape (N, 8)

    Returns
    -------
    tensor of shape (N, 2)
        [Px, Py]
    """

    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    P = p1 + p2

    return P
 
def angular_momentum(state):
    """
    Total angular momentum (scalar) of the two-particle Hamiltonian system.

    Parameters
    ----------
    state : tensor of shape (N, 8)

    Returns
    -------
    tensor of shape (N,)
    """

    q1 = state[:, 0:2]
    q2 = state[:, 2:4]

    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    L1 = q1[:, 0] * p1[:, 1] - q1[:, 1] * p1[:, 0]
    L2 = q2[:, 0] * p2[:, 1] - q2[:, 1] * p2[:, 0]

    L = L1 + L2

    return L

def rhs_numpy(t, y):
    q1 = y[:2]
    q2 = y[2:4]
    p1 = y[4:6]
    p2 = y[6:8]

    diff = q1 - q2
    dq1 = p1
    dq2 = p2
    dp1 = -k * diff
    dp2 = +k * diff

    return np.concatenate([dq1, dq2, dp1, dp2])


# def current_t_end(step):
#     """
#     Curriculum schedule: linearly grow the training window from
#     t_end_start (at step 0) to t_end (at step curriculum_epochs),
#     then hold it fixed at the full domain for the rest of training.
#     """
#     if step >= curriculum_epochs:
#         return t_end
#     frac = step / curriculum_epochs
#     return t_end_start + frac * (t_end - t_end_start)


# -----------------------------
# Training
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

init_state_torch = torch.tensor( y0.reshape(1,-1), dtype=torch.float64, device=device)

model = PINN(init_state_torch).to(device)

# def init_weights(m):
#   if isinstance(m, nn.Linear):
#      nn.init.xavier_uniform_(m.weight)
#      nn.init.zeros_(m.bias)
# model.apply(init_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau( optimizer,factor=0.5, patience=300)

# init_state_torch = torch.tensor(y0.reshape(1, -1), dtype=torch.float64, device=device)
# init_state_torch = init_state_torch.requires_grad_(True)
H0 = hamiltonian(init_state_torch, k).mean().detach()
P0 = linear_momentum(init_state_torch).detach()
L0 = angular_momentum(init_state_torch).detach()
train_losses = []
test_losses = []
eq_losses = []
ham_losses = []
linear_momentum_losses = []
angular_momentum_losses = []
# Train-side component tracking (previously only test-side components were tracked)
train_eq_losses = []
train_ham_losses = []
train_mom_losses = []
train_angular_losses = []

def evaluate_test():
    """Evaluate all loss components on the fixed test grid (no grad)."""
    test_t = torch.linspace(0.0, t_end, num_eval_points, dtype=torch.float64, device=device).reshape(-1, 1)

    with torch.no_grad():
        test_state = model(test_t)
        test_state_dt = finite_diff_state_derivative(test_state, test_t)

        q1_t = test_state[:, :2]
        q2_t = test_state[:, 2:4]
        p1_t = test_state[:, 4:6]
        p2_t = test_state[:, 6:8]
        diff_t = q1_t - q2_t
        rhs_t = torch.cat([p1_t, p2_t, -k * diff_t, k * diff_t], dim=1)

        test_eq_loss = ((test_state_dt - rhs_t) ** 2).mean()
        test_ham_loss = ((hamiltonian(test_state, k) - H0) ** 2).mean()
        test_mom_loss = ((linear_momentum(test_state) - P0) ** 2).mean()
        test_angular_loss = ((angular_momentum(test_state) - L0) ** 2).mean()

        test_loss = (lambda_eq * test_eq_loss + lambda_H * test_ham_loss + lambda_L * test_angular_loss)

    return test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss


# ---- Track best model ----
best_test_loss = float("inf")
best_step = -1
best_train_loss = float("inf")
best_train_step = -1
best_model_state = None

# train_t = None  # will be (re)sampled each epoch inside the loop, per the curriculum

for step in range(num_epochs):

    train_t = torch.rand(num_train_points, 1, dtype=torch.float64, device=device) * t_end
    train_t.requires_grad_(True)
    
    state = model(train_t)
    state_dt = grad_state(state, train_t)

     
    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    diff = q1 - q2
    rhs = torch.cat([p1, p2, -k * diff, k * diff], dim=1)

    # ---- per-point squared residual (kept unreduced for causal weighting) ----
    # eq_res_sq = (state_dt - rhs).pow(2).sum(dim=1)

    # with torch.no_grad():
    #     cum_res = torch.cumsum(eq_res_sq, dim=0)
    #     causal_w = torch.exp(-causal_eps * (cum_res - cum_res[0]))

    eq_loss = ((state_dt - rhs) ** 2).mean()
    H = hamiltonian(state, k)
    ham_loss = ((H - H0) ** 2).mean()
    P = linear_momentum(state)
    mom_loss = ((P - P0) ** 2).mean()
    L = angular_momentum(state)
    angular_loss = ((L - L0)**2).mean()
    # t0 = torch.zeros(1, 1, dtype=torch.float64, device=device)
    # state0 = model(t0)
    # ic_loss = ((state0 - init_state_torch) ** 2).mean()

     # ---- capture normalization constants once, at step 0 ----
    # if step == 0:
    #     loss_norm["eq"] = eq_loss.item() + norm_eps
    #     loss_norm["H"]  = ham_loss.item() + norm_eps
    #     loss_norm["P"]  = mom_loss.item() + norm_eps
    #     loss_norm["L"]  = angular_loss.item() + norm_eps
    #     print("Initial raw loss magnitudes:")
    #     print(f"  eq_loss  = {loss_norm['eq']:.4e}")
    #     print(f"  ham_loss = {loss_norm['H']:.4e}")
    #     print(f"  mom_loss = {loss_norm['P']:.4e}")
    #     print(f"  ang_loss = {loss_norm['L']:.4e}")

    # ---- normalized losses (each ~O(1) at step 0) ----
    # eq_loss_n      = eq_loss      / loss_norm["eq"]
    # ham_loss_n     = ham_loss     / loss_norm["H"]
    # mom_loss_n     = mom_loss     / loss_norm["P"]
    # angular_loss_n = angular_loss / loss_norm["L"]
    
    
    
    
    
    # mom_loss is intentionally excluded: momentum conservation is now a hard
    # architectural constraint (p2 = P0 - p1), not a penalized soft term.
    # Still computed above for logging/diagnostic purposes only.
    train_loss = (lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss)

    optimizer.zero_grad(set_to_none=True)
    train_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
    optimizer.step()
    # scheduler.step(train_loss.item())

    test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss = evaluate_test()

    train_losses.append(train_loss.item())
    test_losses.append(test_loss.item())
    eq_losses.append(test_eq_loss.item())
    ham_losses.append(test_ham_loss.item())
    linear_momentum_losses.append(test_mom_loss.item())
    angular_momentum_losses.append(test_angular_loss.item())
    train_eq_losses.append(eq_loss.item())
    train_ham_losses.append(ham_loss.item())
    train_mom_losses.append(mom_loss.item())
    train_angular_losses.append(angular_loss.item())


    # ---- Save best model checkpoint (by test loss) ----
    if test_loss.item() < best_test_loss:
        best_test_loss = test_loss.item()
        best_step = step
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ---- Track best training epoch (by train loss) ----
    if train_loss.item() < best_train_loss:
        best_train_loss = train_loss.item()
        best_train_step = step


    if step % 1 == 0:
        print(
            f"step {step:4d} | train={train_loss.item():.4e} | test={test_loss.item():.4e}"
            # f"| raw eq={eq_loss.item():.3e} H={ham_loss.item():.3e} "
            # f"P={mom_loss.item():.3e} L={angular_loss.item():.3e}"
        )
        
print(f"\nBest test loss after Adam = {best_test_loss:.4e} at step {best_step}")
print(f"Best train loss after Adam = {best_train_loss:.4e} at step {best_train_step}")

# -----------------------------
# Stage 2: L-BFGS refinement from the best Adam checkpoint
# -----------------------------
model.load_state_dict(best_model_state)

# L-BFGS line search needs a deterministic objective, so use a fixed grid
lbfgs_t = torch.linspace(0.0, t_end, num_train_points, dtype=torch.float64, device=device).reshape(-1, 1)
lbfgs_t.requires_grad_(True)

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

    state = model(lbfgs_t)
    state_dt = grad_state(state, lbfgs_t)

    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]
    diff = q1 - q2
    rhs = torch.cat([p1, p2, -k * diff, k * diff], dim=1)

    eq_loss = ((state_dt - rhs) ** 2).mean()
    ham_loss = ((hamiltonian(state, k) - H0) ** 2).mean()
    mom_loss = ((linear_momentum(state) - P0) ** 2).mean()
    angular_loss = ((angular_momentum(state) - L0) ** 2).mean()

    lbfgs_last["eq"] = eq_loss.item()
    lbfgs_last["ham"] = ham_loss.item()
    lbfgs_last["mom"] = mom_loss.item()
    lbfgs_last["ang"] = angular_loss.item()

    loss = (lambda_eq * eq_loss + lambda_H * ham_loss + lambda_L * angular_loss)
    loss.backward()
    return loss

for lbfgs_step in range(lbfgs_steps):
    train_loss = optimizer_lbfgs.step(lbfgs_closure)

    test_loss, test_eq_loss, test_ham_loss, test_mom_loss, test_angular_loss = evaluate_test()

    step = num_epochs + lbfgs_step
    train_losses.append(train_loss.item())
    test_losses.append(test_loss.item())
    eq_losses.append(test_eq_loss.item())
    ham_losses.append(test_ham_loss.item())
    linear_momentum_losses.append(test_mom_loss.item())
    angular_momentum_losses.append(test_angular_loss.item())
    train_eq_losses.append(lbfgs_last["eq"])
    train_ham_losses.append(lbfgs_last["ham"])
    train_mom_losses.append(lbfgs_last["mom"])
    train_angular_losses.append(lbfgs_last["ang"])

    if test_loss.item() < best_test_loss:
        best_test_loss = test_loss.item()
        best_step = step
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    if train_loss.item() < best_train_loss:
        best_train_loss = train_loss.item()
        best_train_step = step

    print(f"lbfgs {lbfgs_step:4d} | train={train_loss.item():.4e} | test={test_loss.item():.4e}")

print(f"\nBest test loss = {best_test_loss:.4e} at step {best_step}")
print(f"Best train loss = {best_train_loss:.4e} at step {best_train_step}")

# Load best model weights before generating final comparison plots
model.load_state_dict(best_model_state)

with torch.no_grad():
    final_t = torch.linspace(0.0, t_end, num_eval_points, dtype=torch.float64, device=device).reshape(-1, 1)
    final_state = model(final_t)
    final_state_dt = finite_diff_state_derivative(final_state, final_t)

    fq1, fq2, fp1, fp2 = final_state[:, :2], final_state[:, 2:4], final_state[:, 4:6], final_state[:, 6:8]
    fdiff = fq1 - fq2
    final_rhs = torch.cat([fp1, fp2, -k * fdiff, k * fdiff], dim=1)

    final_eq_loss = ((final_state_dt - final_rhs) ** 2).mean()
    final_ham_loss = ((hamiltonian(final_state, k) - H0) ** 2).mean()
    final_mom_loss = ((linear_momentum(final_state) - P0) ** 2).mean()
    final_angular_loss = ((angular_momentum(final_state) - L0) ** 2).mean()

print("Final raw loss magnitudes (best checkpoint):")
print(f"  eq_loss  = {final_eq_loss.item():.4e}")
print(f"  ham_loss = {final_ham_loss.item():.4e}")
print(f"  mom_loss = {final_mom_loss.item():.4e}")
print(f"  ang_loss = {final_angular_loss.item():.4e}")
# -----------------------------
# Numerical reference solution
# -----------------------------

t_grid = np.linspace(0.0, t_end, num_eval_points)
sol = solve_ivp(
    rhs_numpy,
    (0.0, t_end),
    y0,
    t_eval=t_grid,
    method=solver_method,
    rtol=solver_rtol,
    atol=solver_atol,
)

# SciPy trajectory
z_scipy = sol.y.T

# EM trajectory
z_em = energy_momentum_solver(y0, t_grid, k)



# -----------------------------
# Compare PINN vs solver
# -----------------------------

with torch.no_grad():
    t_eval = torch.tensor(t_grid, dtype=torch.float64, device=device).reshape(-1, 1)
    z_pinn = model(t_eval).cpu().numpy()
    
# -----------------------------
# Verify trajectories
# -----------------------------
print()
print("Trajectory shapes")
print("-----------------")
print("PINN  :", z_pinn.shape)
print("SciPy :", z_scipy.shape)
print("EM    :", z_em.shape)

# ===============================================================
# Diagnostics
# ===============================================================

# Hamiltonian
H_pinn = diagnostics.hamiltonian(z_pinn, k)
H_scipy = diagnostics.hamiltonian(z_scipy, k)
H_em = diagnostics.hamiltonian(z_em, k)

# Linear Momentum
P_pinn = diagnostics.linear_momentum(z_pinn)
P_scipy = diagnostics.linear_momentum(z_scipy)
P_em = diagnostics.linear_momentum(z_em)

# Angular Momentum
L_pinn = diagnostics.angular_momentum(z_pinn)
L_scipy = diagnostics.angular_momentum(z_scipy)
L_em = diagnostics.angular_momentum(z_em)

# Trajectory Errors
err_pinn = diagnostics.trajectory_error(z_pinn, z_scipy)
err_em = diagnostics.trajectory_error(z_em, z_scipy)

print()
print("===================================================")
print("Trajectory Accuracy")
print("===================================================")

print("PINN RMS Error :", diagnostics.rms_error(err_pinn))
print("PINN Max Error :", diagnostics.max_error(err_pinn))

print()

print("EM RMS Error   :", diagnostics.rms_error(err_em))
print("EM Max Error   :", diagnostics.max_error(err_em))

print()
print("===================================================")
print("Hamiltonian Conservation")
print("===================================================")

print("PINN :", diagnostics.max_error(np.abs(H_pinn - H_pinn[0])))
print("SciPy:", diagnostics.max_error(np.abs(H_scipy - H_scipy[0])))
print("EM   :", diagnostics.max_error(np.abs(H_em - H_em[0])))

print()
print("===================================================")
print("Linear Momentum Conservation")
print("===================================================")

print("PINN :", diagnostics.max_error(np.linalg.norm(P_pinn - P_pinn[0], axis=1)))
print("SciPy:", diagnostics.max_error(np.linalg.norm(P_scipy - P_scipy[0], axis=1)))
print("EM   :", diagnostics.max_error(np.linalg.norm(P_em - P_em[0], axis=1)))


print()
print("===================================================")
print("Angular Momentum Conservation")
print("===================================================")

print("PINN :", diagnostics.max_error(np.abs(L_pinn - L_pinn[0])))
print("SciPy:", diagnostics.max_error(np.abs(L_scipy - L_scipy[0])))
print("EM   :", diagnostics.max_error(np.abs(L_em - L_em[0])))

# ===============================================================
# Error Arrays for Plotting
# ===============================================================

# Hamiltonian errors
H_err_pinn = np.abs(H_pinn - H_pinn[0])
H_err_scipy = np.abs(H_scipy - H_scipy[0])
H_err_em = np.abs(H_em - H_em[0])

# Linear momentum errors
P_err_pinn = np.linalg.norm(P_pinn - P_pinn[0], axis=1)
P_err_scipy = np.linalg.norm(P_scipy - P_scipy[0], axis=1)
P_err_em = np.linalg.norm(P_em - P_em[0], axis=1)

# Angular momentum errors
L_err_pinn = np.abs(L_pinn - L_pinn[0])
L_err_scipy = np.abs(L_scipy - L_scipy[0])
L_err_em = np.abs(L_em - L_em[0])
# -----------------------------
# Plotting
# -----------------------------
os.makedirs("outputs_pure_hybrid", exist_ok=True)
plt.rcParams.update({"font.size": 13})

fig, axes = plt.subplots(1, 2, figsize=(8, 5))

axes[0].plot(train_losses, linewidth=2, label="train loss", color="tab:blue")
axes[0].plot(test_losses, linewidth=2, label="test loss", color="tab:orange")
axes[0].axvline(best_step, color="red", linestyle="--", linewidth=1.5, label=f"best @ step {best_step}")
axes[0].set_yscale("log")
axes[0].set_xlabel("training step")
axes[0].set_ylabel("loss")
axes[0].set_title("Loss history")
axes[0].legend(loc="best")

axes[1].plot(t_grid, z_pinn[:, 0], linewidth=2, label="PINN q1x", color="tab:blue")
axes[1].plot(t_grid, sol.y[0], "--", linewidth=2, label="SciPy q1x", color="tab:blue", alpha=0.6)
axes[1].plot(t_grid, z_pinn[:, 4], linewidth=2, label="PINN p1x", color="tab:orange")
axes[1].plot(t_grid, sol.y[4], "--", linewidth=2, label="SciPy p1x", color="tab:orange", alpha=0.6)
axes[1].set_xlabel("time")
axes[1].set_ylabel("state")
axes[1].set_title("PINN vs SciPy")
axes[1].legend(loc="best")

plt.tight_layout()
plt.savefig("outputs_pure_hybrid/hamiltonian_pinn_results.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/hamiltonian_pinn_results.png")

# ===============================================================
# Phase Portraits
# ===============================================================

fig, axes = plt.subplots(1, 2, figsize=(12,5))

# ---------------------------------------------------------------
# Left subplot : (q1x, p1x)
# ---------------------------------------------------------------

axes[0].plot(z_pinn[:,0], z_pinn[:,4], linewidth=2, label="PINN")
axes[0].plot(z_scipy[:,0], z_scipy[:,4], "--", linewidth=2, label="SciPy")
axes[0].plot(z_em[:,0], z_em[:,4], ":", linewidth=2, label="González EM")
axes[0].set_xlabel(r"$q_{1x}$")
axes[0].set_ylabel(r"$p_{1x}$")
axes[0].set_title(r"$(q_{1x},\,p_{1x})$")
axes[0].grid(True)



# ---------------------------------------------------------------
# Right subplot : (q1y, p1y)
# ---------------------------------------------------------------

axes[1].plot(z_pinn[:,1], z_pinn[:,5], linewidth=2,   label="PINN")
axes[1].plot(z_scipy[:,1], z_scipy[:,5], "--", linewidth=2, label="SciPy")
axes[1].plot(z_em[:,1], z_em[:,5],  ":",  linewidth=2, label="González EM")
axes[1].set_xlabel(r"$q_{1y}$")
axes[1].set_ylabel(r"$p_{1y}$")
axes[1].set_title(r"$(q_{1y},\,p_{1y})$")
axes[1].grid(True)



# ---------------------------------------------------------------
# Figure
# ---------------------------------------------------------------
handles, labels = axes[0].get_legend_handles_labels()
fig.suptitle("Phase Portrait Comparison", fontsize=16, y=1.05)
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.savefig( "outputs_pure_hybrid/phase_portraits.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/phase_portraits.png")


plt.figure(figsize=(8,5))

plt.semilogy(eq_losses, linewidth=2, label="Equation Residual Loss")
plt.semilogy(ham_losses, linewidth=2, label="Hamiltonian Loss")
plt.semilogy(linear_momentum_losses, linewidth=2, label="Linear Momentum Loss")
plt.semilogy(angular_momentum_losses, linewidth=2, label="Angular Momentum Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Test Loss Components")

plt.legend(loc="best")
plt.grid(True)
plt.savefig("outputs_pure_hybrid/hamiltonian_pinn_training_loss.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/hamiltonian_pinn_training_loss.png")

# ===============================================================
# Trajectory Error
# ===============================================================

plt.figure(figsize=(8,5))

plt.semilogy(t_grid, err_pinn, linewidth=2, label="PINN vs SciPy")
plt.semilogy(t_grid, err_em, linewidth=2, label="EM vs SciPy")
plt.xlabel("Time")
plt.ylabel(r"$\|z_{\mathrm{method}}-z_{\mathrm{SciPy}}\|$")
plt.title("Trajectory Error with Respect to the SciPy Reference")
plt.grid(True)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/trajectory_error.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/trajectory_error.png")


# ===============================================================
# Hamiltonian
# ===============================================================

plt.figure(figsize=(8,5))
plt.plot(t_grid, H_pinn, linewidth=2, label="PINN")
plt.plot(t_grid, H_scipy, "--", linewidth=2, label="SciPy")
plt.plot(t_grid, H_em, ":", linewidth=2, label="González EM")
plt.xlabel("Time")
plt.ylabel(r"$H(t)$")
plt.title("Hamiltonian")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/hamiltonian.png", dpi=300)

# ===============================================================
# Hamiltonian Error
# ===============================================================

plt.figure(figsize=(8,5))

plt.semilogy(t_grid, H_err_pinn, linewidth=2, label="PINN")
plt.semilogy(t_grid, H_err_scipy, linewidth=2, label="SciPy")
plt.semilogy(t_grid, H_err_em, linewidth=2, label="González EM")
plt.xlabel("Time")
plt.ylabel(r"$|H(t)-H(0)|$")
plt.title("Hamiltonian Conservation Error")
plt.grid(True)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/hamiltonian_error.png",dpi=300)
print("Saved plot to outputs_pure_hybrid/hamiltonian_error.png")


# ===============================================================
# Linear Momentum
# ===============================================================

fig, axes = plt.subplots(1,2, figsize=(12,5))

# Px
axes[0].plot(t_grid, P_pinn[:,0], linewidth=2, label="PINN")
axes[0].plot(t_grid, P_scipy[:,0], "--", linewidth=2, label="SciPy")
axes[0].plot(t_grid, P_em[:,0], ":", linewidth=2, label="González EM")

axes[0].set_title(r"$P_x$")
axes[0].set_xlabel("Time")
axes[0].set_ylabel(r"$P_x$")
axes[0].grid(True)

# Py
axes[1].plot(t_grid, P_pinn[:,1], linewidth=2, label="PINN")
axes[1].plot(t_grid, P_scipy[:,1], "--", linewidth=2, label="SciPy")
axes[1].plot(t_grid, P_em[:,1], ":", linewidth=2, label="González EM")

axes[1].set_title(r"$P_y$")
axes[1].set_xlabel("Time")
axes[1].set_ylabel(r"$P_y$")
axes[1].grid(True)

for ax in axes:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.6f"))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("outputs_pure_hybrid/linear_momentum.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/linear_momentum.png")

# ===============================================================
# Linear Momentum Conservation Error
# ===============================================================

plt.figure(figsize=(8,5))

plt.semilogy(t_grid, P_err_pinn, linewidth=2, label="PINN")
plt.semilogy(t_grid, P_err_scipy, linewidth=2, label="SciPy")
plt.semilogy(t_grid, P_err_em, linewidth=2, label="González EM")
plt.xlabel("Time")
plt.ylabel(r"$\|P(t)-P(0)\|$")
plt.title("Linear Momentum Conservation Error")
plt.grid(True)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/linear_momentum_error.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/linear_momentum_error.png")

# ===============================================================
# Angular Momentum
# ===============================================================

plt.figure(figsize=(8,5))

plt.plot(t_grid, L_pinn, linewidth=2, label="PINN")
plt.plot(t_grid, L_scipy, "--", linewidth=2, label="SciPy")
plt.plot(t_grid, L_em, ":", linewidth=2, label="González EM")
plt.xlabel("Time")
plt.ylabel("Angular Momentum")
plt.title("Angular Momentum")
plt.grid(True)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/angular_momentum.png", dpi=300)
print("Saved plot to outputs_pure_hybrid/angular_momentum.png")

# ===============================================================
# Angular Momentum Conservation Error
# ===============================================================

plt.figure(figsize=(8,5))

plt.semilogy(t_grid, L_err_pinn, linewidth=2,  label="PINN")
plt.semilogy(t_grid, L_err_scipy, linewidth=2, label="SciPy")
plt.semilogy(t_grid, L_err_em, linewidth=2, label="González EM")
plt.xlabel("Time")
plt.ylabel(r"$|L(t)-L(0)|$")
plt.title("Angular Momentum Conservation Error")
plt.grid(True)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("outputs_pure_hybrid/angular_momentum_error.png",dpi=300)
print("Saved plot to outputs_pure_hybrid/angular_momentum_error.png")
