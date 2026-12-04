import numpy as np
import torch

# ===============================================================
# Problem setup: planar anharmonic triatomic chain (O-C-O), d = 2
# ===============================================================
# Particles : 1 (mass m), 2 (mass M, centre), 3 (mass m), positions in R^2
#
# State ordering (12 components):
#   z = [q1x, q1y, q2x, q2y, q3x, q3y,
#        p1x, p1y, p2x, p2y, p3x, p3y]
#
# Hamiltonian, Eq. (22):
#   H = |p1|^2/(2m) + |p2|^2/(2M) + |p3|^2/(2m)
#       + V(q2 - q1; k) + V(q3 - q2; k)
#
# Bond potential, Eq. (23), with the FIXED equilibrium vector r0:
#   V(dq; k) = (k/2) rho^2 + (alpha/3) rho^3 + (beta/4) rho^4,
#   rho = || dq - r0 ||          (vector offset, NOT ||dq|| - r0)
#
# Equations of motion (b_1 = q2 - q1, b_2 = q3 - q2, x_j = b_j - r0,
# rho_j = ||x_j||, phi(rho) = k + alpha*rho + beta*rho^2):
#   dp1/dt =  phi(rho_1) x_1
#   dp2/dt = -phi(rho_1) x_1 + phi(rho_2) x_2
#   dp3/dt = -phi(rho_2) x_2
#
# Conserved quantities for THIS potential:
#   H                 : yes
#   P = p1 + p2 + p3  : yes (internal forces cancel)
#   L = sum q_i x p_i : NO. r0 is a fixed lab-frame vector, so H is not rotation
#                       invariant:  dL/dt = -r0 x (phi(rho_1) x_1 + phi(rho_2) x_2).
# L is therefore a DIAGNOSTIC only (lambda_L = 0, USE_ANGULAR_LOSS = False).
#
# Because the Hessian of V at x = 0 is k*I, every direction has the same stiffness:
# the linearised chain has frequencies 0 (x2), omega1 (x2), omega2 (x2) in d = 2.
# Note rho^3 is even in x, so the cubic term gives no stretch/compress asymmetry.


# ---------------------------------------------------------------
# Physical parameters (shared by the PINN, the EM solver and plots)
# ---------------------------------------------------------------
M_OUTER = 1.0                     # m : outer particles
M_CENTER = 10.0                   # M : central particle
R0 = np.array([1.0, 0.0])         # equilibrium bond VECTOR r0
ALPHA = 0.5                       # cubic coefficient   (placeholder: set to our paper's value)
BETA = 0.5                        # quartic coefficient (placeholder: set to our paper's value)

# Small number added under the square root so that autograd stays finite when a
# bond is exactly at its rest vector (x = 0, which is the case at t = 0 for y0).
_SQRT_EPS = 1e-30

# ===============================================================
# Normal-mode frequencies of the linearised chain, Eqs. (25)-(26)
# ===============================================================
def normal_mode_frequencies_torch(k, m=M_OUTER, M=M_CENTER):
    """
    Returns (omega1, omega2) for a tensor k:
        omega1 = sqrt(k/m)                  symmetric stretch
        omega2 = sqrt(k (1 + 2m/M) / m)     antisymmetric stretch
    """
    omega1 = torch.sqrt(k / m)
    omega2 = torch.sqrt(k * (1.0 + 2.0 * m / M) / m)
    return omega1, omega2


def normal_mode_frequencies_numpy(k, m=M_OUTER, M=M_CENTER):
    k = np.asarray(k, dtype=np.float64)
    return np.sqrt(k / m), np.sqrt(k * (1.0 + 2.0 * m / M) / m)


# ===============================================================
# Bond potential pieces (Torch)
# ===============================================================
def _bond_energy_torch(d, k, alpha, beta):
    x = d - d.new_tensor(R0)                       # offset from the rest vector
    rho2 = (x ** 2).sum(dim=1)
    rho = torch.sqrt(rho2 + _SQRT_EPS)             # ||d - r0||
    return 0.5*k*rho2 + (alpha/3.0)*rho2*rho + (beta/4.0)*rho2**2


def _bond_force_torch(d, k, alpha, beta):
    x = d - d.new_tensor(R0)
    rho = torch.sqrt((x ** 2).sum(dim=1, keepdim=True) + _SQRT_EPS)
    phi = k + alpha*rho + beta*rho**2
    return phi * x                                 # grad_x V = phi(rho) x


# ===============================================================
# Hamiltonian (Torch)
# ===============================================================
def hamiltonian_torch(state, k, m=M_OUTER, M=M_CENTER, alpha=ALPHA, beta=BETA):
    """
    Hamiltonian for PyTorch tensors.

    Parameters
    ----------
    state : torch.Tensor, shape (N, 12)
    k     : float, or tensor of shape (N,) or (N, 1)

    Returns
    -------
    torch.Tensor, shape (N,)
    """
    q1 = state[:, 0:2]
    q2 = state[:, 2:4]
    q3 = state[:, 4:6]
    p1 = state[:, 6:8]
    p2 = state[:, 8:10]
    p3 = state[:, 10:12]

    kinetic = (
        0.5 * p1.pow(2).sum(dim=1) / m
        + 0.5 * p2.pow(2).sum(dim=1) / M
        + 0.5 * p3.pow(2).sum(dim=1) / m
    )

    if torch.is_tensor(k):
        k = k.to(state.device).reshape(-1)

    d1 = q2 - q1
    d2 = q3 - q2

    potential = (
        _bond_energy_torch(d1, k, alpha, beta)
        + _bond_energy_torch(d2, k, alpha, beta)
    )

    return kinetic + potential


# ===============================================================
# Hamiltonian vector field (Torch)
# ===============================================================
def rhs_torch(state, k, m=M_OUTER, M=M_CENTER, alpha=ALPHA, beta=BETA):
    """
    dz/dt = J grad H(z) for the anharmonic chain.

    Parameters
    ----------
    state : tensor (N, 12)
    k     : float, or tensor of shape (N,) or (N, 1)

    Returns
    -------
    tensor (N, 12), same ordering as `state`.
    """
    q1 = state[:, 0:2]
    q2 = state[:, 2:4]
    q3 = state[:, 4:6]
    p1 = state[:, 6:8]
    p2 = state[:, 8:10]
    p3 = state[:, 10:12]

    if torch.is_tensor(k):
        k = k.to(state.device).reshape(-1, 1)

    d1 = q2 - q1
    d2 = q3 - q2

    F1 = _bond_force_torch(d1, k, alpha, beta)
    F2 = _bond_force_torch(d2, k, alpha, beta)

    dq1 = p1 / m
    dq2 = p2 / M
    dq3 = p3 / m
    dp1 = F1
    dp2 = -F1 + F2
    dp3 = -F2

    return torch.cat([dq1, dq2, dq3, dp1, dp2, dp3], dim=1)


# ===============================================================
# Hamiltonian (NumPy)
# ===============================================================
def _bond_energy_numpy(d, k, alpha, beta):
    x = d - R0
    rho2 = np.sum(x ** 2, axis=1)
    rho = np.sqrt(rho2)
    return 0.5*k*rho2 + (alpha/3.0)*rho2*rho + (beta/4.0)*rho2**2


def hamiltonian_numpy(z, k, m=M_OUTER, M=M_CENTER, alpha=ALPHA, beta=BETA):
    """
    Hamiltonian for NumPy arrays, z of shape (N, 12).
    Used for diagnostics and plotting.
    """
    q1 = z[:, 0:2]
    q2 = z[:, 2:4]
    q3 = z[:, 4:6]
    p1 = z[:, 6:8]
    p2 = z[:, 8:10]
    p3 = z[:, 10:12]

    kinetic = (
        0.5 * np.sum(p1 ** 2, axis=1) / m
        + 0.5 * np.sum(p2 ** 2, axis=1) / M
        + 0.5 * np.sum(p3 ** 2, axis=1) / m
    )

    if isinstance(k, np.ndarray):
        k = k.reshape(-1)

    d1 = q2 - q1
    d2 = q3 - q2

    potential = (
        _bond_energy_numpy(d1, k, alpha, beta)
        + _bond_energy_numpy(d2, k, alpha, beta)
    )

    return kinetic + potential


# ===============================================================
# Linear Momentum (Torch)
# ===============================================================
def linear_momentum_torch(state):
    """
    Total linear momentum P = p1 + p2 + p3.

    state : tensor of shape (N, 12)
    Returns tensor of shape (N, 2): [Px, Py]
    """
    p1 = state[:, 6:8]
    p2 = state[:, 8:10]
    p3 = state[:, 10:12]

    return p1 + p2 + p3


# ===============================================================
# Linear Momentum (NumPy)
# ===============================================================
def linear_momentum_numpy(z):
    """
    Total linear momentum for NumPy arrays, z of shape (N, 12).
    Returns ndarray of shape (N, 2).
    """
    p1 = z[:, 6:8]
    p2 = z[:, 8:10]
    p3 = z[:, 10:12]

    return p1 + p2 + p3


# ===============================================================
# Angular Momentum (Torch)
# ===============================================================
def angular_momentum_torch(state):
    """
    L = sum_i q_i x p_i (scalar in d = 2).

    Conserved for the rotationally invariant radial bond potential.

    state : tensor of shape (N, 12)
    Returns tensor of shape (N,)
    """
    L = 0.0
    for i in range(3):
        q = state[:, 2 * i:2 * i + 2]
        p = state[:, 6 + 2 * i:6 + 2 * i + 2]
        L = L + q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0]

    return L


# ===============================================================
# Angular Momentum (NumPy)
# ===============================================================
def angular_momentum_numpy(z):
    """
    Total angular momentum for NumPy arrays, z of shape (N, 12).
    Returns ndarray of shape (N,).
    """
    L = 0.0
    for i in range(3):
        q = z[:, 2 * i:2 * i + 2]
        p = z[:, 6 + 2 * i:6 + 2 * i + 2]
        L = L + q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0]

    return L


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


# def finite_diff_state_derivative(state, t):
#     """
#     Central-difference estimate of d(state)/dt along dim 0.

#     Assumes every row of `state` was evaluated at the SAME k and rows
#     are ordered by strictly increasing t. Do NOT call this on a batch
#     where k varies across rows (use grad_state for that -- autograd
#     differentiates each sample independently, so it's unaffected by
#     other samples in the batch having a different k).
#     """
#     t = t.squeeze(-1)
#     deriv = torch.empty_like(state)

#     # Boundary points: one-sided differences (no interior neighbor)
#     deriv[0] = (state[1] - state[0]) / (t[1] - t[0])
#     deriv[-1] = (state[-1] - state[-2]) / (t[-1] - t[-2])

#     # Interior points: true central difference
#     if state.shape[0] > 2:
#         dt_central = (t[2:] - t[:-2]).unsqueeze(1)            # t[i+1] - t[i-1]
#         deriv[1:-1] = (state[2:] - state[:-2]) / dt_central   # state[i+1] - state[i-1]

#     return deriv


# ===============================================================
# Hamiltonian vector field (NumPy, for scipy.integrate.solve_ivp)
# ===============================================================
def rhs_numpy(t, y, k, m=M_OUTER, M=M_CENTER, alpha=ALPHA, beta=BETA):
    q1 = y[0:2]
    q2 = y[2:4]
    q3 = y[4:6]
    p1 = y[6:8]
    p2 = y[8:10]
    p3 = y[10:12]

    x1 = q2 - q1 - R0
    x2 = q3 - q2 - R0
    rho1 = np.linalg.norm(x1)
    rho2 = np.linalg.norm(x2)
    F1 = (k + alpha*rho1 + beta*rho1**2) * x1
    F2 = (k + alpha*rho2 + beta*rho2**2) * x2

    dq1 = p1 / m
    dq2 = p2 / M
    dq3 = p3 / m
    dp1 = F1
    dp2 = -F1 + F2
    dp3 = -F2

    return np.concatenate([dq1, dq2, dq3, dp1, dp2, dp3])