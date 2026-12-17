import numpy as np
import torch
# -----------------------------
# Problem setup
# -----------------------------
# State ordering:
# [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]
# Hamiltonian:
# H(q, p) = 1/2 ||p1||^2 + 1/2 ||p2||^2 + (k/2) ||q1 - q2||^2
# This preserves total momentum because the force is internal.
# Spring constant


# ===============================================================
# Hamiltonian (Torch)
# ===============================================================
def hamiltonian_torch(state, k):
    """
    Hamiltonian for PyTorch tensors.

    Parameters
    ----------
    state : torch.Tensor
        Shape (N,8)

    k : float or torch.Tensor
        Spring constant.
        Can be
            scalar
        or
            tensor of shape (N,) or (N,1)

    Returns
    -------
    torch.Tensor
        Hamiltonian of shape (N,)
    """

    q1 = state[:, :2]
    q2 = state[:, 2:4]
    p1 = state[:, 4:6]
    p2 = state[:, 6:8]

    kinetic = 0.5 * (
        p1.pow(2).sum(dim=1)
        + p2.pow(2).sum(dim=1)
    )
    if torch.is_tensor(k):
        k = k.to(state.device).reshape(-1)
    potential =(
         0.5 * k * ((q1 - q2).pow(2).sum(dim=1))
    )

    return kinetic + potential



# ===============================================================
# Hamiltonian (NumPy)
# ===============================================================
def hamiltonian_numpy(z, k):
    """
    Hamiltonian for NumPy arrays.
    Used for diagnostics and plotting.
    """

    q1 = z[:, 0:2]
    q2 = z[:, 2:4]
    p1 = z[:, 4:6]
    p2 = z[:, 6:8]

    kinetic = (
        0.5 * np.sum(p1**2, axis=1)
        + 0.5 * np.sum(p2**2, axis=1)
    )

    if isinstance(k,np.ndarray):
        k = k.reshape(-1)

    potential = (
        0.5 * k * np.sum((q1 - q2)**2, axis=1)
    )

    return kinetic + potential

# ===============================================================
# Linear Momentum (Torch)
# ===============================================================

def linear_momentum_torch(state):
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

# ===============================================================
# Linear Momentum (NumPy)
# ===============================================================
def linear_momentum_numpy(z):
    """
    Total linear momentum for NumPy arrays.

    Parameters
    ----------
    z : ndarray, shape (N, 8)

    Returns
    -------
    ndarray, shape (N, 2)
    """

    p1 = z[:, 4:6]
    p2 = z[:, 6:8]

    return p1 + p2

# ===============================================================
# Angular Momentum (Torch)
# ===============================================================
 
def angular_momentum_torch(state):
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


# ===============================================================
# Angular Momentum (NumPy)
# ===============================================================
def angular_momentum_numpy(z):
    """
    Total angular momentum for NumPy arrays.

    Parameters
    ----------
    z : ndarray, shape (N, 8)

    Returns
    -------
    ndarray, shape (N,)
    """

    q1 = z[:, 0:2]
    q2 = z[:, 2:4]

    p1 = z[:, 4:6]
    p2 = z[:, 6:8]

    L1 = q1[:, 0] * p1[:, 1] - q1[:, 1] * p1[:, 0]
    L2 = q2[:, 0] * p2[:, 1] - q2[:, 1] * p2[:, 0]

    return L1 + L2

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
#     t = t.squeeze(-1)
#     dt = torch.diff(t)
#     ds = torch.diff(state, dim=0)
#     deriv = torch.empty_like(state)
#     deriv[0] = ds[0] / dt[0]
#     deriv[-1] = ds[-1] / dt[-1]
#     if state.shape[0] > 2:
#         deriv[1:-1] = ds[1:] / dt[1:].unsqueeze(1)
#     return deriv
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
 
def rhs_numpy(t, y, k):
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