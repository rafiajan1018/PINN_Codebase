"""
===============================================================
González Energy–Momentum Scheme
Version 1 : Hamiltonian Definition
===============================================================

Hamiltonian system:
    H(q,p) = 1/2 ||p1||²
           + 1/2 ||p2||²
           + (k/2) ||q1-q2||²

State ordering:
    z = [q1x, q1y, q2x, q2y, p1x, p1y, p2x, p2y]

This file will later contain

1. Hamiltonian
2. Hamiltonian Gradient
3. Discrete Gradient
4. Residual Function
5. One EM Step
6. Complete EM Solver
"""

import numpy as np
from scipy.optimize import fsolve

def hamiltonian_np(z, k):
    """
    Hamiltonian of the two-particle spring system.

    Parameters
    ----------
    z : ndarray, shape (8,)
        State vector

    k : float
        Spring stiffness

    Returns
    -------
    float
        Hamiltonian value
    """

    # ----------------------------------------------------------
    # Position vectors
    # ----------------------------------------------------------
    q1 = z[0:2]
    q2 = z[2:4]

    # ----------------------------------------------------------
    # Momentum vectors
    # ----------------------------------------------------------
    p1 = z[4:6]
    p2 = z[6:8]

    # ----------------------------------------------------------
    # Kinetic Energy
    # ----------------------------------------------------------
    kinetic = (
        0.5 * np.dot(p1, p1)
        +
        0.5 * np.dot(p2, p2)
    )

    # ----------------------------------------------------------
    # Spring Potential Energy
    # ----------------------------------------------------------
    diff = q1 - q2

    potential = (
        0.5 * k * np.dot(diff, diff)
    )

    # ----------------------------------------------------------
    # Hamiltonian
    # ----------------------------------------------------------
    return kinetic + potential

# ===============================================================
# Hamiltonian Gradient
# ===============================================================
def grad_H_np(z, k):
    """
    Gradient of the Hamiltonian

    Parameters
    ----------
    z : ndarray, shape (8,)
        State vector

    k : float
        Spring stiffness

    Returns
    -------
    gradH : ndarray, shape (8,)
        Hamiltonian gradient
    """

    # ----------------------------------------------------------
    # Positions
    # ----------------------------------------------------------
    q1 = z[0:2]
    q2 = z[2:4]

    # ----------------------------------------------------------
    # Momenta
    # ----------------------------------------------------------
    p1 = z[4:6]
    p2 = z[6:8]

    # ----------------------------------------------------------
    # Position derivatives
    # ----------------------------------------------------------
    diff = q1 - q2

    dHdq1 = k * diff
    dHdq2 = -k * diff

    # ----------------------------------------------------------
    # Momentum derivatives
    # ----------------------------------------------------------
    dHdp1 = p1
    dHdp2 = p2

    # ----------------------------------------------------------
    # Assemble gradient
    # ----------------------------------------------------------
    gradH = np.concatenate([
        dHdq1,
        dHdq2,
        dHdp1,
        dHdp2
    ])

    return gradH

# ===============================================================
# Hamiltonian Vector Field
# ===============================================================
def rhs_from_gradient(z, k):
    """
    Compute dz/dt = J grad(H)

    Parameters
    ----------
    z : ndarray (8,)
    k : float

    Returns
    -------
    ndarray (8,)
    """

    gradH = grad_H_np(z, k)

    dHdq = gradH[:4]
    dHdp = gradH[4:]

    rhs = np.concatenate([
        dHdp,
        -dHdq
    ])

    return rhs


# ===============================================================
# González Discrete Gradient
# ===============================================================
def discrete_gradient(z_old, z_new, k):
    """
    González discrete gradient for the quadratic Hamiltonian

        H = 1/2 |p1|²
          + 1/2 |p2|²
          + k/2 |q1-q2|²

    Parameters
    ----------
    z_old : ndarray (8,)
        State at time level n

    z_new : ndarray (8,)
        State at time level n+1

    k : float
        Spring stiffness

    Returns
    -------
    grad_bar : ndarray (8,)
        Discrete gradient
    """

    # ----------------------------------------------------------
    # Positions
    # ----------------------------------------------------------
    q1_old = z_old[0:2]
    q2_old = z_old[2:4]

    q1_new = z_new[0:2]
    q2_new = z_new[2:4]

    # ----------------------------------------------------------
    # Momenta
    # ----------------------------------------------------------
    p1_old = z_old[4:6]
    p2_old = z_old[6:8]

    p1_new = z_new[4:6]
    p2_new = z_new[6:8]

    # ----------------------------------------------------------
    # Spring difference
    # ----------------------------------------------------------
    r_old = q1_old - q2_old
    r_new = q1_new - q2_new

    # ----------------------------------------------------------
    # Position part of discrete gradient
    # ----------------------------------------------------------
    dHdq1 = k * 0.5 * (r_old + r_new)
    dHdq2 = -dHdq1

    # ----------------------------------------------------------
    # Momentum part of discrete gradient
    # ----------------------------------------------------------
    dHdp1 = 0.5 * (p1_old + p1_new)
    dHdp2 = 0.5 * (p2_old + p2_new)

    # ----------------------------------------------------------
    # Assemble discrete gradient
    # ----------------------------------------------------------
    grad_bar = np.concatenate([
        dHdq1,
        dHdq2,
        dHdp1,
        dHdp2
    ])

    return grad_bar


# ===============================================================
# Residual Function for González EM Scheme
# ===============================================================
def residual(z_new, z_old, dt, k):
    """
    Residual of the implicit Energy-Momentum scheme

        F(z_new) =
            z_new
          - z_old
          - dt * J * grad_bar

    Parameters
    ----------
    z_new : ndarray (8,)
        Unknown state at time n+1

    z_old : ndarray (8,)
        Known state at time n

    dt : float
        Time step

    k : float
        Spring stiffness

    Returns
    -------
    F : ndarray (8,)
        Residual vector
    """

    # ----------------------------------------------------------
    # Discrete gradient
    # ----------------------------------------------------------
    grad_bar = discrete_gradient(z_old, z_new, k)

    # ----------------------------------------------------------
    # Split gradient
    # ----------------------------------------------------------
    dHdq = grad_bar[:4]
    dHdp = grad_bar[4:]

    # ----------------------------------------------------------
    # Hamiltonian vector field
    # J grad(H)
    # ----------------------------------------------------------
    Jgrad = np.concatenate([
        dHdp,
        -dHdq
    ])

    # ----------------------------------------------------------
    # Residual
    # ----------------------------------------------------------
    F = z_new - z_old - dt * Jgrad

    return F

# ===============================================================
# One González Energy-Momentum Step
# ===============================================================
def energy_momentum_step(z_old, dt, k):
    """
    Perform one Energy-Momentum time step.

    Parameters
    ----------
    z_old : ndarray (8,)
        State at time n

    dt : float
        Time step

    k : float
        Spring stiffness

    Returns
    -------
    z_new : ndarray (8,)
        State at time n+1
    """

    # ----------------------------------------------------------
    # Initial guess
    # ----------------------------------------------------------
    z_guess = z_old.copy()

    # ----------------------------------------------------------
    # Solve F(z_new)=0
    # ----------------------------------------------------------
    z_new = fsolve(
        residual,
        z_guess,
        args=(z_old, dt, k)
    )

    return z_new


# ===============================================================
# Complete González Energy-Momentum Solver
# ===============================================================
def energy_momentum_solver(z0, t_grid, k, substeps=15):
    """
    Compute the complete trajectory using the
    González Energy-Momentum method.

    Parameters
    ----------
    z0 : ndarray (8,)
        Initial state

    t_grid : ndarray (N,)
        Time grid

    k : float
        Spring stiffness

    substeps : int, optional
        Number of internal substeps (default: 15)

    Returns
    -------
    trajectory : ndarray (N,8)
        Complete solution trajectory
    """

    # ----------------------------------------------------------
    # Number of time points
    # ----------------------------------------------------------
    Nt = len(t_grid)

    # ----------------------------------------------------------
    # Allocate solution array
    # ----------------------------------------------------------
    trajectory = np.zeros((Nt, len(z0)))

    # ----------------------------------------------------------
    # Initial condition
    # ----------------------------------------------------------
    trajectory[0] = z0

    
    # ----------------------------------------------------------
    # Working state, advanced at the finer internal resolution
    # ----------------------------------------------------------
    z_current = z0.copy()

    # ----------------------------------------------------------
    # Time stepping
    # ----------------------------------------------------------
    for n in range(Nt - 1):

        # Output interval (unchanged spacing/meaning)
        dt_out = t_grid[n + 1] - t_grid[n]
        
        # Finer internal step used for the actual integration
        dt_internal = dt_out / substeps

        # Advance across this output interval using `substeps`
        # internal EM steps, discarding intermediate sub-states
        for _ in range(substeps):
            z_current = energy_momentum_step(
                z_current,
                dt_internal,
                k
            )
        # dt = t_grid[n + 1] - t_grid[n]
        
        # Record state only at the output point
        trajectory[n + 1] = z_current

    return trajectory
    
        # trajectory[n + 1] = energy_momentum_step(
        #     trajectory[n],
        #     dt,
        #     k
        # )

    # return trajectory
    
    # ===============================================================
# Test the Hamiltonian
# ===============================================================
# if __name__ == "__main__":

#     k = 1.0

#     z = np.array([
#         0.6,
#         -0.2,
#         -0.4,
#         0.1,
#         0.3,
#         0.2,
#         -0.1,
#         0.4
#     ])

#     H = hamiltonian_np(z, k)
#     gradH = grad_H_np(z, k)
#     rhs = rhs_from_gradient(z, k)

#     print()
#     print("Hamiltonian vector field:")
#     print(rhs)
#     print("Hamiltonian =", H)
#     print()
#     print("Gradient =")
#     print(gradH)
#     # ----------------------------------------------------------
#     # Test discrete gradient
#     # ----------------------------------------------------------

#     z_new = z + 0.01 * rhs

#     grad_bar = discrete_gradient(z, z_new, k)

#     print()
#     print("Discrete Gradient =")
#     print(grad_bar)

#     # ----------------------------------------------------------
#     # Test residual
#     # ----------------------------------------------------------

#     dt = 0.01

#     F = residual(z_new, z, dt, k)

#     print()
#     print("Residual =")
#     print(F)
#     # ----------------------------------------------------------
#     # Test one Energy-Momentum step
#     # ----------------------------------------------------------

#     z_em = energy_momentum_step(z, dt, k)

#     print()
#     print("Energy-Momentum Step =")
#     print(z_em)

#     F_em = residual(z_em, z, dt, k)

#     print()
#     print("Residual after fsolve =")
#     print(F_em)

#     H_old = hamiltonian_np(z, k)
#     H_new = hamiltonian_np(z_em, k)

#     print(H_old)
#     print(H_new)
#     print(H_new-H_old)

#     # ----------------------------------------------------------
#     # Test complete solver
#     # ----------------------------------------------------------

#     t_grid = np.linspace(0.0, 1.0, 101)

#     trajectory = energy_momentum_solver(
#         z,
#         t_grid,
#         k,
#         substeps=15
#     )

#     print()
#     print("Trajectory shape:")
#     print(trajectory.shape)

#     print()
#     print("Final state:")
#     print(trajectory[-1])