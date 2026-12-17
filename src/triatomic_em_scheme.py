"""
Gonzalez Energy-Momentum Scheme for a 2D O-C-O Triatomic System.
Canonical ordering: z=[q1x,q1y,q2x,q2y,q3x,q3y,p1x,p1y,p2x,p2y,p3x,p3y]

Bond potential with the FIXED equilibrium vector r0 (Eq. (23)):
    V(dq) = (k/2) rho^2 + (alpha/3) rho^3 + (beta/4) rho^4,   rho = ||dq ||- r0||

Discrete gradient (scheme "bond"): the Gonzalez correction is applied to each bond
vector d_j = q_{j+1} - q_j. It conserves H and the total linear momentum P exactly
(round-off). The angular momentum is NOT conserved by the continuous system for this
potential, so it is not conserved by the scheme either.

NOTE: m, M, r0, alpha, beta default to M_OUTER, M_CENTER, R0, ALPHA, BETA from
triatomic_mechanics.py, so a call without arguments uses the same physics as the
PINN. r0 must be a 2-vector.
"""
import numpy as np
from scipy.optimize import fsolve

# Single source of truth for the physical parameters: triatomic_mechanics.py
try:
    from src.triatomic_mechanics import M_OUTER, M_CENTER, R0, ALPHA, BETA
except ImportError:                      # running from inside src/
    from triatomic_mechanics import M_OUTER, M_CENTER, R0, ALPHA, BETA

_RES_TOL = 1e-10          # accepted max-norm of the implicit residual

def _offset(delta_q, r0):
    d = np.asarray(delta_q, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    if r0.shape != d.shape:
        raise ValueError(f"r0 must be a vector of shape {d.shape}, got {r0.shape}")
    return d - r0

def potential_np(delta_q, k, r0=R0, alpha=ALPHA, beta=BETA):
    rho = np.linalg.norm(_offset(delta_q, r0))
    return .5*k*rho**2 + (alpha/3)*rho**3 + (beta/4)*rho**4


def grad_potential_np(delta_q, k, r0=R0, alpha=ALPHA, beta=BETA):
    x = _offset(delta_q, r0)
    rho = np.linalg.norm(x)
    return (k + alpha*rho + beta*rho**2)*x


def hamiltonian_np(z, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA):
    z = np.asarray(z, dtype=float)
    q1, q2, q3 = z[:2], z[2:4], z[4:6]
    p1, p2, p3 = z[6:8], z[8:10], z[10:12]
    T = np.dot(p1, p1)/(2*m) + np.dot(p2, p2)/(2*M) + np.dot(p3, p3)/(2*m)
    U = potential_np(q2-q1, k, r0, alpha, beta) + potential_np(q3-q2, k, r0, alpha, beta)
    return T + U


def grad_H_np(z, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA):
    z = np.asarray(z, dtype=float)
    q1, q2, q3 = z[:2], z[2:4], z[4:6]
    p1, p2, p3 = z[6:8], z[8:10], z[10:12]
    g12 = grad_potential_np(q2-q1, k, r0, alpha, beta)
    g23 = grad_potential_np(q3-q2, k, r0, alpha, beta)
    return np.concatenate([-g12, g12-g23, g23, p1/m, p2/M, p3/m])


def rhs_from_gradient(z, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA):
    g = grad_H_np(z, k, m, M, r0, alpha, beta)
    return np.concatenate([g[6:], -g[:6]])


def bond_discrete_gradient(d_old, d_new, k, r0=R0, alpha=ALPHA, beta=BETA):
    """Gonzalez discrete gradient of one bond potential in the bond vector d."""
    d_old = np.asarray(d_old, dtype=float)
    d_new = np.asarray(d_new, dtype=float)
    delta = d_new - d_old
    dmid = .5*(d_old + d_new)
    gmid = grad_potential_np(dmid, k, r0, alpha, beta)
    denom = np.dot(delta, delta)
    if denom <= 1e-30:
        return gmid
    dV = potential_np(d_new, k, r0, alpha, beta) - potential_np(d_old, k, r0, alpha, beta)
    return gmid + (dV - np.dot(gmid, delta))/denom*delta


# def radial_bond_discrete_gradient(d_old, d_new, k, r0=R0, alpha=ALPHA, beta=BETA):
#     """
#     Discrete gradient of one bond potential that is parallel to dbar, so it
#     exerts no torque: grad = 2 mu dbar with mu = divided difference of U(rho).
#     """
#     d_old = np.asarray(d_old, dtype=float)
#     d_new = np.asarray(d_new, dtype=float)
#     dmid = .5*(d_old + d_new)
#     rho_old, rho_new = np.dot(d_old, d_old), np.dot(d_new, d_new)
#     if abs(rho_new - rho_old) > 1e-9:
#         mu = (potential_np(d_new, k, r0, alpha, beta)
#               - potential_np(d_old, k, r0, alpha, beta))/(rho_new - rho_old)
#     else:
#         rm = max(np.sqrt(.5*(rho_old + rho_new)), 1e-15)
#         s = rm - float(r0)
#         mu = (k*s + alpha*s**2 + beta*s**3)/(2*rm)
#     return 2*mu*dmid


def discrete_gradient(z_old, z_new, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA, scheme="bond"):
    z_old = np.asarray(z_old, dtype=float)
    z_new = np.asarray(z_new, dtype=float)
    if scheme != "bond":
        raise ValueError(f"Unknown scheme {scheme!r} (only 'bond' is available)")
    bond_grad = bond_discrete_gradient
    q1o, q2o, q3o = z_old[:2], z_old[2:4], z_old[4:6]
    q1n, q2n, q3n = z_new[:2], z_new[2:4], z_new[4:6]
    p1o, p2o, p3o = z_old[6:8], z_old[8:10], z_old[10:12]
    p1n, p2n, p3n = z_new[6:8], z_new[8:10], z_new[10:12]
    g12 = bond_grad(q2o-q1o, q2n-q1n, k, r0, alpha, beta)
    g23 = bond_grad(q3o-q2o, q3n-q2n, k, r0, alpha, beta)
    return np.concatenate([-g12, g12-g23, g23,
                           (p1o+p1n)/(2*m), (p2o+p2n)/(2*M), (p3o+p3n)/(2*m)])


def residual(z_new, z_old, dt, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA, scheme="bond"):
    gbar = discrete_gradient(z_old, z_new, k, m, M, r0, alpha, beta, scheme)
    Jg = np.concatenate([gbar[6:], -gbar[:6]])
    return z_new - z_old - dt*Jg


def energy_momentum_step(z_old, dt, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA,
                         solver_xtol=1e-10, maxfev=2000, scheme="bond"):
    z_old = np.asarray(z_old, dtype=float)
    # explicit midpoint predictor as the starting guess
    f0 = rhs_from_gradient(z_old, k, m, M, r0, alpha, beta)
    guess = z_old + dt*rhs_from_gradient(z_old + .5*dt*f0, k, m, M, r0, alpha, beta)
    znew, info, ier, msg = fsolve(residual, guess,
                                  args=(z_old, dt, k, m, M, r0, alpha, beta, scheme),
                                  xtol=solver_xtol, maxfev=maxfev, full_output=True)
    # fsolve reports ier=5 ("not making good progress") when the residual is already
    # at round-off, so judge convergence by the residual itself, not by ier.
    res = np.max(np.abs(residual(znew, z_old, dt, k, m, M, r0, alpha, beta, scheme)))
    if res > _RES_TOL:
        raise RuntimeError(f"implicit solve did not converge: max|residual|={res:.2e} ({msg})")
    return znew


def energy_momentum_solver(z0, t_grid, k, m=M_OUTER, M=M_CENTER, r0=R0, alpha=ALPHA, beta=BETA,
                           substeps=1, solver_xtol=1e-10, scheme="bond"):
    z0 = np.asarray(z0, dtype=float)
    t_grid = np.asarray(t_grid, dtype=float)
    if substeps < 1:
        raise ValueError("substeps must be >= 1")
    traj = np.zeros((len(t_grid), 12))
    traj[0] = z0
    current = z0.copy()
    for n in range(len(t_grid)-1):
        dt = (t_grid[n+1]-t_grid[n])/substeps
        for _ in range(substeps):
            current = energy_momentum_step(current, dt, k, m, M, r0, alpha, beta,
                                           solver_xtol, scheme=scheme)
        traj[n+1] = current
    return traj


def linear_momentum_np(z):
    z = np.asarray(z, dtype=float)
    return z[6:8] + z[8:10] + z[10:12]


def angular_momentum_np(z):
    z = np.asarray(z, dtype=float)
    qs = [z[:2], z[2:4], z[4:6]]
    ps = [z[6:8], z[8:10], z[10:12]]
    return sum(q[0]*p[1] - q[1]*p[0] for q, p in zip(qs, ps))


if __name__ == "__main__":
    k, m, M = 1., 16., 12.
    r0 = 1.
    alpha, beta = .1, .01
    z0 = np.array([0., 0., 1., 0., 2., 0., 0., .1, 0., 0., 0., -.1])
    H0 = hamiltonian_np(z0, k, m, M, r0, alpha, beta)
    P0 = linear_momentum_np(z0)
    L0 = angular_momentum_np(z0)
    t = np.linspace(0., 1., 101)
    for scheme in ("bond", "radial"):
        traj = energy_momentum_solver(z0, t, k, m, M, r0, alpha, beta, substeps=2, scheme=scheme)
        H = np.array([hamiltonian_np(z, k, m, M, r0, alpha, beta) for z in traj])
        P = np.array([linear_momentum_np(z) for z in traj])
        L = np.array([angular_momentum_np(z) for z in traj])
        print(f"[{scheme}] shape={traj.shape}  max|dH|={np.max(np.abs(H-H0)):.1e}  "
              f"max|dP|={np.max(np.linalg.norm(P-P0, axis=1)):.1e}  max|dL|={np.max(np.abs(L-L0)):.1e}")