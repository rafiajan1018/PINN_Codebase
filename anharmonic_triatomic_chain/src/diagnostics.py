import numpy as np
# ===============================================================
# Hamiltonian
# ===============================================================
# def hamiltonian(z, k):
#     """
#     Compute the Hamiltonian along an entire trajectory.

#     Parameters
#     ----------
#     z : ndarray, shape (N,8)
#         State trajectory.

#     k : float
#         Spring stiffness.

#     Returns
#     -------
#     H : ndarray, shape (N,)
#         Hamiltonian at every time instant.
#     """

#     # ----------------------------------------------------------
#     # Positions
#     # ----------------------------------------------------------
#     q1 = z[:, 0:2]
#     q2 = z[:, 2:4]

#     # ----------------------------------------------------------
#     # Momenta
#     # ----------------------------------------------------------
#     p1 = z[:, 4:6]
#     p2 = z[:, 6:8]

#     # ----------------------------------------------------------
#     # Kinetic Energy
#     # ----------------------------------------------------------
#     kinetic = (
#         0.5 * np.sum(p1**2, axis=1)
#         +
#         0.5 * np.sum(p2**2, axis=1)
#     )

#     # ----------------------------------------------------------
#     # Potential Energy
#     # ----------------------------------------------------------
#     diff = q1 - q2

#     potential = (
#         0.5 * k * np.sum(diff**2, axis=1)
#     )

#     # ----------------------------------------------------------
#     # Total Hamiltonian
#     # ----------------------------------------------------------
#     H = kinetic + potential

#     return H

# # ===============================================================
# # Linear Momentum
# # ===============================================================
# def linear_momentum(z):
#     """
#     Compute total linear momentum along the trajectory.

#     Parameters
#     ----------
#     z : ndarray, shape (N,8)

#     Returns
#     -------
#     P : ndarray, shape (N,2)

#     Column 0 : Px
#     Column 1 : Py
#     """

#     # ----------------------------------------------------------
#     # Momenta
#     # ----------------------------------------------------------
#     p1 = z[:, 4:6]
#     p2 = z[:, 6:8]

#     # ----------------------------------------------------------
#     # Total momentum
#     # ----------------------------------------------------------
#     P = p1 + p2

#     return P


# # ===============================================================
# # Angular Momentum
# # ===============================================================
# def angular_momentum(z):
#     """
#     Compute total angular momentum along the trajectory.

#     Parameters
#     ----------
#     z : ndarray, shape (N,8)

#     Returns
#     -------
#     L : ndarray, shape (N,)
#         Angular momentum.
#     """

#     # ----------------------------------------------------------
#     # Positions
#     # ----------------------------------------------------------
#     q1 = z[:, 0:2]
#     q2 = z[:, 2:4]

#     # ----------------------------------------------------------
#     # Momenta
#     # ----------------------------------------------------------
#     p1 = z[:, 4:6]
#     p2 = z[:, 6:8]

#     # ----------------------------------------------------------
#     # Angular momentum of particle 1
#     # ----------------------------------------------------------
#     L1 = (
#         q1[:,0]*p1[:,1]
#         -
#         q1[:,1]*p1[:,0]
#     )

#     # ----------------------------------------------------------
#     # Angular momentum of particle 2
#     # ----------------------------------------------------------
#     L2 = (
#         q2[:,0]*p2[:,1]
#         -
#         q2[:,1]*p2[:,0]
#     )

#     # ----------------------------------------------------------
#     # Total angular momentum
#     # ----------------------------------------------------------
#     L = L1 + L2

#     return L# ===============================================================
# Trajectory Error
# ===============================================================
def trajectory_error(z_method, z_reference):
    """
    Euclidean trajectory error with respect to a reference solution.

    Parameters
    ----------
    z_method : ndarray, shape (N,8)
    z_reference : ndarray, shape (N,8)

    Returns
    -------
    error : ndarray, shape (N,)
        Euclidean error at every time instant.
    """

    error = np.linalg.norm(
        z_method - z_reference,
        axis=1
    )

    return error

# ===============================================================
# RMS Error
# ===============================================================
def rms_error(error):
    """
    Compute Root Mean Square (RMS) error.

    Parameters
    ----------
    error : ndarray

    Returns
    -------
    float
    """

    return np.sqrt(np.mean(error**2))

# ===============================================================
# Maximum Error
# ===============================================================
def max_error(error):
    """
    Compute maximum error.

    Parameters
    ----------
    error : ndarray

    Returns
    -------
    float
    """

    return np.max(error)



# ===============================================================
# Test
# ===============================================================
# if __name__ == "__main__":

#     z = np.array([
#         [0.6, -0.2, -0.4, 0.1, 0.3, 0.2, -0.1, 0.4],
#         [0.6029499, -0.19798495,
#          -0.4009499, 0.10398495,
#          0.2899805, 0.20300985,
#          -0.0899805, 0.39699015]
#     ])

#     H = hamiltonian(z, 1.0)

#     print("Hamiltonian history")
#     print(H)

#     P = linear_momentum(z)

#     print()
#     print("Linear Momentum")
#     print(P)

#     L = angular_momentum(z)

#     print()
#     print("Angular Momentum")
#     print(L)

#     z_ref = z.copy()

    err = trajectory_error(z, z_ref)

    print()
    print("Trajectory Error")
    print(err)

    rms = rms_error(err)

    print()
    print("RMS Error")
    print(rms)

    maximum = max_error(err)

    print()
    print("Maximum Error")
    print(maximum)