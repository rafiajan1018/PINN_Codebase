"""
Gonzalez Energy-Momentum Scheme for a 2D O-C-O Triatomic System.
Canonical ordering: z=[q1x,q1y,q2x,q2y,q3x,q3y,p1x,p1y,p2x,p2y,p3x,p3y]
"""
import numpy as np
from scipy.optimize import fsolve
try:
    from src.tri_mech_scalar_r0 import M_OUTER, M_CENTER, R0, ALPHA, BETA
except ImportError:                      # running from inside src/
    from tri_mech_scalar_r0 import M_OUTER, M_CENTER, R0, ALPHA, BETA

_RES_TOL = 1e-10       
def potential_np(delta_q, k, r0=R0, alpha=ALPHA, beta=BETA):
    s=np.linalg.norm(np.asarray(delta_q,dtype=float))-float(r0)
    return .5*k*s**2+(alpha/3)*s**3+(beta/4)*s**4

def grad_potential_np(delta_q,k,r0=R0,alpha=ALPHA,beta=BETA):
    d=np.asarray(delta_q,dtype=float); r=max(np.linalg.norm(d),1e-15); s=r-float(r0)
    return (k+alpha*s+beta*s**2)*(s/r)*d

def hamiltonian_np(z,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA):
    z=np.asarray(z,dtype=float); q1,q2,q3=z[:2],z[2:4],z[4:6]; p1,p2,p3=z[6:8],z[8:10],z[10:12]
    T=np.dot(p1,p1)/(2*m)+np.dot(p2,p2)/(2*M)+np.dot(p3,p3)/(2*m)
    U=potential_np(q2-q1,k,r0,alpha,beta)+potential_np(q3-q2,k,r0,alpha,beta)
    return T+U

def grad_H_np(z,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA):
    z=np.asarray(z,dtype=float); q1,q2,q3=z[:2],z[2:4],z[4:6]; p1,p2,p3=z[6:8],z[8:10],z[10:12]
    g12=grad_potential_np(q2-q1,k,r0,alpha,beta); g23=grad_potential_np(q3-q2,k,r0,alpha,beta)
    return np.concatenate([-g12,g12-g23,g23,p1/m,p2/M,p3/m])

def rhs_from_gradient(z,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA):
    g=grad_H_np(z,k,m,M,r0,alpha,beta); return np.concatenate([g[6:],-g[:6]])

def bond_discrete_gradient(d_old,d_new,k,r0=R0,alpha=ALPHA,beta=BETA):
    """Discrete gradient of V(||d||-r0), constructed in the bond length r=||d||."""
    d_old=np.asarray(d_old,dtype=float); d_new=np.asarray(d_new,dtype=float)
    r_old=np.linalg.norm(d_old); r_new=np.linalg.norm(d_new)
    s0=r_old-float(r0); s1=r_new-float(r0)
    # Exact form of [V(s1)-V(s0)]/(s1-s0); no division by a small number
    dV_dr=(.5*k*(s0+s1)+(alpha/3)*(s0**2+s0*s1+s1**2)
           +(beta/4)*(s0+s1)*(s0**2+s1**2))
    return dV_dr*(d_old+d_new)/max(r_old+r_new,1e-15)

def discrete_gradient(z_old,z_new,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA):
    z_old=np.asarray(z_old,dtype=float); z_new=np.asarray(z_new,dtype=float)
    q1o,q2o,q3o=z_old[:2],z_old[2:4],z_old[4:6]; q1n,q2n,q3n=z_new[:2],z_new[2:4],z_new[4:6]
    p1o,p2o,p3o=z_old[6:8],z_old[8:10],z_old[10:12]; p1n,p2n,p3n=z_new[6:8],z_new[8:10],z_new[10:12]
    g12=bond_discrete_gradient(q2o-q1o,q2n-q1n,k,r0,alpha,beta)
    g23=bond_discrete_gradient(q3o-q2o,q3n-q2n,k,r0,alpha,beta)
    return np.concatenate([-g12,g12-g23,g23,(p1o+p1n)/(2*m),(p2o+p2n)/(2*M),(p3o+p3n)/(2*m)])

def residual(z_new,z_old,dt,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA):
    gbar=discrete_gradient(z_old,z_new,k,m,M,r0,alpha,beta)
    Jg=np.concatenate([gbar[6:],-gbar[:6]])
    return z_new-z_old-dt*Jg

def energy_momentum_step(z_old,dt,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA,solver_xtol=1e-10,maxfev=2000):
    z_old=np.asarray(z_old,dtype=float)
    znew,info,ier,msg=fsolve(residual,z_old.copy(),args=(z_old,dt,k,m,M,r0,alpha,beta),xtol=solver_xtol,maxfev=maxfev,full_output=True)
    if ier!=1: raise RuntimeError("fsolve failed: "+msg)
    return znew

def energy_momentum_solver(z0,t_grid,k,m=M_OUTER,M=M_CENTER,r0=R0,alpha=ALPHA,beta=BETA,substeps=1,solver_xtol=1e-10):
    z0=np.asarray(z0,dtype=float); t_grid=np.asarray(t_grid,dtype=float)
    if substeps<1: raise ValueError("substeps must be >= 1")
    traj=np.zeros((len(t_grid),12)); traj[0]=z0; current=z0.copy()
    for n in range(len(t_grid)-1):
        dt=(t_grid[n+1]-t_grid[n])/substeps
        for _ in range(substeps):
            current=energy_momentum_step(current,dt,k,m,M,r0,alpha,beta,solver_xtol)
        traj[n+1]=current
    return traj

def linear_momentum_np(z):
    z=np.asarray(z,dtype=float); return z[6:8]+z[8:10]+z[10:12]

def angular_momentum_np(z):
    z=np.asarray(z,dtype=float); qs=[z[:2],z[2:4],z[4:6]]; ps=[z[6:8],z[8:10],z[10:12]]
    return sum(q[0]*p[1]-q[1]*p[0] for q,p in zip(qs,ps))

if __name__=="__main__":
    k,m,M=1.,16.,12.; r0=1.; alpha,beta=.1,.01
    z0=np.array([0.,0.,1.,0.,2.,0.,0.,.1,0.,0.,0.,-.1])
    H0=hamiltonian_np(z0,k,m,M,r0,alpha,beta); P0=linear_momentum_np(z0)
    t=np.linspace(0.,1.,101)
    traj=energy_momentum_solver(z0,t,k,m,M,r0,alpha,beta,substeps=2)
    H=np.array([hamiltonian_np(z,k,m,M,r0,alpha,beta) for z in traj])
    P=np.array([linear_momentum_np(z) for z in traj])
    print("Trajectory shape:",traj.shape)
    print("Initial energy:",H0)
    print("Maximum energy deviation:",np.max(np.abs(H-H0)))
    print("Maximum momentum deviation:",np.max(np.linalg.norm(P-P0,axis=1)))
    L=np.array([angular_momentum_np(z) for z in traj])
    print("Maximum angular momentum deviation:",np.max(np.abs(L-L[0])))