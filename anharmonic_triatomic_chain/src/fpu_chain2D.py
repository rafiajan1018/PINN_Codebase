"""
Parametric PINN for an N-particle FPU-type chain in the plane, free ends.
Soft penalties: equations of motion, H and L. Linear momentum is a hard constraint
(p_N = P0 - sum of the other momenta), as in the triatomic script, with no penalty.

    H = sum_i |p_i|^2/(2 m_i) + sum_bonds V(|q_{i+1} - q_i| - r0)
    V(s) = k s^2/2 + alpha s^3/3 + beta s^4/4

Masses alternate M_OUTER, M_CENTER, so N = 3 is the triatomic O-C-O problem.
The triatomic hyperparameters are fixed for every N; only the number of network
outputs (4N - 2) changes. The six inputs are t, k and sin/cos of two frequencies.
State ordering: [q_1 .. q_N, p_1 .. p_N], each a 2-vector.

NOTE: with r0 != 0 the case alpha = beta = 0 ("harmonic") is NOT a linear system:
the bond length is a nonlinear function of the positions.

m = 1, M = 10, r0 = 1. Run from the project root (alpha and beta of each case
are set in CASES):

    python src/fpu_chain2d.py --check                      # must print MATCH
    python src/fpu_chain2d.py --selftest
    python src/fpu_chain2d.py --quick --out results_quick  # installation check only
    python src/fpu_chain2d.py                              # all four cases, N = 2 4 6 8 9
    python src/fpu_chain2d.py --plot-only                  # redraw the figures
"""
import argparse
import contextlib
import csv
import json
import pickle
import platform
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
torch.set_default_dtype(torch.float64)

CASES = {"harmonic": (0.0, 0.0), "alpha": (0.5, 0.0), "beta": (0.0, 0.5), "full": (0.5, 0.5)}
HIDDEN, LAYERS, LR, CLIP = 256, 3, 0.0015306, 3.1495
TRIATOMIC_P = np.array([[0.3, 0.2], [-0.1, 0.4], [-0.2, -0.6]])


# ========================= set-up =========================
def masses(n, cfg):
    return np.where(np.arange(n) % 2 == 0, cfg.m_outer, cfg.m_center).astype(float)


def cosine_modes(n):
    """The two lowest non-constant orthonormal cosine modes (n x 2); columns sum to zero."""
    x = (np.arange(n) + 0.5) / n
    return np.sqrt(2.0 / n) * np.cos(np.pi * np.outer(x, [1, 2]))


def initial_state(n, spacing):
    """
    Particles on the x axis. Momenta: the triatomic momenta expanded in the two
    lowest cosine modes and carried over to n particles. N = 3 gives the original
    state exactly; total momentum is zero for every N.
    """
    q = np.column_stack([spacing * np.arange(n), np.zeros(n)])
    p = np.sqrt(n / 3) * cosine_modes(n) @ (cosine_modes(3).T @ TRIATOMIC_P)
    return np.concatenate([q.ravel(), p.ravel()])


def linear_frequencies(m):
    """Non-zero longitudinal frequencies at k = 1 about the straight equilibrium."""
    n = len(m)
    D = np.diff(np.eye(n), axis=0)
    A = D / np.sqrt(m)
    return np.sqrt(np.linalg.eigvalsh(A.T @ A)[1:])


def embedding_frequencies(n, cfg):
    """
    Two frequencies at k = 1. "triatomic": those of the N = 3 chain, for every N.
    "chain": the lowest and highest of the N-particle chain (equal when N = 2).
    """
    if cfg.embedding == "triatomic":
        return linear_frequencies(masses(3, cfg))
    return linear_frequencies(masses(n, cfg))[[0, -1]]


# ========================= physics ========================
def split(z):
    q, p = z.chunk(2, dim=1)
    return q.reshape(len(z), -1, 2), p.reshape(len(z), -1, 2)


def hamiltonian(z, k, m, a, b, r0):
    q, p = split(z)
    s = torch.linalg.norm(torch.diff(q, dim=1), dim=2).clamp_min(1e-12) - r0
    V = 0.5 * k * s**2 + a / 3 * s**3 + b / 4 * s**4
    return 0.5 * (p**2 / m[None, :, None]).sum((1, 2)) + V.sum(1)


def rhs(z, k, m, a, b, r0):
    q, p = split(z)
    d = torch.diff(q, dim=1)
    length = torch.linalg.norm(d, dim=2).clamp_min(1e-12)
    s = length - r0
    bond = ((k * s + a * s**2 + b * s**3) / length)[:, :, None] * d
    zero = torch.zeros_like(bond[:, :1])
    force = torch.diff(torch.cat([zero, bond, zero], 1), dim=1)
    return torch.cat([(p / m[None, :, None]).flatten(1), force.flatten(1)], 1)


def invariants(z):
    """Total linear momentum (B, 2) and angular momentum about the origin (B,)."""
    q, p = split(z)
    return p.sum(1), (q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]).sum(1)


# ================== reference solution ====================
def reference(z0, t, k, m, a, b, r0, substeps=15, tol=1e-12):
    """
    Gonzalez-type radial discrete gradient (conserves H, P and L up to the solver
    tolerance), all k advanced together, fixed-point iteration.
    """
    n, nk = len(m), len(k)
    k = np.asarray(k)[:, None]
    q = np.tile(z0[:2 * n].reshape(n, 2), (nk, 1, 1))
    p = np.tile(z0[2 * n:].reshape(n, 2), (nk, 1, 1))
    out = np.empty((nk, len(t), 4 * n))
    out[:, 0] = z0
    minv = 1.0 / m[None, :, None]
    for i in range(len(t) - 1):
        dt = (t[i + 1] - t[i]) / substeps
        for _ in range(substeps):
            d0 = np.diff(q, axis=1)
            l0 = np.linalg.norm(d0, axis=2)
            s0 = l0 - r0
            q1, p1 = q + dt * minv * p, p
            for _iteration in range(100):
                d1 = np.diff(q1, axis=1)
                l1 = np.linalg.norm(d1, axis=2)
                s1 = l1 - r0
                # exact divided difference (V(s1) - V(s0)) / (s1 - s0)
                dV = (0.5 * k * (s0 + s1) + a / 3 * (s0**2 + s0 * s1 + s1**2)
                      + b / 4 * (s0 + s1) * (s0**2 + s1**2))
                bond = (dV / np.maximum(l0 + l1, 1e-12))[:, :, None] * (d0 + d1)
                p_new = p + dt * np.diff(np.pad(bond, ((0, 0), (1, 1), (0, 0))), axis=1)
                q_new = q + 0.5 * dt * minv * (p + p_new)
                change = max(np.abs(q_new - q1).max(), np.abs(p_new - p1).max())
                q1, p1 = q_new, p_new
                if change < tol:
                    break
            else:
                raise RuntimeError("reference solver did not converge; increase --substeps")
            q, p = q1, p1
        out[:, i + 1] = np.concatenate([q.reshape(nk, -1), p.reshape(nk, -1)], 1)
    return out


# =========================== PINN =========================
class PINN(nn.Module):
    """Inputs: t, k, sin/cos of two frequencies. Outputs: all q and p except p_N."""

    def __init__(self, z0, freqs):
        super().__init__()
        n = len(z0) // 4
        self.n = n
        self.register_buffer("z0", torch.tensor(z0).reshape(1, -1))
        self.register_buffer("w1", torch.tensor(freqs))
        layers = [nn.Linear(6, HIDDEN), nn.GELU()]
        for _ in range(LAYERS - 1):
            layers += [nn.Linear(HIDDEN, HIDDEN), nn.GELU()]
        layers.append(nn.Linear(HIDDEN, 4 * n - 2))     # p_N is derived
        self.net = nn.Sequential(*layers)

    def forward(self, t, k):
        phase = t * torch.sqrt(k) * self.w1
        x = torch.cat([t, k, torch.sin(phase), torch.cos(phase)], 1)
        free = self.z0[:, :-2] + (1.0 - torch.exp(-t)) * self.net(x)
        p_free = free[:, 2 * self.n:]                               # p_1 .. p_{N-1}
        P0 = self.z0[:, 2 * self.n:].reshape(1, -1, 2).sum(1)
        p_last = P0 - p_free.reshape(len(t), -1, 2).sum(1)         # hard constraint on P
        return torch.cat([free, p_last], 1)


def loss_terms(model, t, k, phys, cfg):
    """Returns [eq, H, P, L] mean squares. P is a round-off diagnostic, not a penalty."""
    z, z_t = torch.func.jvp(lambda s: model(s, k), (t,), (torch.ones_like(t),))
    z0 = model.z0.expand(len(t), -1)
    P, L = invariants(z)
    P0, L0 = invariants(z0)
    dH = hamiltonian(z, k, *phys) - hamiltonian(z0, k, *phys)
    dP, dL = P - P0, L - L0
    if cfg.norm == "site":       # all factors equal 1 at N = 3
        c = len(phys[0]) / 3
        dH, dP, dL = dH / c, dP / c, dL / c**2
    return torch.stack([((z_t - rhs(z, k, *phys)) ** 2).mean(),
                        (dH**2).mean(), (dP**2).mean(), (dL**2).mean()])


# ========================= training =======================
def train(model, K_train, K_val, K_test, phys, cfg, rng, device):
    col = lambda x: torch.tensor(np.asarray(x), device=device).reshape(-1, 1)
    eq, H, L = cfg.weights
    w = torch.tensor([eq, H, 0.0, L], device=device)     # no momentum penalty
    train_k = col(rng.choice(K_train, size=cfg.points))
    grid = np.linspace(0, cfg.t_end, cfg.val_times)
    sets = [(col(np.tile(grid, len(K))), col(np.repeat(K, cfg.val_times))) for K in (K_val, K_test)]
    best = {"loss": float("inf"), "step": -1, "state": None}
    history = []

    def evaluate(t, k):
        with torch.no_grad():
            return sum(loss_terms(model, a, b, phys, cfg) * len(a)
                       for a, b in zip(t.split(4000), k.split(4000))) / len(t)

    def record(step, train_terms):
        val, test = evaluate(*sets[0]), evaluate(*sets[1])
        value = (w @ val).item()
        history.append([step, (w @ train_terms).item(), value, (w @ test).item(),
                        *train_terms.tolist(), *test.tolist()])
        if value < best["loss"]:          # selection uses validation only, never test
            best.update(loss=value, step=step,
                        state={n: v.detach().clone() for n, v in model.state_dict().items()})
        return value

    def backward(t, k):
        terms = loss_terms(model, t, k, phys, cfg)
        (w @ terms).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        return terms.detach()

    adam = torch.optim.Adam(model.parameters(), lr=LR)
    for step in range(cfg.epochs):
        adam.zero_grad(set_to_none=True)
        terms = backward(torch.rand(cfg.points, 1, device=device) * cfg.t_end, train_k)
        adam.step()
        if step % cfg.val_every == 0 or step == cfg.epochs - 1:
            value = record(step, terms)
        if step % 100 == 0 or step == cfg.epochs - 1:
            print(f"  adam {step:5d} | train {(w @ terms).item():.3e} | val {value:.3e}", flush=True)
    if best["state"] is None:
        raise RuntimeError("no finite validation loss")

    model.load_state_dict(best["state"])
    t_fix = col(np.linspace(0, cfg.t_end, cfg.points))
    k_fix = col(np.resize(K_train, cfg.points))
    new_opt = lambda: torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_iter,
                                        history_size=66, line_search_fn="strong_wolfe")
    opt = new_opt()
    last = {}

    def closure():
        opt.zero_grad(set_to_none=True)
        last["terms"] = backward(t_fix, k_fix)
        return w @ last["terms"]

    best_lbfgs, state_lbfgs = float("inf"), best["state"]
    for i in range(cfg.lbfgs_steps):
        opt.step(closure)
        value = record(cfg.epochs + i, last["terms"])
        if not value <= 5 * best_lbfgs:            # diverged or NaN: roll back
            model.load_state_dict(state_lbfgs)
            opt = new_opt()
            history.pop()
            continue
        if value < best_lbfgs:
            best_lbfgs = value
            state_lbfgs = {n: v.detach().clone() for n, v in model.state_dict().items()}
        if i % 10 == 0:
            print(f"  lbfgs {i:3d} | val {value:.3e}", flush=True)

    model.load_state_dict(best["state"])           # final model = best validation model
    return history, best


# ======================= evaluation =======================
def evaluate(model, z0, K_test, phys, m, a, b, t_end, eval_times, substeps, folder, device):
    """Compare the model with the reference solution, save the data, return the metrics."""
    n = len(m)
    r0 = phys[3]
    t = np.linspace(0.0, t_end, eval_times)
    ref = reference(z0, t, K_test, m, a, b, r0, substeps)
    tt = torch.tensor(np.tile(t, len(K_test)), device=device).reshape(-1, 1)
    kk = torch.tensor(np.repeat(K_test, len(t)), device=device).reshape(-1, 1)
    with torch.no_grad():
        z = torch.cat([model(x, y) for x, y in zip(tt.split(20000), kk.split(20000))])
    pred = z.cpu().numpy().reshape(ref.shape)

    def drifts(x):
        """|H-H0|/H0, |P-P0|, |L-L0| as arrays (num_k, num_t)."""
        x = torch.tensor(x.reshape(-1, 4 * n), device=device)
        H = hamiltonian(x, kk, *phys).reshape(len(K_test), -1)
        P, L = invariants(x)
        P, L = P.reshape(len(K_test), -1, 2), L.reshape(len(K_test), -1)
        return [v.cpu().numpy() for v in ((H - H[:, :1]).abs() / H[:, :1],
                                          torch.linalg.norm(P - P[:, :1], dim=2),
                                          (L - L[:, :1]).abs())]

    d_pinn, d_ref = drifts(pred), drifts(ref)
    error = pred - ref
    rms = lambda x: float(np.sqrt(np.mean(x**2)))
    # errors are relative to the MOTION (q - q0): absolute positions grow with N
    rel_q = lambda e, r: rms(e[..., :2 * n]) / rms(r[..., :2 * n] - z0[:2 * n])
    rel_p = lambda e, r: rms(e[..., 2 * n:]) / rms(r[..., 2 * n:])

    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "trajectories.npz", t=t, K_test=K_test, pred=pred, ref=ref)
    np.savetxt(folder / "per_k.csv", np.column_stack(
        [K_test, [rel_q(e, r) for e, r in zip(error, ref)],
         [rel_p(e, r) for e, r in zip(error, ref)], *[d.max(1) for d in d_pinn]]),
        delimiter=",", comments="",
        header="k,rel_error_q,rel_error_p,energy_drift_max,momentum_drift_max,angular_drift_max")
    np.savetxt(folder / "time_curves.csv", np.column_stack(
        [t, np.sqrt(np.mean(error**2, axis=(0, 2))),
         *[d.mean(0) for d in d_pinn], *[d.mean(0) for d in d_ref]]),
        delimiter=",", comments="",
        header="t,rms_solution_error,H_pinn,P_pinn,L_pinn,H_ref,P_ref,L_ref")

    return {"rel_error_q": rel_q(error, ref), "rel_error_p": rel_p(error, ref),
            "energy_drift_mean": float(d_pinn[0].mean()),
            "momentum_drift_mean": float(d_pinn[1].mean()),
            "angular_drift_mean": float(d_pinn[2].mean())}


def add_to_summary(result, out):
    table = Path(out) / "summary.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        if new:
            writer.writeheader()
        writer.writerow(result)
    print(json.dumps(result, indent=2), flush=True)


# =========================== run ==========================
def run(case, n, cfg, device):
    print(f"\n=== case={case}  N={n} ===", flush=True)
    a, b = CASES[case]
    torch.manual_seed(cfg.seed)
    # same k values and train/test split as the triatomic script
    rng = np.random.default_rng(42)
    K = np.sort(rng.uniform(1.0, 10.0, size=cfg.num_k))
    perm = rng.permutation(cfg.num_k)
    cut = int(0.70 * cfg.num_k)
    K_train, K_test = K[perm[:cut]], K[perm[cut:]]
    K_val = np.random.default_rng(123).uniform(1.0, 10.0, size=cfg.num_val)   # separate draw
    print(f"k values: train {len(K_train)}, validation {len(K_val)}, test {len(K_test)}")

    m = masses(n, cfg)
    z0 = initial_state(n, cfg.spacing)
    m_t = torch.tensor(m, device=device)
    phys = (m_t, a, b, cfg.r0)
    model = PINN(z0, embedding_frequencies(n, cfg)).to(device)
    start = time.time()
    history, best = train(model, K_train, K_val, K_test, phys, cfg, rng, device)
    seconds = time.time() - start

    folder = run_folder(case, n, cfg)
    metrics = evaluate(model, z0, K_test, phys, m, a, b, cfg.t_end, cfg.eval_times,
                       cfg.substeps, folder, device)
    result = {"run": time.strftime("%Y%m%d-%H%M%S"), "case": case, "N": n, "alpha": a, "beta": b,
              "seed": cfg.seed, "quick": cfg.quick,
              "parameters": sum(x.numel() for x in model.parameters()),
              "train_seconds": round(seconds, 1), "best_step": best["step"],
              "best_val_loss": best["loss"]}

    result.update(metrics)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    (folder / "config.json").write_text(json.dumps(
        {**vars(cfg), "case": case, "n": n, "alpha_used": a, "beta_used": b,
         "masses": m.tolist(), "initial_state": z0.tolist(), "command": " ".join(sys.argv),
         "python": platform.python_version(), "torch": torch.__version__, "device": device,
         "learning_rate": LR, "grad_clip": CLIP, "hidden": HIDDEN, "layers": LAYERS,
         "K_train": K_train.tolist(), "K_val": K_val.tolist(), "K_test": K_test.tolist()}, indent=2))
    np.savetxt(folder / "history.csv", np.array(history), delimiter=",", comments="",
               header="step,train_loss,val_loss,test_loss,train_eq,train_H,train_P,train_L,"
                      "test_eq,test_H,test_P,test_L")
    write_summaries(result, cfg.out, folder)
    plot_run(folder)
    plot_extras(folder)


# ========================= figures ========================
def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    with open(out / f"{name}.pickle", "wb") as f:
        pickle.dump(fig, f)          # reopen later to restyle without the data
    plt.close(fig)


def plot_summary(folder):
    """Each metric against N, one curve per ablation case (mean over seeds)."""
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    with open(folder / "summary.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["quick"] == "False"]
    if not rows:
        return          # only --quick runs: nothing to plot
    latest = {(r["case"], r["N"], r["seed"]): r for r in rows}
    for key, label in (("rel_error_q", "Relative error in $q$"),
                       ("rel_error_p", "Relative error in $p$"),
                       ("energy_drift_mean", "Mean relative energy drift"),
                       ("momentum_drift_mean", "Mean linear momentum drift"),
                       ("angular_drift_mean", "Mean angular momentum drift"),
                       ("train_seconds", "Training time (s)")):
        fig, ax = plt.subplots(figsize=(6, 4))
        for case in ("harmonic", "alpha", "beta", "full"):
            values = {}
            for r in latest.values():
                if r["case"] == case:
                    values.setdefault(int(r["N"]), []).append(float(r[key]))
            if values:
                x = sorted(values)
                ax.loglog(x, [np.mean(values[v]) for v in x], "o-", label=case)
        ax.set(xlabel="Number of particles $N$", ylabel=label)
        ax.legend()
        save(fig, out, f"scaling_{key}")


def plot_run(folder):
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    n = json.loads((folder / "config.json").read_text())["n"]
    data = np.load(folder / "trajectories.npz")
    t, K, pred, ref = (data[x] for x in ("t", "K_test", "pred", "ref"))
    read = lambda name: np.genfromtxt(folder / name, delimiter=",", names=True)
    hist, per_k, curves = read("history.csv"), read("per_k.csv"), read("time_curves.csv")

    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in (("train_loss", "Training"), ("val_loss", "Validation"), ("test_loss", "Test")):
        ax.semilogy(hist["step"], hist[key], label=label)
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    save(fig, out, "loss")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, term, label in zip(axes, ("eq", "H", "L"),
                               ("Equations of motion", "Energy", "Angular momentum")):
        ax.semilogy(hist["step"], hist[f"train_{term}"], label="Training")
        ax.semilogy(hist["step"], hist[f"test_{term}"], "--", label="Test")
        ax.set(xlabel="Epoch", ylabel="Loss", title=label)
    axes[0].legend()
    save(fig, out, "loss_terms")

    for term, label in (("H", "Mean relative energy drift"), ("P", "Mean linear momentum drift"),
                        ("L", "Mean angular momentum drift")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(curves["t"][1:], curves[f"{term}_pinn"][1:], label="PINN")
        ax.semilogy(curves["t"][1:], curves[f"{term}_ref"][1:], "--", label="Reference")
        ax.set(xlabel="$t$", ylabel=label)
        ax.legend()
        save(fig, out, f"drift_{term}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(curves["t"][1:], curves["rms_solution_error"][1:])
    ax.set(xlabel="$t$", ylabel="RMS solution error")
    save(fig, out, "solution_error")

    order = np.argsort(per_k["k"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(per_k["k"][order], per_k["rel_error_q"][order], label="$q$")
    ax.semilogy(per_k["k"][order], per_k["rel_error_p"][order], label="$p$")
    ax.set(xlabel="$k$", ylabel="Relative error")
    ax.legend()
    save(fig, out, "error_vs_k")

    score = per_k["rel_error_q"]
    chosen = {"median_k": int(np.argsort(score)[len(score) // 2]), "worst_k": int(np.argmax(score))}
    shown = sorted({0, n // 2, n - 1})
    for tag, i in chosen.items():
        # paths of selected particles in the plane
        fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 4), squeeze=False)
        for ax, j in zip(axes[0], shown):
            ax.plot(ref[i, :, 2 * j], ref[i, :, 2 * j + 1], label="Reference")
            ax.plot(pred[i, :, 2 * j], pred[i, :, 2 * j + 1], "--", label="PINN")
            ax.set(xlabel="$x$", ylabel="$y$", title=f"particle {j + 1}")
        axes[0, 0].legend()
        fig.suptitle(f"$k$ = {K[i]:.3f}")
        save(fig, out, f"paths_{tag}")

        fig, axes = plt.subplots(len(shown), 4, figsize=(16, 3 * len(shown)), squeeze=False)
        for row, j in zip(axes, shown):
            cols = (2 * j, 2 * j + 1, 2 * n + 2 * j, 2 * n + 2 * j + 1)
            for ax, col, name in zip(row, cols, ("x", "y", "p_x", "p_y")):
                ax.plot(t, ref[i, :, col], label="Reference")
                ax.plot(t, pred[i, :, col], "--", label="PINN")
                ax.set(xlabel="$t$", ylabel=f"${name}$, particle {j + 1}")
        axes[0, 0].legend()
        fig.suptitle(f"$k$ = {K[i]:.3f}")
        save(fig, out, f"trajectories_{tag}")

# ======================= result layout ====================
CASE_ORDER = ("harmonic", "alpha", "beta", "full")


def run_folder(case, n, cfg):
    """<out>/N<n>/<case>/<case>_N<n>_seed<seed>[_quick]"""
    name = f"{case}_N{n}_seed{cfg.seed}{'_quick' if cfg.quick else ''}"
    return Path(cfg.out) / f"N{n}" / case / name


def run_logged(case, n, cfg, device):
    """One run, with its screen output (and any error) also written to its own log.txt."""
    folder = run_folder(case, n, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "log.txt"
    log.unlink(missing_ok=True)          # a rerun replaces the old log
    tee = Tee(log)
    try:
        with contextlib.redirect_stdout(tee):
            try:
                print("device:", device)
                print({x: getattr(cfg, x) for x in ("m_outer", "m_center", "r0")})
                run(case, n, cfg, device)
            except BaseException:
                traceback.print_exc(file=tee)
                raise
    finally:
        tee.file.close()


def write_summaries(result, out, folder):
    """Row in <out>/summary.csv (all runs) and a summary.csv inside the run folder."""
    add_to_summary(result, out)
    with open(folder / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)


def plot_extras(folder):
    """all_data.pickle and a one-page diagnostics figure (png, pdf, pickle)."""
    read = lambda name: np.atleast_1d(np.genfromtxt(folder / name, delimiter=",", names=True))
    columns = lambda a: {key: a[key] for key in a.dtype.names}
    hist, per_k, curves = (columns(read(x)) for x in ("history.csv", "per_k.csv", "time_curves.csv"))
    with np.load(folder / "trajectories.npz") as data:
        arrays = {key: data[key] for key in data.files}
    with open(folder / "all_data.pickle", "wb") as f:
        pickle.dump({"config": json.loads((folder / "config.json").read_text()),
                     "metrics": json.loads((folder / "metrics.json").read_text()),
                     "history": hist, "per_k": per_k, "time_curves": curves, **arrays}, f)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    ax = axes[0, 0]
    for key, label in (("train_loss", "Training"), ("val_loss", "Validation"), ("test_loss", "Test")):
        ax.semilogy(hist["step"], hist[key], label=label)
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    for ax, term, label in zip((axes[0, 1], axes[0, 2], axes[1, 0]), ("H", "P", "L"),
                               ("Relative energy drift", "Linear momentum drift",
                                "Angular momentum drift")):
        ax.semilogy(curves["t"][1:], curves[f"{term}_pinn"][1:], label="PINN")
        ax.semilogy(curves["t"][1:], curves[f"{term}_ref"][1:], "--", label="Reference")
        ax.set(xlabel="$t$", ylabel=label)
        ax.legend()
    axes[1, 1].semilogy(curves["t"][1:], curves["rms_solution_error"][1:])
    axes[1, 1].set(xlabel="$t$", ylabel="RMS solution error")
    order = np.argsort(per_k["k"])
    axes[1, 2].semilogy(per_k["k"][order], per_k["rel_error_q"][order], label="$q$")
    axes[1, 2].semilogy(per_k["k"][order], per_k["rel_error_p"][order], label="$p$")
    axes[1, 2].set(xlabel="$k$", ylabel="Relative error")
    axes[1, 2].legend()
    save(fig, folder, "diagnostics")


def plot_all_losses(root):
    """Grid of loss curves, rows = N, columns = case, saved in the top folder."""
    runs = {}
    for path in sorted(root.glob("N*/*/*/history.csv")):
        config = json.loads((path.parent / "config.json").read_text())
        if not config["quick"]:
            runs.setdefault((config["n"], config["case"]), []).append(path)
    if not runs:
        return
    sizes = sorted({n for n, _ in runs})
    fig, axes = plt.subplots(len(sizes), len(CASE_ORDER), squeeze=False,
                             figsize=(4 * len(CASE_ORDER), 3 * len(sizes)))
    for row, n in zip(axes, sizes):
        for ax, case in zip(row, CASE_ORDER):
            ax.set(title=f"N = {n}, {case}", xlabel="Epoch", ylabel="Loss")
            for i, path in enumerate(runs.get((n, case), [])):
                hist = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
                for colour, key, label in (("C0", "train_loss", "Training"),
                                           ("C1", "val_loss", "Validation"),
                                           ("C2", "test_loss", "Test")):
                    ax.semilogy(hist["step"], hist[key], color=colour,
                                label=label if i == 0 else None)
            if (n, case) in runs:
                ax.legend()
    save(fig, root, "all_losses")

# ========================= checks =========================
def selftest():
    n, a, b, r0 = 5, 0.5, 0.5, 1.0
    m = np.where(np.arange(n) % 2 == 0, 2.0, 1.0)     # test values only
    mt = torch.tensor(m)
    z0 = initial_state(n, 1.0)
    z = torch.tensor(z0) + 0.1 * torch.randn(4, 4 * n, generator=torch.Generator().manual_seed(1))
    z.requires_grad_(True)
    k = torch.linspace(1.0, 10.0, 4).reshape(-1, 1)
    g, = torch.autograd.grad(hamiltonian(z, k, mt, a, b, r0).sum(), z)
    dq, dp = g.chunk(2, 1)
    e1 = (rhs(z, k, mt, a, b, r0) - torch.cat([dp, -dq], 1)).abs().max().item()

    t, ks = np.linspace(0, 2, 41), np.array([1.0, 10.0])
    sol = [reference(z0, t, ks, m, a, b, r0, s) for s in (20, 40, 80)]
    x = torch.tensor(sol[0].reshape(-1, 4 * n))
    kk = torch.tensor(np.repeat(ks, len(t))).reshape(-1, 1)
    H = hamiltonian(x, kk, mt, a, b, r0).reshape(2, -1)
    P, L = invariants(x)
    P, L = P.reshape(2, -1, 2), L.reshape(2, -1)
    e2 = [(y - y[:, :1]).abs().max().item() for y in (H, P, L)]
    ratio = np.abs(sol[0] - sol[1]).max() / np.abs(sol[1] - sol[2]).max()
    e3 = np.abs(initial_state(3, 1.0)[6:] - TRIATOMIC_P.ravel()).max()
    print(f"rhs vs autograd of H        : {e1:.2e}")
    print(f"reference drift in H, P, L  : " + ", ".join(f"{v:.1e}" for v in e2))
    print(f"self-convergence ratio      : {ratio:.2f} (second order = 4)")
    print(f"N = 3 momenta vs triatomic  : {e3:.2e}")
    assert e1 < 1e-9 and max(e2) < 1e-8 and 3.5 < ratio < 4.5 and e3 < 1e-12
    print("all checks passed")


def check_against_triatomic(cfg):
    """Compare H, rhs, P, L and the embedding frequencies with the project module."""
    import src.tri_mech_scalar_r0 as tri
    m = torch.tensor(masses(3, cfg))
    z0 = torch.tensor(initial_state(3, cfg.spacing))
    z = z0 + 0.1 * torch.randn(6, 12, generator=torch.Generator().manual_seed(0))
    k = torch.linspace(1.0, 10.0, 6).reshape(-1, 1)
    P, L = invariants(z)
    w_tri = tri.normal_mode_frequencies_torch(k, m=cfg.m_outer, M=cfg.m_center)
    w_new = torch.sqrt(k) * torch.tensor(embedding_frequencies(3, cfg))
    pairs = {"H": (hamiltonian(z, k, m, cfg.alpha, cfg.beta, cfg.r0), tri.hamiltonian_torch(z, k)),
             "rhs": (rhs(z, k, m, cfg.alpha, cfg.beta, cfg.r0), tri.rhs_torch(z, k)),
             "P": (P, tri.linear_momentum_torch(z)), "L": (L, tri.angular_momentum_torch(z)),
             "frequencies": (w_new.sort(1).values, torch.cat(list(w_tri), 1).sort(1).values)}
    ok = True
    for name, (mine, theirs) in pairs.items():
        diff = (mine.reshape(-1) - theirs.reshape(-1)).abs().max().item()
        ok &= diff < 1e-9
        print(f"{name:12s} max difference {diff:.2e}")
    print("MATCH" if ok else "MISMATCH: do not use the results until this is resolved")


class Tee:
    """Print to the screen and append to a log file."""

    def __init__(self, path):
        self.screen, self.file = sys.stdout, open(path, "a")

    def write(self, text):
        self.screen.write(text)
        self.file.write(text)
        self.flush()

    def flush(self):
        self.screen.flush()
        self.file.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="all", choices=[*CASES, "all"])
    ap.add_argument("--N", type=int, nargs="+", default=[2, 4, 6, 8, 9])
    ap.add_argument("--weights", type=float, nargs=3, metavar=("EQ", "H", "L"),
                    default=[0.4339, 0.3738, 0.1923])
    ap.add_argument("--norm", default="total", choices=["total", "site"])
    ap.add_argument("--m-outer", type=float, default=1.0, help="mass m (odd-numbered particles)")
    ap.add_argument("--m-center", type=float, default=10.0, help="mass M (even-numbered particles)")
    for name in ("alpha", "beta"):
        ap.add_argument(f"--{name}", type=float, default=0.5)
    ap.add_argument("--r0", type=float, default=1.0, help="rest length, as in the triatomic study")
    ap.add_argument("--spacing", type=float, default=1.0, help="initial particle spacing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_fpuchain2d")
    ap.add_argument("--t-end", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=7000)
    ap.add_argument("--lbfgs-steps", type=int, default=80)
    ap.add_argument("--lbfgs-iter", type=int, default=300)
    ap.add_argument("--points", type=int, default=1000)
    ap.add_argument("--num-k", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--val-times", type=int, default=500)
    ap.add_argument("--num-val", type=int, default=50)
    ap.add_argument("--embedding", default="triatomic", choices=["triatomic", "chain"])
    ap.add_argument("--eval-times", type=int, default=500)
    ap.add_argument("--substeps", type=int, default=15)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from saved results")
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    if cfg.plot_only:
        for history in sorted(Path(cfg.out).rglob("history.csv")):
            plot_run(history.parent)
            plot_extras(history.parent)
        plot_all_losses(Path(cfg.out))
        return plot_summary(Path(cfg.out))
    names = ("m_outer", "m_center", "r0")
    if any(getattr(cfg, x) is None for x in names):
        try:
            import src.tri_mech_scalar_r0 as tri
        except ImportError as e:
            ap.error(f"cannot import src.tri_mech_scalar_r0 ({e}); run from the project root "
                     "or give --m-outer --m-center --r0 --alpha --beta")
        for x in names:
            if getattr(cfg, x) is None:
                setattr(cfg, x, float(getattr(tri, x.upper())))
    if cfg.check:
        return check_against_triatomic(cfg)
    if min(cfg.N) < 2:
        ap.error("N must be at least 2")
    if cfg.quick:
        cfg.epochs, cfg.lbfgs_steps, cfg.lbfgs_iter = 20, 2, 5
        cfg.points, cfg.num_k, cfg.val_every = 100, 30, 10
        cfg.val_times, cfg.eval_times, cfg.num_val = 20, 50, 5
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # sys.stdout = Tee(Path(cfg.out) / "log.txt")
    print("device:", device)
    print({x: getattr(cfg, x) for x in names})
    for n in cfg.N:
        for case in (CASES if cfg.case == "all" else [cfg.case]):
            run_logged(case, n, cfg, device)
            plot_all_losses(Path(cfg.out))
    plot_summary(Path(cfg.out))


if __name__ == "__main__":
    main()