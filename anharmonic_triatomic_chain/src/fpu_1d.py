"""
Parametric PINN for the classical 1D FPU alpha-beta chain, fixed ends, unit masses.

    H = sum_{i=1}^{N} p_i^2/2 + sum_{i=0}^{N} V(q_{i+1} - q_i),   q_0 = q_{N+1} = 0
    V(r) = k r^2/2 + alpha r^3/3 + beta r^4/4

Ablation: linear (alpha = beta = 0), alpha only, beta only, full.
The linear case is compared with the exact normal-mode solution, the others with an
energy-preserving discrete-gradient integrator. Energy is the conserved quantity;
linear momentum is NOT conserved with fixed ends.

    python fpu_1d.py --quick                              # installation check only
    python fpu_1d.py --case all --N 2                     # ablation
    python fpu_1d.py --case all --N 2 8 16 32             # ablation + scaling
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

CASES = {"linear": (0.0, 0.0), "alpha": (0.5, 0.0), "beta": (0.0, 0.5), "full": (0.5, 0.5)}
W_EQ, W_H = 0.537, 0.463          # N = 3 triatomic weights without the L term, renormalised
LR, CLIP, HIDDEN, LAYERS = 0.0015306, 3.1495, 256, 3


# ========================= set-up =========================
def modes(n):
    """Orthonormal sine modes S (n x n) and frequencies at k = 1."""
    j = np.arange(1, n + 1)
    S = np.sqrt(2.0 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
    return S, 2.0 * np.sin(np.pi * j / (2 * (n + 1)))


def initial_state(n, energy_per_particle):
    """
    Lowest min(3, n) modes, at rest, sharing equally the harmonic energy
    n * energy_per_particle evaluated at k = 1.
    """
    S, w = modes(n)
    used = min(3, n)
    Q = np.zeros(n)
    Q[:used] = np.sqrt(2.0 * n * energy_per_particle / used) / w[:used]
    return np.concatenate([S @ Q, np.zeros(n)])


# ========================= physics ========================
def strains(q):
    zero = torch.zeros_like(q[:, :1])
    return torch.diff(torch.cat([zero, q, zero], dim=1), dim=1)


def hamiltonian(z, k, alpha, beta):
    q, p = z.chunk(2, dim=1)
    r = strains(q)
    return 0.5 * p.pow(2).sum(1) + (0.5 * k * r**2 + alpha / 3 * r**3 + beta / 4 * r**4).sum(1)


def rhs(z, k, alpha, beta):
    q, p = z.chunk(2, dim=1)
    r = strains(q)
    tension = k * r + alpha * r**2 + beta * r**3
    return torch.cat([p, torch.diff(tension, dim=1)], dim=1)


# ====================== reference solutions ===============
def exact_linear(z0, t, k):
    n = len(z0) // 2
    S, w1 = modes(n)
    Q0, P0 = S @ z0[:n], S @ z0[n:]
    out = []
    for kv in k:
        w = np.sqrt(kv) * w1
        c, s = np.cos(np.outer(t, w)), np.sin(np.outer(t, w))
        out.append(np.hstack([(Q0 * c + P0 / w * s) @ S, (P0 * c - Q0 * w * s) @ S]))
    return np.stack(out)


def discrete_gradient_reference(z0, t, k, alpha, beta, substeps=20, tol=1e-12):
    """Energy-preserving scheme, all k advanced together, fixed-point iteration."""
    n, nk = len(z0) // 2, len(k)
    k = np.asarray(k)[:, None]
    z = np.tile(z0, (nk, 1))
    out = np.empty((nk, len(t), 2 * n))
    out[:, 0] = z

    def strain(q):
        return np.diff(np.pad(q, ((0, 0), (1, 1))), axis=1)

    for i in range(len(t) - 1):
        dt = (t[i + 1] - t[i]) / substeps
        for _ in range(substeps):
            q0, p0 = z[:, :n], z[:, n:]
            a = strain(q0)
            q1, p1 = q0 + dt * p0, p0
            for _iteration in range(100):
                b = strain(q1)
                dV = (0.5 * k * (a + b) + alpha / 3 * (a**2 + a * b + b**2)
                      + beta / 4 * (a + b) * (a**2 + b**2))
                p_new = p0 + dt * np.diff(dV, axis=1)
                q_new = q0 + dt * 0.5 * (p0 + p_new)
                change = max(np.abs(q_new - q1).max(), np.abs(p_new - p1).max())
                q1, p1 = q_new, p_new
                if change < tol:
                    break
            else:
                raise RuntimeError("reference solver did not converge; increase --substeps")
            z = np.hstack([q1, p1])
        out[:, i + 1] = z
    return out


# =========================== PINN =========================
class PINN(nn.Module):
    """Inputs: t, k, sin/cos of the N linear mode frequencies. Outputs: q and p."""

    def __init__(self, z0):
        super().__init__()
        n = len(z0) // 2
        self.register_buffer("z0", torch.tensor(z0).reshape(1, -1))
        self.register_buffer("w1", torch.tensor(modes(n)[1]))
        layers = [nn.Linear(2 * n + 2, HIDDEN), nn.GELU()]
        for _ in range(LAYERS - 1):
            layers += [nn.Linear(HIDDEN, HIDDEN), nn.GELU()]
        layers.append(nn.Linear(HIDDEN, 2 * n))
        self.net = nn.Sequential(*layers)

    def forward(self, t, k):
        phase = t * torch.sqrt(k) * self.w1
        x = torch.cat([t, k, torch.sin(phase), torch.cos(phase)], dim=1)
        return self.z0 + (1.0 - torch.exp(-t)) * self.net(x)


def loss_fn(model, t, k, alpha, beta):
    z, z_t = torch.func.jvp(lambda s: model(s, k), (t,), (torch.ones_like(t),))
    eq = ((z_t - rhs(z, k, alpha, beta)) ** 2).mean()
    H0 = hamiltonian(model.z0.expand(len(t), -1), k, alpha, beta)
    ham = ((hamiltonian(z, k, alpha, beta) - H0) ** 2).mean()
    return W_EQ * eq + W_H * ham


# ========================= training =======================
def train(model, K_train, K_val, K_test, alpha, beta, cfg, rng, device):
    col = lambda x: torch.tensor(np.asarray(x), device=device).reshape(-1, 1)
    train_k = col(rng.choice(K_train, size=cfg.points))
    val_t = col(np.tile(np.linspace(0, cfg.t_end, cfg.val_times), len(K_val)))
    val_k = col(np.repeat(K_val, cfg.val_times))
    test_t = col(np.tile(np.linspace(0, cfg.t_end, cfg.val_times), len(K_test)))
    test_k = col(np.repeat(K_test, cfg.val_times))
    best = {"loss": float("inf"), "step": -1, "state": None}
    history = []

    def record(step, train_value):
        with torch.no_grad():
            value = sum(loss_fn(model, t, k, alpha, beta).item() * len(t)
                        for t, k in zip(val_t.split(4000), val_k.split(4000))) / len(val_t)
        with torch.no_grad():
            test = sum(loss_fn(model, t, k, alpha, beta).item() * len(t)
                       for t, k in zip(test_t.split(4000), test_k.split(4000))) / len(test_t)
        history.append((step, train_value, value, test))
        if value < best["loss"]:
            best.update(loss=value, step=step,
                        state={n: v.detach().clone() for n, v in model.state_dict().items()})
        return value

    adam = torch.optim.Adam(model.parameters(), lr=LR)
    for step in range(cfg.epochs):
        t = torch.rand(cfg.points, 1, device=device) * cfg.t_end
        loss = loss_fn(model, t, train_k, alpha, beta)
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        adam.step()
        if step % cfg.val_every == 0 or step == cfg.epochs - 1:
            value = record(step, loss.item())
            print(f"  adam {step:5d} | train {loss.item():.3e} | val {value:.3e}", flush=True)
    if best["state"] is None:
        raise RuntimeError("no finite validation loss")

    model.load_state_dict(best["state"])
    t_fix = col(np.linspace(0, cfg.t_end, cfg.points))
    k_fix = col(np.resize(K_train, cfg.points))
    new_opt = lambda: torch.optim.LBFGS(model.parameters(), max_iter=cfg.lbfgs_iter,
                                        history_size=66, line_search_fn="strong_wolfe")
    opt = new_opt()

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, t_fix, k_fix, alpha, beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        return loss

    for i in range(cfg.lbfgs_steps):
        loss = opt.step(closure)
        value = record(cfg.epochs + i, loss.item())
        if not value <= 5 * best["loss"]:          # diverged or NaN: roll back
            model.load_state_dict(best["state"])
            opt = new_opt()
        if i % 10 == 0:
            print(f"  lbfgs {i:3d} | train {loss.item():.3e} | val {value:.3e}", flush=True)

    model.load_state_dict(best["state"])
    return history, best


# =========================== run ==========================
def run(case, n, cfg, device):
    print(f"\n=== case={case}  N={n} ===", flush=True)
    alpha, beta = CASES[case]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(42)
    K = np.sort(rng.uniform(1.0, 10.0, size=cfg.num_k))
    K = K[rng.permutation(cfg.num_k)]
    a = int(0.70 * cfg.num_k)
    K_train, K_test = K[:a], K[a:]
    K_val = K_train[::5]     # subset of training k, for checkpoint selection
    print(f"k values: train {len(K_train)}, val {len(K_val)} (from train), test {len(K_test)}")

    z0 = initial_state(n, cfg.energy)
    model = PINN(z0).to(device)
    start = time.time()
    history, best = train(model, K_train, K_val, K_test, alpha, beta, cfg, rng, device)
    seconds = time.time() - start

    t = np.linspace(0.0, cfg.t_end, cfg.eval_times)
    if case == "linear":
        ref = exact_linear(z0, t, K_test)
    else:
        ref = discrete_gradient_reference(z0, t, K_test, alpha, beta, cfg.substeps)
    tt = torch.tensor(np.tile(t, len(K_test)), device=device).reshape(-1, 1)
    kk = torch.tensor(np.repeat(K_test, len(t)), device=device).reshape(-1, 1)
    with torch.no_grad():
        z = torch.cat([model(x, y) for x, y in zip(tt.split(20000), kk.split(20000))])
        H0 = hamiltonian(model.z0.expand(len(tt), -1), kk, alpha, beta)
        drift = ((hamiltonian(z, kk, alpha, beta) - H0).abs() / H0).reshape(len(K_test), -1)
    pred = z.cpu().numpy().reshape(ref.shape)
    error = pred - ref
    rms = lambda x: float(np.sqrt(np.mean(x**2)))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    result = {"run": stamp, "case": case, "N": n, "alpha": alpha, "beta": beta, "seed": cfg.seed,
              "quick": cfg.quick,
              "parameters": sum(p.numel() for p in model.parameters()),
              "train_seconds": round(seconds, 1), "best_step": best["step"],
              "best_val_loss": best["loss"],
              "rel_error_q": rms(error[..., :n]) / rms(ref[..., :n] - z0[:n]),
              "rel_error_p": rms(error[..., n:]) / rms(ref[..., n:]),
              "rel_energy_drift_mean": drift.mean().item(),
              "rel_energy_drift_max": drift.max().item()}

    folder = Path(cfg.out) / f"{case}_N{n}_seed{cfg.seed}{'_quick' if cfg.quick else ''}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    (folder / "config.json").write_text(json.dumps(
        {**vars(cfg), "command": " ".join(sys.argv), "python": platform.python_version(),
         "torch": torch.__version__, "numpy": np.__version__, "device": device,
         "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
         "alpha": alpha, "beta": beta, "loss_weights": [W_EQ, W_H], "learning_rate": LR,
         "grad_clip": CLIP, "hidden": HIDDEN, "layers": LAYERS, "initial_state": z0.tolist(), "K_train": K_train.tolist(),
         "K_val": K_val.tolist(), "K_test": K_test.tolist()}, indent=2))
    np.savetxt(folder / "history.csv", np.array(history), delimiter=",",
               header="step,train_loss,val_loss,test_loss", comments="")

    # raw data, so that every figure and number can be reproduced without retraining
    np.savez_compressed(folder / "trajectories.npz", t=t, K_test=K_test, pred=pred, ref=ref)
    drift_np = drift.cpu().numpy()
    per_k = np.column_stack([
        K_test,
        [rms(e[:, :n]) / rms(r[:, :n] - z0[:n]) for e, r in zip(error, ref)],
        [rms(e[:, n:]) / rms(r[:, n:]) for e, r in zip(error, ref)],
        drift_np.mean(1), drift_np.max(1)])
    np.savetxt(folder / "per_k.csv", per_k, delimiter=",", comments="",
               header="k,rel_error_q,rel_error_p,energy_drift_mean,energy_drift_max")
    np.savetxt(folder / "time_curves.csv", np.column_stack(
        [t, np.sqrt(np.mean(error**2, axis=(0, 2))), drift_np.mean(0)]),
        delimiter=",", comments="", header="t,rms_solution_error,mean_rel_energy_drift")

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    steps, tr, va, te = np.array(history).T
    ax[0, 0].semilogy(steps, tr, label="Training")
    ax[0, 0].semilogy(steps, va, label="Validation")
    ax[0, 0].semilogy(steps, te, "--", label="Test")
    ax[0, 0].set(xlabel="Epoch", ylabel="Loss")
    ax[0, 0].legend()
    ax[0, 1].semilogy(t[1:], np.sqrt(np.mean(error**2, axis=(0, 2)))[1:])
    ax[0, 1].set(xlabel="t", ylabel="RMS solution error")
    ax[1, 0].semilogy(t[1:], drift.mean(0).cpu().numpy()[1:])
    ax[1, 0].set(xlabel="t", ylabel="Relative energy drift")
    for j in sorted({0, n // 2}):
        line, = ax[1, 1].plot(t, ref[-1, :, j], label=f"particle {j + 1}")
        ax[1, 1].plot(t, pred[-1, :, j], "--", color=line.get_color())
    ax[1, 1].set(xlabel="t", ylabel="q (solid: reference, dashed: PINN)")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(folder / "diagnostics.png", dpi=200)
    plt.close(fig)

    table = Path(cfg.out) / "summary.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        if new:
            writer.writeheader()
        writer.writerow(result)
    print(json.dumps(result, indent=2), flush=True)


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
    ap.add_argument("--case", default="full", choices=[*CASES, "all"])
    ap.add_argument("--N", type=int, nargs="+", default=[2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_fpu1d")
    ap.add_argument("--energy", type=float, default=0.05, help="harmonic energy per particle")
    ap.add_argument("--t-end", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=7000)
    ap.add_argument("--lbfgs-steps", type=int, default=80)
    ap.add_argument("--lbfgs-iter", type=int, default=300)
    ap.add_argument("--points", type=int, default=1000)
    ap.add_argument("--num-k", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-times", type=int, default=200)
    ap.add_argument("--eval-times", type=int, default=500)
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    cfg = ap.parse_args()
    if min(cfg.N) < 2:
        ap.error("N must be at least 2")
    if cfg.quick:
        cfg.epochs, cfg.lbfgs_steps, cfg.lbfgs_iter = 20, 2, 5
        cfg.points, cfg.num_k, cfg.val_every = 100, 20, 10
        cfg.val_times, cfg.eval_times = 20, 50
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(Path(cfg.out) / "log.txt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    for n in cfg.N:
        for case in (CASES if cfg.case == "all" else [cfg.case]):
            run(case, n, cfg, device)


if __name__ == "__main__":
    main()