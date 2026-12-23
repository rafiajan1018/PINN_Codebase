"""
Separate figures from a saved fpu_1d.py run (no retraining).
    python src/plot_fpu1d.py results_fpu1d/<run_folder>
Figures are written to <run_folder>/figures as PNG, PDF and pickle.
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1])
out = run / "figures"
out.mkdir(exist_ok=True)
data = np.load(run / "trajectories.npz")
t, K, pred, ref = (data[x] for x in ("t", "K_test", "pred", "ref"))
read = lambda name: np.genfromtxt(run / name, delimiter=",", names=True)
hist, per_k, curves = read("history.csv"), read("per_k.csv"), read("time_curves.csv")
n = pred.shape[2] // 2


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    with open(out / f"{name}.pickle", "wb") as f:
        pickle.dump(fig, f)          # reopen later to restyle without the data
    plt.close(fig)


# 1. loss
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(hist["step"], hist["train_loss"], label="Training")
ax.semilogy(hist["step"], hist["val_loss"], label="Validation")
ax.semilogy(hist["step"], hist["test_loss"], "--", label="Test")
ax.set(xlabel="Epoch", ylabel="Loss")
ax.legend()
save(fig, "loss")

# 2, 3. error and energy drift against time (mean over test k)
for column, label, name in (("rms_solution_error", "RMS solution error", "solution_error"),
                            ("mean_rel_energy_drift", "Mean relative energy drift", "energy_drift")):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(curves["t"][1:], curves[column][1:])
    ax.set(xlabel="$t$", ylabel=label)
    save(fig, name)

# 4. errors against k
order = np.argsort(per_k["k"])
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(per_k["k"][order], per_k["rel_error_q"][order], label="$q$")
ax.semilogy(per_k["k"][order], per_k["rel_error_p"][order], label="$p$")
ax.set(xlabel="$k$", ylabel="Relative error")
ax.legend()
save(fig, "error_vs_k")

# 5, 6. trajectories and phase portraits at the median and worst test k
score = per_k["rel_error_q"]
chosen = {"median_k": int(np.argsort(score)[len(score) // 2]), "worst_k": int(np.argmax(score))}
particles = sorted({0, n // 2, n - 1})
for tag, i in chosen.items():
    fig, axes = plt.subplots(len(particles), 2, figsize=(10, 3 * len(particles)), squeeze=False)
    for row, j in zip(axes, particles):
        for ax, col, sym in ((row[0], j, "q"), (row[1], n + j, "p")):
            ax.plot(t, ref[i, :, col], label="Reference")
            ax.plot(t, pred[i, :, col], "--", label="PINN")
            ax.set(xlabel="$t$", ylabel=f"${sym}_{{{j + 1}}}$")
    axes[0, 0].legend()
    fig.suptitle(f"$k$ = {K[i]:.3f}")
    save(fig, f"trajectories_{tag}")

    fig, axes = plt.subplots(1, len(particles), figsize=(4 * len(particles), 4), squeeze=False)
    for ax, j in zip(axes[0], particles):
        ax.plot(ref[i, :, j], ref[i, :, n + j], label="Reference")
        ax.plot(pred[i, :, j], pred[i, :, n + j], "--", label="PINN")
        ax.set(xlabel=f"$q_{{{j + 1}}}$", ylabel=f"$p_{{{j + 1}}}$")
    axes[0, 0].legend()
    fig.suptitle(f"$k$ = {K[i]:.3f}")
    save(fig, f"phase_{tag}")

with open(run / "all_data.pickle", "wb") as f:
    pickle.dump({"t": t, "K_test": K, "pred": pred, "ref": ref,
                 "history": hist, "per_k": per_k, "time_curves": curves}, f)

print("figures saved in", out)