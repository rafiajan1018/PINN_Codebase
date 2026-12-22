"""
Triatomic chain: PINN inference time vs. Gonzalez integrator, boxplots over K_test.



    python benchmark_triatomic.py path/to/model.pt

Nothing is trained.
"""
import contextlib
import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAINING_SCRIPT = HERE / "anharmonic_triatomic_chain" / "scripts" / "triatomic_freq_embeded_training.py"
DUMMY_K = [0.5, 10.5, 11.0]   # throwaway warm-up values, not part of the results
REPEATS = 5                 # timed runs per K_test value (median is kept)
REF = "Gonzalez, 15 substeps"
COARSE = "Gonzalez, 1 substep"


def load_setup():
    """Run only the part above EXPERIMENT: K_test, y0, network class."""
    head, marker, _ = TRAINING_SCRIPT.read_text(
        encoding="utf-8").partition("\nEXPERIMENT = {")
    if not marker:
        sys.exit("'EXPERIMENT = {' not found in the training script")
    ns = {"__file__": str(TRAINING_SCRIPT), "__name__": "setup"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(head, str(TRAINING_SCRIPT), "exec"), ns)
    return ns


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return time.perf_counter() - start, out


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python benchmark_triatomic.py path/to/model.pt")
    weights = sys.argv[1]

    torch.set_num_threads(1)
    ns = load_setup()
    torch.set_default_dtype(torch.float64)

    k_test = np.asarray(ns["K_test"], dtype=float)
    dummy = [k for k in DUMMY_K if not np.isclose(k_test, k).any()]
    t_grid = np.linspace(0.0, ns["t_end"], ns["num_eval_points"])

    def gonzalez(substeps):
        return lambda k: ns["energy_momentum_solver"](
            ns["y0"], t_grid, k, m=ns["M_OUTER"], M=ns["M_CENTER"],
            r0=ns["R0"], alpha=ns["ALPHA"], beta=ns["BETA"],
            substeps=substeps)

    def make_pinn(device):
        init = torch.tensor(ns["y0"].reshape(1, -1), device=device)
        model = ns["PINN"](init, activation=ns["activation"],
                           hidden_dim=ns["hidden_dim"],
                           n_hidden_layers=ns["n_hidden_layers"],
                           omega_0=ns["omega_0"]).to(device)
        model.load_state_dict(
            torch.load(weights, map_location=device, weights_only=True))
        model.eval()
        t = torch.tensor(t_grid, device=device).reshape(-1, 1)

        def predict(k):
            with torch.no_grad():
                return model(t, float(k)).cpu().numpy()  # waits for the GPU
        return predict

    methods = {"PINN (CPU)": make_pinn("cpu")}
    if torch.cuda.is_available():
        methods["PINN (GPU)"] = make_pinn("cuda")
    methods[REF] = gonzalez(15)     # same setting as in training
    methods[COARSE] = gonzalez(1)   # cheaper setting, for a fair speed check

    print("Warming up with dummy k values...")
    for k in dummy:
        for fn in methods.values():
            fn(k)

    times = {name: [] for name in methods}
    errors, coarse_errors = [], []
    for i, k in enumerate(k_test, 1):
        outputs = {}
        for name, fn in methods.items():
            runs = [timed(lambda: fn(float(k))) for _ in range(REPEATS)]
            times[name].append(np.median([r[0] for r in runs]) * 1e3)  # ms
            outputs[name] = runs[-1][1]
        z_em = outputs[REF]
        for store, name in ((errors, "PINN (CPU)"), (coarse_errors, COARSE)):
            store.append(np.linalg.norm(outputs[name] - z_em)
                         / np.linalg.norm(z_em))
        print(f"\r{i}/{len(k_test)} K_test values", end="", flush=True)
    print()

    out = HERE / "results" / "runtime_triatomic"
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "runtimes_ms.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k_test", *methods, "PINN_rel_L2_error",
                         "coarse_rel_L2_error"])
        writer.writerows(zip(k_test, *times.values(), errors, coarse_errors))

    lines = [f"K_test values: {len(k_test)}, time points: {len(t_grid)}, "
             f"repeats: {REPEATS}, CPU threads: 1"]
    reference = np.median(times[REF])
    for name, x in times.items():
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        lines.append(f"{name}: median {med:.3f} ms (IQR {q1:.3f}-{q3:.3f}), "
                     f"15-substep Gonzalez/this = {reference / med:.2f}x")
    lines.append(f"PINN relative L2 error: mean {np.mean(errors):.3e}, "
                 f"max {np.max(errors):.3e}")
    lines.append(f"1-substep Gonzalez relative L2 error: mean "
                 f"{np.mean(coarse_errors):.3e}, max {np.max(coarse_errors):.3e}")
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)

    plt.rcParams.update({"font.size": 13, "font.family": "serif",
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(9, 5))
    order = np.argsort(k_test)
    for name, x in times.items():
        ax.plot(k_test[order], np.asarray(x)[order], label=name)
    ax.set_yscale("log")
    ax.set_xlabel(r"$K_{\mathrm{test}}$")
    ax.set_ylabel("Wall-clock time per trajectory (ms)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "runtime_vs_k.png", dpi=300)
    fig.savefig(out / "runtime_vs_k.pdf")
    # ---- Boxplot of runtimes over all K_test values ----
    from matplotlib.colors import to_rgba
    from src.plotpinn_triatomic import _style_log_axis

    colors = {"PINN (CPU)": "#0072B2", "PINN (GPU)": "#000000",
              REF: "#D55E00", COARSE: "#E69F00"}

    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    for pos, (name, x) in enumerate(times.items(), 1):
        color = colors[name]
        bp = ax.boxplot([x], positions=[pos], widths=0.5, patch_artist=True,
                        showmeans=True, manage_ticks=False, whis=(0, 100))
        bp["boxes"][0].set(facecolor=to_rgba(color, 0.25),
                           edgecolor=color, linewidth=1.6)
        for line in bp["whiskers"] + bp["caps"]:
            line.set(color=color, linewidth=1.6)
        bp["medians"][0].set(color=color, linewidth=2.2)
        bp["means"][0].set(marker="^", markersize=7, markerfacecolor=color,
                           markeredgecolor="black", markeredgewidth=0.8)

    ax.set_xlim(0.4, len(times) + 0.6)
    ax.set_xticks(range(1, len(times) + 1),
                  [n.replace(", ", "\n") for n in times])
    _style_log_axis(ax)
    ax.set_ylabel("Wall-clock time per trajectory (ms)")
    ax.set_title(r"Runtime over $K_{\mathrm{test}}$", pad=10)
    fig.savefig(out / "runtime_boxplot.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "runtime_boxplot.pdf", bbox_inches="tight")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()