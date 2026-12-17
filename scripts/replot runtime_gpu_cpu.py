"""
Triatomic chain: replot the saved inference times. Nothing is timed or trained.

    python scripts/replot_runtime_triatomic.py

Reads results/runtime_triatomic/runtimes_ms.csv and writes everything to a new
time-stamped folder, so the old results are not overwritten.
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))    # so that "src" can be imported
from src.plotpinn_triatomic import _style_log_axis

SOURCE = HERE.parent / "results" / "runtime_triatomic" / "runtimes_ms.csv"

# plot label: (column in the saved CSV, colour)
# The Gonzalez times were measured on the CPU.
METHODS = {
    "PINN (CPU)": ("PINN (CPU)", "#0072B2"),
    "PINN (GPU)": ("PINN (GPU)", "#000000"),
    "Gonzalez, 15 substeps": ("Gonzalez, 15 substeps", "#D55E00"),
    "Gonzalez, 1 substep": ("Gonzalez, 1 substep", "#E69F00"),
}


def main():
    with open(SOURCE, newline="") as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return np.array([float(row[name]) for row in rows])

    k_test = column("k_test")
    times = {label: column(col) for label, (col, _) in METHODS.items()}
    errors = column("PINN_rel_L2_error")
    coarse_errors = column("coarse_rel_L2_error")

    out = (HERE.parent / "results"
           / f"runtime_triatomic_{datetime.now():%Y-%m-%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=False)     # never reuse a folder

    # ---- Data and summary ----
    with open(out / "runtimes_ms.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k_test", *times, "PINN_rel_L2_error",
                         "coarse_rel_L2_error"])
        writer.writerows(zip(k_test, *times.values(), errors, coarse_errors))

    lines = [f"Replotted from: {SOURCE}",
             f"K_test values: {len(k_test)}",
             "Gonzalez: CPU timings (1 thread)"]
    cpu_median = np.median(times["PINN (CPU)"])
    gpu_median = np.median(times["PINN (GPU)"])
    for label, x in times.items():
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        lines.append(f"{label}: median {med:.3f} ms (IQR {q1:.3f}-{q3:.3f}), "
                     f"this/PINN (CPU) = {med / cpu_median:.2f}x, "
                     f"this/PINN (GPU) = {med / gpu_median:.2f}x")
    lines.append(f"PINN relative L2 error: mean {np.mean(errors):.3e}, "
                 f"max {np.max(errors):.3e}")
    lines.append(f"1-substep Gonzalez relative L2 error: mean "
                 f"{np.mean(coarse_errors):.3e}, max {np.max(coarse_errors):.3e}")
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)

    # y-limits: all measurements inside, top at the next power of ten
    all_times = np.concatenate(list(times.values()))
    y_limits = (all_times.min() / 1.6,      # small gap below the fastest run
                10 ** np.ceil(np.log10(all_times.max())))

    plt.rcParams.update({"font.size": 13, "font.family": "serif",
                         "pdf.fonttype": 42})

    # ---- Runtime against K_test ----
    fig, ax = plt.subplots(figsize=(9, 5))
    order = np.argsort(k_test)
    for label, x in times.items():
        ax.plot(k_test[order], x[order], color=METHODS[label][1], label=label)
    ax.set_yscale("log")
    ax.set_ylim(y_limits)
    ax.set_xlabel(r"$K_{\mathrm{test}}$")
    ax.set_ylabel("Wall-clock time per trajectory (ms)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "runtime_vs_k.png", dpi=300)
    fig.savefig(out / "runtime_vs_k.pdf")
    plt.close(fig)

    # ---- Boxplot of runtimes over all K_test values ----
    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    for pos, (label, x) in enumerate(times.items(), 1):
        color = METHODS[label][1]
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
                  [label.replace(", ", "\n") for label in times])
    _style_log_axis(ax)
    ax.set_ylim(y_limits)
    ax.set_ylabel("Wall-clock time per trajectory (ms)")
    ax.set_title(r"Runtime over $K_{\mathrm{test}}$", pad=10)
    fig.savefig(out / "runtime_boxplot.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "runtime_boxplot.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()