"""
=============================================================
compare_architectures.py

Compare several PINN architectures from previously saved data
(the *.data.pickle files written by src/plot.py), without
re-running any training and without switching git branches.

Figures
-------
1. plot_loss_accuracy_grid
       2 x 2 grid
           (a) loss vs epoch      - architectures 1 and 2
           (b) accuracy vs epoch  - architectures 1 and 2
           (c) loss vs epoch      - architectures 3 and 4
           (d) accuracy vs epoch  - architectures 3 and 4

2. plot_diagnostics_comparison   (optional)
       Solution residual, Hamiltonian error and angular momentum
       error vs time, plus boxplots over K_test, for all runs.

Usage
-----
Run from the project root so that `src.plot` can be imported:

    python compare_architectures.py
=============================================================
"""

import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Importing src.plot also applies the global style (fonts, line
# widths, Okabe-Ito colours, PDF font embedding).
from src.plot import fig_size, OKABE_ITO, save_figure

# ============================================================
# Style for this script
# ============================================================

# Colour-blind-safe. Orange is left out because it is hard to
# separate from vermillion.
COLORS = [OKABE_ITO[c] for c in ("blue", "vermillion", "green", "purple")]
MARKERS = ["o", "s", "^", "D"]       # keeps curves apart in greyscale print

LEGEND_FONTSIZE = 13

plt.rcParams.update({
    "legend.fontsize": LEGEND_FONTSIZE,
    "legend.handlelength": 2.5,
    "legend.markerscale": 1.3,
    "legend.framealpha": 0.9,
    "legend.borderpad": 0.4,
    "legend.labelspacing": 0.3,
})
from cycler import cycler

# ============================================================
# LaTeX / publication settings
# ============================================================

# Put \the\textwidth in your .tex file; it prints the value in pt.
# 345.0 is only the default for the article class at 10 pt.
TEXTWIDTH_PT = 345.0

def fig_size(fraction=1.0, aspect=0.62, width_pt=TEXTWIDTH_PT):
    """Figure size in inches for a given fraction of the text width.
    aspect = height / width."""
    width_in = width_pt / 72.27 * fraction
    return (width_in, width_in * aspect)

# ============================================================
# 1. Where the saved data lives
# ============================================================
# label -> experiment folder (the one containing "data/").
# Folders may be in different git worktrees.
# The first two entries form the top row, the last two the bottom row.

RUNS = {
    "Model A": Path("results/2026-09-27_exp001_optuna_trial66_adopted"),
    "Model B": Path("results/2026-10-05_exp001_optuna_trial24_adopted"),
    "Model C": Path("results/2026-10-07_exp002_siren_parametric_hard_linear_soft_angular"),
    "Model D": Path("results/2026-09-23_exp001_optuna_trial58_adopted"),
}

OUTPUT_DIR = Path("results/comparison")


# ============================================================
# Color palette (Okabe-Ito, colour-blind safe)
# ============================================================

OKABE_ITO = {
    "black":      "#000000",
    "orange":     "#E69F00",
    "sky_blue":   "#56B4E9",
    "green":      "#009E73",
    "yellow":     "#F0E442",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "purple":     "#CC79A7",
}

PINN_COLOR  = OKABE_ITO["blue"]
SCIPY_COLOR = OKABE_ITO["orange"]
EM_COLOR    = OKABE_ITO["vermillion"]
TRAIN_COLOR = OKABE_ITO["blue"]
TEST_COLOR  = OKABE_ITO["purple"]

# ============================================================
# Global plot style  (single source of truth for line widths)
# ============================================================

LW = 1.5   # change this one number to change every line in the project

plt.rcParams.update({
    "axes.prop_cycle": cycler(color=[
        OKABE_ITO[c] for c in
        ("blue", "vermillion", "green", "orange", "sky_blue", "purple", "black")
    ]),

    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 13,
    "legend.handlelength": 2.5,
    "legend.markerscale": 1.3,
    "legend.framealpha": 0.9,
    "legend.borderpad": 0.4,
    "legend.labelspacing": 0.3,

    "lines.linewidth": LW,
    "lines.markeredgewidth": LW,
    "axes.linewidth": 0.8,
    "boxplot.boxprops.linewidth": LW,
    "boxplot.whiskerprops.linewidth": LW,
    "boxplot.capprops.linewidth": LW,
    "boxplot.medianprops.linewidth": LW,
    "boxplot.flierprops.markeredgewidth": 1.0,

    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,

    "figure.figsize": fig_size(1.0),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 3. Loading helpers
# ============================================================

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_training(run_dir):
    """Loss and accuracy history of one run."""
    path = Path(run_dir) / "data" / "training_loss_and_accuracy.data.pickle"
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    return load_pickle(path)


def load_diagnostics(run_dir):
    """Diagnostics (time series and per-k statistics) of one run."""
    data_dir = Path(run_dir) / "data"
    files = list(data_dir.glob("last_test_k_diagnostics_*.data.pickle"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one diagnostics file in {data_dir}, found {len(files)}"
        )
    return load_pickle(files[0])


# ============================================================
# 4. Figure 1: 2 x 2 loss / accuracy grid
# ============================================================

def plot_loss_accuracy_grid(runs, output_dir, share_y=False,
                            legend_fontsize=9):
    """
    2 x 2 grid: loss (left) and accuracy (right) vs epoch.
    Row 1: architectures 1 and 2. Row 2: architectures 3 and 4.

    Colour      = architecture (Okabe-Ito, colour-blind safe)
    Solid line  = training
    Dashed line = testing
    Two legend boxes above the panels: architecture | train/test.
    """

    names = list(runs)
    if len(names) != 4:
        raise ValueError(f"Expected exactly 4 architectures, got {len(names)}")

    data = {n: load_training(p) for n, p in runs.items()}
    groups = [names[:2], names[2:]]

    # Report how different train and test curves really are
    for n in names:
        tl = np.asarray(data[n]["train_losses"], dtype=float)
        te = np.asarray(data[n]["test_losses"], dtype=float)
        m = min(len(tl), len(te))
        rel = np.max(np.abs(tl[:m] - te[:m]) / np.maximum(np.abs(tl[:m]), 1e-300))
        print(f"{n}: max relative train/test loss difference = {rel:.2e}")

    fig = plt.figure(figsize=fig_size(1.0, aspect=0.95), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.05)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.32, 1, 1])

    ax_leg_arch = fig.add_subplot(gs[0, 0])
    ax_leg_style = fig.add_subplot(gs[0, 1])
    for a in (ax_leg_arch, ax_leg_style):
        a.axis("off")

    axes = np.empty((2, 2), dtype=object)
    for r in range(2):
        for c in range(2):
            kw = {}
            if r == 1:
                kw["sharex"] = axes[0, c]
            if share_y and r == 1:
                kw["sharey"] = axes[0, c]
            axes[r, c] = fig.add_subplot(gs[r + 1, c], **kw)
    for c in range(2):
        axes[0, c].tick_params(labelbottom=False)

    train_kw = dict(ls="-", lw=2.2)
    test_kw = dict(ls=(0, (3, 2)), lw=1.0, marker="o", markersize=4.5,
                   markerfacecolor="white", markeredgewidth=1.0)

    for row, group in enumerate(groups):
        for n in group:
            i = names.index(n)
            tr = data[n]
            ep = np.asarray(tr["epochs"])
            col = COLORS[i]
            mev = max(1, len(ep) // 15)

            axes[row, 0].semilogy(ep, tr["train_losses"], color=col, zorder=2, **train_kw)
            axes[row, 0].semilogy(ep, tr["test_losses"], color=col, zorder=3, markevery=mev, **test_kw)

            axes[row, 1].plot(ep, tr["train_accuracies"], color=col, zorder=2, **train_kw)
            axes[row, 1].plot(ep, tr["test_accuracies"], color=col, zorder=3, markevery=mev, **test_kw)

        axes[row, 0].set_ylabel("Loss")
        axes[row, 1].set_ylabel("Accuracy (%)")

    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")

    for ax, label in zip(axes.ravel(), ["(a)", "(b)", "(c)", "(d)"]):
        ax.grid(True, which="both")
        ax.set_title(label, loc="left", pad=2)

    # ---- legend box 1: architecture (colour) ----------------------
    arch_handles = [
        Line2D([0], [0], color=COLORS[i], ls="-", lw=2.0, label=n)
        for i, n in enumerate(names)
    ]
    ax_leg_arch.legend(
        handles=arch_handles,
        loc="center",
        ncol=2,
        # title="Architecture",
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
        handlelength=1.8,
        columnspacing=1.0,
        borderpad=0.5,
        frameon=True,
        edgecolor="0.3",
        framealpha=1.0,
    )

    # ---- legend box 2: train / test (line style) ------------------
    style_handles = [
        Line2D([0], [0], color="k", label="Training", **train_kw),
        Line2D([0], [0], color="k", label="Testing", **test_kw),
    ]
    ax_leg_style.legend(
        handles=style_handles,
        loc="center",
        ncol=1,
        # title="Data set",
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
        handlelength=2.6,
        borderpad=0.5,
        frameon=True,
        edgecolor="0.3",
        framealpha=1.0,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_figure(
        fig,
        output_dir,
        "loss_accuracy_grid",
        figure_data={n: data[n] for n in names},
    )


# ============================================================
# 5. Figure 2 (optional): diagnostics comparison
# ============================================================

def _colour_boxplot(bp, colors):
    """Give every box of a boxplot its own colour."""
    for i, c in enumerate(colors):
        bp["boxes"][i].set_color(c)
        bp["medians"][i].set_color(c)
        for artist in bp["whiskers"][2 * i:2 * i + 2] + bp["caps"][2 * i:2 * i + 2]:
            artist.set_color(c)
        bp["fliers"][i].set_markeredgecolor(c)
        bp["means"][i].set_markerfacecolor(c)
        bp["means"][i].set_markeredgecolor(c)


def plot_diagnostics_comparison(runs, output_dir):
    """
    Rows: solution residual, Hamiltonian error, angular momentum error.
    Left column: time series of the last training k, all architectures.
    Right column: boxplots over K_test, one box per architecture.
    """

    names = list(runs)
    diag = {n: load_diagnostics(p) for n, p in runs.items()}
    colors = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
    styles = {n: ["-", "--", "-.", ":"][i % 4] for i, n in enumerate(names)}

    # The time series are only comparable at the same k
    k_vals = {n: diag[n]["k_value"] for n in names}
    if len({round(float(k), 8) for k in k_vals.values()}) > 1:
        print("WARNING: runs use different k_value:", k_vals)

    fig, axes = plt.subplots(
        3, 2,
        figsize=fig_size(1.0, aspect=1.0),
        gridspec_kw={"width_ratios": [2, 1]},
        constrained_layout=True,
    )

    rows = [
        ("solution_residual", "per_k_rms", "Solution residual"),
        ("H_err_pinn", "per_k_herr", "Hamiltonian error"),
        ("L_err_pinn", "per_k_lerr", "Angular momentum error"),
    ]

    for r, (ts_key, box_key, ylabel) in enumerate(rows):
        for n in names:
            axes[r, 0].semilogy(
                diag[n]["t_grid"], diag[n][ts_key],
                color=colors[n], ls=styles[n],
            )
        axes[r, 0].set_ylabel(ylabel)

        bp = axes[r, 1].boxplot(
            [np.asarray(diag[n][box_key]) for n in names],
            tick_labels=names,
            showmeans=True,
            meanprops=dict(marker="^", markersize=5),
        )
        _colour_boxplot(bp, [colors[n] for n in names])
        axes[r, 1].set_yscale("log")
        axes[r, 1].tick_params(axis="x", rotation=30)

    axes[2, 0].set_xlabel("Time")
    axes[0, 1].set_xticklabels([])
    axes[1, 1].set_xticklabels([])

    for ax in axes.ravel():
        ax.grid(True, which="both")

    handles = [
        Line2D([0], [0], color=colors[n], ls=styles[n], label=n) for n in names
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=min(len(names), 4),
        fontsize=LEGEND_FONTSIZE,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_figure(
        fig,
        output_dir,
        "diagnostics_comparison",
        figure_data={n: diag[n] for n in names},
    )


# ============================================================
# 6. Main
# ============================================================

if __name__ == "__main__":
    plot_loss_accuracy_grid(RUNS, OUTPUT_DIR)

    # Uncomment to also compare the diagnostics:
    # plot_diagnostics_comparison(RUNS, OUTPUT_DIR)