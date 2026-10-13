"""
=============================================================
plot.py

Reusable plotting utilities for Hamiltonian PINNs

Author : Rafia Jan

Figures
-------
    * Training loss and accuracy vs epoch
    * Diagnostics for the last k: solution residual, Hamiltonian
      error and angular momentum error vs time, with boxplots
      over K_test
    * González EM Hamiltonian error
    * Optuna optimisation history

Also handles experiment folders, descriptions, configuration,
and saving figures together with the data behind them.

All figures are built at their final printed width (see fig_size),
so font sizes in matplotlib equal font sizes in the LaTeX PDF.
Include them with \\includegraphics[width=<same fraction>\\textwidth].
=============================================================
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from cycler import cycler

from src.mechanics import (
    hamiltonian_numpy, angular_momentum_numpy, linear_momentum_numpy
)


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
# Plot utilities
# ============================================================

def configure_axis(ax):

    ax.grid(True)

    ax.set_axisbelow(True)

    ax.tick_params(
        direction="in",
        length=6,
        width=1.2,
    )


def save_pickle(obj, filename):
    """Save any Python object using pickle."""
    with open(filename, "wb") as file:
        pickle.dump(obj, file)


def save_data(data, filename):
    """Save the numerical data used to generate a figure."""
    save_pickle(data, filename)


def save_figure(fig,
                output_dir,
                figure_name,
                figure_data=None):

    figures_dir = output_dir / "figures"
    pickle_dir = output_dir / "figures_pickle"
    data_dir = output_dir / "data"

    figures_dir.mkdir(exist_ok=True)
    pickle_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    fig.savefig(
        figures_dir / f"{figure_name}.png",
        dpi=plt.rcParams["savefig.dpi"],
        bbox_inches="tight",
    )

    fig.savefig(
        figures_dir / f"{figure_name}.pdf",
        bbox_inches="tight",
    )

    save_pickle(
        fig,
        pickle_dir / f"{figure_name}.fig.pickle",
    )

    if figure_data is not None:
        save_data(
            figure_data,
            data_dir / f"{figure_name}.data.pickle",
        )

    plt.close(fig)


# ============================================================
# Experiment management
# ============================================================

def create_experiment_folder(experiment):

    project_root = Path(__file__).resolve().parent.parent
    results = project_root / "results"
    results.mkdir(exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")

    folders = sorted(
        results.glob(f"{today}_exp*")
    )

    experiment_number = len(folders) + 1

    folder_name = (
        f"{today}_exp{experiment_number:03d}"
        f"_{experiment['name']}"
    )

    output_dir = results / folder_name

    output_dir.mkdir()

    return output_dir


def write_description(output_dir,
                      experiment):

    with open(output_dir / "description.txt", "w") as f:

        f.write("=" * 60 + "\n")
        f.write("Hamiltonian PINN Experiment\n")
        f.write("=" * 60 + "\n\n")
        f.write(experiment["description"])


def save_config(output_dir,
                experiment):

    with open(output_dir / "config.json", "w") as f:

        json.dump(
            experiment,
            f,
            indent=4,
        )


# ============================================================
# Statistics helpers
# ============================================================

def _approx_mode(arr, bins=50):
    """Continuous-data stand-in for a statistical mode: the center of
    the histogram bin with the highest count. A literal mode is not
    meaningful for continuous floating-point errors."""

    arr = np.asarray(arr)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan
    hist, edges = np.histogram(finite, bins=bins)
    i = hist.argmax()
    return 0.5 * (edges[i] + edges[i + 1])


def _box_stats(arr):
    arr = np.asarray(arr)
    return {
        "mean": np.mean(arr),
        "median": np.median(arr),
        "mode": _approx_mode(arr),
        "std": np.std(arr),
    }


def _sci_notation(y, pos=None):
    """Always format a tick as mantissa x 10^exponent, in the same
    style no matter what range the axis spans."""
    if y == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(y))))
    mantissa = y / (10 ** exponent)
    return rf"${mantissa:.1f}\times10^{{{exponent}}}$"


def _draw_box(ax, values):
    """One boxplot over a set of per-k values, in the test colour."""

    ax.boxplot(
        np.asarray(values),
        tick_labels=[""],
        showmeans=True,
        boxprops=dict(color=TEST_COLOR),
        whiskerprops=dict(color=TEST_COLOR),
        capprops=dict(color=TEST_COLOR),
        medianprops=dict(color=TEST_COLOR),
        flierprops=dict(markeredgecolor=TEST_COLOR),
        meanprops=dict(
            marker="^",
            markerfacecolor=TEST_COLOR,
            markeredgecolor=TEST_COLOR,
            markersize=6,
        ),
    )

    ax.set_yscale("linear")
    ax.yaxis.set_major_formatter(FuncFormatter(_sci_notation))
    ax.tick_params(
        axis="y",
        which="both",
        left=True,
        right=False,
        labelright=False,
        labelleft=True,
        pad=2,
    )
    ax.margins(y=0.08)


# ============================================================
# Training loss and prediction accuracy vs epoch
# ============================================================

def plot_training_loss_accuracy(
        train_losses,
        test_losses,
        train_accuracies,
        test_accuracies,
        output_dir,
):

    epochs = np.arange(1, len(train_losses) + 1)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=fig_size(1.0, aspect=0.45),
        constrained_layout=True,
    )

    # (a) Loss vs epoch
    axes[0].semilogy(
        epochs,
        train_losses,
        color=TRAIN_COLOR,
        label=r"$K_{\mathrm{train}}$",
    )

    axes[0].semilogy(
        epochs,
        test_losses,
        color=TEST_COLOR,
        linestyle="--",
        label=r"$K_{\mathrm{test}}$",
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("(a) Loss vs Epoch")
    axes[0].grid(True, which="both")
    axes[0].legend(frameon=True)

    # (b) Accuracy vs epoch
    axes[1].plot(
        epochs,
        train_accuracies,
        color=TRAIN_COLOR,
        label=r"$K_{\mathrm{train}}$",
    )

    axes[1].plot(
        epochs,
        test_accuracies,
        color=TEST_COLOR,
        linestyle="--",
        label=r"$K_{\mathrm{test}}$",
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("(b) Accuracy vs Epoch")

    axes[1].set_ylim(
        min(
            0,
            np.nanmin(train_accuracies),
            np.nanmin(test_accuracies),
        ),
        100.5,
    )

    axes[1].grid(True)
    axes[1].legend(frameon=True)

    save_figure(
        fig,
        output_dir,
        "training_loss_and_accuracy",
        figure_data={
            "epochs": epochs,
            "train_losses": np.asarray(train_losses),
            "test_losses": np.asarray(test_losses),
            "train_accuracies": np.asarray(train_accuracies),
            "test_accuracies": np.asarray(test_accuracies),
        },
    )


# ============================================================
# Last-k diagnostics
#
# Left column : time series for the last training k
#               (a) solution residual
#               (b) Hamiltonian conservation error
#               (c) angular momentum conservation error
# Right column: boxplot over ALL K_test values, taken from
#               test_sweep["per_k_rms" / "per_k_herr" / "per_k_lerr"]
#               (already computed in evaluate_k_group)
# ============================================================

def plot_k_diagnostics(
        t_grid,
        train_sweep,
        test_sweep,
        k_values,
        output_dir,
):

    # Last seen train k, used for the time-series panels
    k_val = float(k_values[-1])

    z_pinn = train_sweep["z_pinn"][-1]
    z_em = train_sweep["z_em"][-1]

    # Solution residual
    sol_residual = np.linalg.norm(
        z_pinn - z_em,
        axis=1,
    )

    # Hamiltonian conservation error
    H_pinn = hamiltonian_numpy(z_pinn, k_val)
    H_em = hamiltonian_numpy(z_em, k_val)

    H_err_pinn = np.abs(H_pinn - H_pinn[0])
    H_err_em = np.abs(H_em - H_em[0])

    # Angular momentum conservation error
    L_pinn = angular_momentum_numpy(z_pinn)
    L_em = angular_momentum_numpy(z_em)

    L_err_pinn = np.abs(L_pinn - L_pinn[0])
    L_err_em = np.abs(L_em - L_em[0])

    # Pooled statistics over all K_test values
    sol_residual_box = np.asarray(test_sweep["per_k_rms"])
    H_err_box = np.asarray(test_sweep["per_k_herr"])
    L_err_box = np.asarray(test_sweep["per_k_lerr"])

    # --------------------------------------------------------
    # Figure: 3 rows x 2 columns
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        2,
        figsize=fig_size(1.0, aspect=1.0),
        sharex="col",
        sharey=False,
        gridspec_kw={"width_ratios": [1, 1]},
        constrained_layout=True,
    )

    rows = [
        (sol_residual, sol_residual_box, "(a) Solution residual", "(a')"),
        (H_err_pinn, H_err_box, "(b) Hamiltonian error", "(b')"),
        (L_err_pinn, L_err_box, "(c) Angular momentum error", "(c')"),
    ]

    for r, (series, box, title, box_title) in enumerate(rows):

        ax_t, ax_b = axes[r, 0], axes[r, 1]

        ax_t.semilogy(
            t_grid,
            series,
            color=PINN_COLOR,
        )
        ax_t.yaxis.set_minor_locator(
            LogLocator(base=10, subs=np.arange(2, 10))
        )
        ax_t.set_title(title, pad=8)
        ax_t.grid(True, which="both")

        _draw_box(ax_b, box)
        ax_b.set_title(box_title, pad=8)
        ax_b.grid(True, which="both")

    axes[2, 0].set_xlabel("Time")

    save_figure(
        fig,
        output_dir,
        f"last_test_k_diagnostics_{k_val:.4f}",
        figure_data={
            "k_value": k_val,
            "t_grid": t_grid,
            "solution_residual": sol_residual,
            "H_err_pinn": H_err_pinn,
            "H_err_em": H_err_em,
            "L_err_pinn": L_err_pinn,
            "L_err_em": L_err_em,
            "per_k_rms": sol_residual_box,
            "per_k_herr": H_err_box,
            "per_k_lerr": L_err_box,

            "per_k_rms_stats": _box_stats(sol_residual_box),
            "per_k_herr_stats": _box_stats(H_err_box),
            "per_k_lerr_stats": _box_stats(L_err_box),
        },
    )

    # --------------------------------------------------------
    # González EM: Hamiltonian conservation error vs time
    # --------------------------------------------------------

    # Machine-precision floor ONLY for log-scale visualization
    eps = np.finfo(float).eps
    H_err_plot = np.maximum(H_err_em, eps)

    fig_em, ax_em = plt.subplots(
        figsize=fig_size(0.6),
        constrained_layout=True,
    )

    ax_em.semilogy(
        t_grid,
        H_err_plot,
        color=EM_COLOR,
        label="Hamiltonian",
    )

    save_figure(
        fig_em,
        output_dir,
        f"gonzalez_em_conservation_errors_{k_val:.4f}",
        figure_data={
            "k_value": k_val,
            "t_grid": t_grid,
            "H_err_em": H_err_em,
            "L_err_em": L_err_em,
        },
    )


# ============================================================
# Optuna optimization history (objective vs trial)
# ============================================================

def plot_optuna_history(
        study,
        output_dir,
        direction="minimize",
        show_pruned=False,
):
    """
    Publication-style objective-vs-trial plot for an Optuna study.

    Parameters
    ----------
    study : optuna.Study
        The Optuna study to plot (e.g. from optuna.load_study(...)).
    output_dir : Path
        Passed straight to save_figure; same folder used for the
        rest of the experiment's figures.
    direction : {"minimize", "maximize"}
        Controls whether the running-best curve is a cumulative
        min or max.
    show_pruned : bool
        If True, pruned trials are overlaid as separate markers.
    """

    df = study.trials_dataframe()

    completed = df[df["state"] == "COMPLETE"].sort_values("number")
    pruned = df[df["state"] == "PRUNED"].sort_values("number")

    trial_nums = completed["number"].to_numpy()
    values = completed["value"].to_numpy()

    if direction == "minimize":
        running_best = np.minimum.accumulate(values)
    else:
        running_best = np.maximum.accumulate(values)

    fig, ax = plt.subplots(
        figsize=fig_size(0.6),
        constrained_layout=True,
    )

    ax.scatter(
        trial_nums,
        values,
        s=22,
        facecolors="none",
        edgecolors=PINN_COLOR,
        linewidths=LW,
        alpha=0.85,
        label="Completed trial",
    )

    if show_pruned and not pruned.empty:
        ax.scatter(
            pruned["number"],
            pruned["value"],
            s=22,
            marker="x",
            color=EM_COLOR,
            alpha=0.85,
            label="Pruned trial",
        )

    ax.plot(
        trial_nums,
        running_best,
        color=TEST_COLOR,
        label="Best value",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Objective value")
    ax.set_title("Optuna Optimization History")

    configure_axis(ax)
    ax.grid(True, which="both")

    ax.legend(frameon=True)

    save_figure(
        fig,
        output_dir,
        "optuna_history",
        figure_data={
            "trial_number": trial_nums,
            "objective_value": values,
            "running_best": running_best,
            "pruned_trial_number": pruned["number"].to_numpy(),
            "pruned_value": pruned["value"].to_numpy(),
        },
    )

    return fig