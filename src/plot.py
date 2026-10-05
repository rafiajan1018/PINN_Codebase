"""
=============================================================
plot.py

Reusable plotting utilities for Hamiltonian PINNs

Author : Rafia Jan

Description
-----------
This module provides reusable plotting functions for

    • Training history
    • State comparison
    • Phase portraits
    • Hamiltonian conservation
    • Linear momentum conservation
    • Angular momentum conservation
    • Relative trajectory error

It also automatically

    • creates experiment folders
    • writes experiment descriptions
    • saves configuration
    • saves figures
    • saves plotting data

=============================================================
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

from matplotlib.lines import Line2D
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import LogLocator
from src.mechanics import (
hamiltonian_numpy, angular_momentum_numpy, linear_momentum_numpy
)
# ============================================================
# Global Plot Style
# ============================================================

plt.rcParams.update({

    "font.size":13,

    "axes.labelsize":13,

    "axes.titlesize":15,

    "legend.fontsize":11,

    "figure.figsize":(8,5),

    "figure.dpi":150,

    "savefig.dpi":300,
     
    "lines.linewidth": 1.5, 

    "font.family": "serif",     # switch to "sans-serif" if your venue requires it

    "pdf.fonttype": 42,         # embed real fonts in PDF, not outlined paths
    "ps.fonttype": 42,

    "axes.linewidth": 1.0,
})


# ============================================================
# Color Palette
# ============================================================

PINN_COLOR  = "#0072B2"   # Blue
SCIPY_COLOR = "#E69F00"   # Orange
EM_COLOR    = "#D55E00"   # Vermillion

TRAIN_COLOR = "#0072B2"   # Blue
TEST_COLOR  = "#CC79A7"   # Reddish purple

# ============================================================
# Plot Utilities
# ============================================================

def configure_axis(ax):

    ax.grid(True)

    ax.set_axisbelow(True)

    ax.tick_params(
        direction="in",
        length=6,
        width=1.2
    )


def save_pickle(obj, filename):
    """
    Save any Python object using pickle.
    """
    with open(filename, "wb") as file:

        pickle.dump(obj, file)


def save_data(data, filename):
    """
    Save the numerical data used to generate a figure.
    """
    save_pickle(data, filename)


def save_figure(fig,
                output_dir,
                figure_name,
                figure_data=None):

    figures_dir = output_dir/"figures"

    pickle_dir = output_dir/"figures_pickle"

    data_dir = output_dir/"data"

    figures_dir.mkdir(exist_ok=True)

    pickle_dir.mkdir(exist_ok=True)

    data_dir.mkdir(exist_ok=True)

    fig.savefig(
        figures_dir/f"{figure_name}.png",
        dpi=plt.rcParams["savefig.dpi"],
        bbox_inches="tight"
    )

    fig.savefig(
        figures_dir/f"{figure_name}.pdf",
        bbox_inches="tight"
    )

    save_pickle(
        fig,
        pickle_dir/f"{figure_name}.fig.pickle"
    )

    if figure_data is not None:

        save_data(
            figure_data,
            data_dir/f"{figure_name}.data.pickle"
        )

    plt.close(fig)

    # ============================================================
# Experiment Management
# ============================================================

def create_experiment_folder(experiment):
     
    project_root = Path(__file__).resolve().parent.parent
    results = project_root / "results"
    results.mkdir(exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")

    folders = sorted(
        results.glob(f"{today}_exp*")
    )

    experiment_number = len(folders)+1

    folder_name = (
        f"{today}_exp{experiment_number:03d}"
        f"_{experiment['name']}"
    )

    output_dir = results/folder_name

    output_dir.mkdir()

    return output_dir


def write_description(output_dir,
                      experiment):

    with open(
        output_dir/"description.txt",
        "w"
    ) as f:

        f.write("="*60+"\n")

        f.write("Hamiltonian PINN Experiment\n")

        f.write("="*60+"\n\n")

        f.write(
            experiment["description"]
        )


def save_config(output_dir,
                experiment):

    with open(
        output_dir/"config.json",
        "w"
    ) as f:

        json.dump(
            experiment,
            f,
            indent=4
        )


    


 
# ============================================================
# Statistics helper
# ============================================================
 
def _approx_mode(arr, bins=50):
    """Continuous-data stand-in for a statistical mode: the center of
    the histogram bin with the highest count. A literal mode is not
    meaningful for continuous floating-point errors."""
 
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan
    hist, edges = np.histogram(arr, bins=bins)
    i = hist.argmax()
    return 0.5 * (edges[i] + edges[i + 1])
 
def _sci_notation(y, pos=None):
    """Always format a tick as mantissa x 10^exponent, in the same
    style no matter what range the axis spans."""
    if y == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(y))))
    mantissa = y / (10 ** exponent)
    return rf"${mantissa:.1f}\times10^{{{exponent}}}$"

 
 
# ============================================================
# Consolidated training + conservation plot
#
# All K_train values are averaged into ONE training curve.
# All K_test values are averaged into ONE testing curve.
# No individual-k plots are generated.
#
# Panels:
#   
#   (0,0)  Loss vs epoch  (train / test)
#   (0,1)  reserved for accuracy vs epoch  (left blank for now)
#   (1,0)  Conservation errors — 2 stacked sub-rows
#              top    = Hamiltonian error vs time
#              bottom = Angular momentum error vs time
#   (1,1)  Solution residual vs time (sol_residual(t_n), train vs test)
#
# sol_residual(t_n) = (1/|K|) * sum_i || z_EM(t_n,k_i) - z_pinn(t_n,k_i) ||
# computed here from each sweep's "z_em" / "z_pinn" arrays.
#
# Linear momentum is NOT plotted because it is a hard constraint.
# ============================================================
 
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
        figsize=(14, 4.5),
    )

    # ========================================================
    # (a) Loss vs Epoch
    # ========================================================

    axes[0].semilogy(
        epochs,
        train_losses,
        color=TRAIN_COLOR,
        linewidth=2,
        label=r"$K_{\mathrm{train}}$",
    )

    axes[0].semilogy(
        epochs,
        test_losses,
        color=TEST_COLOR,
        linewidth=2,
        linestyle="--",
        label=r"$K_{\mathrm{test}}$",
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("(a) Loss vs Epoch")

    axes[0].grid(
        True,
        which="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )

    axes[0].legend(
        frameon=True,
        fontsize=9,
    )

    # ========================================================
    # (b) Accuracy vs Epoch
    # ========================================================

    axes[1].plot(
        epochs,
        train_accuracies,
        color=TRAIN_COLOR,
        linewidth=2,
        label=r"$K_{\mathrm{train}}$",
    )

    axes[1].plot(
        epochs,
        test_accuracies,
        color=TEST_COLOR,
        linewidth=2,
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

    axes[1].grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )

    axes[1].legend(
        frameon=True,
        fontsize=9,
    )

    
 
    # ========================================================
    # Layout
    # ========================================================

    fig.tight_layout()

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
# Conservation errors (train vs test) — standalone figure
#
# Two subplots stacked vertically, EACH with its own independent
# time axis (not shared, not nested inside another figure):
#
#   Row 1: Hamiltonian conservation error vs time
#   Row 2: Angular momentum conservation error vs time
# ============================================================
# ============================================================
# Last test-k diagnostics
#
# (a) Solution residual
# (b) Hamiltonian conservation error
# (c) Angular momentum conservation error
# ============================================================

# Column 2 (new): one box per row, pooling every (k, t) point
# across ALL 30 K_test values - i.e. the PINN's generalization
# spread on the held-out test set, as a single statistical
# summary rather than a per-k line.
# ============================================================
# def plot_k_diagnostics(
#         t_grid,
#         train_sweep,
#         test_sweep,
#         k_values,
#         output_dir,
# ):

#     # --------------------------------------------------------
#     #  Last seen train k — used for the time-series panels
#     # --------------------------------------------------------

#     k_val = float(k_values[-1])

#     z_pinn = train_sweep["z_pinn"][-1]
#     z_em   = train_sweep["z_em"][-1]

#     # --------------------------------------------------------
#     # Solution residual
#     # --------------------------------------------------------

#     sol_residual = np.linalg.norm(
#         z_pinn - z_em,
#         axis=1,
#     )

#     # --------------------------------------------------------
#     # Hamiltonian conservation error
#     # --------------------------------------------------------

#     H_pinn = hamiltonian_numpy(
#         z_pinn,
#         k_val,
#     )

#     H_em = hamiltonian_numpy(
#         z_em,
#         k_val,
#     )

#     H_err_pinn = np.abs(
#         H_pinn - H_pinn[0]
#     )

#     H_err_em = np.abs(
#         H_em - H_em[0]
#     )

#     # --------------------------------------------------------
#     # Angular momentum conservation error
#     # --------------------------------------------------------

#     L_pinn = angular_momentum_numpy(
#         z_pinn
#     )

#     L_em = angular_momentum_numpy(
#         z_em
#     )

#     L_err_pinn = np.abs(
#         L_pinn - L_pinn[0]
#     )

#     L_err_em = np.abs(
#         L_em - L_em[0]
#     )


    
#     # --------------------------------------------------------
#     # ALL K_test values (column 2) - pooled generalization stats
#     #
#     # These come straight from evaluate_k_group's own per_k_rms /
#     # per_k_herr / per_k_lerr (already computed there, one value
#     # per test k) - no re-computation of Hamiltonian / angular
#     # momentum here.
#     # --------------------------------------------------------
 
#     sol_residual_box = test_sweep["per_k_rms"]
#     H_err_box = test_sweep["per_k_herr"]
#     L_err_box = test_sweep["per_k_lerr"]


#     #========================================================
#     # Figure: 3 rows x 2 columns
#     #
#     # sharey="row": each box plot shares its row's y-axis (and
#     # log scale) with the matching time-series plot.
#     # sharex="col": the 3 time-series plots share one time axis;
#     # the 3 box plots share one (trivial, single-category) axis.
#     # ========================================================
 
#     # ========================================================
#     # Figure
#     # ========================================================

#     fig, axes = plt.subplots(
#         3,
#         2,
#         figsize=(13.5, 10.5),
#         sharex="col",
#         sharey=False,
#         gridspec_kw={"width_ratios": [1, 1]},
#     )

#     # ========================================================
#     # (a) Solution residual
#     # ========================================================

#     axes[0,0].semilogy(
#         t_grid,
#         sol_residual,
#         color=PINN_COLOR,
#         linewidth=2,
#     )

#     # axes[0,0].set_ylabel(
#         # r"$\|\mathbf{z}_{\mathrm{PINN}}-\mathbf{z}_{\mathrm{EM}}\|_2$"
#     # )

#     axes[0, 0].set_title(
#         "(a) Solution Residual",
#         pad=10,
#     )

#     axes[0, 0].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )

    
#     residual_stats = np.asarray(sol_residual_box)
    
#     residual_mean = np.mean(sol_residual_box)
#     residual_median = np.median(sol_residual_box)
#     residual_mode = _approx_mode(sol_residual_box)
#     residual_std = np.std(sol_residual_box)
#     axes[0, 1].boxplot(
#         sol_residual_box,
#         tick_labels=[""],
#         showmeans=True,
#         boxprops=dict(color=TEST_COLOR),
#         whiskerprops=dict(color=TEST_COLOR),
#         capprops=dict(color=TEST_COLOR),
#         medianprops=dict(color=TEST_COLOR),
#         flierprops=dict(markeredgecolor=TEST_COLOR),
#         meanprops=dict(
#             marker="^",
#             markerfacecolor=TEST_COLOR,
#             markeredgecolor=TEST_COLOR,
#             markersize=6,
#         ),
#     )
 
#     axes[0, 0].set_yscale("log")
#     axes[0, 0].yaxis.set_minor_locator(
#     LogLocator(base=10, subs=np.arange(2, 10))
# )
#     axes[0, 1].set_yscale("linear")
#     axes[0, 1].yaxis.set_major_formatter(FuncFormatter(_sci_notation))
#     # axes[0, 1].yaxis.tick_right()
#     axes[0, 1].tick_params(
#         axis="y",
#         which="both",
#         left=True,
#         right=False,
#         labelright=False,
#         labelleft=True,
#     )
#     axes[0, 1].margins(y=0.08)
#     residual_stats = {
#         "mean": residual_mean,
#         "median": residual_median,
#         "mode": residual_mode,
#         "std": residual_std,
#     }
 
#     axes[0, 1].set_title("(a')" , pad=4
#     )

#     axes[0, 1].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )
 
 
#     # ========================================================
#     # (b) Hamiltonian conservation
#     # ========================================================

#     axes[1,0].semilogy(
#         t_grid,
#         H_err_pinn,
#         color=PINN_COLOR,
#         linewidth=2,
#         label="PINN",
#     )

#     # axes[1,0].semilogy(
#     #     t_grid,
#     #     H_err_em,
#     #     color=EM_COLOR,
#     #     linestyle="--",
#     #     linewidth=2,
#     #     label="González EM",
#     # )

#     # axes[1,0].set_ylabel(
#     #     r"$|H(t)-H(0)|$"
#     # )

#     axes[1,0].set_title(
#         "(b) Hamiltonian Conservation Error",
#         pad=10,
#     )

#     axes[1,0].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )

#     # axes[1,0].legend(
#     #     fontsize=9,
#     #     frameon=True,
#     # )

   
#     H_err_box = np.asarray(H_err_box)
 
#     H_err_mean = np.mean(H_err_box)
#     H_err_median = np.median(H_err_box)
#     H_err_mode = _approx_mode(H_err_box)
#     H_err_std = np.std(H_err_box)
 
#     axes[1, 1].boxplot(
#         H_err_box,
#         tick_labels=[""],
#         showmeans=True,
#         boxprops=dict(color=TEST_COLOR),
#         whiskerprops=dict(color=TEST_COLOR),
#         capprops=dict(color=TEST_COLOR),
#         medianprops=dict(color=TEST_COLOR),
#         flierprops=dict(markeredgecolor=TEST_COLOR),
#         meanprops=dict(
#             marker="^",
#             markerfacecolor=TEST_COLOR,
#             markeredgecolor=TEST_COLOR,
#             markersize=6,
#         ),
#     )
 
#     axes[1, 0].set_yscale("log")
#     axes[1, 0].yaxis.set_minor_locator(
#     LogLocator(base=10, subs=np.arange(2, 10))
# )
#     axes[1, 1].set_yscale("linear")
#     axes[1, 1].yaxis.set_major_formatter(FuncFormatter(_sci_notation))
#     axes[1, 1].tick_params(
#         axis="y",
#         which="both",
#         left=True,
#         right=False,
#         labelright=False,
#         labelleft=True,
#         labelsize=10,
#         pad=2,
#     )
#     axes[1, 1].margins(y=0.08)
#     H_err_stats = {
#         "mean": H_err_mean,
#         "median": H_err_median,
#         "mode": H_err_mode,
#         "std": H_err_std,
#     }
 
#     axes[1, 1].set_title(
#         "(b')", pad=12
#     )

#     axes[1, 1].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )
 
#     # ========================================================
#     # (c) Angular momentum conservation
#     # ========================================================

#     axes[2,0].semilogy(
#         t_grid,
#         L_err_pinn,
#         color=PINN_COLOR,
#         linewidth=2,
#         label="PINN",
#     )

#     # axes[2,0].semilogy(
#     #     t_grid,
#     #     L_err_em,
#     #     color=EM_COLOR,
#     #     linestyle="",
#     #     linewidth=2,
#     #     label="González EM",
#     # )

#     axes[2,0].set_xlabel(
#         r"Time"
#     )

#     # axes[2,0].set_ylabel(
#     #     r"$|L(t)-L(0)|$"
#     # )

#     axes[2,0].set_title(
#         "(c) Angular Momentum Conservation Error",
#         pad=10,
#     )

#     axes[2,0].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )

#     # axes[2,0].legend(
#     #     fontsize=9,
#     #     frameon=True,
#     # )

    
    
#     L_err_box = np.asarray(L_err_box)
 
#     L_err_mean = np.mean(L_err_box)
#     L_err_median = np.median(L_err_box)
#     L_err_mode = _approx_mode(L_err_box)
#     L_err_std = np.std(L_err_box)
 
#     axes[2, 1].boxplot(
#         L_err_box,
#         tick_labels=[""],
#         showmeans=True,
#         boxprops=dict(color=TEST_COLOR),
#         whiskerprops=dict(color=TEST_COLOR),
#         capprops=dict(color=TEST_COLOR),
#         medianprops=dict(color=TEST_COLOR),
#         flierprops=dict(markeredgecolor=TEST_COLOR),
#         meanprops=dict(
#             marker="^",
#             markerfacecolor=TEST_COLOR,
#             markeredgecolor=TEST_COLOR,
#             markersize=6,
#         ),
#     )

#     axes[2, 0].set_yscale("log")
#     axes[2, 0].yaxis.set_minor_locator(
#         LogLocator(base=10, subs=np.arange(2, 10))
#     )
#     axes[2, 1].set_yscale("linear")
#     axes[2, 1].yaxis.set_major_formatter(FuncFormatter(_sci_notation))
#     axes[2, 1].tick_params(
#         axis="y",
#         which="both",
#         left=True,
#         right=False,
#         labelright=False,
#         labelleft=True,
#         labelsize=10,
#         pad=2,
#     )
#     axes[2, 1].margins(y=0.08)
#     L_err_stats = {
#         "mean": L_err_mean,
#         "median": L_err_median,
#         "mode": L_err_mode,
#         "std": L_err_std,
#     }
 
 
#     axes[2, 1].set_title(
#         "(c')", pad=12
        
#     )
 
#     axes[2, 1].grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=0.5,
#         alpha=0.35,
#     )
 
#     # ========================================================
#     # Overall title
#     # ========================================================

#     # fig.suptitle(
#     #     rf"Diagnostics at $k={k_val:.4f}$ ",
        
#     #     fontsize=14,
#     # )

    
#     # Single shared legend for the whole figure (replaces the per-panel
#     # "PINN" legends): one entry for the PINN time-series color, one for
#     # the PINN-Test boxplot color.

#     # legend_elements = [ Line2D([0], [0], color=PINN_COLOR, lw=2, label="PINN TRAIN"),
#     #     Line2D([0], [0], color=TEST_COLOR, lw=2, label="PINN TEST"),
#     #     ]
#     # fig.legend(
#     #     handles=legend_elements,
#     #     loc="upper right",
#     #     bbox_to_anchor=(0.01, 0.995),
#     #     fontsize=10,
#     #     frameon=True,
#     #     ncol=2,
#     # )
#     fig.subplots_adjust(
#         left=0.06,
#         right=0.97,
#         top=0.90,
#         bottom=0.07,
#         wspace=0.4,
#         hspace=0.5,
#     )
    

#     # Shared header for the boxplot column (replaces the per-panel titles)
#     # box_col_x = (axes[0, 1].get_position().x0 + axes[0, 1].get_position().x1) / 2
#     # fig.text(
#     #     box_col_x,
#     #     0.945,
#     #     "PINN Generalization",
#     #     ha="center",
#     #     va="bottom",
#     #     fontsize=12,
#     # )
#     save_figure(
#         fig,
#         output_dir,
#         f"last_test_k_diagnostics_{k_val:.4f}",
#         figure_data={
#             "k_value": k_val,
#             "t_grid": t_grid,
#             "solution_residual": sol_residual,
#             "H_err_pinn": H_err_pinn,
#             "H_err_em": H_err_em,
#             "L_err_pinn": L_err_pinn,
#             "L_err_em": L_err_em,
#             "per_k_rms": sol_residual_box,
#             "per_k_herr": H_err_box,
#             "per_k_lerr": L_err_box,
 
#             "per_k_rms_stats": residual_stats,
#             "per_k_herr_stats": H_err_stats,
#             "per_k_lerr_stats": L_err_stats,
#         },
#     )
    
#     # ========================================================
#     # González EM: Hamiltonian, Angular Momentum & Linear
#     # Momentum conservation errors, all vs time
#     # ========================================================
    

#     # Linear momentum error
#     P_em = linear_momentum_numpy(z_em)
#     P_err_em = np.linalg.norm(P_em - P_em[0], axis=1)

#     # Machine-precision floor ONLY for log-scale visualization
#     eps = np.finfo(float).eps

#     H_err_plot = np.maximum(H_err_em, eps)
#     L_err_plot = np.maximum(L_err_em, eps)
#     P_err_plot = np.maximum(P_err_em, eps)
#     fig_em, ax_em = plt.subplots(figsize=(7.0, 4.5))
 
#     ax_em.semilogy(
#         t_grid,
#         H_err_plot,
#         color=EM_COLOR,
#         linestyle="-",
#         linewidth=2,
#         label="Hamiltonian",
#     )
 
#     # ax_em.semilogy(
#     #     t_grid,
#     #     L_err_plot,
#     #     color=EM_COLOR,
#     #     linestyle="-",
#     #     linewidth=2,
#     #     marker="*",
#     #     markersize=4,
#     #     markevery=1,
#     #     label="Angular Momentum",
#     # )

    
#     # ax_em.semilogy(
#     # t_grid,
#     # P_err_plot,
#     # color=EM_COLOR,
#     # linestyle="--",
#     # linewidth=2,
#     # label="Linear Momentum",
#     # )
#     # ax_em.set_xlabel(r"Time")
#     # ax_em.set_ylabel(r"Conservation Error")
 
#     # ax_em.set_title(
#     #     f"González EM Conservation Errors ($k={k_val:.4f}$)",
#     #     pad=10,
#     # )
 
#     # ax_em.grid(
#     #     True,
#     #     which="both",
#     #     linestyle="--",
#     #     linewidth=0.5,
#     #     alpha=0.35,
#     # )
 
#     # ax_em.legend(
#     #     fontsize=9,
#     #     frameon=True,
#     # )
 
#     # fig_em.tight_layout()
 
#     save_figure(
#         fig_em,
#         output_dir,
#         f"gonzalez_em_conservation_errors_{k_val:.4f}",
#         figure_data={
#             "k_value": k_val,
#             "t_grid": t_grid,
#             "H_err_em": H_err_em,
#             "L_err_em": L_err_em,
#             "P_err_em": P_err_em,
#         },
#     )
 
# # ============================================================
# # Optuna optimization history (objective vs trial)
# # ============================================================
 
# def plot_optuna_history(
#         study,
#         output_dir,
#         direction="minimize",
#         show_pruned=False,
# ):
#     """
#     Publication-style objective-vs-trial plot for an Optuna study.
 
#     Parameters
#     ----------
#     study : optuna.Study
#         The Optuna study to plot (e.g. from optuna.load_study(...)).
#     output_dir : Path
#         Passed straight to save_figure; same folder used for the
#         rest of the experiment's figures.
#     direction : {"minimize", "maximize"}
#         Controls whether the running-best curve is a cumulative
#         min or max.
#     show_pruned : bool
#         If True, pruned trials are overlaid as separate markers.
#     """
 
#     df = study.trials_dataframe()
 
#     completed = df[df["state"] == "COMPLETE"].sort_values("number")
#     pruned = df[df["state"] == "PRUNED"].sort_values("number")
 
#     trial_nums = completed["number"].to_numpy()
#     values = completed["value"].to_numpy()
 
#     if direction == "minimize":
#         running_best = np.minimum.accumulate(values)
#     else:
#         running_best = np.maximum.accumulate(values)
 
#     fig, ax = plt.subplots(figsize=(7, 4.5))
 
#     ax.scatter(
#         trial_nums,
#         values,
#         s=22,
#         facecolors="none",
#         edgecolors=PINN_COLOR,
#         linewidths=2,
#         alpha=0.85,
#         label="Completed trial",
#     )
 
#     if show_pruned and not pruned.empty:
#         ax.scatter(
#             pruned["number"],
#             pruned["value"],
#             s=22,
#             marker="x",
#             color=EM_COLOR,
#             alpha=0.85,
#             label="Pruned trial",
#         )
 
#     ax.plot(
#         trial_nums,
#         running_best,
#         color=TEST_COLOR,
#         linewidth=2,
#         label="Best value",
#     )
 
#     ax.set_yscale("log")
#     ax.set_xlabel("Trial number")
#     ax.set_ylabel("Objective value")
#     ax.set_title("Optuna Optimization History")
 
#     configure_axis(ax)
 
#     ax.grid(
#         True,
#         which="both",
#         linestyle="--",
#         linewidth=2,
#         alpha=0.85,
#     )
 
#     ax.legend(
#         fontsize=9,
#         frameon=True,
#     )
 
#     fig.tight_layout()
 
#     save_figure(
#         fig,
#         output_dir,
#         "optuna_history",
#         figure_data={
#             "trial_number": trial_nums,
#             "objective_value": values,
#             "running_best": running_best,
#             "pruned_trial_number": pruned["number"].to_numpy(),
#             "pruned_value": pruned["value"].to_numpy(),
#         },
#     )
 
#     return fig    