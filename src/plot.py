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

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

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
})


# ============================================================
# Color Palette
# ============================================================

PINN_COLOR="tab:blue"

SCIPY_COLOR="tab:orange"

EM_COLOR="tab:green"

TRAIN_COLOR="tab:blue"

TEST_COLOR="tab:orange"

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
        dpi=300,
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
# Plotting Functions
# ============================================================

def plot_training_results(
        train_losses,
        test_losses,
        best_step,

        train_eq_losses,
        train_ham_losses,
        train_mom_losses,
        train_angular_losses,

        test_eq_losses,
        test_ham_losses,
        test_mom_losses,
        test_angular_losses,

        t_grid,
        z_pinn,
        output_dir,
        k_value,
):
    
    fig, axes = plt.subplots(1, 4, figsize=(20,5), gridspec_kw={'width_ratios': [1, 1, 1, 1]})

    # Share y-axis between Body 1 and Body 2 solution panels
    axes[3].sharey(axes[2])
    # ============================================================
    # Training Loss Components
    # ============================================================

    axes[0].semilogy(train_eq_losses,
                     label="Hamiltonian Residual")

    axes[0].semilogy(train_ham_losses, 
                     label="Hamiltonian")

    axes[0].semilogy(train_mom_losses, 
                     label="Linear Momentum")

    axes[0].semilogy(train_angular_losses, 
                     label="Angular Momentum")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss Components")
    axes[0].grid(True)
    axes[0].legend(fontsize=8)
    # axes[0].set_xticks([0, round(len(eq_losses), -3)])
    # ============================================================
    # Train/Test Loss
    # ============================================================

    axes[1].semilogy(train_losses,
                     label="Train")

    axes[1].semilogy(test_losses,
                     label="Test")

    axes[1].axvline(
        best_step,
        color="red",
        linestyle="--",
        label=f"Best @ {best_step}",
    )
    axes[1].set_title("Training History")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_xticks([0, round(len(train_losses), -3)])
    # ============================================================
    # PINN Solution -Body 1/ Body 2
    # ============================================================

    axes[2].plot(
        t_grid,
        z_pinn[:,0],
        label=r"$q_{1x}$"
    )

    axes[2].plot(
        t_grid,
        z_pinn[:,4],
        label=r"$p_{1x}$"
    )
    axes[2].set_title("PINN Solution - Body 1")
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel("State")
    
    axes[2].grid(True)
    axes[2].legend()
    
    axes[3].plot(t_grid, z_pinn[:, 2], label=r"$q_{2x}$")
    axes[3].plot(t_grid, z_pinn[:, 6], label=r"$p_{2x}$")
    axes[3].set_xlabel("Time")
    axes[3].set_title("PINN Solution — Body 2")
    axes[3].grid(True)
    axes[3].legend()
    plt.setp(axes[3].get_yticklabels(), visible=False)  # avoid duplicate y-axis labels
    plt.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"training_results_k_{k_value:.2f}",
    )

#


    


 
def plot_conservation_errors(
        t_grid,
        H_err_pinn,
        H_err_em,
        P_err_pinn,
        P_err_em,
        L_err_pinn,
        L_err_em,
        output_dir,
        k_value,
):

    fig, axes = plt.subplots(1, 3, figsize=(18,5))

    # ============================================================
    # Hamiltonian Conservation Error
    # ============================================================

    axes[0].semilogy(
        t_grid,
        H_err_pinn,
        linewidth=2,
        label="PINN",
    )

    axes[0].semilogy(
        t_grid,
        H_err_em,
        linewidth=2,
        label="González EM",
    )

    axes[0].set_xlabel("Time")
    axes[0].set_ylabel(r"$\|H(t)-H(0)\|$")
    axes[0].set_title("Hamiltonian")
    axes[0].grid(True)
    axes[0].legend()

    # ============================================================
    # Linear Momentum Conservation Error
    # ============================================================

    axes[1].semilogy(
        t_grid,
        P_err_pinn,
        linewidth=2,
        label="PINN",
    )

    axes[1].semilogy(
        t_grid,
        P_err_em,
        linewidth=2,
        label="González EM",
    )

    axes[1].set_xlabel("Time")
    axes[1].set_ylabel(r"$\|P(t)-P(0)\|$")
    axes[1].set_title("Linear Momentum")
    axes[1].grid(True)
    axes[1].legend()

    # ============================================================
    # Angular Momentum Conservation Error
    # ============================================================

    axes[2].semilogy(
        t_grid,
        L_err_pinn,
        linewidth=2,
        label="PINN",
    )

    axes[2].semilogy(
        t_grid,
        L_err_em,
        linewidth=2,
        label="González EM",
    )

    axes[2].set_xlabel("Time")
    axes[2].set_ylabel(r"$\|L(t)-L(0)\|$")
    axes[2].set_title("Angular Momentum")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()

    save_figure(
        fig,
        output_dir,
         f"conservation_errors_k_{k_value:.2f}",
    )