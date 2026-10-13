"""Optuna optimization history, styled like the manuscript figure:
teal dots = trials, blue line = best value, red filled circle = best trial.

Usage
-----
From a saved Optuna study:
    df = study.trials_dataframe()          # columns: number, value, state, ...
    plot_history(df, out="optimization_history.png")

From a CSV with columns number, value, state:
    python plot_optuna_history.py trials.csv optimization_history.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

TEAL, BLUE, RED = "#3bb3a3", "#0b72b5", "#e02424"


def plot_history(df, out="optimization_history.png", log_y=True,
                 step_line=False, title="Optuna Optimization History"):
    done = df[df["state"] == "COMPLETE"].sort_values("number")
    x, y = done["number"].to_numpy(), done["value"].to_numpy()
    best = done.loc[done["value"].idxmin()]          # idxmax() if maximizing

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=300)

    ax.scatter(x, y, s=26, color=TEAL, edgecolor="none", label="Trial", zorder=3)
    ax.plot(x, np.minimum.accumulate(y), color=BLUE, lw=2.2, label="Best value",
            drawstyle="steps-post" if step_line else "default", zorder=2)
    ax.scatter([best["number"]], [best["value"]], s=95, color=RED,
               edgecolor="#8b0000", linewidth=0.8, label="Best trial", zorder=4)

    ax.set_xlabel("Trial")
    ax.set_ylabel("Objective value")
    ax.set_title(title, loc="center", fontsize=14)
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10), numticks=20))
        ax.yaxis.set_minor_formatter(NullFormatter())

    # dashed major + minor grid
    ax.grid(True, which="major", ls="--", lw=0.8, color="0.65")
    ax.grid(True, which="minor", axis="y", ls=":", lw=0.5, color="0.8")
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_linewidth(1.6)

    # framed legend, upper right, with soft shadow
    ax.legend(loc="upper right", frameon=True, fancybox=True, shadow=True,
              framealpha=1, edgecolor="0.8", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    return fig, ax, best


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "trials.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "optimization_history.png"
    _, _, b = plot_history(pd.read_csv(csv), out)
    print(f"best trial {int(b['number'])}: {b['value']:.4e}")