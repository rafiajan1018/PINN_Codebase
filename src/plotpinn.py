"""
=============================================================
plotpinn.py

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
from pathlib import Path
import sys
"""
=============================================================
plotpinn.py

Reusable plotting utilities for Hamiltonian PINNs

Author : Rafia Jan

Description
-----------
This module provides reusable plotting functions for

    • Training history (loss and accuracy)
    • Last-k diagnostics (errors versus time + box plots)
    • Gonzalez EM conservation errors
    • Optuna optimization history

It also automatically

    • creates experiment folders
    • writes experiment descriptions
    • saves configuration
    • saves figures
    • saves plotting data

Replotting
----------
Every figure is drawn from a plain dictionary of numbers
(figure_data).  That dictionary is what save_figure stores in
<experiment>/data/<name>.data.pickle.  replot_from_saved() reads
those files and redraws the figures with the CURRENT code in this
module (legend, template, colours, ...) without rerunning training
or evaluation, and without touching the data pickles.

=============================================================
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import pickle
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator
from matplotlib.colors import to_rgba, to_hex

# NOTE: src.mechanics is imported lazily inside _k_diagnostics_data, the
# only place that needs it.  Replotting from saved data therefore does
# not require the model code to be importable.


# ============================================================
# Global Plot Style  (template: edit here to restyle every figure)
# ============================================================

# Font size: the single source of truth for every figure in this module.
# Titles, axis labels, tick labels and legends all use this one size, so
# the text is identical in all plots.  Change FONT_SIZE to resize it all.
FONT_SIZE = 13

TITLE_FS  = FONT_SIZE     # plot titles
LABEL_FS  = FONT_SIZE     # x / y axis titles
LEGEND_FS = TITLE_FS      # legends
TICK_FS   = FONT_SIZE     # tick labels

# Fractional margin added on each side of a linear x-axis (time, trial
# number, ...) so that no curve or marker touches the frame.
X_MARGIN = 0.03

# Legend settings (used by every legend in this module)
LEGEND_FRAME = True
# Corners tried in turn by _legend_inside; the first one that covers no
# data is used.  Reorder or shorten to change the preference.
LEGEND_LOCS = ("upper right", "upper left", "lower right", "lower left")

# Training-history figure.  Both curves use the colour of Model D in the
# architecture-comparison figure; they are told apart by line style:
#   training : solid line
#   testing  : dashed line with open circles
# To use the K_train / K_test notation of the text instead, set
#   TRAIN_LABEL = r"$K_{\mathrm{train}}$"
#   TEST_LABEL  = r"$K_{\mathrm{test}}$"
TRAIN_LABEL = "Training"
TEST_LABEL  = "Testing"

# Approximate number of open circles per testing curve (markers are
# spaced evenly with markevery).
N_TEST_MARKERS = 25

ACC_YLIM       = (-20, 105)             # None = automatic
ACC_YTICKS     = np.arange(0, 101, 20)
LOSS_YLIM      = None                   # e.g. (1e-4, 1e1) to zoom like the manuscript
EPOCH_AXIS_MAX = 8000                   # x-axis always reaches this epoch; None = data only
plt.rcParams.update({

    "font.size": FONT_SIZE,
    "axes.labelsize": LABEL_FS,
    "axes.titlesize": TITLE_FS,
    "legend.fontsize": LEGEND_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,

    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "savefig.dpi": 300,

    "lines.linewidth": 1.5,

    "font.family": "serif",     # switch to "sans-serif" if your venue requires it

    "pdf.fonttype": 42,         # embed real fonts in PDF, not outlined paths
    "ps.fonttype": 42,

    "axes.linewidth": 1.0,

    # ticks point outward on every axis (linear and logarithmic)
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8,
})


# ============================================================
# Color Palette
# ============================================================

PINN_COLOR  = "#0072B2"   # Blue
SCIPY_COLOR = "#E69F00"   # Orange
EM_COLOR    = "#D55E00"   # Vermillion

TRAIN_COLOR = "#0072B2"   # Blue
TEST_COLOR  = "#CC79A7"   # Reddish purple

BEST_COLOR  = "#E69F00"   # Orange: best Optuna trial

# Colour of Model D in the architecture-comparison figure (Okabe-Ito
# reddish purple).  Change this one line if Model D uses another colour.
MODEL_D_COLOR = "#CC79A7"

# One colour per physical quantity (Okabe-Ito subset + black), chosen by
# maximizing the smallest CIELAB distance between curves under normal
# vision, protanopia, deuteranopia and tritanopia (worst case DeltaE ~57).
# Used consistently in the diagnostics and Gonzalez figures.
COLOR_RES = "#D55E00"     # Solution residual   (vermillion)
COLOR_H   = "#0072B2"     # Hamiltonian error   (blue)
COLOR_L   = "#000000"     # Angular momentum    (black)
COLOR_P   = "#E69F00"     # Linear momentum     (orange)


# ============================================================
# Plot Utilities
# ============================================================

def configure_axis(ax, tick_direction="out"):

    ax.grid(True)

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="both",
        which="major",
        direction=tick_direction,
        length=6,
        width=1.2
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction=tick_direction,
        length=3,
        width=0.8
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
                figure_data=None,
                write_data=True):
    """
    Save a figure as PNG, PDF and pickled matplotlib figure.

    write_data : bool
        If True (default) and figure_data is given, the numerical data
        are written to <output_dir>/data/<figure_name>.data.pickle.
        Replotting passes False, so existing data files are never
        touched.
    """

    output_dir = Path(output_dir)

    figures_dir = output_dir/"figures"
    pickle_dir = output_dir/"figures_pickle"

    figures_dir.mkdir(parents=True, exist_ok=True)
    pickle_dir.mkdir(parents=True, exist_ok=True)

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

    if figure_data is not None and write_data:

        data_dir = output_dir/"data"
        data_dir.mkdir(parents=True, exist_ok=True)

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
    hist, edges = np.histogram(finite, bins=bins)
    i = hist.argmax()
    return 0.5 * (edges[i] + edges[i + 1])


def _summary_stats(arr):
    """Mean / median / approximate mode / std of a 1-D sample."""

    arr = np.asarray(arr, dtype=float)

    return {
        "mean": np.mean(arr),
        "median": np.median(arr),
        "mode": _approx_mode(arr),
        "std": np.std(arr),
    }


# ============================================================
# Axis helpers
# ============================================================

def _padded_limits(values, pad_fraction=0.04, min_pad=0.0):
    """Linear-axis limits containing all finite `values`, with a margin
    so that nothing touches the frame."""

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]

    if v.size == 0:
        return None

    lo, hi = v.min(), v.max()
    pad = max(pad_fraction * (hi - lo), min_pad)

    return lo - pad, hi + pad


def _style_linear_axis(ax):
    """Outward major/minor ticks for a linear axis."""

    ax.tick_params(axis="both", which="major",
                   direction="out", length=6, width=1.2)
    ax.tick_params(axis="both", which="minor",
                   direction="out", length=3, width=0.8)


def _style_log_axis(ax, ylim=None):
    """Log y-axis with outward major/minor ticks and a light grid."""

    ax.set_yscale("log")

    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax.yaxis.set_minor_locator(
        LogLocator(base=10, subs=np.arange(2, 10), numticks=15)
    )
    ax.yaxis.set_minor_formatter(NullFormatter())

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.tick_params(axis="both", which="major",
                   direction="out", length=6, width=1.2)
    ax.tick_params(axis="both", which="minor",
                   direction="out", length=3, width=0.8)

    ax.grid(True, which="both", linestyle="--",
            linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)


def _powers_of_ten_ticks(ax, n_decades=2):
    """Linear y-axis whose ticks sit only at 0 and at powers of ten,
    labelled 0, 10^-3, 10^-2, ...  The axis itself stays linear."""
    lo, hi = ax.get_ylim()
    k_top = int(np.floor(np.log10(hi)))
    ticks = [0.0] + [10.0 ** k
                     for k in range(k_top - n_decades + 1, k_top + 1)]
    ticks = [t for t in ticks if lo <= t <= hi]

    ax.set_yticks(ticks)
    ax.set_yticklabels(
        ["0" if t == 0 else rf"$10^{{{int(round(np.log10(t)))}}}$"
         for t in ticks]
    )


def adjust_axis_limits(ax, data_points, axis='y', is_log_scale=False,
                       max_steps=1, headroom=0.0, floor=None,
                       floor_pad_decades=0.15, min_limit=None):
    """
    Adjust axis limits based on data range and current tick intervals.
    Extends limits by tick steps if data overflows, so that every data
    point lies inside the axes and the limits end on tick values.

    headroom : float
        Log axes: minimum distance (in decades) between the data and
        the frame.  Linear axes: the same, as a fraction of the tick
        step.  If the data are closer, one more tick step is added, so
        that no curve touches the frame.
    floor : float or None
        Log axes only.  Lower cut-off of the display: the axis is never
        extended below `floor`.  If data lie on the floor (cut-off
        points), the lower limit is `floor` lowered by
        `floor_pad_decades`, so that the markers are fully visible and
        the `floor` tick stays labelled.
    min_limit : float or None
        Linear axes only.  The lower limit is never set below this
        value (e.g. 0 for quantities that cannot be negative).

    `data_points` may be a list or a numpy array; NaN/inf (and, on a
    log axis, non-positive values) are ignored.
    """

    data = np.asarray(data_points, dtype=float).ravel()
    data = data[np.isfinite(data)]
    if is_log_scale:
        data = data[data > 0.0]
    if data.size == 0:
        return

    ax.relim()
    ax.autoscale_view()

    data_min = data.min()
    data_max = data.max()

    if axis == 'x':
        get_ticks = ax.get_xticks
        set_lim = ax.set_xlim
    elif axis == 'y':
        get_ticks = ax.get_yticks
        set_lim = ax.set_ylim
    elif axis == 'z':
        get_ticks = ax.get_zticks
        set_lim = ax.set_zlim
    else:
        return

    tick_values = np.asarray(get_ticks(), dtype=float)
    if len(tick_values) < 2:
        return

    if is_log_scale:
        log_ticks = np.log10(tick_values[tick_values > 0])
        if len(log_ticks) < 2:
            return

        log_step = log_ticks[-1] - log_ticks[-2]
        if log_step <= 1e-12:
            return
        new_min, new_max = log_ticks[0], log_ticks[-1]
        log_dmin, log_dmax = np.log10(data_min), np.log10(data_max)

        steps = 0
        while new_max < log_dmax and steps < max_steps:
            new_max += log_step
            steps += 1
        if headroom and new_max - log_dmax < headroom:
            new_max += log_step

        steps = 0
        while new_min > log_dmin and steps < max_steps:
            new_min -= log_step
            steps += 1

        if floor is not None:
            log_floor = np.log10(floor)
            if log_dmin <= log_floor + 1e-9:
                new_min = log_floor - floor_pad_decades
            else:
                new_min = max(new_min, log_floor)
        elif headroom and log_dmin - new_min < headroom:
            new_min -= log_step

        set_lim([10 ** new_min, 10 ** new_max])

    else:
        step = tick_values[1] - tick_values[0]
        if step <= 1e-12:
            return
        new_min, new_max = tick_values[0], tick_values[-1]

        steps = 0
        while new_max < data_max and steps < max_steps:
            new_max += step
            steps += 1
        if headroom and new_max - data_max < headroom * step:
            new_max += step

        steps = 0
        while new_min > data_min and steps < max_steps:
            new_min -= step
            steps += 1
        if headroom and data_min - new_min < headroom * step:
            new_min -= step

        if axis == 'x' and 'dimension' in ax.get_xlabel().lower():
            new_min = max(0, new_min)
        if min_limit is not None:
            new_min = max(new_min, min_limit)

        set_lim([new_min, new_max])


# ============================================================
# Log-axis helpers (cut-off floor for error curves)
# ============================================================

def _positive_finite(arr, name=None):
    """Return a float copy of `arr` in which every value that cannot be
    drawn on a logarithmic axis (zero, negative, NaN, inf) is replaced
    by NaN.  Nothing else is altered."""

    arr = np.asarray(arr, dtype=float)
    ok = np.isfinite(arr) & (arr > 0.0)
    n_masked = int(arr.size - ok.sum())

    if name is not None and n_masked > 0:
        print(f"[plot] {name}: {n_masked} of {arr.size} value(s) are "
              f"zero/non-finite and cannot be shown on a log axis.")

    return np.where(ok, arr, np.nan)


# Log-scale error curves are cut off below 10^LOG_FLOOR_EXP.  Cut-off
# points are drawn on the floor as small squares (see _floor_series and
# _draw_cutoff_markers).  Stored figure data are never modified.
LOG_FLOOR_EXP = -15
LOG_FLOOR = 10.0 ** LOG_FLOOR_EXP


def _floor_series(y, floor=LOG_FLOOR, keep_zeros=False, name=None):
    """Prepare a curve for a log axis with a lower cut-off.

    Returns (y_plot, cut):
      y_plot : float copy of `y` in which every value below `floor` is
               replaced by `floor`; NaN, inf and negative values become
               NaN.
      cut    : boolean mask of the points that were cut off.

    Exact zeros count as cut-off values if `keep_zeros` is True;
    otherwise they are dropped.  The input array is not modified."""

    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y) & ((y >= 0.0) if keep_zeros else (y > 0.0))
    cut = ok & (y < floor)

    y_plot = np.where(ok, y, np.nan)
    y_plot = np.where(cut, floor, y_plot)

    if name is not None:
        n_dropped = int(y.size - ok.sum())
        if cut.any():
            print(f"[plot] {name}: {int(cut.sum())} of {y.size} value(s) "
                  f"below 1e{LOG_FLOOR_EXP} cut off and marked.")
        if n_dropped > 0:
            print(f"[plot] {name}: {n_dropped} of {y.size} value(s) are "
                  f"zero/negative/non-finite and are not drawn.")

    return y_plot, cut


def _draw_cutoff_markers(ax, x, y_plot, cut, color):
    """Square markers at the points of a curve that were cut off."""

    if not np.any(cut):
        return

    x = np.asarray(x, dtype=float)

    ax.plot(
        x[cut],
        y_plot[cut],
        linestyle="none",
        marker="s",
        markersize=3.5,
        markerfacecolor=color,
        markeredgecolor=color,
        zorder=3,
    )


def _cutoff_legend_handle():
    """Legend entry that explains the square cut-off markers."""

    return Line2D(
        [0], [0],
        linestyle="none",
        marker="s",
        markersize=5,
        markerfacecolor="0.6",
        markeredgecolor="0.3",
        label=rf"Cut off ($<10^{{{LOG_FLOOR_EXP}}}$)",
    )


# ============================================================
# Legend helper
# ============================================================

def _legend_inside(fig, ax, handles, ncol=1, step_decades=0.5, max_steps=6):
    """Legend INSIDE the axes frame, in the title font size (LEGEND_FS),
    placed so that it covers no data point.

    The corners in LEGEND_LOCS are tried in turn.  If every corner would
    cover a curve, the upper y-limit is raised step by step
    (`step_decades` on a log axis) until the upper-right corner is free,
    so the legend always sits in empty space and no curve is hidden."""

    def covered(leg):
        fig.canvas.draw()
        bb = leg.get_window_extent().expanded(1.03, 1.08)

        for ln in ax.lines:
            xy = np.asarray(ln.get_xydata(), dtype=float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if ax.get_yscale() == "log":
                xy = xy[xy[:, 1] > 0.0]
            if xy.size == 0:
                continue
            px = ax.transData.transform(xy)
            if np.any((px[:, 0] >= bb.x0) & (px[:, 0] <= bb.x1) &
                      (px[:, 1] >= bb.y0) & (px[:, 1] <= bb.y1)):
                return True
        return False

    def make(loc):
        return ax.legend(handles=handles, loc=loc, ncol=ncol,
                         frameon=LEGEND_FRAME, fontsize=LEGEND_FS)

    leg = None

    for loc in LEGEND_LOCS:
        if leg is not None:
            leg.remove()
        leg = make(loc)
        if not covered(leg):
            return leg

    # no free corner: make room above the curves
    leg.remove()
    leg = make("upper right")

    for _ in range(max_steps):
        if not covered(leg):
            break
        lo, hi = ax.get_ylim()
        if ax.get_yscale() == "log":
            ax.set_ylim(lo, hi * 10.0 ** step_decades)
        else:
            ax.set_ylim(lo, hi + 0.15 * (hi - lo))

    return leg


def _require_distinct_colors(colors, where):
    """Raise if two curves in the same plot share a colour."""

    hexes = [to_hex(c).lower() for c in colors]

    if len(set(hexes)) != len(hexes):
        raise ValueError(
            f"{where}: curves in one plot must use different colours, "
            f"got {hexes}"
        )


# ============================================================
# Figure: training loss and prediction accuracy vs epoch
#
#   (a) Loss vs epoch      (training solid, testing dashed + circles)
#   (b) Accuracy vs epoch  (same styles)
# ============================================================

def plot_training_loss_accuracy(
        train_losses,
        test_losses,
        train_accuracies,
        test_accuracies,
        output_dir,
        write_data=True,
):
    """write_data=False redraws the figure without rewriting its
    .data.pickle (used when replotting from saved data)."""

    epochs = np.arange(1, len(train_losses) + 1)

    # spacing of the open circles on the testing curves
    every = max(1, len(epochs) // N_TEST_MARKERS)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4.5),
    )

    # ========================================================
    # (a) Loss vs Epoch
    # ========================================================

    # Training: solid line
    axes[0].semilogy(
        epochs,
        train_losses,
        color=MODEL_D_COLOR,
        linewidth=2,
        linestyle="-",
        label=TRAIN_LABEL,
    )

    # Testing: dashed line + open-circle markers
    axes[0].semilogy(
        epochs,
        test_losses,
        color=MODEL_D_COLOR,
        linewidth=2,
        linestyle="--",
        label=TEST_LABEL,
        marker="o",
        markevery=every,
        markersize=5,
        markerfacecolor="white",
        markeredgecolor=MODEL_D_COLOR,
        markeredgewidth=1.3,
    )

    axes[0].set_xlabel("Epoch", fontsize=LABEL_FS)
    axes[0].set_ylabel("Loss", fontsize=LABEL_FS)
    axes[0].set_title("(a) Loss versus epoch", fontsize=TITLE_FS, pad=10)

    axes[0].grid(
        True,
        which="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )

    # ========================================================
    # (b) Accuracy vs Epoch
    # ========================================================

    # Training: solid line
    axes[1].plot(
        epochs,
        train_accuracies,
        color=MODEL_D_COLOR,
        linewidth=2,
        linestyle="-",
        label=TRAIN_LABEL,
    )

    # Testing: dashed line + open-circle markers
    axes[1].plot(
        epochs,
        test_accuracies,
        color=MODEL_D_COLOR,
        linewidth=2,
        linestyle="--",
        label=TEST_LABEL,
        marker="o",
        markevery=every,
        markersize=5,
        markerfacecolor="white",
        markeredgecolor=MODEL_D_COLOR,
        markeredgewidth=1.3,
    )

    axes[1].set_xlabel("Epoch", fontsize=LABEL_FS)
    axes[1].set_ylabel("Accuracy (%)", fontsize=LABEL_FS)
    axes[1].set_title("(b) Accuracy versus epoch", fontsize=TITLE_FS, pad=10)

    # The accuracy axis always spans the full 0-100 % range (and more,
    # if any value falls outside it), with a small margin so that
    # curves at 0 % or 100 % do not touch the frame.
    acc_all = np.concatenate([
        np.asarray(train_accuracies, dtype=float),
        np.asarray(test_accuracies, dtype=float),
    ])
    acc_all = acc_all[np.isfinite(acc_all)]

    if acc_all.size > 0:
        # Ticks step down from 100 until the lowest value is covered, so
        # negative early-epoch accuracies are shown as well.
        lo = min(0.0, acc_all.min())
        step = 20 * max(1, int(np.ceil((100.0 - lo) / 160.0)))
        n_steps = int(np.ceil((100.0 - lo) / step))
        ticks = 100.0 - step * np.arange(n_steps, -1, -1)
        top = max(100.0, acc_all.max())
        pad = 0.03 * (top - ticks[0])
        axes[1].set_yticks(ticks)
        axes[1].set_ylim(ticks[0] - pad, top + pad)

    axes[1].grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )

    # ========================================================
    # Axis limits (all data + margin) and outward ticks
    # ========================================================

    # same margin as every other figure (at least half an epoch)
    x_max = max(len(epochs), EPOCH_AXIS_MAX or 0)
    pad = X_MARGIN * x_max

    for ax_i in axes:
        ax_i.set_xlim(-pad, x_max + pad)
        if EPOCH_AXIS_MAX and x_max == EPOCH_AXIS_MAX:
            ax_i.set_xticks(np.arange(0, x_max + 1, 1000))
        _style_linear_axis(ax_i)

    _style_log_axis(axes[0])
    adjust_axis_limits(
        axes[0],
        np.concatenate([np.asarray(train_losses, dtype=float),
                        np.asarray(test_losses, dtype=float)]),
        axis="y", is_log_scale=True, max_steps=1, headroom=0.1,
    )

    # ========================================================
    # Legend outside the axes (above both panels).  Both panels use
    # the same colour and line styles, so one legend serves the whole
    # figure.
    # ========================================================

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=LEGEND_FRAME,
        fontsize=LEGEND_FS,
    )

    # ========================================================
    # Layout (top of the figure is left free for the legend)
    # ========================================================

    fig.tight_layout(rect=(0, 0, 1, 0.90))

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
        write_data=write_data,
    )


# ============================================================
# Last-k diagnostics  (1 x 2 figure)  +  Gonzalez EM conservation
#
# Figure 1 : last_k_diagnostics
#
#   (a) ONE axes, three curves versus time, for the last test
#       value k = test_k_values[-1]:
#           - solution residual        ||z_PINN - z_EM||_2
#           - Hamiltonian error        |H(t) - H(0)|
#           - angular-momentum error   |L(t) - L(0)|
#
#   (b) ONE axes, three box plots, one per quantity in (a), pooled
#       over every K_test value (one scalar per k):
#           - solution residual        RMS over t   (per_k_rms)
#           - Hamiltonian error        max over t   (per_k_herr)
#           - angular-momentum error   max over t   (per_k_lerr)
#       Each box has the colour of its curve in (a).
#
# Figure 2 : gonzalez_em_conservation_errors
#
#   Gonzalez EM scheme, three curves versus time:
#       Hamiltonian, angular momentum, linear momentum.
#
# Structure (this is what makes replotting possible):
#
#   _k_diagnostics_data  raw sweep  -> plain dicts of numbers
#   _draw_k_diagnostics  dict       -> figure 1
#   _draw_gonzalez       dict       -> figure 2
#
# The dicts are stored as .data.pickle, so the two draw functions can
# redraw both figures later from the saved files alone.
# ============================================================

def _last_test_k(test_sweep, test_k_values=None):
    """Value of k belonging to test_sweep["z_pinn"][-1] / ["z_em"][-1].

    The k values are taken from `test_k_values` if given, otherwise from
    test_sweep["k_values"].  Nothing is guessed: if neither is available,
    or their length does not match the sweep, an error is raised so that
    the wrong k can never be printed silently."""

    if test_k_values is None and "k_values" in test_sweep:
        test_k_values = test_sweep["k_values"]

    if test_k_values is None:
        raise ValueError(
            "plot_k_diagnostics: the K_test values are needed to label the "
            "last test k.  Pass test_k_values=<the k array used to build "
            "test_sweep>, or store it as test_sweep['k_values']."
        )

    k_test = np.asarray(test_k_values, dtype=float).ravel()

    if k_test.size != len(test_sweep["z_pinn"]):
        raise ValueError(
            f"plot_k_diagnostics: {k_test.size} test k value(s) given, but "
            f"test_sweep holds {len(test_sweep['z_pinn'])} trajectories."
        )

    return float(k_test[-1])


def _k_diagnostics_data(t_grid, test_sweep, test_k_values=None):
    """Compute everything the last-k diagnostics and the Gonzalez figures
    show, from the raw sweep.  Returns (diag, em): two dicts whose
    contents are exactly what is stored as figure data, so the figures
    can be redrawn later from the saved files without any model."""

    # Needed only here, not for replotting
    from src.mechanics import (
        hamiltonian_numpy, angular_momentum_numpy, linear_momentum_numpy
    )

    # --------------------------------------------------------
    # Last TEST k - used for the time-series panel
    # --------------------------------------------------------

    k_val = _last_test_k(test_sweep, test_k_values)

    t_grid = np.asarray(t_grid, dtype=float)

    z_pinn = test_sweep["z_pinn"][-1]
    z_em   = test_sweep["z_em"][-1]

    # Solution residual
    sol_residual = np.linalg.norm(z_pinn - z_em, axis=1)

    # Hamiltonian conservation error
    H_pinn = hamiltonian_numpy(z_pinn, k_val)
    H_em   = hamiltonian_numpy(z_em, k_val)

    H_err_pinn = np.abs(H_pinn - H_pinn[0])
    H_err_em   = np.abs(H_em - H_em[0])

    # Angular momentum conservation error
    L_pinn = angular_momentum_numpy(z_pinn)
    L_em   = angular_momentum_numpy(z_em)

    L_err_pinn = np.abs(L_pinn - L_pinn[0])
    L_err_em   = np.abs(L_em - L_em[0])

    # --------------------------------------------------------
    # Pooled generalization data over ALL K_test values
    # (one scalar per test k, already computed in evaluate_k_group)
    # --------------------------------------------------------

    sol_residual_box = np.asarray(test_sweep["per_k_rms"], dtype=float)
    H_err_box        = np.asarray(test_sweep["per_k_herr"], dtype=float)
    L_err_box        = np.asarray(test_sweep["per_k_lerr"], dtype=float)

    # Statistics are computed on the full, unmodified samples
    residual_stats = _summary_stats(sol_residual_box)
    H_err_stats    = _summary_stats(H_err_box)
    L_err_stats    = _summary_stats(L_err_box)

    # Linear momentum error
    P_em = linear_momentum_numpy(z_em)
    P_err_em = np.linalg.norm(P_em - P_em[0], axis=1)

    diag = {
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

        "per_k_rms_stats": residual_stats,
        "per_k_herr_stats": H_err_stats,
        "per_k_lerr_stats": L_err_stats,
    }

    em = {
        "k_value": k_val,
        "t_grid": t_grid,
        "H_err_em": H_err_em,
        "L_err_em": L_err_em,
        "P_err_em": P_err_em,
    }

    return diag, em


def _power_of_ten_axis(ax, y_max):
    """Linear y-axis from 0 to at least y_max; every tick is written with
    the same power of ten, e.g. 10^-3, 2 x 10^-3, ..."""

    y_max = float(y_max) or 1.0
    ticks = MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]).tick_values(
        0.0, y_max)
    e = int(np.floor(np.log10(y_max)))

    def label(y):
        c = y / 10.0 ** e
        if np.isclose(c, 0):
            return "0"
        text = (rf"10^{{{e}}}" if np.isclose(c, 1)
                else rf"{c:g}\times10^{{{e}}}")
        return rf"$\mathdefault{{{text}}}$"

    ax.set_yticks(ticks)
    ax.set_yticklabels([label(t) for t in ticks])
    ax.set_ylim(-X_MARGIN * ticks[-1], (1.0 + X_MARGIN) * ticks[-1])
    _style_linear_axis(ax)


def _draw_k_diagnostics(data, output_dir, box_yscale="linear",
                        write_data=True):
    """Draw and save the last-k diagnostics figure (time series + box
    plots) from the dictionary produced by _k_diagnostics_data, or loaded
    from a saved 'last_k_diagnostics_*.data.pickle'.

    write_data=False leaves the .data.pickle untouched."""

    k_val            = float(data["k_value"])
    t_grid           = np.asarray(data["t_grid"], dtype=float)
    sol_residual     = np.asarray(data["solution_residual"], dtype=float)
    H_err_pinn       = np.asarray(data["H_err_pinn"], dtype=float)
    L_err_pinn       = np.asarray(data["L_err_pinn"], dtype=float)
    sol_residual_box = np.asarray(data["per_k_rms"], dtype=float)
    H_err_box        = np.asarray(data["per_k_herr"], dtype=float)
    L_err_box        = np.asarray(data["per_k_lerr"], dtype=float)

    # --------------------------------------------------------
    # One consistent colour / line style per quantity
    # --------------------------------------------------------

    _require_distinct_colors(
        [COLOR_RES, COLOR_H, COLOR_L], "last-k diagnostics"
    )

    time_series = [
        (sol_residual, COLOR_RES, "-",  "Solution residual"),
        (H_err_pinn,   COLOR_H,   "--", "Hamiltonian error"),
        (L_err_pinn,   COLOR_L,   "-.", "Angular momentum error"),
    ]

    box_series = [
        (sol_residual_box, COLOR_RES, "Solution\nresidual"),
        (H_err_box,        COLOR_H,   "Hamiltonian\nerror"),
        (L_err_box,        COLOR_L,   "Angular\nmomentum error"),
    ]

    # ========================================================
    # Figure: 1 row x 2 columns
    # ========================================================

    fig, (ax_ts, ax_box) = plt.subplots(
        1,
        2,
        figsize=(14, 5.8),
        gridspec_kw={"width_ratios": [1.5, 1]},
        layout="constrained",
    )

    # --------------------------------------------------------
    # (a) Three curves in one axes
    # --------------------------------------------------------

    plotted = []

    for y, color, linestyle, label in time_series:

        # Values below 1e-15 are cut off and marked by squares.  Exact
        # zeros (the t = 0 reference value) are not drawn here.
        y_plot, cut = _floor_series(y, keep_zeros=False, name=label)

        ax_ts.plot(
            t_grid,
            y_plot,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

        _draw_cutoff_markers(ax_ts, t_grid, y_plot, cut, color)

        plotted.append(y_plot)

    t_span = t_grid[-1] - t_grid[0]
    ax_ts.set_xlim(
        t_grid[0] - X_MARGIN * t_span,
        t_grid[-1] + X_MARGIN * t_span,
    )

    _style_log_axis(ax_ts)
    adjust_axis_limits(
        ax_ts, np.concatenate(plotted),
        axis="y", is_log_scale=True, max_steps=1, headroom=0.1,
        floor=LOG_FLOOR,
    )

    ax_ts.set_xlabel("Time", fontsize=LABEL_FS)
    ax_ts.set_ylabel("Error", fontsize=LABEL_FS)
    ax_ts.set_title(
        rf"(a) Errors versus time at  $K_{{\mathrm{{test}}}}={k_val:.4f}$",
        fontsize=TITLE_FS,
        pad=10,
    )

    # --------------------------------------------------------
    # (b) Three box plots in one axes, colours matching (a)
    # --------------------------------------------------------

    box_data = []

    for values, _, label in box_series:

        v = np.asarray(values, dtype=float)

        # Retain every finite sample, including exact zeros.
        # These are non-negative error quantities.
        if np.any(v[np.isfinite(v)] < 0.0):
            raise ValueError(
                f"Negative error encountered in box plot: {label}"
            )

        n_invalid = int((~np.isfinite(v)).sum())

        if n_invalid:
            print(
                f"[plot] {label.splitlines()[0]}: "
                f"{n_invalid} non-finite sample(s) omitted."
            )

        v = v[np.isfinite(v)]

        if v.size == 0:
            raise ValueError(f"No valid samples for box plot: {label}")

        box_data.append(v)

    # Conservation errors use the LEFT axis, the solution residual the
    # RIGHT axis (both linear).  With box_yscale="log" one axis is shared.
    twin = box_yscale != "log"
    ax_right = ax_box.twinx() if twin else ax_box

    order = [1, 2, 0]                       # Hamiltonian, angular, residual
    targets = [ax_box, ax_box, ax_right]

    for pos, i, ax in zip([1, 2, 3], order, targets):

        color = box_series[i][1]
        bp = ax.boxplot(
            [box_data[i]],
            positions=[pos],
            widths=0.5,
            patch_artist=True,
            showmeans=True,
            manage_ticks=False,
            whis=(0, 100),     # whiskers span min to max: all data shown
        )

        bp["boxes"][0].set(facecolor=to_rgba(color, 0.25),
                           edgecolor=color, linewidth=1.6)
        for line in bp["whiskers"] + bp["caps"]:
            line.set(color=color, linewidth=1.6)
        bp["medians"][0].set(color=color, linewidth=2.2)
        bp["means"][0].set(marker="^", markersize=7, markerfacecolor=color,
                           markeredgecolor="black", markeredgewidth=0.8)

    ax_box.set_xlim(0.4, 3.6)
    ax_box.set_xticks([1, 2, 3])
    ax_box.set_xticklabels([box_series[i][2] for i in order],
                           fontsize=TICK_FS)

    if twin:
        _power_of_ten_axis(ax_box, max(box_data[1].max(), box_data[2].max()))
        _power_of_ten_axis(ax_right, box_data[0].max())
        ax_box.set_ylabel("Conservation error", fontsize=LABEL_FS)
        ax_right.set_ylabel("Solution residual", fontsize=LABEL_FS,
                            color=COLOR_RES)
        ax_right.tick_params(axis="y", colors=COLOR_RES)
        ax_box.axvline(2.5, color="0.5", linewidth=0.9, linestyle=":")
        ax_box.grid(True, axis="y", linestyle="--", linewidth=0.5,
                    alpha=0.35)
        ax_box.set_axisbelow(True)
    else:
        _style_log_axis(ax_box)
        adjust_axis_limits(
            ax_box, np.concatenate(box_data),
            axis="y", is_log_scale=True, max_steps=1, headroom=0.1,
        )

    ax_box.set_title(
        r"(b) Generalization over $K_{\mathrm{test}}$",
        fontsize=TITLE_FS,
        pad=10,
    )

    # --------------------------------------------------------
    # One legend for the whole figure (colours are shared)
    # --------------------------------------------------------
    ts_handles = [
        Line2D([0], [0], color=color, linestyle=linestyle,
               linewidth=2.0, label=label)
        for _, color, linestyle, label in time_series
    ]

    # inside the axes of panel (a), title font size, covers no curve
    _legend_inside(fig, ax_ts, ts_handles)

    save_figure(
        fig,
        output_dir,
        f"last_k_diagnostics_{k_val:.4f}",
        figure_data=data,
        write_data=write_data,
    )


def _draw_gonzalez(data, output_dir, write_data=True):
    """Draw and save the Gonzalez EM conservation-error figure from the
    dictionary produced by _k_diagnostics_data, or loaded from a saved
    'gonzalez_em_conservation_errors_*.data.pickle'.

    write_data=False leaves the .data.pickle untouched."""

    k_val    = float(data["k_value"])
    t_grid   = np.asarray(data["t_grid"], dtype=float)
    H_err_em = np.asarray(data["H_err_em"], dtype=float)
    L_err_em = np.asarray(data["L_err_em"], dtype=float)
    P_err_em = np.asarray(data["P_err_em"], dtype=float)

    t_span = t_grid[-1] - t_grid[0]

    # Values below 1e-15 (including exact zeros) are cut off for the
    # log-scale display only and marked by squares.  The unmodified
    # arrays are what is stored in figure_data.

    fig_em, ax_em = plt.subplots(
        figsize=(8.0, 5.4),
        layout="constrained",
    )

    _require_distinct_colors(
        [COLOR_H, COLOR_L, COLOR_P], "Gonzalez conservation errors"
    )

    em_series = [
        (H_err_em, COLOR_H, "-",  "Hamiltonian"),
        (L_err_em, COLOR_L, "--", "Angular momentum"),
        (P_err_em, COLOR_P, "-.", "Linear momentum"),
    ]

    plotted_em = []

    for y, color, linestyle, label in em_series:

        # The error at the initial time is zero by definition: it is
        # neither drawn nor cut off, so it cannot pull the log y-axis
        # down to the floor.  Later samples keep the cut-off markers.
        y0 = np.array(y, dtype=float)
        y0[0] = np.nan
        y_plot, cut = _floor_series(y0, keep_zeros=True, name=label)

        ax_em.plot(
            t_grid,
            y_plot,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

        _draw_cutoff_markers(ax_em, t_grid, y_plot, cut, color)

        plotted_em.append(y_plot)

    ax_em.set_xlim(
        t_grid[0] - X_MARGIN * t_span,
        t_grid[-1] + X_MARGIN * t_span,
    )

    _style_log_axis(ax_em)
    adjust_axis_limits(
        ax_em, np.concatenate(plotted_em),
        axis="y", is_log_scale=True, max_steps=1, headroom=0.1,
        floor=LOG_FLOOR,
    )

    ax_em.set_xlabel("Time", fontsize=LABEL_FS)
    ax_em.set_ylabel("Conservation error", fontsize=LABEL_FS)

    em_handles = [
        Line2D([0], [0], color=color, linestyle=linestyle,
               linewidth=2.0, label=label)
        for _, color, linestyle, label in em_series
    ]

    # To explain the square cut-off markers, append:
    # em_handles.append(_cutoff_legend_handle())

    # inside the axes, title font size, covers no curve
    _legend_inside(fig_em, ax_em, em_handles)

    save_figure(
        fig_em,
        output_dir,
        f"gonzalez_em_conservation_errors_{k_val:.4f}",
        figure_data=data,
        write_data=write_data,
    )


def plot_k_diagnostics(
        t_grid,
        train_sweep,
        test_sweep,
        k_values,
        output_dir,
        box_yscale="linear",
        test_k_values=None,
):
    """Full-run entry point: compute the arrays from the raw sweep, draw
    both figures and store their data.

    box_yscale : {"log", "linear"}
        y-axis scale of the box plot in panel (b).

    test_k_values : array
        The K_test values, in the same order as test_sweep["z_pinn"]
        (or store them as test_sweep["k_values"]).  The time-series
        panel and the Gonzalez figure use the LAST of them.
        train_sweep and k_values are no longer used (kept so that
        existing calls do not break).
    """

    diag, em = _k_diagnostics_data(t_grid, test_sweep, test_k_values)

    _draw_k_diagnostics(diag, output_dir, box_yscale=box_yscale)
    _draw_gonzalez(em, output_dir)


# ============================================================
# Replot from saved data (no training, no model evaluation)
# ============================================================

def replot_from_saved(source_dir, output_dir=None, box_yscale="linear",
                      which=("diagnostics", "gonzalez"), max_epochs=None):
    """Redraw the training-history, last-k diagnostics and Gonzalez
    figures of a finished experiment from the numerical data saved by
    save_figure, using the CURRENT plotting code of this module
    (legend, template, colours, ...).

    The saved .data.pickle files are only READ, never rewritten.

    source_dir : experiment folder (the one containing 'data/'), or the
                 data folder itself.
    output_dir : where the new figures are written.
                 Default: the experiment folder itself, so the old
                 figures/*.png, figures/*.pdf and figures_pickle/*.pickle
                 are replaced in place.  Pass another path to keep the
                 old figures.
    box_yscale : {"log", "linear"} for the box plot in panel (b).
    which      : figures to redraw, any of
                   "training"    training/testing loss and accuracy vs epoch
                   "diagnostics" last-k errors vs time + box plots
                   "gonzalez"    Gonzalez EM conservation errors
                 Default: the two conservation figures only.
    max_epochs : if given (e.g. 8000), only the first max_epochs epochs of
                 the saved training history are drawn.  A warning is
                 printed if the saved history is shorter.

    The Optuna history is not redrawn here (it needs the Optuna study).
    """

    source_dir = Path(source_dir)

    if (source_dir / "data").is_dir():
        exp_dir = source_dir
        data_dir = source_dir / "data"
    else:
        data_dir = source_dir
        exp_dir = source_dir.parent if source_dir.name == "data" \
            else source_dir

    if output_dir is None:
        output_dir = exp_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def load_all(pattern):
        files = sorted(data_dir.glob(pattern))
        if not files:
            print(f"[replot] no file matching {pattern} in {data_dir}")
        for f in files:
            with open(f, "rb") as fh:
                yield f.name, pickle.load(fh)

    which = (which,) if isinstance(which, str) else tuple(which)
    unknown = set(which) - {"training", "diagnostics", "gonzalez"}
    if unknown:
        raise ValueError(
            f"replot_from_saved: unknown figure group(s) {sorted(unknown)}; "
            f"use 'training', 'diagnostics' and/or 'gonzalez'."
        )

    if "training" in which:
        for name, d in load_all("training_loss_and_accuracy.data.pickle"):
            print(f"[replot] {name}")

            series = [np.asarray(d[key]) for key in (
                "train_losses", "test_losses",
                "train_accuracies", "test_accuracies")]

            n_saved = len(series[0])
            if max_epochs is not None:
                if n_saved < max_epochs:
                    print(f"[replot] saved history has only {n_saved} "
                          f"epochs, fewer than max_epochs={max_epochs}.")
                series = [s[:max_epochs] for s in series]

            print(f"[replot] drawing {len(series[0])} epochs "
                  f"(saved: {n_saved}).")

            plot_training_loss_accuracy(
                *series,
                output_dir,
                write_data=False,
            )

    if "diagnostics" in which:
        for name, d in load_all("last_k_diagnostics_*.data.pickle"):
            print(f"[replot] {name}")
            _draw_k_diagnostics(d, output_dir, box_yscale=box_yscale,
                                write_data=False)

    if "gonzalez" in which:
        for name, d in load_all(
                "gonzalez_em_conservation_errors_*.data.pickle"):
            print(f"[replot] {name}")
            _draw_gonzalez(d, output_dir, write_data=False)

    print(f"[replot] figures written to {output_dir / 'figures'}")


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

    # A pruned trial has no final value: use the last value it reported,
    # so that every trial that has an error value is shown.
    last_reported = {
        t.number: t.intermediate_values[max(t.intermediate_values)]
        for t in study.get_trials(deepcopy=False)
        if t.state.name == "PRUNED" and t.intermediate_values
    }
    pruned = pruned.copy()
    pruned["value"] = pruned["number"].map(last_reported)

    n_no_value = int(pruned["value"].isna().sum())
    if n_no_value:
        print(f"[plot] optuna history: {n_no_value} pruned trial(s) "
              f"reported no value and cannot be shown.")
    pruned = pruned.dropna(subset=["value"])

    trial_nums = completed["number"].to_numpy()
    values = completed["value"].to_numpy()

    if direction == "minimize":
        running_best = np.minimum.accumulate(values)
    else:
        running_best = np.maximum.accumulate(values)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Completed trials: filled circles
    ax.scatter(
        trial_nums,
        values,
        s=28,
        marker="o",
        facecolors=PINN_COLOR,
        edgecolors=PINN_COLOR,
        linewidths=0.8,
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
        linewidth=0.5,
        label="Best value",
    )

    # Best trial: larger filled circle in its own colour, drawn on top
    if values.size > 0:

        if direction == "minimize":
            best_idx = int(np.argmin(values))
        else:
            best_idx = int(np.argmax(values))

        ax.scatter(
            trial_nums[best_idx],
            values[best_idx],
            s=85,
            marker="o",
            facecolors=BEST_COLOR,
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
            label="Best trial",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Trial number", fontsize=LABEL_FS)
    ax.set_ylabel("Objective value", fontsize=LABEL_FS)
    ax.set_title("Optuna optimization history", fontsize=TITLE_FS, pad=10)

    configure_axis(ax, tick_direction="out")

    # Axis limits: y from the plotted values only; x from ALL trials
    # (completed + pruned), so the axis always covers every trial number
    y_arrays = [values, running_best]
    x_all = [df["number"].to_numpy()]

    if show_pruned and not pruned.empty:
        y_arrays.append(pruned["value"].to_numpy())

    adjust_axis_limits(
        ax,
        np.concatenate([np.asarray(a, dtype=float) for a in y_arrays]),
        axis="y", is_log_scale=True, max_steps=1, headroom=0.1,
    )

    x_nums = np.concatenate(x_all)
    x_lim = _padded_limits(x_nums, pad_fraction=X_MARGIN, min_pad=1.0)

    # "Nice" integer ticks that cover the whole data range, so the final
    # tick lies at or beyond the last trial (e.g. 0, 20, ..., 100).
    x_ticks = MaxNLocator(
        nbins=7, integer=True, steps=[1, 2, 5, 10],
    ).tick_values(x_nums.min(), x_nums.max())
    x_ticks = x_ticks[x_ticks >= 0]

    ax.set_xticks(x_ticks)

    # Set limits after the ticks, and make sure the last tick is inside them
    if x_lim is not None:
        ax.set_xlim(x_lim[0], max(x_lim[1], x_ticks[-1] + 1.0))

    ax.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.35,
    )

    ax.legend(
        fontsize=LEGEND_FS,
        frameon=LEGEND_FRAME,
    )

    fig.tight_layout()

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