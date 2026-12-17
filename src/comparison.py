import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import plotpinn as pp


# ============================================================
# 0. LATEX FONT SETTINGS
#    Placed right after the plotpinn import so that these
#    settings override anything plotpinn sets on import.
# ============================================================

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath}",
    "axes.unicode_minus": True,   # real minus signs on tick labels / exponents
})

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{amsmath}",
})

# ============================================================
# 1. PATHS AND EXISTING DATA
# ============================================================

BASE_DIR = Path("results/comparison")

DATA_PATH = BASE_DIR / "data" / "loss_accuracy_grid.data.pickle"
FIG_DIR = BASE_DIR / "figures"
PICKLE_DIR = BASE_DIR / "figures_pickle"

FIG_DIR.mkdir(parents=True, exist_ok=True)
PICKLE_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Comparison data not found: {DATA_PATH}")

with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)


# ============================================================
# 2. MODEL COLOURS
# ============================================================

colors = {
    "Model A": "#0072B2",  # Blue
    "Model B": "#D55E00",  # Orange
    "Model C": "#009E73",  # Green
    "Model D": "#CC79A7",  # Pink
}

models = list(colors.keys())

required_keys = [
    "epochs",
    "train_losses",
    "test_losses",
    "train_accuracies",
    "test_accuracies",
]

# Validate data without modifying it.
for model in models:

    if model not in data:
        raise KeyError(f"Missing {model} in comparison data.")

    for key in required_keys:
        if key not in data[model]:
            raise KeyError(f"{model} is missing {key}.")

    lengths = [
        len(data[model][key])
        for key in required_keys
    ]

    if len(set(lengths)) != 1:
        raise ValueError(
            f"Inconsistent array lengths for {model}: {lengths}"
        )


# ============================================================
# 3. MARGIN-AWARE Y-AXIS LIMITS
# ============================================================

def set_padded_y_limits(
    ax,
    values,
    log_scale=False,
    margin=0.15,
):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("No finite observations available.")

    ymin = np.min(values)
    ymax = np.max(values)

    if log_scale:

        if np.any(values <= 0):
            raise ValueError(
                "Logarithmic axis requires positive values."
            )

        log_min = np.log10(ymin)
        log_max = np.log10(ymax)

        span = log_max - log_min

        if span == 0:
            span = 1.0

        padding = margin * span

        ax.set_ylim(
            10 ** (log_min - padding),
            10 ** (log_max + padding),
        )

    else:

        span = ymax - ymin

        if span == 0:
            span = max(abs(ymin), 1.0)

        padding = margin * span

        ax.set_ylim(
            ymin - padding,
            ymax + padding,
        )


# ============================================================
# 4. FIGURE LAYOUT
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10, 8),
    layout="constrained",
)

ax_a = axes[0, 0]
ax_b = axes[0, 1]
ax_c = axes[1, 0]
ax_d = axes[1, 1]


# ============================================================
# 5. PANEL DEFINITIONS
# ============================================================

panels = [
    {
        "ax": ax_a,
        "models": ["Model A", "Model B"],
        "train_key": "train_losses",
        "test_key": "test_losses",
        "ylabel": "Loss",
        "label": "(a)",
        "log": True,
        "epoch_label": False,
    },
    {
        "ax": ax_b,
        "models": ["Model A", "Model B"],
        "train_key": "train_accuracies",
        "test_key": "test_accuracies",
        "ylabel": r"Accuracy (\%)",   # escaped % because usetex=True
        "label": "(b)",
        "log": False,
        "epoch_label": False,
    },
    {
        "ax": ax_c,
        "models": ["Model C", "Model D"],
        "train_key": "train_losses",
        "test_key": "test_losses",
        "ylabel": "Loss",
        "label": "(c)",
        "log": True,
        "epoch_label": True,
    },
    {
        "ax": ax_d,
        "models": ["Model C", "Model D"],
        "train_key": "train_accuracies",
        "test_key": "test_accuracies",
        "ylabel": r"Accuracy (\%)",   # escaped % because usetex=True
        "label": "(d)",
        "log": False,
        "epoch_label": True,
    },
]


# ============================================================
# 6. PLOT TRAINING AND TESTING CURVES
# ============================================================

X_MARGIN_FRACTION = 0.025
Y_MARGIN = 0.20

for panel in panels:

    ax = panel["ax"]

    model_names = panel["models"]

    train_key = panel["train_key"]
    test_key = panel["test_key"]

    all_values = []
    all_epochs = []

    for model in model_names:

        d = data[model]

        epochs = np.asarray(d["epochs"], dtype=float)
        train = np.asarray(d[train_key], dtype=float)
        test = np.asarray(d[test_key], dtype=float)

        if not (len(epochs) == len(train) == len(test)):
            raise ValueError(
                f"Array length mismatch in {model}"
            )

        # Validate that all observations can be plotted.
        if not (
            np.all(np.isfinite(epochs))
            and np.all(np.isfinite(train))
            and np.all(np.isfinite(test))
        ):
            raise ValueError(
                f"Non-finite observations found in {model}"
            )

        color = colors[model]

        # ----------------------------------------------------
        # Training: solid line -- ALL observations
        # ----------------------------------------------------

        ax.plot(
            epochs,
            train,
            color=color,
            linestyle="-",
            linewidth=1.6,
            zorder=2,
        )

        # ----------------------------------------------------
        # Testing: dashed line + open-circle markers
        # ----------------------------------------------------

        markevery = max(1, len(epochs) // 35)

        ax.plot(
            epochs,
            test,
            color=color,
            linestyle="--",
            linewidth=1.4,
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.0,
            markevery=markevery,
            zorder=3,
        )

        # Preserve every original observation.
        all_values.extend([train, test])
        all_epochs.append(epochs)

    # --------------------------------------------------------
    # Complete data ranges
    # --------------------------------------------------------

    all_values = np.concatenate(all_values)
    all_epochs = np.concatenate(all_epochs)

    xmin = np.min(all_epochs)
    xmax = np.max(all_epochs)

    xspan = xmax - xmin

    if xspan == 0:
        xspan = max(abs(xmin), 1.0)

    # --------------------------------------------------------
    # Y-axis: complete data + margins
    # --------------------------------------------------------

    if panel["log"]:
        ax.set_yscale("log")

    set_padded_y_limits(
        ax,
        all_values,
        log_scale=panel["log"],
        margin=Y_MARGIN,
    )

    # --------------------------------------------------------
    # X-axis: include every epoch + margins
    # --------------------------------------------------------

    # Keep all data visible, including the final observations.
    # Small left gap so the 0 tick is detached from the y-axis.
    x_left_gap = 100
    xpadding = 150

    ax.set_xlim(
        -x_left_gap,
        max(xmax, 8000) + xpadding
    )

    # Uniform 1000-epoch tick intervals
    ax.set_xticks(
        np.arange(0, 8001, 1000)
    )

    # --------------------------------------------------------
    # Panel labels
    # --------------------------------------------------------

    ax.set_title(
        panel["label"],
        loc="left",
        pad=8,
    )

    ax.set_ylabel(
        panel["ylabel"],
        labelpad=8,
    )

    if panel["epoch_label"]:
        ax.set_xlabel("Epoch", labelpad=8)
    else:
        ax.set_xlabel("")
        ax.tick_params(
            axis="x",
            labelbottom=False,
        )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    pp.configure_axis(ax)

    ax.tick_params(
        axis="both",
        direction="out",
        length=4,
        width=0.9,
        pad=5,
    )

    ax.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=0.5,
        alpha=0.30,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    # Verify the plotted range.
    print(
        f"{panel['label']}: "
        f"epoch range = {xmin:.0f}-{xmax:.0f}, "
        f"observations = {len(all_epochs)}"
    )


# ============================================================
# 7. MODEL COLOUR LEGEND
# ============================================================

model_handles = [
    Line2D(
        [0],
        [0],
        color=colors[model],
        linewidth=2.0,
        label=model,
    )
    for model in models
]

fig.legend(
    handles=model_handles,
    loc="upper center",
    bbox_to_anchor=(0.39, 1.04),
    ncol=2,
    frameon=True,
    fontsize=10,
    columnspacing=1.2,
    handlelength=2.2,
)


# ============================================================
# 8. TRAINING / TESTING STYLE LEGEND
# ============================================================

style_handles = [

    Line2D(
        [0],
        [0],
        color="black",
        linewidth=2.0,
        linestyle="-",
        label="Training",
    ),

    Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.5,
        linestyle="--",
        marker="o",
        markersize=5,
        markerfacecolor="white",
        markeredgecolor="black",
        label="Testing",
    ),

]

fig.legend(
    handles=style_handles,
    loc="upper center",
    bbox_to_anchor=(0.80, 1.04),
    ncol=1,
    frameon=True,
    fontsize=10,
    handlelength=2.2,
)


# ============================================================
# 9. SAVE FIGURES
# ============================================================

png_path = FIG_DIR / "loss_accuracy_grid.png"
pdf_path = FIG_DIR / "loss_accuracy_grid.pdf"

pickle_path = (
    PICKLE_DIR / "loss_accuracy_grid.fig.pickle"
)
print({k: plt.rcParams[k] for k in
       ["text.usetex", "font.family", "font.serif",
        "axes.unicode_minus", "axes.formatter.use_mathtext"]})
fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(pdf_path, bbox_inches="tight", backend="pgf")

with open(pickle_path, "wb") as f:

    pickle.dump(
        fig,
        f,
        protocol=pickle.HIGHEST_PROTOCOL,
    )


# ============================================================
# 10. REPORT
# ============================================================

print("\n" + "=" * 65)
print("COMPARISON FIGURE REGENERATED SUCCESSFULLY")
print("=" * 65)

print("\nSource data:")
print(DATA_PATH)

print("\nSaved figures:")
print("PNG:", png_path)
print("PDF:", pdf_path)
print("Figure pickle:", pickle_path)

print("\nModel epoch counts:")

for model in models:

    epochs = np.asarray(
        data[model]["epochs"]
    )

    print(
        f"{model}: "
        f"{len(epochs)} observations, "
        f"epoch range {epochs.min()}-{epochs.max()}"
    )

print("\nPanel arrangement:")
print("(a) Training/testing loss: Models A and B")
print("(b) Training/testing accuracy: Models A and B")
print("(c) Training/testing loss: Models C and D")
print("(d) Training/testing accuracy: Models C and D")

print("\nEpoch labels: bottom two panels only.")
print("All stored observations are plotted.")
print("Y-axis margins are calculated from the complete data.")
print("No training was performed.")
print("=" * 65)

plt.show()