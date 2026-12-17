from pathlib import Path
from plotpinn import replot_from_saved

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXP = PROJECT_ROOT / "results" / "2026-11-16_exp001_optuna_trial48_adopted"

replot_from_saved(
    EXP,                           # source_dir: the folder that contains data/
    output_dir=EXP / "replot",     # new figures go here; old ones stay in figures/
    which=("diagnostics", "gonzalez", "training"),
    box_yscale="linear",
    max_epochs=8000,
)