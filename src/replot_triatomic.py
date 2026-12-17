import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))   # needed for "from src...." imports

from src.plotpinn_triatomic import replot_from_saved

EXP = PROJECT_ROOT / "results" / "2026-12-08_exp001_triatomic_trial37_adopted"

replot_from_saved(
    EXP,                           # folder that contains data/
    output_dir=EXP / "replot",     # the original figures/ stay untouched
    box_yscale="linear",
)