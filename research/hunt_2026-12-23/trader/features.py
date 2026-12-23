"""Finalists of hunter "trader", ranked. Rules live in ideas.py, building blocks in lib.py (same folder); nothing is fitted."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ideas as R  # noqa: E402
from lib import ALL, B  # noqa: E402


def build(P, daily="D:/canopy_work/golden-forest/hunt/panel_2016/daily"):  # daily is not used
    b = B(P)
    return {
        "wick_reject_20d": R.wick(P, b, ALL, h="1d", n=20),
        "failed_break_5d": R.failed(P, b, ALL, n=5, within=12, depth=0.03, h="1d"),
        "efficiency_switch_4h": R.regime(P, b, ALL, h=240, mode="er"),
    }
