"""
The holdout seal (research/holdout_seal.json): fixed dates, read here so that research code cuts its data through
these functions and never by hand.

    load_seal()                 the seal's dates
    exploration_end_ms(seal)    the last decision time (UTC ms) exploration may use
    is_holdout_month(month)     'YYYY-MM' overlaps a holdout: its data is downloaded blind (schema and counts only)
"""

import datetime
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEAL_FILE = ROOT / "research" / "holdout_seal.json"
MINUTE_MS = 60_000


def _ms(d: datetime.date) -> int:
    return int(datetime.datetime.combine(d, datetime.time(), datetime.UTC).timestamp() * 1000)


@dataclass(frozen=True)
class Seal:
    holdout_1: tuple[datetime.date, datetime.date]
    holdout_2_from: datetime.date
    embargo_minutes: int

    @property
    def start_ms(self) -> int:
        """Start of holdout 1 (UTC ms): no exploration row, label or feature reads data from here on."""
        return _ms(self.holdout_1[0])


def load_seal(path: str | Path = SEAL_FILE) -> Seal:
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    if s["status"] != "sealed" or s["unit"] != "decision":
        raise ValueError(f"{path}: expected a sealed seal by decision")
    h1 = (datetime.date.fromisoformat(s["holdout_1"]["decision_date_from"]),
          datetime.date.fromisoformat(s["holdout_1"]["decision_date_to"]))
    h2 = datetime.date.fromisoformat(s["holdout_2"]["decision_date_from"])
    seal = Seal(h1, h2, int(s["embargo_minutes"]))
    if not (h1[0] <= h1[1] < h2) or seal.embargo_minutes < 1:
        raise ValueError(f"bad seal: {seal}")
    return seal


def exploration_end_ms(seal: Seal | None = None) -> int:
    """The last decision time (UTC ms) of exploration: one embargo before holdout 1."""
    seal = seal or load_seal()
    return seal.start_ms - seal.embargo_minutes * MINUTE_MS


def is_holdout_month(month: str, seal: Seal | None = None) -> bool:
    """'YYYY-MM' overlaps holdout 1 or holdout 2."""
    seal = seal or load_seal()
    first = datetime.date.fromisoformat(month + "-01")
    nxt = (first + datetime.timedelta(days=32)).replace(day=1)
    return nxt > seal.holdout_1[0]
