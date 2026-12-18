"""goldenforest.seal: the sealed dates, the exploration cut, holdout months, and the seal never changes once committed."""

import datetime
import json
import shutil
import subprocess

import pytest

from goldenforest.seal import ROOT, SEAL_FILE, exploration_end_ms, is_holdout_month, load_seal

D = datetime.date


def test_the_sealed_dates():
    s = load_seal()
    assert s.holdout_1 == (D(2025, 1, 1), D(2026, 12, 31))
    assert s.holdout_2_from == D(2027, 1, 1)
    assert s.embargo_minutes == 1440


def test_exploration_ends_one_day_before_holdout_1():
    end = datetime.datetime.fromtimestamp(exploration_end_ms() / 1000, datetime.UTC)
    assert end == datetime.datetime(2024, 12, 31, tzinfo=datetime.UTC)


def test_holdout_months():
    months = ["2024-11", "2024-12", "2025-01", "2026-12", "2027-01", "2027-06"]
    assert [m for m in months if is_holdout_month(m)] == ["2025-01", "2026-12", "2027-01", "2027-06"]


def test_seal_is_unchanged_since_its_sealing_commit():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    rel = SEAL_FILE.relative_to(ROOT).as_posix()
    log = subprocess.run(["git", "log", "--format=%H", "--", rel], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    if not log:
        pytest.skip("the seal is not committed yet")
    assert len(log) == 1, f"{rel} changed after its sealing commit"
    blob = subprocess.run(["git", "show", f"{log[0]}:{rel}"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    assert json.loads(SEAL_FILE.read_text(encoding="utf-8")) == json.loads(blob)
