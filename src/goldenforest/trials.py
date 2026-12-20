"""
Append-only trial log, research/trials.jsonl (PLAN section 5.4).

    from goldenforest.trials import record
    record(family="B", config={...}, folds={...}, baselines={...}, seeds=[0, 1, 2], fixes=None)

Each call appends one line: id (sequential), UTC time, git commit (refused if the tree has uncommitted changes under
src/ or scripts/, so every trial can be rerun from its commit), config and its SHA-256, the SHA-256 of the data
manifests, seeds, Python and package versions, and the results. Lines are never edited or removed.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "research" / "trials.jsonl"
MANIFESTS = ROOT / "research" / "manifests"
PACKAGES = ("numpy", "polars", "scikit-learn", "lightgbm", "xgboost")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


def manifest_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(MANIFESTS.glob("*.jsonl")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def record(family: str, config: dict, folds: dict, baselines: dict | None = None, seeds: list[int] | None = None,
           fixes: str | None = None, note: str = "", log: Path = LOG, allow_dirty: bool = False) -> str:
    dirty = _git("status", "--porcelain", "--", "src", "scripts")
    if dirty and not allow_dirty:
        raise RuntimeError("commit src/ and scripts/ before recording a trial:\n" + dirty)
    n = sum(1 for _ in log.open(encoding="utf-8")) if log.exists() else 0
    tid = f"T{n + 1:05d}"
    row = {"id": tid, "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "commit": _git("rev-parse", "HEAD"), "dirty": bool(dirty), "family": family, "config": config,
           "config_sha256": hashlib.sha256(_canon(config).encode()).hexdigest(), "data_sha256": manifest_hash(),
           "seeds": seeds or [], "env": _versions(), "folds": folds, "baselines": baselines or {}, "fixes": fixes,
           "note": note}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(_canon(row) + "\n")
    return tid
