#!/usr/bin/env python3
"""
Commit-reveal, matching canopy's scripts/research/commit_hash.py: a file that counts is committed by its SHA-256 in
research/commitments.jsonl and stamped with OpenTimestamps (research/timestamps/<sha256[:16]>.ots).

    commit_hash.py <file> --label "<what it is>" [--path <path to record>]
    commit_hash.py --blob <commit>:<path> --label "..."   the git blob's bytes at that commit
    commit_hash.py --upgrade                              `ots upgrade` every stamp
    commit_hash.py --verify <file>                        `ots verify` against the stamp of its hash
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_OTS_SHIM = """
import ctypes.util, os, sys
if sys.platform == "win32":
    _find = ctypes.util.find_library
    _dll = os.path.join(sys.base_prefix, "DLLs", "libcrypto-3.dll")
    ctypes.util.find_library = lambda n: _dll if n in ("ssl.35", "ssl", "libeay32") else _find(n)
from otsclient.ots import main
sys.argv = ["ots"] + sys.argv[1:]
main()
"""


def _ots_python() -> str | None:
    if importlib.util.find_spec("otsclient") is not None:
        return sys.executable
    canopy_py = ROOT.parent / "canopy" / ".venv" / "Scripts" / "python.exe"
    if canopy_py.exists():
        return str(canopy_py)
    return None


def run_ots(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    py = _ots_python()
    if py is not None:
        return subprocess.run([py, "-c", _OTS_SHIM, *args], capture_output=True, text=True, check=check)
    return subprocess.run(["ots", *args], capture_output=True, text=True, check=check)


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def stamp_path(sha: str) -> Path:
    return ROOT / "research" / "timestamps" / f"{sha[:16]}.ots"


def commit(data: bytes, label: str, path: str) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    rec = {
        "label": label,
        "path": path,
        "sha256": sha,
        "bytes": len(data),
        "utc": datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "git_head": git("rev-parse", "HEAD").decode().strip(),
    }
    ots = stamp_path(sha)
    if not ots.exists():
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "file"
            copy.write_bytes(data)
            run_ots(["stamp", str(copy)])
            ots.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(copy) + ".ots", ots)
    with open(ROOT / "research" / "commitments.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("file", nargs="?", type=Path)
    what.add_argument("--blob", metavar="COMMIT:PATH")
    what.add_argument("--upgrade", action="store_true")
    what.add_argument("--verify", type=Path, metavar="FILE")
    p.add_argument("--label")
    p.add_argument("--path", help="the path to record (default: the file's, relative to the repo)")
    a = p.parse_args()
    if a.upgrade:
        for s in sorted((ROOT / "research" / "timestamps").glob("*.ots")):
            r = run_ots(["upgrade", str(s)], check=False)
            print(s.name, (r.stdout + r.stderr).strip().splitlines()[-1:] or "")
        return
    if a.verify:
        sha = hashlib.sha256(a.verify.read_bytes()).hexdigest()
        r = run_ots(["--no-bitcoin", "verify", "-f", str(a.verify), str(stamp_path(sha))], check=False)
        print((r.stdout + r.stderr).strip())
        return
    if not a.label:
        p.error("--label is required")
    if a.blob:
        rec = commit(git("show", a.blob), a.label, a.path or a.blob.split(":", 1)[1])
    else:
        rec = commit(a.file.read_bytes(), a.label, a.path or a.file.resolve().relative_to(ROOT).as_posix())
    print(f"{rec['path']}: {rec['sha256']}")


if __name__ == "__main__":
    main()
