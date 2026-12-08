"""Keep every test result: nothing a script writes may silently replace an earlier result (Chloe, 4 Dec 2026).

preserve(path) is called just before a script writes `path`:
    if `path` exists, it is moved to data/regime_model/archive/<UTC timestamp>__<file name> first;
    one line is appended to data/regime_model/RESULTS_LOG.csv:
        written_at, script, git_commit, output, previous_version_archived_as
So the newest result is always at its usual path, every earlier version is kept, and the log says which
code commit produced each one. The live monthly run (regime_model/run.py) is not covered: its output is a
dated folder per run already.
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("data/regime_model")
ARCHIVE = ROOT / "archive"
LOG = ROOT / "RESULTS_LOG.csv"


def _commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"


def preserve(path) -> Path:
    path = Path(path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archived = ""
    if path.exists():
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        dest = ARCHIVE / f"{stamp}__{path.name}"
        shutil.move(str(path), dest)
        archived = str(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["written_at", "script", "git_commit", "output", "previous_version_archived_as"])
        w.writerow([stamp, Path(sys.argv[0]).name, _commit(), str(path), archived])
    return path
