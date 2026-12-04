"""Cheap before/after file snapshots so EV can verify what an agent really changed."""
from __future__ import annotations

import os
from pathlib import Path

EXCLUDE_DIRS = frozenset({
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "dist", "build", ".next", "target", ".tox",
})
MAX_FILES = 50_000

Snapshot = dict[str, tuple[int, int]]  # relative path -> (mtime_ns, size)


def take_snapshot(root: str | Path) -> Snapshot | None:
    """Return a snapshot, or None if the tree is too large to walk cheaply."""
    base = Path(root)
    snap: Snapshot = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            snap[os.path.relpath(full, base)] = (st.st_mtime_ns, st.st_size)
            if len(snap) > MAX_FILES:
                return None
    return snap


def diff_snapshots(before: Snapshot | None, after: Snapshot | None) -> dict[str, list[str]]:
    if before is None or after is None:
        return {"created": [], "modified": [], "deleted": []}
    return {
        "created": sorted(set(after) - set(before)),
        "modified": sorted(p for p in set(after) & set(before) if after[p] != before[p]),
        "deleted": sorted(set(before) - set(after)),
    }
