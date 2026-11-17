"""Reproducibility utilities: seeding, git state inspection, and data hashing."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GitInfo:
    """Snapshot of the repository git commit and working-tree cleanliness."""

    commit: str
    dirty: bool


def set_global_seed(seed: int) -> int:
    """Set global RNG seeds for Python stdlib and NumPy, returning the seed used."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def get_git_info(repo_dir: str | Path = ".") -> GitInfo:
    """Inspect current git HEAD commit hash and whether uncommitted changes exist."""
    cwd = Path(repo_dir)
    try:
        inside = subprocess.check_output(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if inside != "true":
            return GitInfo(commit="no-git", dirty=True)
    except (subprocess.SubprocessError, FileNotFoundError):
        return GitInfo(commit="no-git", dirty=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except subprocess.SubprocessError:
        commit = "unborn"

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=cwd,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    return GitInfo(commit=commit or "unborn", dirty=bool(status))


def hash_dataframe(df: pd.DataFrame) -> str:
    """Compute a deterministic 12-char SHA-256 digest of a DataFrame's values and index."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    digest = hashlib.sha256()
    digest.update(",".join(map(str, df.columns)).encode("utf-8"))
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()[:12]
