"""Filesystem path helpers for locating repository assets and scenes."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "assets"
        ).is_dir():
            return parent
    return here.parents[4]


def assets_dir() -> Path:
    """Return the root directory for shared model assets."""
    env_dir = os.environ.get("MPM_ASSETS_DIR")
    if env_dir:
        return Path(env_dir)
    return repo_root() / "assets"


def asset_path(relative: str | Path) -> Path:
    """Resolve an asset path under ``assets_dir()`` and verify it exists."""
    path = (assets_dir() / relative).resolve()
    if not path.exists():
        msg = f"Asset not found: {path}"
        raise FileNotFoundError(msg)
    return path


def scenes_dir() -> Path:
    """Return the directory containing scene definitions."""
    return repo_root() / "scenes"
