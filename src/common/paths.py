"""Shared helper for locating the project's Data/ directory.

Every item script loads its inputs through data_path() instead of a
hardcoded path, so the whole project can be run from any machine/OS
by either keeping the default layout (<repo_root>/Data/...) or
pointing the AIP_DATA_DIR environment variable at wherever the data
actually lives.
"""

import os
from pathlib import Path

# src/common/paths.py -> parents[0]=common, [1]=src, [2]=repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AIP_DATA_DIR", PROJECT_ROOT / "Data"))


def data_path(*parts: str) -> Path:
    """Resolve a path inside the project's data directory.

    Example: data_path("Landsat-9", "B5.TIF")
    """
    return DATA_DIR.joinpath(*parts)
