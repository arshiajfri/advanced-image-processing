"""Centralized resolution of the project's data directory.

Every algorithm module in this project loads its inputs through
:func:`data_path` rather than a hardcoded, machine-specific path. This
is what makes every script in ``src/`` runnable unmodified on any
operating system and from any clone location: the default resolves
relative to the repository itself, and can be overridden globally
(e.g. to point at an external drive or a shared dataset cache) via a
single environment variable.
"""

import os
from pathlib import Path

# This file lives at <repo_root>/src/common/paths.py, so climbing two
# parents (common -> src -> repo_root) gives the repository root
# regardless of the current working directory the script is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Root directory searched for input data. Defaults to ``<repo_root>/Data``;
#: override with the ``AIP_DATA_DIR`` environment variable to use a
#: different location without editing any script.
DATA_DIR = Path(os.environ.get("AIP_DATA_DIR", PROJECT_ROOT / "Data"))


def data_path(*parts: str) -> Path:
    """Resolve a path inside the project's data directory.

    Args:
        *parts: One or more path components, joined onto ``DATA_DIR``
            in order (mirrors the signature of ``pathlib.Path.joinpath``).

    Returns:
        The resolved, OS-appropriate ``Path``. Existence is not checked
        here -- callers (typically ``cv2.imread``/``rasterio.open``)
        surface a clear error if the file is actually missing.

    Example:
        >>> data_path("Landsat-9", "B5.TIF")
        PosixPath('/.../Data/Landsat-9/B5.TIF')
    """
    return DATA_DIR.joinpath(*parts)
