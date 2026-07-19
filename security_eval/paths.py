"""Optional per-model namespacing for results/plots directories."""
from __future__ import annotations

import os
from pathlib import Path


def scoped_dir(base_dir: Path) -> Path:
    """Returns base_dir nested under $SECURITY_RUN_TAG if set, so multiple
    models' runs don't overwrite each other. Unset = flat directory (default)."""
    tag = os.environ.get("SECURITY_RUN_TAG", "").strip()
    return (base_dir / tag) if tag else base_dir
