"""Optional per-model namespacing for results/plots directories."""
from __future__ import annotations

import os
from pathlib import Path


def scoped_dir(base_dir: Path) -> Path:
    """base_dir, nested under $SECURITY_RUN_TAG if that's set - lets
    multiple models' runs (e.g. security.sh on Kaggle, once per model) write
    to separate results/plots subfolders instead of overwriting each other.
    Unset (the default) keeps the existing flat-directory behavior
    unchanged, so single-model/local runs and existing tests are unaffected."""
    tag = os.environ.get("SECURITY_RUN_TAG", "").strip()
    return (base_dir / tag) if tag else base_dir
