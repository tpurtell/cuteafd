"""Ensure `exp/magi2/companion` is on `sys.path` so `pytest -q exp/magi2/` works out of the box."""

import sys
from pathlib import Path

_COMPANION_DIR = str(Path(__file__).resolve().parents[1])
if _COMPANION_DIR not in sys.path:
    sys.path.insert(0, _COMPANION_DIR)
