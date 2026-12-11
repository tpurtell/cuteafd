"""Family adapters: the only family-specific code in MCQ.

``glm5_flash`` is the first adapter and the worked example; ``_template`` is the
file a new family copies. The calibration contract (``units``, ``read_plan``,
``build``, ``stages``, ``routes``, ``expert_math``, ``finish``) is in
``calibrate.py``; the writer, the preflight and the verifier add the few
methods listed in ``_template.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Callable


@dataclass(frozen=True)
class Module:
    """One quantized projection: its source tensor and the widths it is stored at.

    Core modules carry the recipe's core widths (one stack per width, native
    bytes in ``original``); a routed expert carries the single expert width and
    is shared by every view.
    """
    name: str
    in_features: int
    out_features: int
    bits: tuple[int, ...]
    expert: bool = False

    @property
    def source(self):
        return self.name + ".weight"

    @property
    def stored_out_features(self):
        return (self.out_features + 127) // 128 * 128


@dataclass(frozen=True)
class Stored:
    """How the package stores one native source tensor when not byte for byte (``Adapter.stored``):
    its stored dtype and shape, and the conversion from the source tensor. The conversion is
    part of the package format, not of calibration (which always reads the source tensor)."""
    dtype: str
    shape: tuple
    convert: Callable


def load(name):
    """The adapter class of one family, by its recipe name."""
    if not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"invalid adapter name {name!r}")
    try:
        return importlib.import_module(f"{__name__}.{name}").Adapter
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise ValueError(f"unknown family adapter {name!r}") from error
