"""Hadamard rotation widths per matrix (#843): the recipe's ``rotation``.

A codebook that states its rotation (the fork's ``Codebook.states_rotation``: FITQ) rotates each matrix's input and
output in Hadamard blocks whose widths the package records per matrix: the tensor-storage entry's ``rotation``
(``{"input": R_in, "output": R_out}``) and the sign records' shapes (``suh`` [in / R_in, R_in], ``svh``
[out / R_out, R_out]). The loader refuses a package where they are missing or disagree. The classic codebooks (MCG,
MUL1) store flat signs that imply 128 x 128 and take no rotation.

- ``"128"`` (the default): 128 x 128.
- ``"wide"``: the input rotates over the largest power-of-two factor of its width (Qwen4-35B-A3B: hidden 2,048), at most
  ``MAX``, except where a tensor-parallel layout would split the input across GPUs, which keeps 128 per shard (its output
  projections and every down_proj). The adapter declares those matrices (``Adapter.split_inputs``: name patterns, ``()`` for none); an
  adapter that does not declare them cannot take ``"wide"``. Outputs keep 128. The engine's int8 activation blocks
  stay 128 wide either way: only the rotation widens.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

MODES = ("128", "wide")
BASE = 128
MAX = 4096         # the widest rotation the engine runs (cuteafd-loader-io ``MAX_ROTATION``)


def widest(width):
    """The largest power-of-two factor of ``width``, at most ``MAX`` (and at least 128 for a 128-aligned width)."""
    if type(width) is not int or width <= 0 or width % BASE:
        raise ValueError(f"a rotated width is a positive multiple of {BASE}, not {width!r}")
    return min(width & -width, MAX)


@dataclass(frozen=True)
class Rotation:
    """The (input, output) rotation block widths of every matrix of a pass."""
    mode: str = "128"
    split_inputs: tuple[str, ...] = ()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"rotation is one of {', '.join(MODES)}, not {self.mode!r}")
        if not isinstance(self.split_inputs, tuple) or not all(isinstance(p, str) for p in self.split_inputs):
            raise ValueError("split_inputs is a tuple of module-name patterns")

    def __call__(self, name, in_features, out_features):
        """(R_in, R_out) of the matrix ``name`` with ``in_features`` inputs and ``out_features`` (stored) outputs."""
        widest(out_features)
        if self.mode == "128" or any(re.fullmatch(pattern, name) for pattern in self.split_inputs):
            widest(in_features)
            return BASE, BASE
        return widest(in_features), BASE

    def module(self, module):
        """The widths of a planned ``adapters.Module``."""
        return self(module.name, module.in_features, module.stored_out_features)


NARROW = Rotation()


def for_recipe(mode, adapter):
    """The pass's policy: ``"wide"`` only through an adapter that declares which inputs a layout splits. ``adapter`` is
    the pass's adapter, or its class: an adapter whose split inputs follow its checkpoint's layer schedule (one kind of
    block splits an input another keeps whole, under the same name) sets them on the instance."""
    if mode == "128":
        return NARROW
    split = getattr(adapter, "split_inputs", None)
    if split is None:
        raise ValueError(f"adapter {adapter.name} does not declare which matrix inputs an engine layout splits "
                         f"across GPUs (Adapter.split_inputs), so it cannot take rotation = \"wide\"")
    return Rotation(mode, tuple(split))


def record(widths):
    """The tensor-storage entry's rotation field."""
    rotation_in, rotation_out = widths
    return {"input": rotation_in, "output": rotation_out}
