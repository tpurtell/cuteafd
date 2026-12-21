"""Family adapters: the only family-specific code in MCQ.

``glm5_flash`` is the first adapter and the worked example; ``muse_glimmer`` is
the dense-only FITQ 2.0 example; ``_template`` is the file a new family copies.
The calibration contract (``units``, ``read_plan``, ``build``, ``stages``,
``routes``, ``expert_math``, ``finish``) is in ``calibrate.py``; the writer, the
probe and the verifier add the few methods listed in ``_template.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Callable

# Dense-only family adapters (zero routed experts): declared here so stdlib-only
# CLI recipe validation can identify them without importing PyTorch.
DENSE_ONLY = frozenset({"muse_glimmer"})


def is_dense_only(name) -> bool:
    """Whether ``name`` is a registered dense-only family adapter."""
    return isinstance(name, str) and name in DENSE_ONLY


# Tensor roles every adapter shares, named for what a tensor does rather than for its checkpoint name or layer. An
# adapter maps its own names onto them; the rule for each role lives here.
#
# ``mtp_envelope``: a bundled MTP drafter's input projection over the next-token embedding and the target's hidden
# state (NemoChonk ``mtp_linear``, Qwen4 ``mtp.fc``). Its hidden half is close to a scaled identity, which no core code
# holds: NemoChonk Flash's fq6 encode misses the 1e-3 bar by 50-150x on that half (#986, diagnostic job 30875). So it
# stays native, BF16 byte for byte, at every core bitrate: TJ, Ask #349 (2026-12-21), an exception to #1079 for this
# projection only. Every other MTP core matrix follows the core bitrate.
MTP_ENVELOPE = "mtp_envelope"
NATIVE_ROLES = frozenset({MTP_ENVELOPE})


def stays_native(role):
    """Whether a tensor of this shared role (``None``: none) is native whatever the recipe's core widths."""
    return role in NATIVE_ROLES


@dataclass(frozen=True)
class Module:
    """One quantized projection: its source tensor and the widths it is stored at.

    Core modules carry the recipe's core widths (one stack per width, native
    bytes in ``original``); a routed expert carries the single expert width and
    is shared by every view. A drafter's routed expert (``drafter``, an MTP
    layer's) is packed at the expert width in the compact views only: the
    ``original`` view keeps its source tensors byte for byte (role ``drafter``).
    """
    name: str
    in_features: int
    out_features: int
    bits: tuple[int | float, ...]
    expert: bool = False
    drafter: bool = False

    def __post_init__(self):
        if self.drafter and not self.expert:
            raise ValueError(f"a drafter module is a routed expert: {self.name}")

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


def first_units(adapter):
    """The first unit of every layer kind (``Adapter.kind``) among ``adapter``'s units, in causal order."""
    first = {}
    for unit in adapter.units():
        kind = adapter.kind(unit)
        if kind is not None:
            first.setdefault(kind, unit)
    return list(first.values())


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
