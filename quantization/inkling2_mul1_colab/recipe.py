"""New MUL1 recipe; the published MCG recipe remains frozen."""
from __future__ import annotations

from inkling2 import recipe as old
from .source_manifest import REPO, REVISION

BASE_REPO = REPO
BASE_REVISION = REVISION
CODEBOOK = "mul1"
MUL1_MULTIPLIER = 0x83DCD12D
SUFFIXES = ("trellis", "suh", "svh", CODEBOOK)
LAYER_COUNT = old.LAYER_COUNT
MTP_LAYER_COUNT = old.MTP_LAYER_COUNT
EXPERTS_PER_LAYER = old.EXPERTS_PER_LAYER
EXPERT_MODULE_COUNT = old.EXPERT_MODULE_COUNT
CORE_MODULE_COUNT = old.CORE_MODULE_COUNT
ENCODE_COUNT = old.ENCODE_COUNT
TARGET_PAYLOAD_BYTES = old.TARGET_PAYLOAD_BYTES
TARGET_TENSOR_COUNT = old.TARGET_TENSOR_COUNT


def _mul1(modules):
    return {name: dict(geometry, codebook=CODEBOOK) for name, geometry in modules.items()}


def reviewed_core_modules(*, core_bits=6, include_head=True, include_mtp=True):
    return _mul1(old.reviewed_core_modules(core_bits=core_bits,
                                          include_head=include_head, include_mtp=include_mtp))


def reviewed_expert_modules():
    return _mul1(old.reviewed_expert_modules())


def validate_geometry(source):
    """Validate source tensors against the existing architecture geometry.

    ManifestSource already validates the new config, source index and complete
    dtype/shape digest. Check each logical projection and the physical MXFP8
    block layout before any encoding.
    """
    for name, g in reviewed_core_modules().items():
        if source.specs.get(name + ".weight") != ("BF16", [g["out_features"], g["in_features"]]):
            raise ValueError(f"native core geometry differs: {name}")
    for layer in range(LAYER_COUNT):
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        for name, dtype, shape in (
            ("w13_weight", "F8_E4M3", [384, 4608, 4608]),
            ("w2_weight", "F8_E4M3", [384, 4608, 2304]),
            ("w13_weight_scale", "U8", [384, 4608, 144]),
            ("w2_weight_scale", "U8", [384, 4608, 72]),
        ):
            if source.specs.get(prefix + name) != (dtype, shape):
                raise ValueError(f"native MXFP8 expert geometry differs: {prefix+name}")
    experts, k8, k6 = reviewed_expert_modules(), reviewed_core_modules(core_bits=8), reviewed_core_modules(core_bits=6)
    if (len(experts), len(k8), len(k6)) != (EXPERT_MODULE_COUNT, CORE_MODULE_COUNT, CORE_MODULE_COUNT):
        raise ValueError("unexpected MUL1 module inventory")
    return {"experts": experts, "k8": k8, "k6": k6}
