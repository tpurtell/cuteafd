"""MC package format helpers shared by MCQ's writer, verifier and plain mode.

The per-module EXL3 storage record, the codebook multipliers, the extra tensors a codebook
adds, and GPTQModel's per-view quantization declaration. The format itself is
``docs/mc-checkpoints.md``; ``scripts/lib/mc_manifest.py`` validates ``cuteafd-mc.json``.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/lib'))
import mc_manifest  # noqa: E402,F401  (MCQ reads the manifest schema through this module)

DTYPES = {'BF16': 'bfloat16', 'F32': 'float32', 'F16': 'float16',
          'F8_E4M3': 'float8_e4m3fn', 'I16': 'int16', 'I32': 'int32'}
# Marker values of the multiplier codebooks (the on-disk ``.mcg`` / ``.mul1`` tensor).
MCG = 0xCBAC1FED
MUL1 = 0x83DCD12D
CODEBOOK_MULTIPLIERS = {"mcg": MCG, "mul1": MUL1}


def check_core_widths(widths, codebook):
    """Validate compact widths both at recipe load and for direct adapter plans."""
    # Dict membership alone treats 5.0 as 5, but integer rates must remain integers in JSON.
    allowed = {(type(bits), bits) for bits in mc_manifest.COMPACT_VIEWS}
    if any((type(width), width) not in allowed for width in widths):
        raise ValueError(f"unsupported compact core widths: {widths}")
    if codebook != "fitq" and set(widths).intersection(mc_manifest.FITQ_CORE_BITS):
        raise ValueError(f"only FITQ supports compact core widths below K6: {widths}")


def tensor_storage_entry(geometry, stored_tensors, *, mcg_multiplier=MCG,
                         mul1_multiplier=None, **extra):
    """Build the common EXL3 record without discarding family-specific fields."""
    entry = dict(quant_format='exl3', bits_per_weight=geometry['bits'],
                 **{key: geometry[key] for key in
                    ('in_features', 'out_features', 'stored_out_features')},
                 stored_tensors=stored_tensors, **extra)
    if mcg_multiplier is not None:
        entry['mcg_multiplier'] = mcg_multiplier
    if mul1_multiplier is not None:
        entry['mul1_multiplier'] = mul1_multiplier
    return entry


def quantize_config_for_view(quantization_config, **metadata):
    """Mirror the view's inline declaration into its per-module metadata file."""
    return dict(metadata, **deepcopy(quantization_config))


# Extra per-module tensors the MC format defines beyond trellis/suh/svh and the
# marker: suffix -> (dtype, shape) from (inputs, stored outputs, bits). FITQ's
# fitq_srow is one F32 rotated-basis scale per stored output feature (FITQ 2.0).
EXTRA_TENSOR_SPECS = {
    'fitq_srow': lambda inputs, outputs, bits: ('F32', [outputs]),
}


# MCQ writes FITQ format 3 and declares ``"fitq_format": 3`` beside ``"codebook": "fitq"`` in every quantization
# declaration: each FITQ storage entry has a ``rotation`` record and block-shaped sign records (as in format 2), and
# every ``fitq_srow`` is F32, FITQ 2.0's row scale. Format 2 is the same with F16 row scales (the published packages);
# format 1.0 (no field, flat sign records) is retired and engines refuse it (#874).
FITQ_FORMAT = 3


def gptqmodel_mc_view(config, metadata, *, bits, core_bits=None, module_include, codebook="mcg"):
    """Package MC storage using GPTQModel's declaration and provenance schema."""
    config, metadata = deepcopy(config), deepcopy(metadata)
    previous = config['quantization_config']
    declaration = dict(quant_method='exl3', format='exl3', checkpoint_format='exl3',
                       bits=bits, per_module_metadata=previous['per_module_metadata'])
    if codebook not in (*CODEBOOK_MULTIPLIERS, 'fitq'):
        raise ValueError('unknown GPTQModel MC codebook')
    # FITQ markers hold each module's code id, so FITQ declares no multiplier;
    # each FITQ storage entry names its code (FITQp writes fitq_fq2, fitq_q3k2p5,
    # fitq_fq3, fitq_q2k3p5, fitq_t4, ..., fitq_q4k6, fitq_plain8), and ``bits`` may be
    # a non-integer rate such as 2.5.
    if codebook == 'fitq':
        declaration.update(codebook=codebook)
        if 'fitq_format' in previous:
            declaration['fitq_format'] = previous['fitq_format']
    elif codebook != 'mcg':
        declaration.update(codebook=codebook, codebook_multiplier=CODEBOOK_MULTIPLIERS[codebook])
    if core_bits is not None:
        declaration['core_bits'] = core_bits
    config['quantization_config'] = declaration
    meta = metadata.setdefault('meta', {})
    meta['source_quantization_config'] = previous
    for key in ('provenance', 'core_view', 'upstream_activations', 'activation_quantization'):
        if key in metadata:
            meta[key] = metadata.pop(key)
    metadata.pop('format', None)
    storage = metadata['tensor_storage']
    metadata.update(method='exl3', codebook=codebook, out_scales='auto', group_size=-1,
                    desc_act=False, module_include=list(module_include),
                    lm_head=any(name == 'lm_head' or name.endswith('.lm_head') or name == 'output'
                                for name in storage))
    return quantize_config_for_view(declaration, **metadata), config
