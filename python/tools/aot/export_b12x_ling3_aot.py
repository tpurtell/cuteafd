#!/usr/bin/env python3
"""Additive SM120 AOT exporter for Ling-3.2-flash (``bailing_moe_v3_vl``) KDA + Gated MLA (#503).

Exports the complete Ling attention program inventory from ``b12x.integration.cuteafd.ling3_kda``
and ``b12x.integration.cuteafd.ling3_mla`` (shared verbatim by the 9 target MLA layers and NextN
MTP layer 72, plus TP1 64-head and TP2 32-head KDA/MLA configurations across all 8 KV cache
formats including opt-in BMS ``i4m:bf16`` / ``i4m:i8``), plus the coordinator FFN glue
(SwiGLU pointwise, hidden RMSNorm, F32 router logits) and the native FP8 dense and
shared-expert projections.

Design invariants:
- Strictly additive and opt-in: never alters any existing family's program list, compile key,
  descriptor, or ``PROGRAMS.json`` hash.
- Fail-closed on rotated BMS (``i4mr*``) and on BMS decode capacities above 64 rows
  (``DECODE_ROWS=128`` is supported for all 6 non-BMS KV modes; BMS stays strictly ``<= 64``).
- One prefill route at every unit size (#1023): the prefill FP8 projections are the
  ``_static`` W8A16 programs and the prefill KDA cores run the chunked recurrence at every
  row count; both attest ``exact_row_cap``, so a prefill row's bits do not depend on how many
  rows share its unit. Decode/verify keeps the canonical GEMV and token-sequential programs.
- Native persistent quantized storage: all FP8 projections (``w_qkv_a [2176, 4096]``,
  ``q_b``, ``qkv``, ``fg``, ``o_proj``/``dense``, ``w_uk``, ``w_uv``) remain E4M3 with FP32
  scales (zero persistent BF16 weight caches).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

FAMILY = "ling3"
TP2_FAMILY = "ling32"
GEOMETRIES = (FAMILY, TP2_FAMILY)

DECODE_ROWS = 64
WIDE_DECODE_ROWS = 128
PREFILL_ROWS = 4096
DEFAULT_MAX_CONTEXT = 1_048_576
MAX_SUPPORTED_CONTEXT = 2_097_152
BMS_MAX_DECODE_ROWS = 64
DEFAULT_SEQ_CTAS = 1

BASE_KV_FORMATS: tuple[str, ...] = ("bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8")
BMS_KV_FORMATS: tuple[str, ...] = ("i4m:bf16", "i4m:i8")
ALL_KV_FORMATS: tuple[str, ...] = BASE_KV_FORMATS + BMS_KV_FORMATS

KV_FORMAT_ALIASES: dict[str, str] = {
    "i8": "i8:bf16",
    "i4": "i4:bf16",
    "i4m": "i4m:bf16",
}

KV_FORMAT_TAGS: dict[str, str] = {
    "bf16": "bf16",
    "fp8": "fp8",
    "i8:bf16": "i8",
    "i8:i8": "i8_i8",
    "i4:bf16": "i4",
    "i4:i8": "i4_i8",
    "i4m:bf16": "i4m",
    "i4m:i8": "i4m_i8",
}

HEAD_AGNOSTIC_MLA_OPS = frozenset({
    "mla_rank_norm_pack",
    "mla_bms_latent",
    "mla_bms_open_write",
    "mla_bms_seal",
    "mla_bms_seal_from",
})

# Ling-3.2-flash native block-128 E4M3 projection (N, K, output) shapes for KDA + MLA + MTP L72,
# then the coordinator FFN projections (dense layers 0-3 SwiGLU 10240, shared expert SwiGLU 1280).
# Every K is a multiple of 128, and so is every N but the NextN gate, whose 64 rows share one
# partial scale block (qkv_a = concat(q_a [1536], pad64(kv_a [576])) = 2176).
# FFN shapes are appended after the attention shapes so earlier programs keep their order.
# Dense and shared gate/up are separate launches of one shape (separate checkpoint tensors).
FP8_ATTENTION_SHAPES_BY_TP: dict[int, tuple[tuple[int, int, str], ...]] = {
    1: (
        (2176, 4096, "bf16"),   # MLA + MTP fused qkv_a (1536 + pad64(576))
        (4096, 8192, "bf16"),   # KDA o_proj & MLA/MTP dense
        (12288, 1536, "bf16"),  # MLA + MTP q_b (64 * 192)
        (8192, 4096, "bf16"),   # KDA q, k, v, f and g members (the KDA core reads each as [rows, 8192])
        (64, 4096, "bf16"),     # MTP layer 72 g_proj (FP8 there, BF16 in the target MLA layers; decode only)
        (10240, 4096, "bf16"),  # dense FFN gate and up (layers 0-3)
        (4096, 10240, "bf16"),  # dense FFN down
        (1280, 4096, "bf16"),   # shared expert gate and up
        (4096, 1280, "bf16"),   # shared expert down
    ),
    2: (
        (2176, 4096, "bf16"),   # MLA + MTP fused qkv_a (whole owner or HeadSplit)
        (4096, 4096, "bf16"),   # KDA o_proj / MLA dense (BF16); KDA q, k, v, f and g members (32 heads)
        (4096, 4096, "f32"),    # KDA o_proj / MLA dense TP2 F32 partial
        (6144, 1536, "bf16"),   # MLA TP2 HeadSplit q_b (32 * 192)
        (5120, 4096, "bf16"),   # dense FFN TP2 gate and up halves
        (4096, 5120, "f32"),    # dense FFN TP2 down F32 partial
        (640, 4096, "bf16"),    # shared expert TP2 gate and up halves
        (4096, 640, "f32"),     # shared expert TP2 down F32 partial
    ),
}

HIDDEN = 4096
RMSNORM_EPS = 1e-6
ROUTED_EXPERTS = 512
SWIGLU_LIMIT = 10.0
# Full-width (TP1) SwiGLU intermediates; TP2 owns one half of each.
DENSE_INTER = 10240
SHARED_INTER = 1280

# BF16 KDA b_proj and target MLA g_proj share the exact same (K=4096, N=heads) shape.
BF16_HEAD_PROJECTION_SHAPES_BY_TP: dict[int, tuple[tuple[int, int], ...]] = {
    # (4096, 64): KDA b_proj / target MLA g_proj; (8192, 4096): the MTP eh_proj, which the
    # release stores in BF16 without a scale (one whole owner on the head GPU, #508).
    1: ((4096, 64), (8192, 4096)),
    2: ((4096, 32),),
}

# Milestone 1 verified census profile (64 programs across KDA + all 8 MLA KV modes).
MILESTONE1_CENSUS_PROGRAMS: tuple[str, ...] = (
    "ling3_kda_core_m64",
    "ling3_kda_core_m64_live",
    "ling3_kda_core_m128",
    "ling3_kda_core_m128_live",
    "ling3_kda_core_m128_bf16",
    "ling3_kda_core_m4096",
    "ling32_kda_core_m128_live",
    "ling3_kda_commit_m128",
    "ling3_kda_commit_m128_bf16",
    "ling3_mla_q_absorb_fp8_h64_decode",
    "ling3_mla_q_absorb_fp8_h64_decode_live",
    "ling3_mla_q_absorb_fp8_h64_prefill",
    "ling3_mla_uv_fp8_h64_decode",
    "ling3_mla_gate_uv_fp8_h64_decode",
    "ling3_mla_gate_uv_fp8_h64_decode_live",
    "ling3_mla_gate_uv_fp8_h64_prefill",
    "ling3_mla_bms_latent",
    "ling3_mla_bms_latent_live",
    *(
        stem
        for tag in ("bf16", "fp8", "i8", "i8_i8", "i4", "i4_i8")
        for stem in (
            f"ling3_mla_rank_norm_pack_{tag}",
            f"ling3_mla_rank_norm_pack_{tag}_live",
            f"ling3_dense_mla_decode_h64_{tag}_m128",
            f"ling3_dense_mla_decode_h64_{tag}_m128_live",
            f"ling3_dense_mla_extend_h64_{tag}_m4096",
        )
    ),
    *(
        stem
        for tag in ("i4m", "i4m_i8")
        for stem in (
            f"ling3_mla_rank_norm_pack_{tag}",
            f"ling3_mla_rank_norm_pack_{tag}_live",
            f"ling3_dense_mla_decode_h64_{tag}_m64",
            f"ling3_dense_mla_decode_h64_{tag}_m64_live",
            f"ling3_dense_mla_extend_h64_{tag}_m4096",
            f"ling3_mla_bms_open_write_{tag}",
            f"ling3_mla_bms_seal_{tag}",
            f"ling3_mla_bms_seal_from_{tag}",
        )
    ),
)


def _bootstrap_pinned_sparkinfer():
    """Verify and prepend CUTEAFD's verified SparkInfer source tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[1] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer

    return _pinned_sparkinfer


def canonical_kv_format(fmt: str) -> str:
    """Validate and canonicalize one Ling MLA KV cache spelling; refuse rotated BMS fail-closed."""
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError(f"Ling MLA kv_cache must be a non-empty string, got {fmt!r}")
    token = fmt.strip().lower()
    if "i4mr" in token:
        raise ValueError(
            f"rotated BMS KV format {fmt!r} (+RHT_128) is not supported for Ling MLA"
        )
    canonical = KV_FORMAT_ALIASES.get(token, token)
    if canonical not in ALL_KV_FORMATS:
        raise ValueError(
            f"unsupported Ling MLA kv_cache {fmt!r}; expected one of {', '.join(ALL_KV_FORMATS)}"
        )
    return canonical


def normalize_kv_formats(
    kv_formats: Iterable[str] | None,
    *,
    include_bms: bool = True,
) -> tuple[str, ...]:
    """Return canonical, deduplicated Ling MLA KV formats in deterministic order."""
    if kv_formats is None:
        return ALL_KV_FORMATS if include_bms else BASE_KV_FORMATS
    requested = {canonical_kv_format(fmt) for fmt in kv_formats}
    if not requested:
        raise ValueError("Ling MLA kv_formats must not be empty")
    if not include_bms:
        requested -= set(BMS_KV_FORMATS)
        if not requested:
            raise ValueError("Ling MLA kv_formats has no non-BMS entries with include_bms=False")
    return tuple(fmt for fmt in ALL_KV_FORMATS if fmt in requested)


def is_bms_format(fmt: str) -> bool:
    return canonical_kv_format(fmt) in BMS_KV_FORMATS


def kv_format_tag(fmt: str) -> str:
    return KV_FORMAT_TAGS[canonical_kv_format(fmt)]


def validate_decode_capacity(kv_format: str, max_rows: int) -> None:
    """Enforce Ling decode capacity bounds (non-BMS: 64 or 128; BMS: strictly <= 64)."""
    canonical = canonical_kv_format(kv_format)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"Ling MLA decode max_rows must be a positive int, got {max_rows!r}")
    if canonical in BMS_KV_FORMATS and max_rows > BMS_MAX_DECODE_ROWS:
        raise ValueError(
            f"Ling BMS MLA decode ({canonical}) requires max_rows <= {BMS_MAX_DECODE_ROWS} "
            f"(one 64-row open page per request per step), got {max_rows}"
        )
    if max_rows not in (DECODE_ROWS, WIDE_DECODE_ROWS):
        raise ValueError(
            f"Ling MLA decode max_rows must be {DECODE_ROWS} or {WIDE_DECODE_ROWS}, got {max_rows!r}"
        )


def validate_export_capacities(
    *,
    decode_rows: int = DECODE_ROWS,
    prefill_rows: int = PREFILL_ROWS,
    max_context: int = DEFAULT_MAX_CONTEXT,
    seq_ctas: int = DEFAULT_SEQ_CTAS,
) -> None:
    if isinstance(decode_rows, bool) or not isinstance(decode_rows, int) or decode_rows not in (DECODE_ROWS, WIDE_DECODE_ROWS):
        raise ValueError(f"Ling decode_rows must be 64 or 128, got {decode_rows!r}")
    if isinstance(prefill_rows, bool) or not isinstance(prefill_rows, int) or not 1 <= prefill_rows <= PREFILL_ROWS:
        raise ValueError(f"Ling prefill_rows must be in 1..{PREFILL_ROWS}, got {prefill_rows!r}")
    if isinstance(max_context, bool) or not isinstance(max_context, int) or not 1 <= max_context <= MAX_SUPPORTED_CONTEXT:
        raise ValueError(f"Ling max_context must be in 1..{MAX_SUPPORTED_CONTEXT}, got {max_context!r}")
    if isinstance(seq_ctas, bool) or not isinstance(seq_ctas, int) or not 1 <= seq_ctas <= 65535:
        raise ValueError(f"Ling seq_ctas must be in 1..65535, got {seq_ctas!r}")


def supports_ling3_kernels() -> bool:
    """Return True when the importable SparkInfer tree ships Ling-3.2-flash KDA + MLA modules."""
    try:
        from b12x.integration.cuteafd import ling3_kda, ling3_mla  # noqa: F401
    except ImportError:
        return False
    return (
        callable(getattr(ling3_kda, "ling3_kda_program_inventory", None))
        and callable(getattr(ling3_mla, "ling3_mla_program_inventory", None))
    )


def require_ling3_kernels() -> None:
    if not supports_ling3_kernels():
        raise RuntimeError(
            "Ling-3.2-flash attention AOT exports require SparkInfer's "
            "b12x.integration.cuteafd.{ling3_kda,ling3_mla} modules (#503 Milestone 1); "
            "pass CUTEAFD_SPARKINFER_SOURCE_DIR + CUTEAFD_SPARKINFER_LOCK_FILE or bump the pin"
        )


def _classify_mla_entry(name: str, cap: int, heads: int, max_context: int) -> tuple[str, dict[str, Any]]:
    """Derive canonical (op, params) metadata for one ``ling3_mla_program_inventory`` entry."""
    is_live = name.endswith("_live")
    base = name.removesuffix("_live")
    live_meta = {"live_rows": True} if is_live else {}
    if base.startswith("ling3_mla_q_absorb_fp8_"):
        mode = "decode" if base.endswith("_decode") else "prefill"
        return "mla_q_absorb_fp8", {"max_rows": cap, "heads": heads, "mode": mode, **live_meta}
    if base.startswith("ling3_mla_uv_fp8_"):
        mode = "decode" if base.endswith("_decode") else "prefill"
        return "mla_uv_fp8", {"max_rows": cap, "heads": heads, "mode": mode, **live_meta}
    if base.startswith("ling3_mla_gate_uv_fp8_"):
        mode = "decode" if base.endswith("_decode") else "prefill"
        return "mla_gate_uv_fp8", {"max_rows": cap, "heads": heads, "mode": mode, **live_meta}
    if base == "ling3_mla_bms_latent":
        return "mla_bms_latent", {"max_rows": cap, "bms": True, **live_meta}
    if base.startswith("ling3_mla_rank_norm_pack_"):
        tag = base.removeprefix("ling3_mla_rank_norm_pack_")
        kv_cache = next(fmt for fmt, t in KV_FORMAT_TAGS.items() if t == tag)
        return "mla_rank_norm_pack", {
            "max_rows": cap,
            "kv_cache": kv_cache,
            "kv_cache_tag": tag,
            "bms": kv_cache in BMS_KV_FORMATS,
            **live_meta,
        }
    if base.startswith("ling3_dense_mla_decode_"):
        prefix = f"ling3_dense_mla_decode_h{heads}_"
        tail = base.removeprefix(prefix)
        tag, m_cap = tail.rsplit("_m", 1)
        kv_cache = next(fmt for fmt, t in KV_FORMAT_TAGS.items() if t == tag)
        validate_decode_capacity(kv_cache, int(m_cap))
        return "dense_mla_decode", {
            "max_rows": int(m_cap),
            "heads": heads,
            "mode": "decode",
            "kv_cache": kv_cache,
            "kv_cache_tag": tag,
            "max_context": max_context,
            "bms": kv_cache in BMS_KV_FORMATS,
            **live_meta,
        }
    if base.startswith("ling3_dense_mla_extend_"):
        prefix = f"ling3_dense_mla_extend_h{heads}_"
        tail = base.removeprefix(prefix)
        tag, m_cap = tail.rsplit("_m", 1)
        kv_cache = next(fmt for fmt, t in KV_FORMAT_TAGS.items() if t == tag)
        return "dense_mla_extend", {
            "max_rows": int(m_cap),
            "heads": heads,
            "mode": "extend",
            "kv_cache": kv_cache,
            "kv_cache_tag": tag,
            "max_context": max_context,
            "bms": kv_cache in BMS_KV_FORMATS,
        }
    for prefix, op in (
        ("ling3_mla_bms_open_write_", "mla_bms_open_write"),
        ("ling3_mla_bms_seal_from_", "mla_bms_seal_from"),
        ("ling3_mla_bms_seal_", "mla_bms_seal"),
    ):
        if base.startswith(prefix):
            tag = base.removeprefix(prefix)
            kv_cache = next(fmt for fmt, t in KV_FORMAT_TAGS.items() if t == tag)
            return op, {
                "max_rows": cap,
                "kv_cache": kv_cache,
                "kv_cache_tag": tag,
                "bms": True,
            }
    raise ValueError(f"unrecognized Ling MLA inventory program name: {name!r}")


def _classify_kda_entry(name: str, cap: int, tp: int, seq_ctas: int) -> tuple[str, str, str, dict[str, Any]]:
    """Derive canonical (family, suffix, op, params) for one ``ling3_kda_program_inventory`` entry."""
    family = FAMILY if tp == 1 else TP2_FAMILY
    prefix = f"{family}_"
    if not name.startswith(prefix):
        raise ValueError(f"unexpected Ling KDA program prefix for tp={tp}: {name!r}")
    suffix = name.removeprefix(prefix)
    is_live = suffix.endswith("_live")
    base = suffix.removesuffix("_live")
    state_dtype = "bfloat16" if base.endswith("_bf16") else "float32"
    heads = 64 // tp
    live_meta = {"live_rows": True} if is_live else {}
    if base.startswith("kda_core_m"):
        decode = cap <= WIDE_DECODE_ROWS
        params: dict[str, Any] = {
            "max_rows": cap,
            "heads": heads,
            "tp": tp,
            "decode": decode,
            "state_dtype": state_dtype,
            **live_meta,
        }
        if decode and seq_ctas != 1:
            params["seq_ctas"] = seq_ctas
        return family, suffix, "kda_core", params
    if base.startswith("kda_commit_m"):
        return family, suffix, "kda_commit", {
            "max_rows": cap,
            "heads": heads,
            "tp": tp,
            "replay_rows": cap,
            "state_dtype": state_dtype,
        }
    raise ValueError(f"unrecognized Ling KDA inventory program name: {name!r}")


def kda_programs(
    *,
    tp: int = 1,
    include_bf16_state: bool = True,
    include_live: bool = False,
    seq_ctas: int = DEFAULT_SEQ_CTAS,
    prefill_rows: int = PREFILL_ROWS,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Return canonical ``(family, suffix, op, params, factory)`` KDA entries for TP1 or TP2."""
    if tp not in (1, 2):
        raise ValueError(f"Ling KDA tp must be 1 or 2, got {tp!r}")
    validate_export_capacities(prefill_rows=prefill_rows, seq_ctas=seq_ctas)
    from b12x.integration.cuteafd.ling3_kda import ling3_kda_program_inventory

    inventory = ling3_kda_program_inventory(
        tp=tp,
        include_bf16_state=include_bf16_state,
        include_live=include_live,
        seq_ctas=seq_ctas,
        prefill_rows=prefill_rows,
        prefill_chunked_all_rows=True,
    )
    entries = []
    for name, (cap, factory) in inventory.items():
        family, suffix, op, params = _classify_kda_entry(name, int(cap), tp, seq_ctas)
        entries.append((family, suffix, op, params, factory))
    return entries


def mla_programs(
    *,
    heads: int = 64,
    kv_formats: Iterable[str] | None = None,
    include_bms: bool = True,
    include_live: bool = False,
    max_context: int = DEFAULT_MAX_CONTEXT,
    prefill_rows: int = PREFILL_ROWS,
    include_shared: bool = True,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Return canonical ``(family, suffix, op, params, factory)`` Gated MLA entries.

    Shared verbatim by the 9 target MLA layers and NextN MTP layer 72 (``heads=64``).
    Optional ``heads=32`` provides TP2 HeadSplit MLA kernels while sharing head-agnostic
    rank-norm/BMS writers when ``include_shared=False``.
    """
    if heads not in (32, 64):
        raise ValueError(f"Ling MLA heads must be 32 or 64, got {heads!r}")
    validate_export_capacities(prefill_rows=prefill_rows, max_context=max_context)
    selected_formats = normalize_kv_formats(kv_formats, include_bms=include_bms)
    has_bms = any(fmt in BMS_KV_FORMATS for fmt in selected_formats)

    from b12x.integration.cuteafd.ling3_mla import ling3_mla_program_inventory

    inventory = ling3_mla_program_inventory(
        heads=heads,
        include_bms=has_bms,
        include_live=include_live,
        max_context=max_context,
        prefill_rows=prefill_rows,
    )
    selected_set = set(selected_formats)
    entries = []
    for name, (cap, factory) in inventory.items():
        if not name.startswith(f"{FAMILY}_"):
            raise ValueError(f"unexpected Ling MLA program name: {name!r}")
        op, params = _classify_mla_entry(name, int(cap), heads, max_context)
        if not include_shared and op in HEAD_AGNOSTIC_MLA_OPS:
            continue
        kv_cache = params.get("kv_cache")
        if kv_cache is not None and kv_cache not in selected_set:
            continue
        suffix = name.removeprefix(f"{FAMILY}_")
        entries.append((FAMILY, suffix, op, params, factory))
    return entries


def bf16_head_projection_programs(
    *,
    tp: int = 1,
    prefill_rows: int = PREFILL_ROWS,
    include_live: bool = False,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Return Ling BF16 head projections (KDA ``b_proj`` and MLA/MTP ``g_proj`` share ``4096 -> H``)."""
    if tp not in (1, 2):
        raise ValueError(f"Ling BF16 head projection tp must be 1 or 2, got {tp!r}")
    validate_export_capacities(prefill_rows=prefill_rows)
    import torch
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    family = FAMILY if tp == 1 else TP2_FAMILY
    entries = []
    for width, outputs in BF16_HEAD_PROJECTION_SHAPES_BY_TP[tp]:
        base = f"bf16_projection_k{width}_n{outputs}"
        params = {"max_rows": prefill_rows, "width": width, "outputs": outputs, "tp": tp}
        entries.append((
            family,
            base,
            "bf16_projection",
            params,
            partial(
                compile_bf16_projection_aot,
                width=width,
                outputs=outputs,
                output_dtype=torch.bfloat16,
                live_rows=False,
            ),
        ))
        if include_live:
            entries.append((
                family,
                f"{base}_live",
                "bf16_projection",
                {**params, "max_rows": WIDE_DECODE_ROWS, "live_rows": True},
                partial(
                    compile_bf16_projection_aot,
                    width=width,
                    outputs=outputs,
                    output_dtype=torch.bfloat16,
                    live_rows=True,
                ),
            ))
    return entries


def _with_live_twin(
    entries: list,
    family: str,
    base: str,
    op: str,
    params: dict[str, Any],
    factory: partial,
    include_live: bool,
) -> None:
    """Append one exact row-agnostic entry and, when requested, its 128-row ``*_live`` twin."""
    entries.append((family, base, op, params, factory))
    if include_live:
        entries.append((
            family,
            f"{base}_live",
            op,
            {**params, "max_rows": WIDE_DECODE_ROWS, "live_rows": True},
            partial(factory.func, *factory.args, **{**factory.keywords, "live_rows": True}),
        ))


def compile_expert_input_quant_aot():
    """Hidden BF16 rows -> the shared FP8 K32 expert wire (E4M3 + UE8M0 K32, row 4224 bytes).

    The same MXFP8 row producer Muse exports (``export_b12x_muse_aot.py``): Spark FP8-K32 ingress
    and RTX owners reading K32 wire rows take it. It runs at the host live row count outside
    decode graphs, so it has no ``*_live`` twin.
    """
    from b12x.integration.cuteafd._common import AotProgram, Operand, Scalar
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    import torch

    h = HIDDEN
    compiled = compile_mxfp8_rows_quant_aot(size_k=h, expected_m=80, amax_floor=1e-4, wire_rows=True)
    return AotProgram(
        name="expert_input_quant", compiled=compiled,
        operands=(Operand("source_ptr", torch.bfloat16, f"[rows,{h}]"),
                  Operand("values_ptr", torch.uint32, f"[rows,{(h + h // 32) // 4}] (u8 [rows,{h + h // 32}])", "out"),
                  Operand("scale_rows_ptr", torch.uint8, "values_ptr + H", "out"),
                  Operand("scale_mma_ptr", torch.uint8, "unused", "in")),
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry={"hidden": h, "row_bytes": h + h // 32, "expected_m": 80, "amax_floor": 1e-4,
                  "exact_row_cap": 2**31 - 1},
        doc=compile_expert_input_quant_aot.__doc__,
    )


def coordinator_ffn_programs(
    *,
    tp: int = 1,
    prefill_rows: int = PREFILL_ROWS,
    include_live: bool = False,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Return Ling coordinator FFN glue: SwiGLU pointwise, hidden RMSNorm and the F32 router.

    Every program here is row-agnostic (one exact program serves m64, m128 and the prefill
    capacity); the matching native FP8 gate/up/down projections come from
    ``FP8_ATTENTION_SHAPES_BY_TP`` via ``append_ling3_native_fp8_projections``.

    - ``swiglu_split_i{inter}``: dense layers 0-3 and the unclamped shared expert (layers 4-63 and
      MTP), BF16 arithmetic: silu rounded to BF16, then the product rounded to BF16.
    - ``post_silu_split_w{width}_c10``: shared expert on layers 64-71,
      ``silu(gate).clamp(max=10) * up.clamp(-10, 10)`` in FP32 rounded once to BF16.
    - ``rmsnorm_h4096``: HF RMSNorm, eps 1e-6, FP32 normalize, cast to BF16, then the BF16
      weight product rounded to BF16 (replicated, identical at TP2).
    - ``bf16_projection_k4096_n512_f32`` (+ ``_comp``): BF16 router weight with FP32 logits
      (replicated, identical at TP2); ``_comp`` is the K16 compensated FP32 accumulation.
    """
    if tp not in (1, 2):
        raise ValueError(f"Ling coordinator FFN tp must be 1 or 2, got {tp!r}")
    validate_export_capacities(prefill_rows=prefill_rows)
    import torch
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot
    from b12x.integration.cuteafd.pointwise import (
        compile_affine_norm_aot,
        compile_bf16_projection_aot,
        compile_post_silu_split_aot,
    )

    family = FAMILY if tp == 1 else TP2_FAMILY
    entries: list = []
    for inter in (DENSE_INTER // tp, SHARED_INTER // tp):
        _with_live_twin(
            entries,
            family,
            f"swiglu_split_i{inter}",
            "swiglu_split",
            {"max_rows": prefill_rows, "inter": inter, "tp": tp},
            partial(compile_swiglu_split_aot, inter=inter, live_rows=False),
            include_live,
        )
    shared_width = SHARED_INTER // tp
    _with_live_twin(
        entries,
        family,
        f"post_silu_split_w{shared_width}_c{int(SWIGLU_LIMIT)}",
        "post_silu_split",
        {"max_rows": prefill_rows, "width": shared_width, "limit": SWIGLU_LIMIT, "tp": tp},
        partial(compile_post_silu_split_aot, width=shared_width, limit=SWIGLU_LIMIT, live_rows=False),
        include_live,
    )
    _with_live_twin(
        entries,
        family,
        f"rmsnorm_h{HIDDEN}",
        "rmsnorm",
        {
            "max_rows": prefill_rows,
            "hidden": HIDDEN,
            "eps": RMSNORM_EPS,
            "round_normalized_before_weight": True,
            "tp": tp,
        },
        partial(
            compile_affine_norm_aot,
            width=HIDDEN,
            eps=RMSNORM_EPS,
            input_dtype=torch.bfloat16,
            parameter_dtype=torch.bfloat16,
            round_normalized_before_weight=True,
            live_rows=False,
        ),
        include_live,
    )
    for compensated in (False, True):
        _with_live_twin(
            entries,
            family,
            f"bf16_projection_k{HIDDEN}_n{ROUTED_EXPERTS}_f32" + ("_comp" if compensated else ""),
            "bf16_projection",
            {
                "max_rows": prefill_rows,
                "width": HIDDEN,
                "outputs": ROUTED_EXPERTS,
                "output_dtype": "float32",
                "compensated": compensated,
                "tp": tp,
            },
            partial(
                compile_bf16_projection_aot,
                width=HIDDEN,
                outputs=ROUTED_EXPERTS,
                output_dtype=torch.float32,
                compensated=compensated,
                live_rows=False,
            ),
            include_live,
        )
    return entries


def expert_wire_programs(*, tp: int = 1, prefill_rows: int = PREFILL_ROWS) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Return the hidden-row FP8 K32 expert-wire quantizer (exact, no ``*_live`` twin)."""
    if tp not in (1, 2):
        raise ValueError(f"Ling expert wire tp must be 1 or 2, got {tp!r}")
    validate_export_capacities(prefill_rows=prefill_rows)
    family = FAMILY if tp == 1 else TP2_FAMILY
    return [(
        family,
        "expert_input_quant",
        "expert_input_quant",
        {"max_rows": prefill_rows, "hidden": HIDDEN, "row_bytes": HIDDEN + HIDDEN // 32, "tp": tp},
        partial(compile_expert_input_quant_aot),
    )]


# Shapes only the NextN drafter binds: decode stages only, no prefill program.
DECODE_ONLY_FP8_SHAPES = frozenset({(64, 4096, "bf16")})


def fp8_projection_shapes(tps: Sequence[int] = (1,)) -> tuple[tuple[int, int, str], ...]:
    """Deduplicated native block-128 E4M3 ``(N, K, output)`` shapes for requested TP worlds."""
    seen: set[tuple[int, int, str]] = set()
    ordered: list[tuple[int, int, str]] = []
    for tp in tps:
        if tp not in FP8_ATTENTION_SHAPES_BY_TP:
            raise ValueError(f"Ling FP8 projection tp must be 1 or 2, got {tp!r}")
        for shape in FP8_ATTENTION_SHAPES_BY_TP[tp]:
            if shape not in seen:
                seen.add(shape)
                ordered.append(shape)
    return tuple(ordered)


def append_ling3_native_fp8_projections(
    work: list,
    *,
    tps: Sequence[int] = (1,),
    compile_fp8,
    prefill_rows: int = PREFILL_ROWS,
    shapes: Sequence[tuple[int, int, str]] | None = None,
) -> list[str]:
    """Append deduplicated native block-128 FP8 attention and FFN projections onto ``work``:
    ``shapes`` (Ling-3.3's), or those of Ling-3.2 for ``tps``.

    Exports the canonical-GEMV decode stages ``m64`` and ``m128``, and the prefill stage
    ``m{prefill_rows}_static``: the W8A16 TMA route at every row count (#1023), never the
    row-tiled ``m{prefill_rows}`` program whose GEMV edge at 64 rows made a prefill row's bits
    depend on its unit's size. Other families' programs, shapes and indices are unchanged.
    """
    existing = {(family, suffix) for family, suffix, *_ in work}
    added: list[str] = []
    for n, k, output in fp8_projection_shapes(tps) if shapes is None else shapes:
        out_suffix = "_f32" if output == "f32" else ""
        stages = [(DECODE_ROWS, ""), (WIDE_DECODE_ROWS, "")]
        if (n, k, output) not in DECODE_ONLY_FP8_SHAPES:
            stages.append((prefill_rows, "_static"))
        for cap, schedule in stages:
            suffix = f"n{n}_k{k}_m{cap}{out_suffix}{schedule}"
            key = ("native_attention", suffix)
            if key in existing:
                continue
            existing.add(key)
            params: dict[str, Any] = {"max_rows": cap}
            if cap == WIDE_DECODE_ROWS:
                params["decode_rows"] = WIDE_DECODE_ROWS
            factory = (partial(compile_fp8, n, k, cap, output, static=True) if schedule
                       else partial(compile_fp8, n, k, cap, output))
            work.append((*key, "attention_projection", params, factory))
            added.append(f"native_attention_{suffix}")
    return added


def programs(
    *,
    tp: int = 1,
    kv_formats: Iterable[str] | None = None,
    include_bms: bool = True,
    include_bf16_state: bool = True,
    include_live: bool = False,
    include_shared_mla: bool = True,
    include_bf16_projections: bool = True,
    include_ffn: bool = True,
    seq_ctas: int = DEFAULT_SEQ_CTAS,
    max_context: int = DEFAULT_MAX_CONTEXT,
    prefill_rows: int = PREFILL_ROWS,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Build deterministic Ling-3.2-flash KDA + Gated MLA + coordinator FFN worklist entries for ``tp`` (1 or 2)."""
    if tp not in (1, 2):
        raise ValueError(f"Ling tp must be 1 or 2, got {tp!r}")
    heads = 64 // tp
    entries = kda_programs(
        tp=tp,
        include_bf16_state=include_bf16_state,
        include_live=include_live,
        seq_ctas=seq_ctas,
        prefill_rows=prefill_rows,
    )
    entries.extend(
        mla_programs(
            heads=heads,
            kv_formats=kv_formats,
            include_bms=include_bms,
            include_live=include_live,
            max_context=max_context,
            prefill_rows=prefill_rows,
            include_shared=include_shared_mla,
        )
    )
    if include_bf16_projections:
        entries.extend(
            bf16_head_projection_programs(
                tp=tp,
                prefill_rows=prefill_rows,
                include_live=include_live,
            )
        )
    if include_ffn:
        entries.extend(
            coordinator_ffn_programs(
                tp=tp,
                prefill_rows=prefill_rows,
                include_live=include_live,
            )
        )
        entries.extend(expert_wire_programs(tp=tp, prefill_rows=prefill_rows))
    return entries


def manifest_family_metadata(*, tp: int, max_context: int, kv_formats: Sequence[str], seq_ctas: int = 1) -> dict[str, Any]:
    """Deterministic manifest ``families`` block for ``ling3`` (TP1) or ``ling32`` (TP2)."""
    heads = 64 // tp
    return {
        "family": "ling3",
        "tp": tp,
        "hidden": 4096,
        "kda_heads": heads,
        "kda_head_dim": 128,
        "kda_layers": 63,
        "mla_heads": heads,
        "mla_layers": 9,
        "mtp_mla_reuse": heads == 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_dim": 128,
        "qk_rope_dim": 64,
        "v_head_dim": 128,
        "qkv_a_stride": 2176,
        "mrope_layout": "video_rope",
        "mrope_section": [8, 12, 12],
        "kv_formats": list(kv_formats),
        "bms_max_decode_rows": BMS_MAX_DECODE_ROWS,
        "max_context": max_context,
        "seq_ctas": seq_ctas,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tp", default="1,2", help="comma-separated TP worlds to export (1, 2, or 1,2)")
    parser.add_argument(
        "--kv-caches",
        default="all",
        help="all (default: all 8 KV modes incl. BMS), base (6 non-BMS modes), or comma-separated formats",
    )
    parser.add_argument("--no-bms", action="store_true", help="omit opt-in BMS i4m/i4m:i8 programs")
    parser.add_argument("--no-bf16-state", action="store_true", help="omit optional BF16 KDA state programs")
    parser.add_argument("--no-live", action="store_true", help="omit zero-waste *_live decode twins")
    parser.add_argument("--no-bf16-projections", action="store_true", help="omit BF16 b_proj/g_proj programs")
    parser.add_argument("--no-ffn", action="store_true", help="omit coordinator SwiGLU/RMSNorm/router and expert-wire programs")
    parser.add_argument("--seq-ctas", type=int, default=DEFAULT_SEQ_CTAS)
    parser.add_argument("--prefill-rows", type=int, default=PREFILL_ROWS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--capability", type=int, choices=(120, 121), default=120)
    parser.add_argument(
        "--census-profile",
        action="store_true",
        help="select the exact 64 Milestone 1 census programs across KDA + all 8 MLA KV modes",
    )
    parser.add_argument("--only", help="comma-separated full program names to export")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    pinned = _bootstrap_pinned_sparkinfer()
    require_ling3_kernels()

    tps = tuple(dict.fromkeys(int(tok.strip()) for tok in args.tp.split(",") if tok.strip()))
    if not tps or any(tp not in (1, 2) for tp in tps):
        raise SystemExit(f"--tp must contain 1 and/or 2, got {args.tp!r}")

    if args.kv_caches.strip().lower() == "all":
        kv_formats = normalize_kv_formats(ALL_KV_FORMATS, include_bms=not args.no_bms)
    elif args.kv_caches.strip().lower() == "base":
        kv_formats = normalize_kv_formats(BASE_KV_FORMATS, include_bms=False)
    else:
        kv_formats = normalize_kv_formats(
            [tok.strip() for tok in args.kv_caches.split(",") if tok.strip()],
            include_bms=not args.no_bms,
        )

    from b12x._lib.aot_target import describe_target
    import torch
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    describe_target(args.capability)

    work: list[tuple[str, str, str, dict[str, Any], partial]] = []
    seen_names: set[str] = set()
    for index, tp in enumerate(tps):
        for entry in programs(
            tp=tp,
            kv_formats=kv_formats,
            include_bms=not args.no_bms,
            include_bf16_state=not args.no_bf16_state,
            include_live=not args.no_live,
            include_shared_mla=(index == 0),
            include_bf16_projections=not args.no_bf16_projections,
            include_ffn=not args.no_ffn,
            seq_ctas=args.seq_ctas,
            max_context=args.max_context,
            prefill_rows=args.prefill_rows,
        ):
            full_name = f"{entry[0]}_{entry[1]}"
            if full_name not in seen_names:
                seen_names.add(full_name)
                work.append(entry)

    selected: set[str] | None = None
    if args.census_profile:
        selected = set(MILESTONE1_CENSUS_PROGRAMS)
    if args.only:
        only_set = {tok.strip() for tok in args.only.split(",") if tok.strip()}
        selected = only_set if selected is None else (selected & only_set)
    if selected is not None:
        unknown = sorted(selected - seen_names)
        if unknown:
            raise SystemExit(f"unknown Ling program(s): {', '.join(unknown)}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    includes: list[str] = []
    c_entries: list[str] = []
    records: list[dict[str, Any]] = []
    scalar_map = {"int32": "i", "int64": "l", "float32": "f"}

    for family, suffix, op, params, factory in work:
        name = f"{family}_{suffix}"
        if selected is not None and name not in selected:
            continue
        capacity = int(params["max_rows"])
        with exportable_compilation():
            prog = factory()
        prefix = "cuteafd_" + name
        prog.export_to_c(str(output), name, prefix)
        checked = validate_exported_header(prog, output / f"{name}.h", prefix)
        abi = prog.abi
        kinds = "".join(scalar_map[kind] for _, kind in abi["scalars"])
        if checked["argument_count"] != len(abi["pointers"]) + len(kinds) + 1:
            raise ValueError(f"{name}: header argument count disagrees with ABI")
        includes.append(f'#include "{name}.h"')
        c_entries.append(
            f'{{"{name}", _mlir_{prefix}_cuda_init, _mlir_{prefix}_cuda_load_to_device, '
            f'{checked["symbol"]}, {len(abi["pointers"])}, "{kinds}", 0}}'
        )
        records.append({
            "name": name,
            "family": family,
            "op": op,
            "params": params,
            "geometry": dict(prog.geometry),
            "pointers": [dict(zip(("name", "dtype", "shape", "role"), p)) for p in abi["pointers"]],
            "scalars": [dict(zip(("name", "type"), s)) for s in abi["scalars"]],
            "capacity_rows": capacity,
            "scratch_bytes_at_capacity": prog.scratch_bytes(capacity),
            "entry": checked["symbol"],
            "object_sha256": hashlib.sha256((output / f"{name}.o").read_bytes()).hexdigest(),
        })
        print(f"exported {name}", flush=True)

    manifest = {
        "abi_version": 1,
        "schema": 1,
        "capability": [args.capability // 10, args.capability % 10],
        "sparkinfer_revision": pinned.REVISION,
        "source_tree_sha256": pinned.LOCK_DATA["source_tree_sha256"],
        "families": {
            (FAMILY if tp == 1 else TP2_FAMILY): manifest_family_metadata(
                tp=tp, max_context=args.max_context, kv_formats=kv_formats, seq_ctas=args.seq_ctas
            )
            for tp in tps
        },
        "programs": records,
    }
    (output / "ling3_programs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "ling3_programs.h").write_text(
        "\n".join([
            "#pragma once",
            *includes,
            "#define CUTEAFD_LING3_PROGRAMS " + ", ".join(c_entries),
            "",
        ])
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("offline Ling AOT export initialized CUDA")


if __name__ == "__main__":
    main()
