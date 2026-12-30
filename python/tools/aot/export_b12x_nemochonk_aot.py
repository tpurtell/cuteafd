#!/usr/bin/env python3
"""Strictly additive, opt-in SM120 AOT exporter for Mistral 5 NemoChonk (#972).

Exports the complete coordinator program inventory for:
- **Nano-95B-A7B** (``nano`` TP1, ``nano2`` TP2): ``dim=3072``, ``H_gdp=24/12``,
  ``decay_lower_bound=None``, ``dsa_q_heads=16/8``, ``index_heads=4``,
  ``latent=768``, ``dense_inter=12288/6144``, ``shared_inter=4096/2048``,
  ``router_bias_space="score"``, ``routed_scale=3.16``, ``mtp.shortcut_moe=True``,
  and opt-in Ask #301 ``CORE_VIEW=fp8-compact`` (OCP MXFP8 W8A8).
- **Flash-422B-A24B** (``flash`` TP1, ``flash2`` TP2): ``dim=5632``, ``H_gdp=40/20``,
  ``decay_lower_bound=-20.0``, ``dsa_q_heads=32/16``, ``index_heads=8``,
  ``latent=1536``, ``dense_inter=22528/11264``, ``shared_inter=7168/3584``,
  ``router_bias_space="logit"``, ``routed_scale=3.16``, ``mtp.shortcut_moe=False``,
  BF16-only core (``CORE_VIEW=fp8-compact`` is refused fail-closed).

Design invariants:
- Strictly additive and opt-in: never modifies any existing family's program list,
  compile key, descriptor, or ``PROGRAMS.json`` hash.
- Exact 1:1 lockstep with ``rust/crates/cuteafd-ffi/src/nemochonk.rs`` for every
  program name, operand order, scalar ABI, capacity, and scratch-byte contract.
- Routed MXFP4 MoE experts are packaged separately by ``package_fp8_moe_aot.py``
  (#965) and are not duplicated here.
- Zero CUDA initialization during offline export, ``--list``, or ``--dry-run``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

FAMILY = "nemochonk"

SUPPORTED_GEOMETRIES: tuple[str, ...] = ("nano", "nano2", "flash", "flash2")
K1_FORMATS = ("i8", "i8:i4", "i4")
BMS_FORMATS = ("i8:i4m", "i4m")
# Same three builders as the pinned _nemochonk_k1._compile_bms_writers.
BMS_WRITER_MODULE = "b12x.integration.cuteafd.gqa_bms_seal"
BMS_WRITERS = {
    "bms_open_pack": "compile_gqa_bms_open_pack_aot",
    "bms_seal": "compile_gqa_bms_seal_aot",
    "bms_seal_from": "compile_gqa_bms_seal_from_launch_rows_aot",
}
SUPPORTED_KV_FORMATS: tuple[str, ...] = ("bf16", "fp8")
# PROGRAMS.json packages the shared target/MTP kernels ahead of launcher admission.
SERVING_K1_FORMATS = ("i8", "i8:i4")
SERVING_KV_FORMATS = SUPPORTED_KV_FORMATS + SERVING_K1_FORMATS
SUPPORTED_CORE_VIEWS: tuple[str, ...] = ("original", "fp8-compact")
SUPPORTED_DECODE_ROWS: tuple[int, ...] = (64, 128)
SUPPORTED_SLOT_DTYPES: tuple[str, ...] = ("int32", "int64")

DECODE_ROWS = 64
WIDE_DECODE_ROWS = 128
PREFILL_ROWS = 4096
HEAD_MAX_ROWS = 128
DEFAULT_MAX_CONTEXT = 1_048_576
MAX_SUPPORTED_CONTEXT = 2_097_152

PAGE_SIZE = 64
WIDE_STREAMS = 3
GDP_K_DIM = 128
GDP_V_DIM = 64
GDP_HOUSEHOLDER = 3
GDP_CONV_KERNEL = 4
GDP_CONV_PER_HEAD = 704
GDP_IN_PER_HEAD = 772
MQA_HEAD_DIM = 256
MQA_KV_HEADS = 1
MQA_DECODE_SPLITS = 8
MQA_PREFILL_SPLITS = 1
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
NUM_EXPERTS = 512
EXPERT_TOPK = 10
ROUTED_SCALE = 3.16
VOCAB_SIZE = 262_144
NORM_EPS = 1.0e-5
INDEX_NORM_EPS = 1.0e-6
CLAMP_SCALE = 16.0
MAX_FORGET = 0.1
PROGRAM_NAME_MAX = 128

_PROGRAM_NAME_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class NemoChonkGeometrySpec:
    """Immutable model-and-TP geometry for one NemoChonk AOT export target."""

    name: str
    variant: str
    tp: int
    hidden: int
    gdp_heads: int
    decay_lower_bound: float | None
    dsa_q_heads: tuple[int, ...]
    index_heads: int
    latent_dim: int
    dense_inter: int
    shared_inter: int
    full_shared_inter: int
    router_bias_space: str
    routed_scale: float
    mtp_shortcut_moe: bool
    supports_mxfp8_core: bool

    @property
    def gdp_conv_width(self) -> int:
        return self.gdp_heads * GDP_CONV_PER_HEAD

    @property
    def gdp_value_width(self) -> int:
        return self.gdp_heads * GDP_V_DIM

    @property
    def gdp_in_width(self) -> int:
        return self.gdp_heads * GDP_IN_PER_HEAD

    @property
    def gdp_beta_width(self) -> int:
        return self.gdp_heads * GDP_HOUSEHOLDER

    @property
    def clamped_relu2_widths(self) -> tuple[int, ...]:
        """Deduplicated ascending FFN widths owned by this geometry (incl. MTP shared on TP2)."""
        widths = {self.dense_inter, self.shared_inter, self.full_shared_inter}
        return tuple(sorted(widths))

    @property
    def rmsnorm_widths(self) -> tuple[int, ...]:
        """Post-combine latent RMSNorm + full-hidden trunk/MTP RMSNorm widths."""
        return (self.latent_dim, self.hidden)


GEOMETRY_SPECS: dict[str, NemoChonkGeometrySpec] = {
    "nano": NemoChonkGeometrySpec(
        name="nano",
        variant="nano",
        tp=1,
        hidden=3072,
        gdp_heads=24,
        decay_lower_bound=None,
        dsa_q_heads=(16,),
        index_heads=4,
        latent_dim=768,
        dense_inter=12288,
        shared_inter=4096,
        full_shared_inter=4096,
        router_bias_space="score",
        routed_scale=ROUTED_SCALE,
        mtp_shortcut_moe=True,
        supports_mxfp8_core=True,
    ),
    "nano2": NemoChonkGeometrySpec(
        name="nano2",
        variant="nano",
        tp=2,
        hidden=3072,
        gdp_heads=12,
        decay_lower_bound=None,
        # Whole-DSA alternating ownership + MTP head rank use 16 heads; HeadSplit TP2 uses 8.
        dsa_q_heads=(8, 16),
        index_heads=4,
        latent_dim=768,
        dense_inter=6144,
        shared_inter=2048,
        full_shared_inter=4096,
        router_bias_space="score",
        routed_scale=ROUTED_SCALE,
        mtp_shortcut_moe=True,
        supports_mxfp8_core=True,
    ),
    "flash": NemoChonkGeometrySpec(
        name="flash",
        variant="flash",
        tp=1,
        hidden=5632,
        gdp_heads=40,
        decay_lower_bound=-20.0,
        dsa_q_heads=(32,),
        index_heads=8,
        latent_dim=1536,
        dense_inter=22528,
        shared_inter=7168,
        full_shared_inter=7168,
        router_bias_space="logit",
        routed_scale=ROUTED_SCALE,
        mtp_shortcut_moe=False,
        supports_mxfp8_core=False,
    ),
    "flash2": NemoChonkGeometrySpec(
        name="flash2",
        variant="flash",
        tp=2,
        hidden=5632,
        gdp_heads=20,
        decay_lower_bound=-20.0,
        # Whole-DSA alternating ownership + MTP head rank use 32 heads; HeadSplit TP2 uses 16.
        dsa_q_heads=(16, 32),
        index_heads=8,
        latent_dim=1536,
        dense_inter=11264,
        shared_inter=3584,
        full_shared_inter=7168,
        router_bias_space="logit",
        routed_scale=ROUTED_SCALE,
        mtp_shortcut_moe=False,
        supports_mxfp8_core=False,
    ),
}


@dataclass(frozen=True)
class ProgramDescriptor:
    """Pure-Python deterministic AOT program plan record (zero torch/CUDA imports)."""

    family: str
    suffix: str
    op: str
    params: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.family}_{self.suffix}"

    @property
    def max_rows(self) -> int:
        return int(self.params["max_rows"])

    @property
    def live_rows(self) -> bool:
        return bool(self.params.get("live_rows", False))


# ---------------------------------------------------------------------------
# Validation & canonicalization helpers (fail-closed)
# ---------------------------------------------------------------------------


def _bootstrap_pinned_sparkinfer():
    """Verify and prepend CUTEAFD's verified SparkInfer source tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[1] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer

    return _pinned_sparkinfer


def canonical_geometry(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"NemoChonk geometry must be a non-empty string, got {name!r}")
    token = name.strip().lower()
    if token not in GEOMETRY_SPECS:
        raise ValueError(
            f"unsupported NemoChonk geometry {name!r}; expected one of {', '.join(SUPPORTED_GEOMETRIES)}"
        )
    return token


def normalize_geometries(geometries: Iterable[str] | str | None) -> tuple[str, ...]:
    """Return canonical deduplicated geometries in deterministic order."""
    if geometries is None:
        return ("nano",)
    if isinstance(geometries, str):
        tokens = [tok.strip().lower() for tok in geometries.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in geometries if str(tok).strip()]
    if not tokens:
        raise ValueError("NemoChonk geometries must not be empty")
    requested: set[str] = set()
    for token in tokens:
        if token == "all":
            requested.update(SUPPORTED_GEOMETRIES)
        else:
            requested.add(canonical_geometry(token))
    return tuple(g for g in SUPPORTED_GEOMETRIES if g in requested)


def canonical_kv_format(fmt: str) -> str:
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError(f"NemoChonk kv_format must be a non-empty string, got {fmt!r}")
    token = fmt.strip().lower()
    if token not in SUPPORTED_KV_FORMATS:
        raise ValueError(
            f"unsupported NemoChonk kv_format {fmt!r}; expected one of {', '.join(SUPPORTED_KV_FORMATS)}"
        )
    return token


def normalize_kv_formats(kv_formats: Iterable[str] | str | None) -> tuple[str, ...]:
    """Return canonical deduplicated KV formats in deterministic order."""
    if kv_formats is None:
        return SUPPORTED_KV_FORMATS
    if isinstance(kv_formats, str):
        tokens = [tok.strip().lower() for tok in kv_formats.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in kv_formats if str(tok).strip()]
    if not tokens:
        raise ValueError("NemoChonk kv_format must not be empty")
    requested: set[str] = set()
    for token in tokens:
        if token == "all":
            requested.update(SUPPORTED_KV_FORMATS)
        else:
            requested.add(canonical_kv_format(token))
    return tuple(fmt for fmt in SUPPORTED_KV_FORMATS if fmt in requested)


def normalize_decode_rows(decode_rows: Iterable[int] | str | None) -> tuple[int, ...]:
    """Validate and sort requested decode capacities (subset of ``{64, 128}``)."""
    if decode_rows is None:
        return SUPPORTED_DECODE_ROWS
    if isinstance(decode_rows, str):
        raw_tokens = [tok.strip() for tok in decode_rows.split(",") if tok.strip()]
        if not raw_tokens:
            raise ValueError("NemoChonk decode_rows must not be empty")
        values: list[int] = []
        for tok in raw_tokens:
            try:
                values.append(int(tok))
            except ValueError as exc:
                raise ValueError(f"invalid NemoChonk decode_rows entry {tok!r}") from exc
    else:
        values = list(decode_rows)
        if not values:
            raise ValueError("NemoChonk decode_rows must not be empty")
    parsed: set[int] = set()
    for val in values:
        if isinstance(val, bool) or not isinstance(val, int) or val not in SUPPORTED_DECODE_ROWS:
            raise ValueError(
                f"NemoChonk decode_rows entries must be in {SUPPORTED_DECODE_ROWS}, got {val!r}"
            )
        parsed.add(val)
    return tuple(sorted(parsed))


def resolve_core_views(geometry: str, core_view: str) -> tuple[str, ...]:
    """Resolve Ask #301 ``core_view`` for ``geometry``, refusing ``fp8-compact`` on Flash.

    - ``"original"`` -> ``("original",)`` on all geometries.
    - ``"fp8-compact"`` -> ``("fp8-compact",)`` on Nano/Nano2; raises ``ValueError``
      fail-closed on Flash/Flash2 (BF16-only core checkpoints without ``qscale_weight``).
    - ``"all"`` -> ``("original", "fp8-compact")`` on Nano/Nano2, ``("original",)`` on
      Flash/Flash2.
    """
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    if not isinstance(core_view, str) or not core_view.strip():
        raise ValueError(f"NemoChonk core_view must be a non-empty string, got {core_view!r}")
    token = core_view.strip().lower()
    if token == "original":
        return ("original",)
    if token == "fp8-compact":
        if not spec.supports_mxfp8_core:
            raise ValueError(
                f"NemoChonk CORE_VIEW=fp8-compact is supported on Nano only (qscale_weight); "
                f"refused fail-closed for {spec.name} (BF16-only core; use --core-view original)"
            )
        return ("fp8-compact",)
    if token == "all":
        return ("original", "fp8-compact") if spec.supports_mxfp8_core else ("original",)
    raise ValueError(
        f"unsupported NemoChonk core_view {core_view!r}; expected original, fp8-compact, or all"
    )


def validate_export_capacities(
    *,
    decode_rows: Sequence[int] = SUPPORTED_DECODE_ROWS,
    prefill_rows: int = PREFILL_ROWS,
    max_context: int = DEFAULT_MAX_CONTEXT,
) -> tuple[int, ...]:
    caps = normalize_decode_rows(decode_rows)
    if isinstance(prefill_rows, bool) or not isinstance(prefill_rows, int) or not 1 <= prefill_rows <= PREFILL_ROWS:
        raise ValueError(f"NemoChonk prefill_rows must be in 1..{PREFILL_ROWS}, got {prefill_rows!r}")
    if isinstance(max_context, bool) or not isinstance(max_context, int) or not 1 <= max_context <= MAX_SUPPORTED_CONTEXT:
        raise ValueError(
            f"NemoChonk max_context must be in 1..{MAX_SUPPORTED_CONTEXT}, got {max_context!r}"
        )
    return caps


def max_pages_for_context(max_context: int, page_size: int = PAGE_SIZE) -> int:
    if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context <= 0:
        raise ValueError(f"max_context must be positive int, got {max_context!r}")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"page_size must be positive int, got {page_size!r}")
    return (max_context + page_size - 1) // page_size


# ---------------------------------------------------------------------------
# Projection shape tables (1:1 lockstep with cuteafd-ffi/src/nemochonk.rs)
# ---------------------------------------------------------------------------


def bf16_projection_shapes(geometry: str) -> tuple[tuple[int, int, str], ...]:
    """Return sorted deduplicated ``(K, N, output)`` BF16 core projection shapes.

    Covers every BF16 projection across trunk GDP, trunk/MTP DSA, indexer, dense & shared FFN,
    LatentMoE up, F32 ``lm_head``, and ``mtp_linear [D, 2*D]`` that ``bf16_pairs`` does not run.
    TP2 geometries also include rank-local halves and F32 partial outputs on
    input-sharded projections (``wo``, dense ``w2``, shared ``w2``) while staying
    self-contained for whole-DSA owners and the head-rank MTP drafter.
    """
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    d = spec.hidden
    shapes: set[tuple[int, int, str]] = set()

    # GDP projections (rank-local heads): wqkv, wo_gate, wo.
    shapes.add((d, spec.gdp_conv_width, "bf16"))
    shapes.add((d, spec.gdp_value_width, "bf16"))
    shapes.add((spec.gdp_value_width, d, "bf16"))
    if spec.tp == 2:
        shapes.add((spec.gdp_value_width, d, "f32"))

    # DSA MQA projections (every supported H_q for this geometry): wq, wk, wv, wo.
    for h_q in spec.dsa_q_heads:
        q_dim = h_q * MQA_HEAD_DIM
        shapes.add((d, q_dim, "bf16"))
        shapes.add((q_dim, d, "bf16"))
        if spec.tp == 2 and h_q < max(spec.dsa_q_heads):
            shapes.add((q_dim, d, "f32"))
    shapes.add((d, MQA_KV_HEADS * MQA_HEAD_DIM, "bf16"))  # wk, wv

    # DSA FP8 indexer projections: wq_b, wk (KV-only unit), and standalone weights_proj (quantized wk).
    shapes.add((d, spec.index_heads * INDEX_HEAD_DIM, "bf16"))
    shapes.add((d, INDEX_HEAD_DIM, "bf16"))
    shapes.add((d, spec.index_heads, "bf16"))

    # Dense & shared FFN projections (rank-local; TP2 adds F32 partial on w2 and keeps full MTP shared).
    shapes.add((d, spec.dense_inter, "bf16"))
    shapes.add((spec.dense_inter, d, "bf16"))
    shapes.add((d, spec.shared_inter, "bf16"))
    shapes.add((spec.shared_inter, d, "bf16"))
    if spec.tp == 2:
        shapes.add((spec.dense_inter, d, "f32"))
        shapes.add((spec.shared_inter, d, "f32"))
        shapes.add((d, spec.full_shared_inter, "bf16"))
        shapes.add((spec.full_shared_inter, d, "bf16"))

    # Standalone router gate (FP32 logits, quantized routed_expert_down_proj) and LatentMoE up projection.
    shapes.add((d, NUM_EXPERTS, "f32"))
    shapes.add((spec.latent_dim, d, "bf16"))

    # LM head (FP32 logits, unemb_logits_in_fp32=true).
    shapes.add((d, VOCAB_SIZE, "f32"))

    # Native MTP linear projection [D, 2*D] (on head rank).
    shapes.add((2 * d, d, "bf16"))

    return tuple(sorted(shapes))


def bf16_pairs(geometry: str) -> tuple[tuple[int, tuple[int, int], tuple[str, str], str], ...]:
    """Return ``(K, (N0, N1), outputs, reduction)`` of the BF16 projections of the same rows that share a launch.

    GDP ``w_decay`` + ``w_beta`` and indexer ``wk`` + ``weights_proj`` have few outputs and split K over threads;
    the router gate + LatentMoE ``down_proj`` keep the ordered K16 chain.
    """
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    return (
        (spec.hidden, (spec.gdp_heads, spec.gdp_beta_width), ("bf16", "bf16"), "split_k"),
        (spec.hidden, (INDEX_HEAD_DIM, spec.index_heads), ("bf16", "bf16"), "split_k"),
        (spec.hidden, (NUM_EXPERTS, spec.latent_dim), ("f32", "bf16"), "ordered_k16"),
    )


def mxfp8_projection_shapes(geometry: str) -> tuple[tuple[int, int], ...]:
    """Return sorted deduplicated ``(K, N)`` OCP MXFP8 shapes for Ask #301 Nano ``fp8-compact``.

    Refuses Flash / Flash2 fail-closed (no ``qscale_weight`` in checkpoint).
    """
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    if not spec.supports_mxfp8_core:
        raise ValueError(
            f"NemoChonk MXFP8 core projections are supported on Nano only; refused for {spec.name}"
        )
    d = spec.hidden
    shapes: set[tuple[int, int]] = set()

    # Quantized DSA projections (wq, wk, wv, wo) and indexer wq_b.
    for h_q in spec.dsa_q_heads:
        q_dim = h_q * MQA_HEAD_DIM
        shapes.add((d, q_dim))
        shapes.add((q_dim, d))
    shapes.add((d, MQA_KV_HEADS * MQA_HEAD_DIM))
    shapes.add((d, spec.index_heads * INDEX_HEAD_DIM))

    # Quantized dense FFN & shared expert projections (plus full MTP shared on TP2).
    shapes.add((d, spec.dense_inter))
    shapes.add((spec.dense_inter, d))
    shapes.add((d, spec.shared_inter))
    shapes.add((spec.shared_inter, d))
    if spec.tp == 2:
        shapes.add((d, spec.full_shared_inter))
        shapes.add((spec.full_shared_inter, d))

    # Quantized mtp_linear [D, 2*D].
    shapes.add((2 * d, d))
    return tuple(sorted(shapes))


def f32_narrow_pack_widths(geometry: str, core_views: Sequence[str]) -> tuple[int, ...]:
    """Widths needing ``f32_narrow_pack`` (TP2 F32 partials + Nano ``fp8-compact`` outputs)."""
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    widths: set[int] = {spec.hidden}
    if "fp8-compact" in core_views:
        for _k, n in mxfp8_projection_shapes(spec.name):
            widths.add(n)
    return tuple(sorted(widths))


# ---------------------------------------------------------------------------
# Pure-Python program name builders (1:1 lockstep with cuteafd-ffi/src/nemochonk.rs)
# ---------------------------------------------------------------------------


def gdp_core_suffix(variant: str, heads: int, max_rows: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"{variant}_gdp_core_h{heads}_m{max_rows}{live}"


def gdp_full_suffix(variant: str, heads: int, max_rows: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"{variant}_gdp_full_h{heads}_m{max_rows}{live}"


def gdp_commit_suffix(variant: str, heads: int, replay_rows: int) -> str:
    return f"{variant}_gdp_commit_h{heads}_m{replay_rows}"


def wide_residual_write_suffix(
    hidden: int, *, streams: int = WIDE_STREAMS, has_extra_update: bool = False, live_rows: bool = False
) -> str:
    extra = "_extra" if has_extra_update else ""
    live = "_live" if live_rows else ""
    return f"wide_residual_write_s{streams}_h{hidden}{extra}{live}"


def wide_residual_read_norm_suffix(
    hidden: int,
    *,
    streams: int = WIDE_STREAMS,
    dual_read: bool = False,
    quantize: bool = False,
    live_rows: bool = False,
) -> str:
    dual = "_dual" if dual_read else ""
    mxfp8 = "_mxfp8" if quantize else ""
    live = "_live" if live_rows else ""
    return f"wide_residual_read_norm_s{streams}_h{hidden}{dual}{mxfp8}{live}"


def wide_residual_write_read_norm_suffix(
    hidden: int,
    *,
    streams: int = WIDE_STREAMS,
    has_extra_update: bool = False,
    dual_read: bool = False,
    quantize: bool = False,
    live_rows: bool = False,
) -> str:
    extra = "_extra" if has_extra_update else ""
    dual = "_dual" if dual_read else ""
    mxfp8 = "_mxfp8" if quantize else ""
    live = "_live" if live_rows else ""
    return f"wide_residual_write_read_norm_s{streams}_h{hidden}{extra}{dual}{mxfp8}{live}"


def add_rmsnorm_suffix(hidden: int, *, has_extra_delta: bool = False, live_rows: bool = False) -> str:
    extra = "_extra" if has_extra_delta else ""
    live = "_live" if live_rows else ""
    return f"add_rmsnorm_h{hidden}{extra}{live}"


def layernorm_bf16_suffix(hidden: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"layernorm_bf16_h{hidden}{live}"


def index_q_quant_suffix(index_heads: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"index_q_quant_h{index_heads}{live}"


def index_k_write_suffix(
    *, page_size: int = PAGE_SIZE, slot_dtype: str = "int32", live_rows: bool = False
) -> str:
    slot_tag = "_i64" if slot_dtype == "int64" else ""
    live = "_live" if live_rows else ""
    return f"index_k_write_p{page_size}{slot_tag}{live}"


def index_topk_suffix(
    index_heads: int,
    mode: str,
    max_rows: int,
    *,
    output_index_space: str = "logical",
    live_rows: bool = False,
) -> str:
    space = "" if output_index_space == "logical" else f"_{output_index_space}"
    live = "_live" if live_rows else ""
    return f"index_topk_{mode}_h{index_heads}{space}_m{max_rows}{live}"


def kv_cache_write_suffix(
    kv_format: str,
    *,
    page_size: int = PAGE_SIZE,
    slot_dtype: str = "int32",
    live_rows: bool = False,
) -> str:
    slot_tag = "_i64" if slot_dtype == "int64" else ""
    live = "_live" if live_rows else ""
    return f"kv_cache_write_{kv_format}_p{page_size}{slot_tag}{live}"


def sparse_mqa_suffix(
    kv_format: str,
    mode: str,
    num_q_heads: int,
    max_rows: int,
    *,
    selection_mode: str = "sparse",
    live_rows: bool = False,
) -> str:
    live = "_live" if live_rows else ""
    return f"{selection_mode}_mqa_{kv_format}_{mode}_h{num_q_heads}_m{max_rows}{live}"


def router_suffix(bias_space: str, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"router_{bias_space}{live}"


def rmsnorm_suffix(hidden: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"rmsnorm_h{hidden}{live}"


def expert_input_quant_suffix(hidden: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"expert_input_quant_h{hidden}{live}"


def clamped_relu2_suffix(width: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"clamped_relu2_w{width}{live}"


def bf16_projection_suffix(k: int, n: int, output: str = "bf16", *, live_rows: bool = False) -> str:
    out_tag = "_f32" if output == "f32" else ""
    live = "_live" if live_rows else ""
    return f"bf16_projection_k{k}_n{n}{out_tag}{live}"


def bf16_pair_suffix(k: int, widths: Sequence[int], outputs: Sequence[str]) -> str:
    columns = "".join(f"_n{n}" + ("_f32" if output == "f32" else "") for n, output in zip(widths, outputs))
    return f"bf16_pair_k{k}{columns}"


def mxfp8_projection_suffix(k: int, n: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"mxfp8_k{k}_n{n}{live}"


def mxfp8_quant_suffix(k: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"mxfp8_quant_k{k}{live}"


def f32_narrow_pack_suffix(width: int, *, live_rows: bool = False) -> str:
    live = "_live" if live_rows else ""
    return f"f32_narrow_pack_w{width}{live}"


# ---------------------------------------------------------------------------
# Pure-Python deterministic worklist planner
# ---------------------------------------------------------------------------


def _add_descriptor(
    by_name: dict[str, ProgramDescriptor],
    suffix: str,
    op: str,
    params: dict[str, Any],
) -> None:
    desc = ProgramDescriptor(family=FAMILY, suffix=suffix, op=op, params=params)
    full = desc.name
    if len(full) >= PROGRAM_NAME_MAX or not _PROGRAM_NAME_RE.fullmatch(full):
        raise ValueError(f"invalid NemoChonk program name {full!r}")
    prev = by_name.get(full)
    if prev is None:
        by_name[full] = desc
    elif prev.op != desc.op or prev.params != desc.params:
        raise ValueError(f"conflicting NemoChonk program definition for {full!r}: {prev} vs {desc}")


CAPACITY_BOUND_OPS: frozenset[str] = frozenset({
    "gdp_core",
    "gdp_full",
    "index_topk",
    "sparse_mqa",
    "router",
    "dense_mxfp8",
    "dense_mxfp8_quant",
})


def _add_with_live(
    by_name: dict[str, ProgramDescriptor],
    suffix: str,
    op: str,
    params: dict[str, Any],
    *,
    include_live: bool,
    live_max_rows: int | None = None,
) -> None:
    _add_descriptor(by_name, suffix, op, params)
    if include_live:
        if live_max_rows is not None and op not in CAPACITY_BOUND_OPS:
            raise ValueError(
                f"{suffix}: capacity-independent NemoChonk op {op!r} must not override live_max_rows"
            )
        if op in CAPACITY_BOUND_OPS and "max_rows" not in params:
            raise ValueError(
                f"{suffix}: capacity-bound NemoChonk op {op!r} missing params['max_rows']"
            )
        live_params = {**params, "live_rows": True}
        if live_max_rows is not None:
            live_params["max_rows"] = live_max_rows
        _add_descriptor(by_name, f"{suffix}_live", op, live_params)


def _add_mqa_programs(
    by_name: dict[str, ProgramDescriptor],
    spec: NemoChonkGeometrySpec,
    selected_kv: Sequence[str],
    caps: Sequence[int],
    prefill_rows: int,
    include_live: bool,
    include_dense_mqa: bool,
) -> None:
    selection_modes = ("sparse", "dense") if include_dense_mqa else ("sparse",)
    for kv_fmt in selected_kv:
        # The mixed K1 layout keeps its canonical colon in the manifest only.
        tag = kv_fmt.replace(":", "_")
        # BMS uses the open/seal package, never a plain row writer.
        for slot_dtype in (() if kv_fmt in BMS_FORMATS else SUPPORTED_SLOT_DTYPES):
            _add_with_live(
                by_name,
                kv_cache_write_suffix(tag, page_size=PAGE_SIZE, slot_dtype=slot_dtype),
                "kv_cache_write",
                {
                    "max_rows": prefill_rows,
                    "kv_format": kv_fmt,
                    "page_size": PAGE_SIZE,
                    "slot_dtype": slot_dtype,
                },
                include_live=include_live,
            )
        for h_q in spec.dsa_q_heads:
            for sel in selection_modes:
                for cap in caps:
                    _add_with_live(
                        by_name,
                        sparse_mqa_suffix(tag, "decode", h_q, cap, selection_mode=sel),
                        "sparse_mqa",
                        {
                            "max_rows": cap,
                            "num_q_heads": h_q,
                            "kv_format": kv_fmt,
                            "mode": "decode",
                            "selection_mode": sel,
                            "page_size": PAGE_SIZE,
                            "topk": INDEX_TOPK,
                            "num_splits": MQA_DECODE_SPLITS,
                        },
                        include_live=include_live,
                        live_max_rows=cap,
                    )
                _add_descriptor(
                    by_name,
                    sparse_mqa_suffix(tag, "prefill", h_q, prefill_rows, selection_mode=sel),
                    "sparse_mqa",
                    {
                        "max_rows": prefill_rows,
                        "num_q_heads": h_q,
                        "kv_format": kv_fmt,
                        "mode": "prefill",
                        "selection_mode": sel,
                        "page_size": PAGE_SIZE,
                        "topk": INDEX_TOPK,
                        "num_splits": MQA_PREFILL_SPLITS,
                    },
                )


def _compile_plain_k1_write(builder, *, kv_format: str, slot_dtype: str, live_rows: bool):
    program = builder(kv_format, gather=False, slot_dtype=_torch_dtype(slot_dtype), live_rows=live_rows)
    # The private row builder records the page geometry only. Check its inputs
    # before recording the remaining writer geometry required by the Rust FFI.
    _check_k1_writer_inputs(program.abi.get("pointers"), slot_dtype, live_rows)
    return replace(program, geometry={**program.geometry, "head_dim": MQA_HEAD_DIM, "slot_dtype": slot_dtype})


def _check_k1_writer_inputs(pointers, slot_dtype: str, live_rows: bool) -> None:
    names = ["key", "value", "kv_cache", "slot_mapping"]
    if live_rows:
        names.append("live_rows_ptr")
    if (
        not isinstance(pointers, (tuple, list))
        or any(not isinstance(p, (tuple, list)) or len(p) != 4 for p in pointers)
        or [p[0] for p in pointers] != names
    ):
        raise ValueError(f"NemoChonk K1 writer expected pointers {names}, got {pointers!r}")
    key, value, _, slots, *_ = pointers
    if (
        key[1] != "bfloat16" or key[2] != f"[rows,{MQA_HEAD_DIM}]"
        or value[1:] != key[1:] or slots[1] != slot_dtype or slots[2] != "[rows]"
    ):
        raise ValueError(f"NemoChonk K1 writer input geometry mismatch: {key=}, {value=}, {slots=}")


def plan_programs(
    *,
    geometries: Iterable[str] | str = ("nano",),
    kv_formats: Iterable[str] | str = SUPPORTED_KV_FORMATS,
    core_view: str = "original",
    decode_rows: Iterable[int] | str = SUPPORTED_DECODE_ROWS,
    prefill_rows: int = PREFILL_ROWS,
    max_context: int = DEFAULT_MAX_CONTEXT,
    include_live: bool = True,
    include_projections: bool = True,
    include_gdp_full: bool = False,
    include_dense_mqa: bool = False,
    k1_only: bool = False,
    bms_writers_only: bool = False,
    bms_only: bool = False,
) -> list[ProgramDescriptor]:
    """Build the complete, deduplicated, deterministically sorted program descriptor plan.

    Runs in pure Python with zero torch/b12x/CUDA imports so ``--list``, ``--dry-run``,
    and CPU-only Rust/Python lockstep tests work without a GPU or SparkInfer checkout.
    """
    selected_geoms = normalize_geometries(geometries)
    selected_kv = normalize_kv_formats(kv_formats)
    caps = validate_export_capacities(
        decode_rows=normalize_decode_rows(decode_rows),
        prefill_rows=prefill_rows,
        max_context=max_context,
    )
    if bms_only and bms_writers_only:
        raise ValueError("select one BMS export scope")
    if bms_writers_only or bms_only:
        if (k1_only or selected_kv != SUPPORTED_KV_FORMATS or include_dense_mqa or include_gdp_full
                or core_view != "original" or prefill_rows != PREFILL_ROWS):
            raise ValueError("BMS export requires default KV, core and prefill settings")
        if DECODE_ROWS not in caps:
            raise ValueError("BMS staging requires 64-row decode")
        package: dict[str, ProgramDescriptor] = {}
        for fmt in BMS_FORMATS:
            for op in BMS_WRITERS:
                _add_descriptor(
                    package, f"{op}_{fmt.replace(':', '_')}_p{PAGE_SIZE}", op,
                    {"kv_format": fmt, "page_size": PAGE_SIZE, "max_rows": PREFILL_ROWS},
                )
        if bms_only:
            for geometry in selected_geoms:
                _add_mqa_programs(
                    package, GEOMETRY_SPECS[geometry], BMS_FORMATS, (DECODE_ROWS,), prefill_rows,
                    include_live=include_live, include_dense_mqa=False,
                )
        return [package[name] for name in sorted(package)]
    if k1_only:
        if prefill_rows != PREFILL_ROWS:
            raise ValueError(f"K1 requires {PREFILL_ROWS} prefill rows")
        if selected_kv != SUPPORTED_KV_FORMATS or include_dense_mqa or include_gdp_full or core_view != "original":
            raise ValueError("K1-only export requires sparse DSA and no core or KV format overrides")
        writers_and_readers: dict[str, ProgramDescriptor] = {}
        for geometry in selected_geoms:
            _add_mqa_programs(
                writers_and_readers, GEOMETRY_SPECS[geometry], K1_FORMATS, caps, prefill_rows,
                include_live=include_live, include_dense_mqa=False,
            )
        return [writers_and_readers[name] for name in sorted(writers_and_readers)]

    wide_live_cap = max(caps)
    max_pages = max_pages_for_context(max_context, PAGE_SIZE)

    # Validate Ask #301 core_view fail-closed across EVERY requested geometry before building.
    views_by_geom: dict[str, tuple[str, ...]] = {
        g_name: resolve_core_views(g_name, core_view) for g_name in selected_geoms
    }

    by_name: dict[str, ProgramDescriptor] = {}

    for g_name in selected_geoms:
        spec = GEOMETRY_SPECS[g_name]
        views = views_by_geom[g_name]
        has_fp8_compact = "fp8-compact" in views
        d = spec.hidden

        # 1. GDP Core & Commit (+ optional GDP Full)
        for cap in caps:
            gdp_decode_params = {
                "max_rows": cap,
                "variant": spec.variant,
                "hidden": d,
                "heads": spec.gdp_heads,
                "decay_lower_bound": spec.decay_lower_bound,
                "decode": True,
                "replay_rows": cap,
            }
            _add_with_live(
                by_name,
                gdp_core_suffix(spec.variant, spec.gdp_heads, cap),
                "gdp_core",
                gdp_decode_params,
                include_live=include_live,
                live_max_rows=cap,
            )
            _add_descriptor(
                by_name,
                gdp_commit_suffix(spec.variant, spec.gdp_heads, cap),
                "gdp_commit",
                {
                    "max_rows": cap,
                    "variant": spec.variant,
                    "hidden": d,
                    "heads": spec.gdp_heads,
                    "decay_lower_bound": spec.decay_lower_bound,
                    "replay_rows": cap,
                },
            )
            if include_gdp_full:
                _add_with_live(
                    by_name,
                    gdp_full_suffix(spec.variant, spec.gdp_heads, cap),
                    "gdp_full",
                    gdp_decode_params,
                    include_live=include_live,
                    live_max_rows=cap,
                )

        gdp_prefill_params = {
            "max_rows": prefill_rows,
            "variant": spec.variant,
            "hidden": d,
            "heads": spec.gdp_heads,
            "decay_lower_bound": spec.decay_lower_bound,
            "decode": False,
        }
        _add_descriptor(
            by_name,
            gdp_core_suffix(spec.variant, spec.gdp_heads, prefill_rows),
            "gdp_core",
            gdp_prefill_params,
        )
        if include_gdp_full:
            _add_descriptor(
                by_name,
                gdp_full_suffix(spec.variant, spec.gdp_heads, prefill_rows),
                "gdp_full",
                gdp_prefill_params,
            )

        # 2. 3-Stream Wide Residual + MTP Add+RMSNorm (dynamic-row / capacity-independent)
        for has_extra in (False, True):
            _add_with_live(
                by_name,
                wide_residual_write_suffix(d, has_extra_update=has_extra),
                "wide_residual_write",
                {
                    "max_rows": prefill_rows,
                    "hidden": d,
                    "streams": WIDE_STREAMS,
                    "has_extra_update": has_extra,
                },
                include_live=include_live,
            )

        quant_modes = (False, True) if has_fp8_compact else (False,)
        for dual_read in (False, True):
            for quantize in quant_modes:
                _add_with_live(
                    by_name,
                    wide_residual_read_norm_suffix(d, dual_read=dual_read, quantize=quantize),
                    "wide_residual_read_norm",
                    {
                        "max_rows": prefill_rows,
                        "hidden": d,
                        "streams": WIDE_STREAMS,
                        "dual_read": dual_read,
                        "quantize": quantize,
                        "store_normed": True,
                        "store_scale_rows": quantize,
                        "store_scale_mma": quantize,
                    },
                    include_live=include_live,
                )
                for has_extra in (False, True):
                    _add_with_live(
                        by_name,
                        wide_residual_write_read_norm_suffix(
                            d, has_extra_update=has_extra, dual_read=dual_read, quantize=quantize
                        ),
                        "wide_residual_write_read_norm",
                        {
                            "max_rows": prefill_rows,
                            "hidden": d,
                            "streams": WIDE_STREAMS,
                            "has_extra_update": has_extra,
                            "dual_read": dual_read,
                            "quantize": quantize,
                            "store_normed": True,
                            "store_scale_rows": quantize,
                            "store_scale_mma": quantize,
                        },
                        include_live=include_live,
                    )

        for has_extra_delta in (False, True):
            _add_with_live(
                by_name,
                add_rmsnorm_suffix(d, has_extra_delta=has_extra_delta),
                "add_rmsnorm",
                {
                    "max_rows": prefill_rows,
                    "hidden": d,
                    "has_extra_delta": has_extra_delta,
                },
                include_live=include_live,
            )

        # 3. DSA FP8 Indexer
        _add_with_live(
            by_name,
            layernorm_bf16_suffix(d),
            "layernorm_bf16",
            {"max_rows": prefill_rows, "hidden": d},
            include_live=include_live,
        )
        _add_with_live(
            by_name,
            index_q_quant_suffix(spec.index_heads),
            "index_q_quant",
            {"max_rows": prefill_rows, "num_heads": spec.index_heads, "weights_dtype": "bfloat16"},
            include_live=include_live,
        )
        for slot_dtype in SUPPORTED_SLOT_DTYPES:
            _add_with_live(
                by_name,
                index_k_write_suffix(page_size=PAGE_SIZE, slot_dtype=slot_dtype),
                "index_k_write",
                {"max_rows": prefill_rows, "page_size": PAGE_SIZE, "slot_dtype": slot_dtype},
                include_live=include_live,
            )
        for cap in caps:
            _add_with_live(
                by_name,
                index_topk_suffix(spec.index_heads, "decode", cap, output_index_space="logical"),
                "index_topk",
                {
                    "max_rows": cap,
                    "num_heads": spec.index_heads,
                    "max_pages": max_pages,
                    "mode": "decode",
                    "topk": INDEX_TOPK,
                    "output_index_space": "logical",
                },
                include_live=include_live,
                live_max_rows=cap,
            )
        _add_descriptor(
            by_name,
            index_topk_suffix(spec.index_heads, "prefill", prefill_rows, output_index_space="logical"),
            "index_topk",
            {
                "max_rows": prefill_rows,
                "num_heads": spec.index_heads,
                "max_pages": max_pages,
                "mode": "prefill",
                "topk": INDEX_TOPK,
                "output_index_space": "logical",
            },
        )

        # 4. NoPE Sparse (/ optional Dense) MQA & KV Cache Write
        _add_mqa_programs(by_name, spec, selected_kv, caps, prefill_rows, include_live, include_dense_mqa)

        # 5. Router, Latent/Plain RMSNorm, and Expert Input MXFP8 Wire Quant
        _add_with_live(
            by_name,
            router_suffix(spec.router_bias_space),
            "router",
            {
                "max_rows": prefill_rows,
                "experts": NUM_EXPERTS,
                "topk": EXPERT_TOPK,
                "routed_scale": spec.routed_scale,
                "bias_space": spec.router_bias_space,
            },
            include_live=include_live,
            live_max_rows=wide_live_cap,
        )
        for norm_h in spec.rmsnorm_widths:
            _add_with_live(
                by_name,
                rmsnorm_suffix(norm_h),
                "rmsnorm",
                {"max_rows": prefill_rows, "hidden": norm_h},
                include_live=include_live,
            )
        _add_with_live(
            by_name,
            expert_input_quant_suffix(spec.latent_dim),
            "expert_input_quant",
            {
                "max_rows": prefill_rows,
                "hidden": spec.latent_dim,
                "row_bytes": spec.latent_dim + spec.latent_dim // 32,
                "amax_floor": 0.0,
            },
            include_live=include_live,
        )

        # 6. Dense & Shared FFN clamped_relu2
        for width in spec.clamped_relu2_widths:
            _add_with_live(
                by_name,
                clamped_relu2_suffix(width),
                "clamped_relu2",
                {
                    "max_rows": prefill_rows,
                    "width": width,
                    "clamp_scale": CLAMP_SCALE,
                    "round_before_relu": False,
                },
                include_live=include_live,
            )

        # 7. Core Projections (BF16 original + Ask #301 Nano-only MXFP8 fp8-compact + f32_narrow_pack)
        if include_projections:
            for k, n, output in bf16_projection_shapes(g_name):
                is_lm_head = n == VOCAB_SIZE
                cap_rows = HEAD_MAX_ROWS if is_lm_head else prefill_rows
                _add_with_live(
                    by_name,
                    bf16_projection_suffix(k, n, output),
                    "bf16_projection",
                    {
                        "max_rows": cap_rows,
                        "input_features": k,
                        "output_features": n,
                        "output": output,
                    },
                    include_live=(include_live and not is_lm_head),
                )
            for k, widths, outputs, reduction in bf16_pairs(g_name):
                _add_descriptor(
                    by_name,
                    bf16_pair_suffix(k, widths, outputs),
                    "bf16_pair",
                    {
                        # Prefill runs this program too: 128 rows is where its joined kernel ends, not its row limit.
                        "max_rows": prefill_rows,
                        "input_features": k,
                        "output_features": list(widths),
                        "outputs": list(outputs),
                        "reduction": reduction,
                    },
                )

            if has_fp8_compact:
                mxfp8_shapes = mxfp8_projection_shapes(g_name)
                for k, n in mxfp8_shapes:
                    _add_with_live(
                        by_name,
                        mxfp8_projection_suffix(k, n),
                        "dense_mxfp8",
                        {
                            "max_rows": prefill_rows,
                            "input_features": k,
                            "output_features": n,
                            "encoding": "mxfp8",
                            "sharded_side": 1,
                            "input_dtype": "bf16",
                            "rotation_count": 1,
                            "decode": "auto",
                        },
                        include_live=include_live,
                        live_max_rows=wide_live_cap,
                    )
                for k in sorted({k for k, _ in mxfp8_shapes}):
                    _add_with_live(
                        by_name,
                        mxfp8_quant_suffix(k),
                        "dense_mxfp8_quant",
                        {
                            "max_rows": prefill_rows,
                            "input_features": k,
                            "input_dtype": "bf16",
                            "rotation_count": 1,
                        },
                        include_live=include_live,
                        live_max_rows=wide_live_cap,
                    )

            for width in f32_narrow_pack_widths(g_name, views):
                _add_with_live(
                    by_name,
                    f32_narrow_pack_suffix(width),
                    "f32_narrow_pack",
                    {"max_rows": prefill_rows, "width": width, "pitch": width},
                    include_live=include_live,
                )

    return [by_name[name] for name in sorted(by_name)]


# ---------------------------------------------------------------------------
# SparkInfer factory binding (lazy b12x / torch imports)
# ---------------------------------------------------------------------------

GDP_OPS: frozenset[str] = frozenset({"gdp_core", "gdp_full", "gdp_commit"})

# Authoritative 1:1 op -> (module, callable_name) map shared by preflight and dispatch.
OP_BUILDER_SYMBOLS: dict[str, tuple[str, str]] = {
    "gdp_core": ("b12x.integration.cuteafd.nemochonk_gdp", "compile_nemochonk_gdp_core_aot"),
    "gdp_full": ("b12x.integration.cuteafd.nemochonk_gdp", "compile_nemochonk_gdp_aot"),
    "gdp_commit": ("b12x.integration.cuteafd.nemochonk_gdp", "compile_nemochonk_gdp_commit_aot"),
    "wide_residual_write": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_wide_residual_write_aot",
    ),
    "wide_residual_read_norm": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_wide_residual_read_norm_aot",
    ),
    "wide_residual_write_read_norm": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_wide_residual_write_read_norm_aot",
    ),
    "add_rmsnorm": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_add_rmsnorm_aot",
    ),
    "layernorm_bf16": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_layernorm_bf16_aot",
    ),
    "index_q_quant": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_index_q_quant_aot",
    ),
    "index_k_write": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_index_k_write_aot",
    ),
    "index_topk": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_index_topk_aot",
    ),
    "kv_cache_write": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_kv_cache_write_aot",
    ),
    "sparse_mqa": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_sparse_mqa_aot",
    ),
    "router": (
        "b12x.integration.cuteafd.nemochonk_router",
        "compile_nemochonk_router_aot",
    ),
    "rmsnorm": (
        "b12x.integration.cuteafd.nemochonk_router",
        "compile_nemochonk_latent_rmsnorm_aot",
    ),
    "expert_input_quant": (
        "b12x.integration.cuteafd.nemochonk_router",
        "compile_nemochonk_expert_input_quant_aot",
    ),
    "clamped_relu2": (
        "b12x.integration.cuteafd.nemochonk_attn",
        "compile_nemochonk_clamped_relu2_aot",
    ),
    "bf16_projection": (
        "b12x.integration.cuteafd.native_projection",
        "compile_bf16_projection_aot",
    ),
    "bf16_pair": (
        "b12x.integration.cuteafd.native_projection",
        "compile_bf16_joined_projection_aot",
    ),
    "dense_mxfp8": (
        "b12x.integration.cuteafd.dense_mxfp8",
        "compile_dense_mxfp8_aot",
    ),
    "dense_mxfp8_quant": (
        "b12x.integration.cuteafd.dense_mxfp8",
        "compile_dense_mxfp8_quant_aot",
    ),
    "f32_narrow_pack": (
        "b12x.integration.cuteafd.native_dense",
        "compile_f32_narrow_pack_aot",
    ),
}


# The pinned fork exposes plain K1 through separate builders. Its public
# BF16/FP8 entry points deliberately reject all integer formats.
K1_BUILDERS = {
    "kv_cache_write": ("b12x.integration.cuteafd._nemochonk_k1", "_compile_rows"),
    "sparse_mqa": ("b12x.integration.cuteafd.nemochonk_attn", "_compile_sparse_mqa"),
}


def _builder_symbol(desc: ProgramDescriptor) -> tuple[str, str]:
    if desc.op in BMS_WRITERS:
        return BMS_WRITER_MODULE, BMS_WRITERS[desc.op]
    builders = K1_BUILDERS if desc.params.get("kv_format") in K1_FORMATS + BMS_FORMATS else OP_BUILDER_SYMBOLS
    if desc.op not in builders:
        raise ValueError(f"unrecognized NemoChonk op {desc.op!r} for {desc.name!r}")
    return builders[desc.op]


def required_builder_symbols(
    plan: Sequence[ProgramDescriptor] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return sorted unique ``(module, attr)`` builder symbols required by ``plan`` (or all export modes)."""
    symbols: set[tuple[str, str]] = set()
    if plan is None:
        symbols.update(OP_BUILDER_SYMBOLS.values())
        symbols.update(K1_BUILDERS.values())
        symbols.update((BMS_WRITER_MODULE, name) for name in BMS_WRITERS.values())
        symbols.add(("b12x.integration.cuteafd", "NemoChonkGeometry"))
    else:
        for desc in plan:
            symbols.add(_builder_symbol(desc))
            if desc.op in GDP_OPS:
                symbols.add(("b12x.integration.cuteafd", "NemoChonkGeometry"))
    return tuple(sorted(symbols))


def missing_nemochonk_builders(plan: Sequence[ProgramDescriptor] | None = None) -> list[str]:
    """Return sorted ``module.attr`` strings missing or non-callable for ``plan`` (or all export modes)."""
    missing: list[str] = []
    cached_mods: dict[str, Any] = {}
    for mod_name, attr_name in required_builder_symbols(plan):
        if mod_name not in cached_mods:
            try:
                cached_mods[mod_name] = importlib.import_module(mod_name)
            except ImportError:
                cached_mods[mod_name] = None
        mod = cached_mods[mod_name]
        if mod is None or not callable(getattr(mod, attr_name, None)):
            missing.append(f"{mod_name}.{attr_name}")
    return missing


def supports_nemochonk_kernels(plan: Sequence[ProgramDescriptor] | None = None) -> bool:
    """Return True when the importable SparkInfer tree ships every builder required by ``plan``."""
    return not missing_nemochonk_builders(plan)


def require_nemochonk_kernels(plan: Sequence[ProgramDescriptor] | None = None) -> None:
    """Fail closed before writing any artifacts if any required SparkInfer builder is missing."""
    missing = missing_nemochonk_builders(plan)
    if missing:
        raise RuntimeError(
            "NemoChonk AOT export preflight failed; missing SparkInfer builder(s): "
            f"{', '.join(missing)} (#972); "
            "pass CUTEAFD_SPARKINFER_SOURCE_DIR + CUTEAFD_SPARKINFER_LOCK_FILE or bump the SparkInfer pin"
        )


def _resolve_builder(desc: ProgramDescriptor):
    mod_name, attr_name = _builder_symbol(desc)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name, None)
    if not callable(fn):
        raise RuntimeError(f"missing SparkInfer builder {mod_name}.{attr_name}")
    return fn


def _torch_dtype(name: str):
    import torch

    table = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    if name not in table:
        raise ValueError(f"unsupported dtype token {name!r}")
    return table[name]


def _make_gdp_geometry(params: dict[str, Any]):
    from b12x.integration.cuteafd import NemoChonkGeometry

    variant = params["variant"]
    heads = int(params["heads"])
    return NemoChonkGeometry(
        name=f"nemochonk_{variant}_h{heads}",
        hidden=int(params["hidden"]),
        gdp_heads=heads,
        decay_lower_bound=params["decay_lower_bound"],
    )


def factory_for_descriptor(desc: ProgramDescriptor) -> partial:
    """Bind one :class:`ProgramDescriptor` to its exact SparkInfer ``compile_*_aot`` partial."""
    op = desc.op
    p = desc.params
    live = bool(p.get("live_rows", False))

    builder = _resolve_builder(desc)

    if op in BMS_WRITERS:
        return partial(builder, kv_heads=MQA_KV_HEADS, head_dim=MQA_HEAD_DIM, kv_format=p["kv_format"])

    if op == "gdp_core":
        g = _make_gdp_geometry(p)
        kw: dict[str, Any] = {
            "max_rows": int(p["max_rows"]),
            "decode": bool(p["decode"]),
            "live_rows": live,
        }
        if p["decode"]:
            kw["replay_rows"] = int(p["replay_rows"])
        return partial(builder, g, **kw)

    if op == "gdp_full":
        g = _make_gdp_geometry(p)
        kw = {
            "max_rows": int(p["max_rows"]),
            "decode": bool(p["decode"]),
            "live_rows": live,
        }
        if p["decode"]:
            kw["replay_rows"] = int(p["replay_rows"])
        return partial(builder, g, **kw)

    if op == "gdp_commit":
        g = _make_gdp_geometry(p)
        return partial(builder, g, replay_rows=int(p["replay_rows"]))

    if op == "wide_residual_write":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            streams=int(p["streams"]),
            has_extra_update=bool(p["has_extra_update"]),
            logit_dtype=_torch_dtype("bfloat16"),
            live_rows=live,
        )

    if op == "wide_residual_read_norm":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            streams=int(p["streams"]),
            dual_read=bool(p["dual_read"]),
            quantize=bool(p["quantize"]),
            store_normed=bool(p["store_normed"]),
            store_scale_rows=bool(p["store_scale_rows"]),
            store_scale_mma=bool(p["store_scale_mma"]),
            logit_dtype=_torch_dtype("bfloat16"),
            live_rows=live,
        )

    if op == "wide_residual_write_read_norm":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            streams=int(p["streams"]),
            has_extra_update=bool(p["has_extra_update"]),
            dual_read=bool(p["dual_read"]),
            quantize=bool(p["quantize"]),
            store_normed=bool(p["store_normed"]),
            store_scale_rows=bool(p["store_scale_rows"]),
            store_scale_mma=bool(p["store_scale_mma"]),
            logit_dtype=_torch_dtype("bfloat16"),
            live_rows=live,
        )

    if op == "add_rmsnorm":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            has_extra_delta=bool(p["has_extra_delta"]),
            live_rows=live,
        )

    if op == "layernorm_bf16":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            live_rows=live,
        )

    if op == "index_q_quant":
        return partial(
            builder,
            num_heads=int(p["num_heads"]),
            weights_dtype=_torch_dtype(str(p["weights_dtype"])),
            live_rows=live,
        )

    if op == "index_k_write":
        return partial(
            builder,
            page_size=int(p["page_size"]),
            slot_dtype=_torch_dtype(str(p["slot_dtype"])),
            live_rows=live,
        )

    if op == "index_topk":
        return partial(
            builder,
            num_heads=int(p["num_heads"]),
            max_rows=int(p["max_rows"]),
            max_pages=int(p["max_pages"]),
            mode=str(p["mode"]),
            topk=int(p["topk"]),
            output_index_space=str(p["output_index_space"]),
            live_rows=live,
        )

    if op == "kv_cache_write":
        if p["kv_format"] in K1_FORMATS:
            return partial(
                _compile_plain_k1_write, builder, kv_format=p["kv_format"],
                slot_dtype=p["slot_dtype"], live_rows=live,
            )
        return partial(
            builder,
            kv_format=str(p["kv_format"]),
            page_size=int(p["page_size"]),
            slot_dtype=_torch_dtype(str(p["slot_dtype"])),
            live_rows=live,
        )

    if op == "sparse_mqa":
        return partial(
            builder,
            num_q_heads=int(p["num_q_heads"]),
            max_rows=int(p["max_rows"]),
            kv_format=str(p["kv_format"]),
            mode=str(p["mode"]),
            selection_mode=str(p["selection_mode"]),
            page_size=int(p["page_size"]),
            topk=int(p["topk"]),
            num_splits=int(p["num_splits"]),
            live_rows=live,
        )

    if op == "router":
        return partial(
            builder,
            experts=int(p["experts"]),
            topk=int(p["topk"]),
            routed_scale=float(p["routed_scale"]),
            bias_space=str(p["bias_space"]),
            max_rows=int(p["max_rows"]),
            live_rows=live,
        )

    if op == "rmsnorm":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            live_rows=live,
        )

    if op == "expert_input_quant":
        return partial(
            builder,
            hidden=int(p["hidden"]),
            amax_floor=float(p["amax_floor"]),
            live_rows=live,
        )

    if op == "clamped_relu2":
        return partial(
            builder,
            width=int(p["width"]),
            clamp_scale=float(p["clamp_scale"]),
            round_before_relu=bool(p["round_before_relu"]),
            live_rows=live,
        )

    if op == "bf16_projection":
        return partial(
            builder,
            input_features=int(p["input_features"]),
            output_features=int(p["output_features"]),
            output=str(p["output"]),
            live_rows=live,
        )

    if op == "bf16_pair":
        return partial(
            builder,
            input_features=int(p["input_features"]),
            output_features=tuple(p["output_features"]),
            outputs=tuple(p["outputs"]),
            reduction=str(p["reduction"]),
        )

    if op == "dense_mxfp8":
        return partial(
            builder,
            input_features=int(p["input_features"]),
            output_features=int(p["output_features"]),
            encoding=str(p["encoding"]),
            sharded_side=int(p["sharded_side"]),
            input_dtype=str(p["input_dtype"]),
            rotation_count=int(p["rotation_count"]),
            max_rows=int(p["max_rows"]),
            decode=p["decode"],
            live_rows=live,
        )

    if op == "dense_mxfp8_quant":
        return partial(
            builder,
            input_features=int(p["input_features"]),
            input_dtype=str(p["input_dtype"]),
            rotation_count=int(p["rotation_count"]),
            max_rows=int(p["max_rows"]),
            live_rows=live,
        )

    if op == "f32_narrow_pack":
        return partial(
            builder,
            width=int(p["width"]),
            pitch=int(p["pitch"]),
            live_rows=live,
        )

    raise ValueError(f"unrecognized NemoChonk op {op!r} for {desc.name!r}")


def _compile_serving_decode_topk(*, expected_heads: int, **kwargs):
    from b12x.integration.cuteafd.nemochonk_attn import compile_nemochonk_index_topk_aot

    heads = kwargs["num_heads"]
    if heads != expected_heads:
        raise ValueError(f"NemoChonk indexer requires {expected_heads} heads, got {heads}")
    program = compile_nemochonk_index_topk_aot(**kwargs)
    g = program.geometry
    # SparkInfer uses "paged_fused" for two different algorithms. NemoChonk uses
    # _narrow_fused.py (rank64 ties, last CTA merges, no grid barrier). Only
    # identify that specific ABI here; the shared guards reject generic fused.
    if (heads not in (4, 8) or program.name != f"nemochonk_index_topk_decode_h{heads}_logical"
            or g.get("route") != "paged_fused" or g.get("mode") != "decode"
            or g.get("num_heads") != heads or g.get("topk") != INDEX_TOPK
            or g.get("output_index_space") != "logical"
            or g.get("max_rows") not in SUPPORTED_DECODE_ROWS
            or g.get("deterministic") is not True or g.get("runtime_sm_count") is not False
            or g.get("supertile_tokens") != 0 or "minimum_sms" in g):
        raise ValueError(f"unexpected NemoChonk narrow indexer geometry: {g}")
    return replace(program, geometry={**g, "route": "narrow_fused"})


def serving_programs(geometries: Sequence[str]):
    selected = normalize_geometries(geometries)
    # A mixed Nano/Flash table carries both head counts. Bind each factory to
    # the geometry behind its exact symbol, including the TP2-only Flash case.
    heads_by_suffix = {
        index_topk_suffix(spec.index_heads, "decode", cap): spec.index_heads
        for spec in (GEOMETRY_SPECS[name] for name in selected)
        for cap in SUPPORTED_DECODE_ROWS
    }
    # Target and native MTP share each writer and sparse reader. The union
    # exporter adds live twins once, after merging the selected geometries.
    plan = plan_programs(geometries=selected, include_live=False)
    by_name = {desc.name: desc for desc in plan}
    for name in selected:
        _add_mqa_programs(
            by_name, GEOMETRY_SPECS[name], SERVING_K1_FORMATS, SUPPORTED_DECODE_ROWS,
            PREFILL_ROWS, include_live=False, include_dense_mqa=False,
        )
    for name in sorted(by_name):
        desc = by_name[name]
        suffix, op, params = desc.suffix, desc.op, dict(desc.params)
        factory = factory_for_descriptor(desc)
        if op == "index_topk" and params["mode"] == "decode":
            if suffix not in heads_by_suffix or params["num_heads"] != heads_by_suffix[suffix]:
                raise ValueError(f"unexpected NemoChonk indexer {suffix} for {selected}")
            factory = partial(_compile_serving_decode_topk, expected_heads=heads_by_suffix[suffix], **factory.keywords)
        yield desc.family, suffix, op, params, factory


def programs(
    *,
    geometries: Iterable[str] | str = ("nano",),
    kv_formats: Iterable[str] | str = SUPPORTED_KV_FORMATS,
    core_view: str = "original",
    decode_rows: Iterable[int] | str = SUPPORTED_DECODE_ROWS,
    prefill_rows: int = PREFILL_ROWS,
    max_context: int = DEFAULT_MAX_CONTEXT,
    include_live: bool = True,
    include_projections: bool = True,
    include_gdp_full: bool = False,
    include_dense_mqa: bool = False,
) -> list[tuple[str, str, str, dict[str, Any], partial]]:
    """Build deterministic ``(family, suffix, op, params, factory)`` worklist entries."""
    plan = plan_programs(
        geometries=geometries,
        kv_formats=kv_formats,
        core_view=core_view,
        decode_rows=decode_rows,
        prefill_rows=prefill_rows,
        max_context=max_context,
        include_live=include_live,
        include_projections=include_projections,
        include_gdp_full=include_gdp_full,
        include_dense_mqa=include_dense_mqa,
    )
    return [
        (desc.family, desc.suffix, desc.op, dict(desc.params), factory_for_descriptor(desc))
        for desc in plan
    ]


def manifest_family_metadata(
    *,
    geometry: str,
    kv_formats: Sequence[str],
    core_views: Sequence[str],
    decode_rows: Sequence[int],
    prefill_rows: int,
    max_context: int,
) -> dict[str, Any]:
    """Deterministic manifest ``families`` block for one NemoChonk geometry."""
    spec = GEOMETRY_SPECS[canonical_geometry(geometry)]
    return {
        "family": FAMILY,
        "geometry": spec.name,
        "variant": spec.variant,
        "tp": spec.tp,
        "hidden": spec.hidden,
        "wide_streams": WIDE_STREAMS,
        "gdp_heads": spec.gdp_heads,
        "gdp_k_dim": GDP_K_DIM,
        "gdp_v_dim": GDP_V_DIM,
        "gdp_householder": GDP_HOUSEHOLDER,
        "gdp_conv_kernel": GDP_CONV_KERNEL,
        "gdp_decay_lower_bound": spec.decay_lower_bound,
        "dsa_q_heads": list(spec.dsa_q_heads),
        "dsa_kv_heads": MQA_KV_HEADS,
        "head_dim": MQA_HEAD_DIM,
        "index_heads": spec.index_heads,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": INDEX_TOPK,
        "latent_dim": spec.latent_dim,
        "dense_inter": spec.dense_inter,
        "shared_inter": spec.shared_inter,
        "num_experts": NUM_EXPERTS,
        "expert_topk": EXPERT_TOPK,
        "routed_scale": spec.routed_scale,
        "router_bias_space": spec.router_bias_space,
        "vocab_size": VOCAB_SIZE,
        "clamp_scale": CLAMP_SCALE,
        "mtp_shortcut_moe": spec.mtp_shortcut_moe,
        "supports_mxfp8_core": spec.supports_mxfp8_core,
        "core_views": list(core_views),
        "kv_formats": list(kv_formats),
        "decode_rows": list(decode_rows),
        "prefill_rows": prefill_rows,
        "max_context": max_context,
        "page_size": PAGE_SIZE,
    }


def dry_run_manifest(
    plan: Sequence[ProgramDescriptor],
    *,
    geometries: Sequence[str],
    kv_formats: Sequence[str],
    core_view: str,
    decode_rows: Sequence[int],
    prefill_rows: int,
    max_context: int,
    capability: int,
) -> dict[str, Any]:
    """Deterministic pure-Python dry-run manifest (no compiled objects or CUDA required)."""
    return {
        "abi_version": 1,
        "schema": 1,
        "dry_run": True,
        "capability": [capability // 10, capability % 10],
        "capacities": {
            "decode_rows": max(decode_rows),
            "prefill_rows": prefill_rows,
            "max_context": max_context,
        },
        "families": {
            g: manifest_family_metadata(
                geometry=g,
                kv_formats=kv_formats,
                core_views=resolve_core_views(g, core_view),
                decode_rows=decode_rows,
                prefill_rows=prefill_rows,
                max_context=max_context,
            )
            for g in geometries
        },
        "program_count": len(plan),
        "programs": [
            {
                "name": d.name,
                "family": d.family,
                "op": d.op,
                "params": dict(d.params),
                "capacity_rows": d.max_rows,
                "live_rows": d.live_rows,
            }
            for d in plan
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        default=None,
        help="comma-separated geometries from {nano,nano2,flash,flash2} or 'all' (default: nano)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="export all four NemoChonk geometries (nano, nano2, flash, flash2)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--k1-only", action="store_true",
        help="export only the i8, i8:i4 and i4 DSA writers and sparse readers (i4 is offline only)",
    )
    selection.add_argument(
        "--bms-only", action="store_true",
        help="export offline target BMS writers and sparse readers (64-row decode, no serving support)",
    )
    selection.add_argument(
        "--bms-writers-only", action="store_true",
        help="export only the target i4m and i8:i4m open and seal writers (no reader or serving support)",
    )
    selection.add_argument(
        "--kv-format",
        default="all",
        help="KV cache formats: bf16, fp8, all, or comma-separated (default: all)",
    )
    parser.add_argument(
        "--core-view",
        default="original",
        help="Ask #301 core view: original (default BF16), fp8-compact (Nano-only), or all",
    )
    parser.add_argument(
        "--decode-rows",
        default="64,128",
        help="comma-separated decode/verify capacities from {64, 128} (default: 64,128)",
    )
    parser.add_argument("--prefill-rows", type=int, default=PREFILL_ROWS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--capability", type=int, choices=(120, 121), default=120)
    parser.add_argument("--no-live", action="store_true", help="omit zero-waste *_live decode twins")
    parser.add_argument(
        "--no-projections",
        action="store_true",
        help="omit BF16/MXFP8 core projection & f32_narrow_pack programs",
    )
    parser.add_argument(
        "--include-gdp-full",
        action="store_true",
        help="also export fused full-layer GDP programs (compile_nemochonk_gdp_aot)",
    )
    parser.add_argument(
        "--include-dense-mqa",
        action="store_true",
        help="also export selection_mode='dense' MQA programs alongside sparse MQA",
    )
    parser.add_argument("--only", help="comma-separated full program names to select")
    parser.add_argument("--output-dir", type=Path, help="output directory for compiled .o/.h/manifest")
    parser.add_argument("--list", action="store_true", help="print sorted program names and exit")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="emit deterministic plan manifest without compiling CUDA objects",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="optional path to write JSON manifest (works with --dry-run or full export)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.all and args.geometry is not None:
        raise SystemExit("pass either --all or --geometry, not both")

    try:
        geoms = SUPPORTED_GEOMETRIES if args.all else normalize_geometries(args.geometry or "nano")
        kv_formats = normalize_kv_formats(args.kv_format)
        decode_caps = validate_export_capacities(
            decode_rows=normalize_decode_rows(args.decode_rows),
            prefill_rows=args.prefill_rows,
            max_context=args.max_context,
        )
        plan = plan_programs(
            geometries=geoms,
            kv_formats=kv_formats,
            core_view=args.core_view,
            decode_rows=decode_caps,
            prefill_rows=args.prefill_rows,
            max_context=args.max_context,
            include_live=not args.no_live,
            include_projections=not args.no_projections,
            include_gdp_full=args.include_gdp_full,
            include_dense_mqa=args.include_dense_mqa,
            k1_only=args.k1_only,
            bms_writers_only=args.bms_writers_only,
            bms_only=args.bms_only,
        )
        if args.k1_only:
            kv_formats = K1_FORMATS
        elif args.bms_writers_only or args.bms_only:
            kv_formats = BMS_FORMATS
            decode_caps = (DECODE_ROWS,)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.only:
        only_set = {tok.strip() for tok in args.only.split(",") if tok.strip()}
        known = {d.name for d in plan}
        unknown = sorted(only_set - known)
        if unknown:
            raise SystemExit(f"unknown NemoChonk program(s): {', '.join(unknown)}")
        plan = [d for d in plan if d.name in only_set]

    if args.list:
        for desc in plan:
            print(desc.name)
        if args.manifest is not None:
            payload = dry_run_manifest(
                plan,
                geometries=geoms,
                kv_formats=kv_formats,
                core_view=args.core_view,
                decode_rows=decode_caps,
                prefill_rows=args.prefill_rows,
                max_context=args.max_context,
                capability=args.capability,
            )
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(payload, indent=2) + "\n")
        return

    if args.dry_run:
        payload = dry_run_manifest(
            plan,
            geometries=geoms,
            kv_formats=kv_formats,
            core_view=args.core_view,
            decode_rows=decode_caps,
            prefill_rows=args.prefill_rows,
            max_context=args.max_context,
            capability=args.capability,
        )
        rendered = json.dumps(payload, indent=2) + "\n"
        if args.manifest is not None:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(rendered)
        else:
            sys.stdout.write(rendered)
        return

    if args.output_dir is None:
        raise SystemExit("--output-dir is required unless --list or --dry-run is specified")

    pinned = _bootstrap_pinned_sparkinfer()
    require_nemochonk_kernels(plan)

    from b12x._lib.aot_target import describe_target
    import torch
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    describe_target(args.capability)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    includes: list[str] = []
    c_entries: list[str] = []
    records: list[dict[str, Any]] = []
    scalar_map = {"int32": "i", "int64": "l", "float32": "f"}

    for desc in plan:
        name = desc.name
        capacity = desc.max_rows
        factory = factory_for_descriptor(desc)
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
            "family": desc.family,
            "op": desc.op,
            "params": dict(desc.params),
            "geometry": dict(prog.geometry),
            "pointers": [dict(zip(("name", "dtype", "shape", "role"), ptr)) for ptr in abi["pointers"]],
            "scalars": [dict(zip(("name", "type"), sc)) for sc in abi["scalars"]],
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
        "capacities": {
            "decode_rows": max(decode_caps),
            "prefill_rows": args.prefill_rows,
            "max_context": args.max_context,
        },
        "families": {
            g: manifest_family_metadata(
                geometry=g,
                kv_formats=kv_formats,
                core_views=resolve_core_views(g, args.core_view),
                decode_rows=decode_caps,
                prefill_rows=args.prefill_rows,
                max_context=args.max_context,
            )
            for g in geoms
        },
        "programs": records,
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (output / "nemochonk_programs.json").write_text(manifest_text)
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(manifest_text)
    (output / "nemochonk_programs.h").write_text(
        "\n".join([
            "#pragma once",
            *includes,
            "#define CUTEAFD_NEMOCHONK_PROGRAMS " + ", ".join(c_entries),
            "",
        ])
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("offline NemoChonk AOT export initialized CUDA")


if __name__ == "__main__":
    main()
