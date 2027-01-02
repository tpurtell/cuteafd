#!/usr/bin/env python3
"""Export Muse-Glimmer-1.5-30B SM120 coordinator attention & BMS programs (#1085 Stage B).

Geometries:
- ``glimmer`` (TP1): 32 query heads, 2 KV heads, D128, window 2048, page 64.
- ``glimmer2`` (TP2): 16 query heads, 1 KV head, D128, window 2048, page 64.

Each rank exports 62 exact programs covering:
- elementwise BF16 sigmoid attention output gate (``attn_gate``);
- fused weightless D128 QK-norm (+3.87 Q scale, split-half RoPE on SWA / NoPE on
  full, forward RHT-128 on ``i4mr`` / ``i8:i4mr``) + KV writer across all 9 full
  formats and 3 SWA formats;
- full prefill (``max_splits=1``) and per-row split-K full decode
  (``max_rows=512``, ``max_splits=32``, ``split_chunk=1024``) across all 9 full formats;
- SWA prefill (``max_splits=1``), per-row split-K SWA decode (``max_splits=2``,
  ``split_chunk=1024``), and SWA circular-ring commit across all 3 SWA formats
  for ``ring_rows=2112`` (``DECODE_ROWS <= 64``), ``ring_rows=2176``
  (``DECODE_ROWS in 65..=128``), and ``ring_rows=2560`` (``DECODE_ROWS in 129..=512``);
- shared D128 BMS page sealers (``bms_seal``, ``bms_seal_from``) for ``i4m`` and
  ``i8:i4m`` (reused by rotated ``i4mr`` / ``i8:i4mr``).

Zero-waste ``*_live`` decode twins (40 per rank) live in
``python/tools/aot/live_programs/glimmer.py`` (namespace ``glimmer``).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer  # noqa: F401

GEOMETRIES = ("glimmer", "glimmer2")
FULL_KV_FORMATS = ("bf16", "fp8", "i8", "i8:i4", "i4", "i8:i4m", "i4m", "i8:i4mr", "i4mr")
SWA_KV_FORMATS = ("bf16", "fp8", "i8")
BMS_BASE_KV_FORMATS = ("i4m", "i8:i4m")

HIDDEN_SIZE = 6656
HEAD_DIM = 128
WINDOW = 2048
PAGE_ROWS = 64
ROPE_THETA = 500000.0
QK_SCALE = 3.87
RMS_NORM_EPS = 1e-5

DECODE_MAX_SPLITS = 32
DECODE_SPLIT_CHUNK = 1024
SWA_DECODE_MAX_SPLITS = (WINDOW + DECODE_SPLIT_CHUNK - 1) // DECODE_SPLIT_CHUNK
DEFAULT_DECODE_MAX_ROWS = 512
MAX_PREFILL_ROWS = 4096

# (ring_rows, decode_row_cap, stem_suffix): matches cache.rs swa_ring(2048, ring_step, 64),
# with ring_step=512 (ring_rows=2560) serving every DECODE_ROWS in 129..=512 (#1117).
RING_ROWS_SPECS = (
    (2112, 64, ""),
    (2176, 128, "_r2176"),
    (2560, 512, "_r2560"),
)


def _geometry(tp: int):
    from b12x.integration.cuteafd.muse_glimmer import MUSE_GLIMMER, MUSE_GLIMMER_TP2

    if tp == 1:
        return MUSE_GLIMMER
    if tp == 2:
        return MUSE_GLIMMER_TP2
    raise ValueError(f"Muse-Glimmer supports tp=1 or tp=2, got {tp}")


def kv_tag(kv_cache: str) -> str:
    return kv_cache.replace(":", "_")


def validate_export_capacities(*, decode_rows: int, prefill_rows: int) -> None:
    if not 1 <= int(decode_rows) <= DEFAULT_DECODE_MAX_ROWS:
        raise ValueError(
            f"Muse-Glimmer decode_rows must be in 1..={DEFAULT_DECODE_MAX_ROWS}, got {decode_rows}"
        )
    if not 1 <= int(prefill_rows) <= MAX_PREFILL_ROWS:
        raise ValueError(
            f"Muse-Glimmer prefill_rows must be in 1..={MAX_PREFILL_ROWS}, got {prefill_rows}"
        )


def family_metadata(tp: int) -> dict:
    if tp not in (1, 2):
        raise ValueError(f"Muse-Glimmer supports tp=1 or tp=2, got {tp}")
    return {
        "tp": tp,
        "heads": 32 // tp,
        "kv_heads": 2 // tp,
        "head_dim": HEAD_DIM,
        "hidden": HIDDEN_SIZE,
        "window": WINDOW,
        "ring_rows": [ring for ring, _, _ in RING_ROWS_SPECS],
        "page_rows": PAGE_ROWS,
        "rope_theta": ROPE_THETA,
        "qk_scale": QK_SCALE,
        "rms_norm_eps": RMS_NORM_EPS,
        "decode_max_rows": DEFAULT_DECODE_MAX_ROWS,
        "decode_max_splits": DECODE_MAX_SPLITS,
        "decode_split_chunk": DECODE_SPLIT_CHUNK,
        "swa_decode_max_splits": SWA_DECODE_MAX_SPLITS,
        "full_kv_formats": list(FULL_KV_FORMATS),
        "swa_kv_formats": list(SWA_KV_FORMATS),
    }


def compile_attn_gate(*, tp: int, live_rows: bool = False):
    from b12x.integration.cuteafd.muse_glimmer import compile_muse_glimmer_attn_gate_aot

    return compile_muse_glimmer_attn_gate_aot(_geometry(tp), live_rows=live_rows)


def compile_qk_norm_rope(*, tp: int, kind: str, kv_cache: str, live_rows: bool = False):
    from b12x.integration.cuteafd.muse_glimmer import compile_muse_glimmer_qk_norm_rope_aot

    return compile_muse_glimmer_qk_norm_rope_aot(
        _geometry(tp), kind=kind, kv_cache=kv_cache, live_rows=live_rows
    )


def compile_attention(
    *,
    tp: int,
    kind: str,
    route: str,
    max_rows: int,
    ring_rows: int,
    kv_cache: str,
    max_splits: int = 1,
    split_chunk: int = 0,
    live_rows: bool = False,
):
    from b12x.integration.cuteafd.muse_glimmer import compile_muse_glimmer_attention_aot

    return compile_muse_glimmer_attention_aot(
        _geometry(tp),
        kind=kind,
        route=route,
        max_rows=max_rows,
        ring_rows=ring_rows,
        kv_cache=kv_cache,
        max_splits=max_splits,
        split_chunk=split_chunk,
        live_rows=live_rows,
    )


def compile_swa_commit(*, tp: int, max_rows: int, ring_rows: int, kv_cache: str, live_rows: bool = False):
    from b12x.integration.cuteafd.muse_glimmer import compile_muse_glimmer_swa_commit_aot

    return compile_muse_glimmer_swa_commit_aot(
        _geometry(tp),
        max_rows=max_rows,
        ring_rows=ring_rows,
        kv_cache=kv_cache,
        live_rows=live_rows,
    )


def compile_bms_seal(*, tp: int, kv_format: str, from_launch_rows: bool = False):
    from b12x.integration.cuteafd.muse_glimmer import compile_muse_glimmer_bms_seal_aot

    prefix = "glimmer" if tp == 1 else "glimmer2"
    return compile_muse_glimmer_bms_seal_aot(
        _geometry(tp),
        kv_format=kv_format,
        from_launch_rows=from_launch_rows,
        prefix=prefix,
    )


def programs(tp: int, prefill_rows: int = MAX_PREFILL_ROWS) -> list[tuple[str, str, dict, partial]]:
    """Return the exact SM120 coordinator attention & BMS programs for one Muse-Glimmer TP rank."""
    if tp not in (1, 2):
        raise ValueError(f"Muse-Glimmer supports tp=1 or tp=2, got {tp}")
    validate_export_capacities(decode_rows=DEFAULT_DECODE_MAX_ROWS, prefill_rows=prefill_rows)
    out: list[tuple[str, str, dict, partial]] = []

    out.append((
        "attn_gate",
        "attn_gate",
        {"max_rows": prefill_rows},
        partial(compile_attn_gate, tp=tp),
    ))

    for kv in FULL_KV_FORMATS:
        tag = kv_tag(kv)
        out.append((
            f"qk_norm_nope_full_kv_{tag}",
            "qk_norm_nope_full",
            {"max_rows": prefill_rows, "kv_cache": kv},
            partial(compile_qk_norm_rope, tp=tp, kind="full", kv_cache=kv),
        ))
        out.append((
            f"attention_full_prefill_kv_{tag}",
            "attention_full_prefill",
            {
                "max_rows": prefill_rows,
                "kind": "full",
                "route": "prefill",
                "kv_cache": kv,
                "max_splits": 1,
                "split_chunk": 0,
            },
            partial(
                compile_attention,
                tp=tp,
                kind="full",
                route="prefill",
                max_rows=prefill_rows,
                ring_rows=RING_ROWS_SPECS[0][0],
                kv_cache=kv,
                max_splits=1,
                split_chunk=0,
            ),
        ))
        out.append((
            f"attention_full_decode_kv_{tag}",
            "attention_full_decode",
            {
                "max_rows": DEFAULT_DECODE_MAX_ROWS,
                "kind": "full",
                "route": "decode",
                "kv_cache": kv,
                "max_splits": DECODE_MAX_SPLITS,
                "split_chunk": DECODE_SPLIT_CHUNK,
            },
            partial(
                compile_attention,
                tp=tp,
                kind="full",
                route="decode",
                max_rows=DEFAULT_DECODE_MAX_ROWS,
                ring_rows=RING_ROWS_SPECS[0][0],
                kv_cache=kv,
                max_splits=DECODE_MAX_SPLITS,
                split_chunk=DECODE_SPLIT_CHUNK,
            ),
        ))

    for kv in SWA_KV_FORMATS:
        tag = kv_tag(kv)
        out.append((
            f"qk_norm_rope_swa_kv_{tag}",
            "qk_norm_rope_swa",
            {"max_rows": prefill_rows, "kv_cache": kv},
            partial(compile_qk_norm_rope, tp=tp, kind="swa", kv_cache=kv),
        ))

    for ring_rows, decode_cap, ring_suffix in RING_ROWS_SPECS:
        for kv in SWA_KV_FORMATS:
            tag = kv_tag(kv)
            out.append((
                f"attention_swa_prefill_kv_{tag}{ring_suffix}",
                "attention_swa_prefill",
                {
                    "max_rows": prefill_rows,
                    "kind": "swa",
                    "route": "prefill",
                    "ring_rows": ring_rows,
                    "kv_cache": kv,
                    "max_splits": 1,
                    "split_chunk": 0,
                },
                partial(
                    compile_attention,
                    tp=tp,
                    kind="swa",
                    route="prefill",
                    max_rows=prefill_rows,
                    ring_rows=ring_rows,
                    kv_cache=kv,
                    max_splits=1,
                    split_chunk=0,
                ),
            ))
            out.append((
                f"attention_swa_decode_kv_{tag}{ring_suffix}",
                "attention_swa_decode",
                {
                    "max_rows": decode_cap,
                    "kind": "swa",
                    "route": "decode",
                    "ring_rows": ring_rows,
                    "kv_cache": kv,
                    "max_splits": SWA_DECODE_MAX_SPLITS,
                    "split_chunk": DECODE_SPLIT_CHUNK,
                },
                partial(
                    compile_attention,
                    tp=tp,
                    kind="swa",
                    route="decode",
                    max_rows=decode_cap,
                    ring_rows=ring_rows,
                    kv_cache=kv,
                    max_splits=SWA_DECODE_MAX_SPLITS,
                    split_chunk=DECODE_SPLIT_CHUNK,
                ),
            ))
            out.append((
                f"swa_commit_kv_{tag}{ring_suffix}",
                "swa_commit",
                {"max_rows": prefill_rows, "ring_rows": ring_rows, "kv_cache": kv},
                partial(
                    compile_swa_commit,
                    tp=tp,
                    max_rows=prefill_rows,
                    ring_rows=ring_rows,
                    kv_cache=kv,
                ),
            ))

    for kv in BMS_BASE_KV_FORMATS:
        tag = kv_tag(kv)
        out.append((
            f"bms_seal_kv_{tag}",
            "bms_seal",
            {"kv_cache": kv},
            partial(compile_bms_seal, tp=tp, kv_format=kv, from_launch_rows=False),
        ))
        out.append((
            f"bms_seal_from_kv_{tag}",
            "bms_seal_from",
            {"kv_cache": kv},
            partial(compile_bms_seal, tp=tp, kv_format=kv, from_launch_rows=True),
        ))

    return out
