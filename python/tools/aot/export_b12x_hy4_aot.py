#!/usr/bin/env python3
"""Export native Hy4-flash coordinator AOT programs from the verified SparkInfer fork."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import contextlib
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer

ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG = "--allow-nondeterministic-dsa-topk"


def _is_dsa_topk_candidate(
    stem: str,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping | None = None,
    geometry: Mapping | None = None,
) -> bool:
    """Pure-Python prefilter matching ``_dsa_topk_guard.is_dsa_index_topk_program``."""
    if isinstance(geometry, Mapping):
        route = geometry.get("route")
        if isinstance(route, str) and route.strip() == "paged_fused":
            return True
    if family in ("qwen4", "qwen4moe"):
        return False
    if op in (
        "scored_index_topk",
        "index_topk_decode",
        "index_topk_prefill",
        "scored_index_topk_decode",
        "scored_index_topk_prefill",
    ):
        return True
    if op == "index_topk":
        if params is not None and ("mode" in params or "max_pages" in params):
            return True
        if isinstance(geometry, Mapping) and ("route" in geometry or "mode" in geometry or "topk" in geometry):
            return True
        return "decode" in stem or "prefill" in stem
    if stem:
        return (
            "index_topk_decode" in stem
            or "index_topk_prefill" in stem
            or "scored_index_topk" in stem
        )
    return False


def _guarded_dsa_topk_compile(compile_fn, geometry, /, **kwargs):
    """Lazy-import ``_dsa_topk_guard`` strictly on DSA top-k compilation paths."""
    import _dsa_topk_guard
    return _dsa_topk_guard.guarded_dsa_topk_compile(compile_fn, geometry, **kwargs)


def _dsa_topk_nondet_scope(enabled: bool):
    import _dsa_topk_guard
    return _dsa_topk_guard.allow_nondeterministic_dsa_topk(enabled)


def _validate_nondeterministic_dsa_topk_output_dir(
    output_dir: Path,
    *,
    only: str | None,
    shipping_files: tuple[str, ...],
    diagnostic_manifest: str,
) -> None:
    import _dsa_topk_guard
    _dsa_topk_guard.validate_nondeterministic_output_dir(
        output_dir,
        only=only,
        shipping_files=shipping_files,
        diagnostic_manifest=diagnostic_manifest,
    )


def _validate_dsa_topk_env_if_needed(
    stem: str,
    *,
    op: str | None = None,
    family: str | None = None,
    allow_nondeterministic: bool = False,
) -> None:
    if not _is_dsa_topk_candidate(stem, op=op, family=family):
        return
    import _dsa_topk_guard
    _dsa_topk_guard.validate_dsa_topk_env(
        stem, op=op, family=family, allow_nondeterministic=allow_nondeterministic,
    )


def _validate_dsa_topk_program_if_needed(
    stem: str,
    geometry: Mapping | None = None,
    *,
    op: str | None = None,
    family: str | None = None,
    allow_nondeterministic: bool = False,
) -> None:
    if not _is_dsa_topk_candidate(stem, op=op, family=family, geometry=geometry):
        return
    import _dsa_topk_guard
    _dsa_topk_guard.validate_dsa_topk_program(
        stem, geometry, op=op, family=family, allow_nondeterministic=allow_nondeterministic,
    )


def _hy4_wide_geometry(kv_cache: str, heads: int, window: int | None, dims: tuple[tuple[str, object], ...]):
    from b12x.integration.cuteafd.hy4_mla import Hy4MlaGeometry
    return Hy4MlaGeometry(heads=heads, window_size=window, kv_cache=kv_cache, **dict(dims))


def _hy4_wide_swa_decode(tp: int, r: int, dims: tuple[tuple[str, object], ...], kv_cache: str):
    from b12x.integration.cuteafd.hy4_mla import compile_hy4_mla_attention_aot
    return compile_hy4_mla_attention_aot(
        _hy4_wide_geometry(kv_cache, 64 // tp, 512, dims),
        max_rows=r, max_context=512, mode="decode", page_size=64,
    )


def _hy4_wide_sink_gate_uv(dims: tuple[tuple[str, object], ...], heads: int, window: int | None):
    return compile_hy4_mla_sink_gate_uv_m128_aot(_hy4_wide_geometry("bf16", heads, window, dims))


def _hy4_wide_index_topk(r: int, pages: int):
    from b12x.integration.cuteafd import GLM53, glm_indexer as glm_idx
    return _guarded_dsa_topk_compile(
        glm_idx.compile_glm_index_topk_aot,
        GLM53,
        stem=f"index_topk_decode_m{r}",
        max_rows=r,
        max_pages=pages,
        mode="decode",
    )


def _hy4_wide_scored_topk(r: int, pages: int):
    from b12x.integration.cuteafd import GLM53, context_split as cs
    return _guarded_dsa_topk_compile(
        cs.compile_scored_index_topk_aot,
        GLM53,
        stem=f"scored_index_topk_decode_m{r}",
        scored_logical=True,
        max_rows=r,
        max_pages=pages,
        mode="decode",
    )


GROUPS = ("ihc", "engram", "attention", "indexer", "pointwise", "projections", "draft")
HY4_GROUPS = ("ihc", "attention", "indexer", "pointwise", "projections", "draft")
ROUTER_SKINNY_MAX_ROWS = 64
WIDE_DECODE_ROWS = 128


def _live_rows_operand() -> tuple:
    """The trailing ``live_rows_ptr`` operand of a zero-waste twin (SparkInfer's own helper)."""
    from b12x.integration.cuteafd._live_rows import live_rows_operand
    return (live_rows_operand(),)


def compile_hy4_router_scores_aot(experts: int, hidden: int, *, max_skinny_rows: int = ROUTER_SKINNY_MAX_ROWS,
                                  live_rows: bool = False):
    """Export FP32 router scores: skinny GEMV (<=max_skinny_rows) + TMA projection (>max_skinny_rows).

    Uses ``RoutedBf16Projection`` with ``ROUTER_TILES_BY_ROWS[(experts, hidden)]`` when present
    (Hy4 ``(256, 6144)`` keeps tuned row-tiled skinny tiles) and generic skinny GEMV otherwise
    (Hy4-flash ``(512, 3072)``), while rows > ``max_skinny_rows`` stay on ``TmaBf16Projection``
    instead of ``_V41RouterScores`` so prefill-width router latency stays at TMA parity.

    ``live_rows=True`` is the zero-waste twin (#648): the exact operands plus a trailing
    ``live_rows_ptr`` that bounds the rows computed and stored; ``rows`` (the bucket) still
    picks the route and tiles.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass import Int32
    from b12x.gemm.bf16_gemv._skinny import ROUTER_TILES_BY_ROWS, RoutedBf16Projection
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    cap = int(max_skinny_rows)
    skinny_tiles = ROUTER_TILES_BY_ROWS.get((experts, hidden), ())
    proj = RoutedBf16Projection(
        experts,
        hidden,
        out_dtype=cutlass.Float32,
        max_skinny_rows=cap,
        skinny_tiles_by_rows=skinny_tiles,
    )

    if live_rows:
        def _call(self, x, w, logits, live_rows_ptr, rows, stream):
            self.proj(x, w, logits, rows, stream, live_rows_ptr=live_rows_ptr)

        _call.__annotations__ = {
            "x": cute.Pointer,
            "w": cute.Pointer,
            "logits": cute.Pointer,
            "live_rows_ptr": cute.Pointer,
            "rows": Int32,
            "stream": cuda.CUstream,
        }
    else:
        def _call(self, x, w, logits, rows, stream):
            self.proj(x, w, logits, rows, stream)

        _call.__annotations__ = {
            "x": cute.Pointer,
            "w": cute.Pointer,
            "logits": cute.Pointer,
            "rows": Int32,
            "stream": cuda.CUstream,
        }
    _call.__name__ = "__call__"

    class _Hy4RouterScores:
        def __init__(self, inner):
            self.proj = inner

        __call__ = cute.jit(_call)

    launch = _Hy4RouterScores(proj)
    return compile_program(
        launch,
        name="hy4_router_scores" if cap == ROUTER_SKINNY_MAX_ROWS else f"hy4_router_scores_m{cap}",
        operands=(
            Operand("x", torch.bfloat16, f"[rows,{hidden}]"),
            Operand("w", torch.bfloat16, f"[{experts},{hidden}]", note="mlp.gate.weight"),
            Operand("logits", torch.float32, f"[rows,{experts}]", "out"),
        ) + (_live_rows_operand() if live_rows else ()),
        scalars=(Scalar("rows"),),
        key=(experts, hidden, cap, proj.key()) + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": hidden,
            "experts": experts,
            "skinny_max_rows": cap,
            "exact_row_cap": proj.exact_row_cap,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=__doc__,
    )


def compile_hy4_mla_sink_gate_uv_m128_aot(g):
    """Export Hy4/Hy4-flash sink+gate+UV decode program bitwise invariant across rows 1..=128.

    Reuses ``_Hy4SinkGateUvCoalescedMma`` (2-way K-split m16n8k16 MMA) in 64-row chunks so
    rows 1..=64 execute the exact same single launch as ``mla_sink_gate_uv_*`` and rows 65..=128
    stay on the identical 2-way K-split reduction instead of crossing into ``_Hy4SinkGateUvMmaFused``.
    """
    global cute, cuda, BFloat16, Float32, Int32, Int64
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.hy4_mla import _Hy4SinkGateUvCoalescedMma, _use_fast_mla

    if not _use_fast_mla(g):
        raise ValueError(f"compile_hy4_mla_sink_gate_uv_m128_aot expects fast Hy4 MLA geometry, got {g}")
    heads = int(g.heads)

    class _Hy4SinkGateUvM128:
        def __init__(self):
            self.heads = heads
            self.mma16 = _Hy4SinkGateUvCoalescedMma(heads=heads, num_m_tiles=1)
            self.mma32 = _Hy4SinkGateUvCoalescedMma(heads=heads, num_m_tiles=2)
            self.mma64 = _Hy4SinkGateUvCoalescedMma(heads=heads, num_m_tiles=4)

        @cute.jit
        def __call__(
            self,
            attn: cute.Pointer,
            w_uv: cute.Pointer,
            gate: cute.Pointer,
            lse: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            rows: Int32,
            stream: cuda.CUstream,
        ):
            offset = Int32(0)
            attn_base = Int64(attn.toint())
            gate_base = Int64(gate.toint())
            lse_base = Int64(lse.toint())
            out_base = Int64(out.toint())
            attn_stride = Int64(self.heads * 512 * 2)
            gate_stride = Int64(self.heads * 256 * 2)
            lse_stride = Int64(self.heads * 4)
            while offset < rows:
                chunk = cutlass.min(rows - offset, Int32(64))
                row_off = Int64(offset)
                attn_p = cute.make_ptr(BFloat16, attn_base + row_off * attn_stride, cute.AddressSpace.gmem, assumed_align=16)
                gate_p = cute.make_ptr(BFloat16, gate_base + row_off * gate_stride, cute.AddressSpace.gmem, assumed_align=16)
                lse_p = cute.make_ptr(Float32, lse_base + row_off * lse_stride, cute.AddressSpace.gmem, assumed_align=4)
                out_p = cute.make_ptr(BFloat16, out_base + row_off * gate_stride, cute.AddressSpace.gmem, assumed_align=16)
                if chunk <= Int32(16):
                    self.mma16._launch(attn_p, w_uv, gate_p, lse_p, sink, out_p, chunk, stream)
                elif chunk <= Int32(32):
                    self.mma32._launch(attn_p, w_uv, gate_p, lse_p, sink, out_p, chunk, stream)
                else:
                    self.mma64._launch(attn_p, w_uv, gate_p, lse_p, sink, out_p, chunk, stream)
                offset = offset + chunk

    launch = _Hy4SinkGateUvM128()
    return compile_program(
        launch,
        name=f"hy4_mla_sink_gate_uv_h{heads}_m{WIDE_DECODE_ROWS}",
        operands=(
            Operand("attn", torch.bfloat16, f"[rows,{heads},512]"),
            Operand("w_uv", torch.bfloat16, f"[{heads},256,512]"),
            Operand("gate", torch.bfloat16, f"[rows,{heads},256]"),
            Operand("lse", torch.float32, f"[rows,{heads}]", align=4),
            Operand("sink", torch.float32, f"[{heads}]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{heads},256]", "out"),
        ),
        scalars=(Scalar("rows"),),
        key=(heads, "sink_gate_uv_m128", WIDE_DECODE_ROWS),
        geometry={
            "heads": heads,
            "v_head_dim": 256,
            "kv_lora_rank": 512,
            "max_rows": WIDE_DECODE_ROWS,
            "exact_row_cap": WIDE_DECODE_ROWS,
        },
        doc=__doc__,
    )


def builders(tp: int, group: str, *, decode_rows: int = 64, max_rows: int = 4096, max_context: int = 262144):
    """Shared compiler definitions for Hy4-flash TP1 (hy4f) and TP2 (hy4f2)."""
    if tp not in (1, 2):
        raise ValueError(f"Hy4-flash supports TP1 or TP2 coordinator shards, got tp={tp}")
    dsa_heads = 32 // tp
    swa_heads = 64 // tp
    dense_inter = 13824 // tp
    shared_inter = 1536 // tp

    if group == "ihc":
        from b12x.integration.cuteafd import hy4_ihc as ihc

        return {
            "ihc_pre": lambda **options: ihc.compile_hy4_ihc_pre_aot(ihc.HY4_FLASH_IHC, **options),
            "ihc_post": lambda **options: ihc.compile_hy4_ihc_post_aot(ihc.HY4_FLASH_IHC, **options),
            "ihc_post_pre": lambda **options: ihc.compile_hy4_ihc_post_pre_aot(ihc.HY4_FLASH_IHC, **options),
            "hc_head": lambda: ihc.compile_hy4_hc_head_aot(ihc.HY4_FLASH_IHC),
        }

    if group == "engram":
        from b12x.integration.cuteafd import hy4_engram as eg

        return {
            "engram_head_norm": lambda **options: eg.compile_hy4_engram_head_norm_aot(eg.HY4_FLASH_ENGRAM, **options),
            "engram_gate_add": lambda **options: eg.compile_hy4_engram_gate_add_aot(eg.HY4_FLASH_ENGRAM, **options),
        }

    if group == "attention":
        from b12x.integration.cuteafd import hy4_mla as mla

        dsa_bf16 = mla.Hy4MlaGeometry(heads=dsa_heads, window_size=None, kv_cache="bf16")
        dsa_fp8 = mla.Hy4MlaGeometry(heads=dsa_heads, window_size=None, kv_cache="fp8")
        swa_bf16 = mla.Hy4MlaGeometry(heads=swa_heads, window_size=512, kv_cache="bf16")
        swa_fp8 = mla.Hy4MlaGeometry(heads=swa_heads, window_size=512, kv_cache="fp8")
        entries = {
            "mla_rank_norm_pack_bf16": lambda **options: mla.compile_hy4_mla_rank_norm_pack_aot(dsa_bf16, **options),
            "mla_rank_norm_pack_fp8": lambda **options: mla.compile_hy4_mla_rank_norm_pack_aot(dsa_fp8, **options),
            "mla_q_absorb_dsa": lambda **options: mla.compile_hy4_mla_q_absorb_aot(dsa_bf16, **options),
            "mla_q_absorb_swa": lambda **options: mla.compile_hy4_mla_q_absorb_aot(swa_bf16, **options),
            "mla_sink_gate_uv_dsa": lambda **options: mla.compile_hy4_mla_sink_gate_uv_aot(dsa_bf16, **options),
            "mla_sink_gate_uv_swa": lambda **options: mla.compile_hy4_mla_sink_gate_uv_aot(swa_bf16, **options),
            "mla_dsa_decode_bf16": lambda **options: mla.compile_hy4_mla_attention_aot(
                dsa_bf16, max_rows=max_rows, max_context=2048, mode="decode", page_size=1, **options
            ),
            "mla_dsa_decode_fp8": lambda **options: mla.compile_hy4_mla_attention_aot(
                dsa_fp8, max_rows=max_rows, max_context=2048, mode="decode", page_size=1, **options
            ),
            "mla_swa_decode_bf16": lambda **options: mla.compile_hy4_mla_attention_aot(
                swa_bf16, max_rows=decode_rows, max_context=512, mode="decode", page_size=64, **options
            ),
            "mla_swa_decode_fp8": lambda **options: mla.compile_hy4_mla_attention_aot(
                swa_fp8, max_rows=decode_rows, max_context=512, mode="decode", page_size=64, **options
            ),
            "mla_swa_extend_bf16": lambda: mla.compile_hy4_mla_attention_aot(
                swa_bf16, max_rows=max_rows, max_context=max_context, mode="extend", page_size=64
            ),
            "mla_swa_extend_fp8": lambda: mla.compile_hy4_mla_attention_aot(
                swa_fp8, max_rows=max_rows, max_context=max_context, mode="extend", page_size=64
            ),
        }
        if tp == 2:
            from b12x.integration.cuteafd import context_split as cs

            dsa32_bf16 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16")
            dsa32_fp8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="fp8")
            entries.update({
                "mla_dsa_partial_bf16_h0": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa32_bf16, max_rows=max_rows, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_bf16_h16": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa32_bf16, max_rows=max_rows, head_begin=16, head_count=16, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_fp8_h0": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa32_fp8, max_rows=max_rows, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_fp8_h16": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa32_fp8, max_rows=max_rows, head_begin=16, head_count=16, num_splits=16, row_chunk_size=64, **options
                ),
                "lse_combine2": lambda **options: cs.compile_lse_combine2_aot(heads=16, has_sink=True, **options),
                "mla_gate_uv_dsa": lambda **options: mla.compile_hy4_mla_gate_uv_aot(dsa_bf16, **options),
                "paged_staging_gather_kv_bf16": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=dsa32_bf16.record_bytes, page_rows=64
                ),
                "paged_staging_gather_kv_fp8": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=dsa32_fp8.record_bytes, page_rows=64
                ),
            })
        return entries

    if group == "indexer":
        from b12x.integration.cuteafd import hy4_indexer as idx

        entries = {
            "indexer_query_rope": lambda **options: idx.compile_hy4_indexer_query_rope_aot(idx.HY4_FLASH_INDEXER, **options),
            "indexer_pool_group": lambda **options: idx.compile_hy4_indexer_pool_group_aot(idx.HY4_FLASH_INDEXER, **options),
            "indexer_score_groups": lambda **options: idx.compile_hy4_indexer_score_groups_aot(idx.HY4_FLASH_INDEXER, **options),
            "indexer_topk_expand": lambda **options: idx.compile_hy4_indexer_topk_expand_aot(idx.HY4_FLASH_INDEXER, **options),
        }
        if tp == 2:
            from b12x.integration.cuteafd import context_split as cs

            entries.update({
                "indexer_scored_topk": lambda **options: idx.compile_hy4_indexer_scored_topk_aot(idx.HY4_FLASH_INDEXER, **options),
                "indexer_merge_expand_owned": lambda **options: idx.compile_hy4_indexer_merge_expand_owned_aot(idx.HY4_FLASH_INDEXER, **options),
                "paged_staging_gather_index": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=132, page_rows=16
                ),
            })
        return entries

    import torch
    from b12x.integration.cuteafd import pointwise as p

    if group == "pointwise":
        from b12x.integration.cuteafd.dsv4_ffn import compile_dsv4_expert_input_quant_aot

        return {
            "rms_norm_3072": lambda **options: p.compile_affine_norm_aot(
                width=3072, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **options
            ),
            "rms_norm_128": lambda **options: p.compile_affine_norm_aot(
                width=128, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **options
            ),
            "route_weights": lambda **options: p.compile_route_weights_aot(
                experts=512, topk=16, epsilon=1e-20, factor=3.998, **options
            ),
            "expert_input_quant": lambda **options: compile_dsv4_expert_input_quant_aot(SimpleNamespace(hidden=1536), **options),
            "post_silu_split_dense": lambda **options: p.compile_post_silu_split_aot(width=dense_inter, limit=1e30, **options),
            "post_silu_split_shared": lambda **options: p.compile_post_silu_split_aot(width=shared_inter, limit=1e30, **options),
        }

    if group == "projections":
        reduce_dtype = torch.bfloat16 if tp == 1 else torch.float32
        shapes = {
            "q_a": (3072, 1024, torch.bfloat16),
            "kv_a": (3072, 576, torch.bfloat16),
            "q_b_dsa": (1024, dsa_heads * 256, torch.bfloat16),
            "q_b_swa": (1024, swa_heads * 256, torch.bfloat16),
            "linear_gate_dsa": (3072, dsa_heads * 256, torch.bfloat16),
            "linear_gate_swa": (3072, swa_heads * 256, torch.bfloat16),
            "o_proj_dsa": (dsa_heads * 256, 3072, reduce_dtype),
            "o_proj_swa": (swa_heads * 256, 3072, reduce_dtype),
            "indexer_wq_b": (1024, 2048, torch.bfloat16),
            "indexer_wk": (3072, 128, torch.bfloat16),
            "indexer_weights": (3072, 16, torch.bfloat16),
            "engram_value": (1536, 3072, torch.bfloat16),
            "engram_key": (1536, 12288, torch.bfloat16),
            "latent_down": (3072, 1536, torch.bfloat16),
            "latent_up": (1536, 3072, torch.bfloat16),
            "dense_gate_up": (3072, dense_inter, torch.bfloat16),
            "dense_down": (dense_inter, 3072, reduce_dtype),
            "shared_gate_up": (3072, shared_inter, torch.bfloat16),
            "shared_down": (shared_inter, 3072, reduce_dtype),
        }
        entries = {
            name: (
                lambda width=width, outputs=outputs, dtype=dtype, **options: p.compile_bf16_projection_aot(
                    width=width, outputs=outputs, output_dtype=dtype, **options
                )
            )
            for name, (width, outputs, dtype) in shapes.items()
        }
        entries["router"] = lambda **options: compile_hy4_router_scores_aot(experts=512, hidden=3072, **options)
        return entries

    if group == "draft":
        from b12x.integration.cuteafd import hy4_mla as mla
        from b12x.integration.cuteafd.context_split import compile_paged_staging_gather_aot

        draft_inter = 9216 // tp
        reduce_dtype = torch.bfloat16 if tp == 1 else torch.float32
        draft = {
            "draft_silu": lambda width=draft_inter: p.compile_post_silu_split_aot(width=width, limit=1e30),
            "draft_proj_gate_up": lambda outputs=draft_inter: p.compile_bf16_projection_aot(
                width=3072, outputs=outputs, output_dtype=torch.bfloat16
            ),
            "draft_proj_down": lambda width=draft_inter, dtype=reduce_dtype: p.compile_bf16_projection_aot(
                width=width, outputs=3072, output_dtype=dtype
            ),
        }
        for kv in ("bf16", "fp8"):
            g = mla.Hy4MlaGeometry(heads=dsa_heads, kv_cache=kv)
            draft[f"draft_attention_{kv}"] = lambda g=g: mla.compile_hy4_mla_attention_aot(
                g, max_rows=6 * 64, max_context=2048 + 6, mode="decode", page_size=1
            )
            if tp == 1:
                draft[f"draft_gather_{kv}"] = lambda g=g: compile_paged_staging_gather_aot(
                    row_bytes=g.record_bytes, page_rows=1
                )
        if tp == 1:
            draft["draft_gated_residual"] = lambda: p.compile_gated_residual_bf16_aot(width=3072)
            draft["draft_correction_silu"] = lambda: p.compile_post_silu_split_aot(width=3072, limit=1e30)
            for name, width, outputs in (
                ("join", 6144, 3072),
                ("correction_down", 3072, 3072),
            ):
                draft[f"draft_proj_{name}"] = lambda width=width, outputs=outputs: p.compile_bf16_projection_aot(
                    width=width, outputs=outputs
                )
        return draft

    raise ValueError(f"unknown Hy4-flash export group: {group}")


def kv_builders(family: str, tp: int, records, *, decode_rows: int, max_rows: int, max_context: int):
    """Hy4 (``hy4``) / Hy4-flash (``hy4f``) programs over K2 integer MLA records, after every
    existing program: name -> (canonical kv_cache, compiler). ``records``: (canonical K2
    kv_cache, Rust MlaKvLayout::program_tag) pairs; stems end in the tag where the FP8 stem ends
    in ``fp8``. Per record: the rank-norm writer (shared with DFly2), DSA decode, the TP2 DSA
    context partials and record staging gather (K4), and DFly2's attention and (TP1) gather.
    Hy4-flash's SWA-512 rings are their own MLA record: the ``i8`` latent with each record's
    RoPE key (``i8`` or ``i8:i8``; SWA takes no ``i4``). Geometries are built at compile time,
    so listing needs no K2 kernels."""
    flash = family == "hy4f"
    dsa_heads = (32 if flash else 64) // tp
    dims = {} if flash else {"q_lora_rank": 2048, "norm_eps": 1e-6}
    draft_rows, draft_context = (6 * 64, 2048 + 6) if flash else (7 * 64, 2048 + 7)
    half = 16 if flash else 32

    def geometry(kv_cache, heads=dsa_heads, window=None):
        from b12x.integration.cuteafd.hy4_mla import Hy4MlaGeometry
        return Hy4MlaGeometry(heads=heads, window_size=window, kv_cache=kv_cache, **dims)

    def attention(kv_cache, *, heads=dsa_heads, window=None, **kwargs):
        from b12x.integration.cuteafd.hy4_mla import compile_hy4_mla_attention_aot
        return compile_hy4_mla_attention_aot(geometry(kv_cache, heads, window), **kwargs)

    def rank_norm_pack(kv_cache, **options):
        from b12x.integration.cuteafd.hy4_mla import compile_hy4_mla_rank_norm_pack_aot
        return compile_hy4_mla_rank_norm_pack_aot(geometry(kv_cache), **options)

    def dsa_partial(kv_cache, begin, **options):
        from b12x.integration.cuteafd.hy4_mla import compile_hy4_mla_dsa_partial_aot
        return compile_hy4_mla_dsa_partial_aot(geometry(kv_cache, heads=2 * half), max_rows=max_rows,
                                               head_begin=begin, head_count=half, num_splits=16, row_chunk_size=64, **options)

    def record_gather(kv_cache):
        from b12x.integration.cuteafd.context_split import compile_mla_paged_staging_gather_aot
        return compile_mla_paged_staging_gather_aot(kv_cache=kv_cache, rope_dim=64, page_rows=64)

    def draft_gather(kv_cache):
        from b12x.integration.cuteafd.context_split import compile_paged_staging_gather_aot
        return compile_paged_staging_gather_aot(row_bytes=geometry(kv_cache).record_bytes, page_rows=1)

    entries = {}
    for kv_cache, tag in records:
        entries[f"mla_rank_norm_pack_{tag}"] = (kv_cache, partial(rank_norm_pack, kv_cache))
        entries[f"mla_dsa_decode_{tag}"] = (kv_cache, partial(
            attention, kv_cache, max_rows=max_rows, max_context=2048, mode="decode", page_size=1))
        if tp == 2:
            for begin in (0, half):
                entries[f"mla_dsa_partial_{tag}_h{begin}"] = (kv_cache, partial(dsa_partial, kv_cache, begin))
            entries[f"paged_staging_gather_kv_{tag}"] = (kv_cache, partial(record_gather, kv_cache))
        entries[f"draft_attention_{tag}"] = (kv_cache, partial(
            attention, kv_cache, max_rows=draft_rows, max_context=draft_context, mode="decode", page_size=1))
        if tp == 1:
            entries[f"draft_gather_{tag}"] = (kv_cache, partial(draft_gather, kv_cache))
    if flash:
        for kv_cache in dict.fromkeys("i8:i8" if kv.endswith(":i8") else "i8:bf16" for kv, _ in records):
            tag = "i8_i8" if kv_cache == "i8:i8" else "i8"
            ring = dict(heads=64 // tp, window=512)
            entries[f"mla_swa_decode_{tag}"] = (kv_cache, partial(
                attention, kv_cache, **ring, max_rows=decode_rows, max_context=512, mode="decode", page_size=64))
            entries[f"mla_swa_extend_{tag}"] = (kv_cache, partial(
                attention, kv_cache, **ring, max_rows=max_rows, max_context=max_context, mode="extend", page_size=64))
    return entries


# The daemon's BMS program stems (``hy4/records.rs``, ``hy4_flash/records.rs``,
# ``hy4_bms.rs``): the pre-pass, the shared open-page writer and seals, the paged DSA reader,
# DFly2's flat K1 pack, attention and recall gather, and on two GPUs ContextSplit's partial
# readers and page gather.
BMS_STEMS = ("mla_bms_latent", "mla_bms_open_write_", "mla_bms_seal_", "mla_bms_seal_from_", "mla_dsa_decode_",
             "mla_rank_norm_pack_", "draft_attention_", "draft_gather_", "mla_dsa_partial_", "paged_staging_gather_kv_")


def bms_builders(family: str, tp: int, *, decode_rows: int, max_rows: int):
    """Opt-in BMS pages (``MLA_KV_CACHE=i4m`` / ``i4m:i8``, RFC #402, #421, #483) on the DSA layers
    of a Hy4 (``hy4`` / ``hy42``) or Hy4-flash (``hy4f`` / ``hy4f2``) launch, after every existing
    program and before the K2 records of ``kv_builders`` (exported whatever ``--mla-kv-caches``
    names): stem -> (kv_cache or None, capacity, compiler), exactly the programs the daemon loads,
    from SparkInfer's opt-in inventory. Two-GPU launches run ContextSplit, so TP2 adds its partial
    readers and page gather (its recall gather is the TP1 one). Hy4 takes no ``*_live`` twins. A
    pin without the Hy4 BMS kernels exports none of them, so a BMS launch keeps failing closed."""
    from b12x.integration.cuteafd import hy4_mla
    if tp not in (1, 2) or not hasattr(hy4_mla, "hy4_bms_program_inventory"):
        return {}
    inventory = hy4_mla.hy4_bms_program_inventory(family=family, tp=tp, include_bms=True, max_rows=max_rows,
                                                  decode_rows=decode_rows, include_live=False)
    prefix = family if tp == 1 else {"hy4": "hy42", "hy4f": "hy4f2"}[family]
    entries = {}
    for name, (capacity, build) in inventory.items():
        if not name.startswith(f"{prefix}_"):
            continue
        stem = name.removeprefix(f"{prefix}_")
        if stem.startswith(BMS_STEMS):
            kv_cache = None if stem == "mla_bms_latent" else ("i4m:i8" if "_i4m_i8" in stem else "i4m:bf16")
            entries[stem] = (kv_cache, capacity, build)
    return entries


def bms_programs(family: str, tp: int, decode_rows: int, max_rows: int):
    """``bms_builders`` as dispatcher entries."""
    return [(name, name, {"max_rows": capacity, **({"kv_cache": kv_cache} if kv_cache else {})}, build)
            for name, (kv_cache, capacity, build) in bms_builders(
                family, tp, decode_rows=decode_rows, max_rows=max_rows).items()]


def programs(tp: int, decode_rows: int, max_rows: int, max_context: int, records=()):
    """Entries for the shared Programs dispatcher in export_b12x_dsv4_aot.py (``records``: the
    K2 integer MLA records of ``kv_builders``, after every existing program)."""
    def capacity(name):
        if name.startswith("draft_"):
            return 6 * 64
        return decode_rows if "swa_decode" in name else max_rows

    return [
        (name, name, {"max_rows": capacity(name)}, build)
        for group in GROUPS
        for name, build in builders(
            tp, group, decode_rows=decode_rows, max_rows=max_rows, max_context=max_context
        ).items()
    ] + bms_programs("hy4f", tp, decode_rows, max_rows) + [
        (name, name, {"max_rows": capacity(name), "kv_cache": kv_cache}, build)
        for name, (kv_cache, build) in kv_builders(
            "hy4f", tp, records, decode_rows=decode_rows, max_rows=max_rows, max_context=max_context).items()]


def hy4_builders(tp: int, group: str, *, decode_rows: int = 64, max_rows: int = 4096, max_context: int = 1048576):
    """Shared compiler definitions for Hy4 TP1 (hy4) and TP2 (hy42)."""
    if tp not in (1, 2):
        raise ValueError(f"Hy4 supports TP1 or TP2 coordinator shards, got tp={tp}")
    dsa_heads = 64 // tp
    dense_inter = 18432 // tp
    shared_inter = 2048 // tp
    pages = (max_context + 63) // 64

    if group == "ihc":
        from b12x.integration.cuteafd import hy4_ihc as ihc

        return {
            "ihc_pre": lambda **options: ihc.compile_hy4_ihc_pre_aot(ihc.HY4_IHC, **options),
            "ihc_post": lambda **options: ihc.compile_hy4_ihc_post_aot(ihc.HY4_IHC, **options),
            "ihc_post_pre": lambda **options: ihc.compile_hy4_ihc_post_pre_aot(ihc.HY4_IHC, **options),
            "hc_head": lambda: ihc.compile_hy4_hc_head_aot(ihc.HY4_IHC),
        }

    if group == "attention":
        from b12x.integration.cuteafd import hy4_mla as mla

        dsa_bf16 = mla.Hy4MlaGeometry(
            heads=dsa_heads, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="bf16"
        )
        dsa_fp8 = mla.Hy4MlaGeometry(
            heads=dsa_heads, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="fp8"
        )
        entries = {
            "mla_rank_norm_pack_bf16": lambda **options: mla.compile_hy4_mla_rank_norm_pack_aot(dsa_bf16, **options),
            "mla_rank_norm_pack_fp8": lambda **options: mla.compile_hy4_mla_rank_norm_pack_aot(dsa_fp8, **options),
            "mla_q_absorb_dsa": lambda **options: mla.compile_hy4_mla_q_absorb_aot(dsa_bf16, **options),
            "mla_sink_gate_uv_dsa": lambda **options: mla.compile_hy4_mla_sink_gate_uv_aot(dsa_bf16, **options),
            "mla_dsa_decode_bf16": lambda **options: mla.compile_hy4_mla_attention_aot(
                dsa_bf16, max_rows=max_rows, max_context=2048, mode="decode", page_size=1, **options
            ),
            "mla_dsa_decode_fp8": lambda **options: mla.compile_hy4_mla_attention_aot(
                dsa_fp8, max_rows=max_rows, max_context=2048, mode="decode", page_size=1, **options
            ),
        }
        if tp == 2:
            from b12x.integration.cuteafd import context_split as cs

            dsa64_bf16 = mla.Hy4MlaGeometry(
                heads=64, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="bf16"
            )
            dsa64_fp8 = mla.Hy4MlaGeometry(
                heads=64, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="fp8"
            )
            entries.update({
                "mla_dsa_partial_bf16_h0": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa64_bf16, max_rows=max_rows, head_begin=0, head_count=32, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_bf16_h32": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa64_bf16, max_rows=max_rows, head_begin=32, head_count=32, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_fp8_h0": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa64_fp8, max_rows=max_rows, head_begin=0, head_count=32, num_splits=16, row_chunk_size=64, **options
                ),
                "mla_dsa_partial_fp8_h32": lambda **options: mla.compile_hy4_mla_dsa_partial_aot(
                    dsa64_fp8, max_rows=max_rows, head_begin=32, head_count=32, num_splits=16, row_chunk_size=64, **options
                ),
                "lse_combine2": lambda **options: cs.compile_lse_combine2_aot(heads=32, has_sink=True, **options),
                "mla_gate_uv_dsa": lambda **options: mla.compile_hy4_mla_gate_uv_aot(dsa_bf16, **options),
                "paged_staging_gather_kv_bf16": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=dsa64_bf16.record_bytes, page_rows=64
                ),
                "paged_staging_gather_kv_fp8": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=dsa64_fp8.record_bytes, page_rows=64
                ),
            })
        return entries

    if group == "indexer":
        from b12x.integration.cuteafd import GLM53, glm_indexer as glm_idx, hy4_indexer as idx

        entries = {
            "index_post": lambda **options: idx.compile_hy4_index_post_aot(idx.HY4_INDEXER, **options),
            "index_topk_decode": lambda **options: _guarded_dsa_topk_compile(
                glm_idx.compile_glm_index_topk_aot,
                GLM53,
                stem="index_topk_decode",
                max_rows=decode_rows,
                max_pages=pages,
                mode="decode",
                **options,
            ),
            "index_topk_prefill": lambda: _guarded_dsa_topk_compile(
                glm_idx.compile_glm_index_topk_aot,
                GLM53,
                stem="index_topk_prefill",
                max_rows=max_rows,
                max_pages=pages,
                mode="prefill",
            ),
        }
        if tp == 2:
            from b12x.integration.cuteafd import context_split as cs

            entries.update({
                "scored_index_topk_decode": lambda **options: _guarded_dsa_topk_compile(
                    cs.compile_scored_index_topk_aot,
                    GLM53,
                    stem="scored_index_topk_decode",
                    scored_logical=True,
                    max_rows=decode_rows,
                    max_pages=pages,
                    mode="decode",
                    **options,
                ),
                "scored_index_topk_prefill": lambda: _guarded_dsa_topk_compile(
                    cs.compile_scored_index_topk_aot,
                    GLM53,
                    stem="scored_index_topk_prefill",
                    scored_logical=True,
                    max_rows=max_rows,
                    max_pages=pages,
                    mode="prefill",
                ),
                "dsa_candidate_merge": lambda **options: cs.compile_dsa_candidate_merge_aot(topk=2048, unit_rows=64, **options),
                "paged_staging_gather_index": lambda: cs.compile_paged_staging_gather_aot(
                    row_bytes=128, page_rows=64, page_bytes=8448
                ),
            })
        return entries

    import torch
    from b12x.integration.cuteafd import pointwise as p

    if group == "pointwise":
        from b12x.integration.cuteafd.dsv4_ffn import compile_dsv4_expert_input_quant_aot

        return {
            "rms_norm_6144": lambda **options: p.compile_affine_norm_aot(
                width=6144, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **options
            ),
            "route_weights": lambda **options: p.compile_route_weights_aot(
                experts=256, topk=8, epsilon=1e-20, factor=2.827, **options
            ),
            "expert_input_quant": lambda **options: compile_dsv4_expert_input_quant_aot(SimpleNamespace(hidden=6144), **options),
            "post_silu_split_dense": lambda **options: p.compile_post_silu_split_aot(width=dense_inter, limit=1e30, **options),
            "post_silu_split_shared": lambda **options: p.compile_post_silu_split_aot(width=shared_inter, limit=1e30, **options),
        }

    if group == "projections":
        reduce_dtype = torch.bfloat16 if tp == 1 else torch.float32
        shapes = {
            "q_a": (6144, 2048, torch.bfloat16),
            "kv_a": (6144, 576, torch.bfloat16),
            "q_b_dsa": (2048, dsa_heads * 256, torch.bfloat16),
            "linear_gate_dsa": (6144, dsa_heads * 256, torch.bfloat16),
            "o_proj_dsa": (dsa_heads * 256, 6144, reduce_dtype),
            "indexer_wq_b": (2048, 4096, torch.bfloat16),
            "indexer_wk": (6144, 128, torch.bfloat16),
            "indexer_weights": (6144, 32, torch.bfloat16),
            "dense_gate_up": (6144, dense_inter, torch.bfloat16),
            "dense_down": (dense_inter, 6144, reduce_dtype),
            "shared_gate_up": (6144, shared_inter, torch.bfloat16),
            "shared_down": (shared_inter, 6144, reduce_dtype),
        }
        entries = {
            name: (
                lambda width=width, outputs=outputs, dtype=dtype, **options: p.compile_bf16_projection_aot(
                    width=width, outputs=outputs, output_dtype=dtype, **options
                )
            )
            for name, (width, outputs, dtype) in shapes.items()
        }
        entries["router"] = lambda **options: compile_hy4_router_scores_aot(experts=256, hidden=6144, **options)
        return entries

    if group == "draft":
        from b12x.integration.cuteafd import hy4_mla as mla
        from b12x.integration.cuteafd.context_split import compile_paged_staging_gather_aot

        draft_inter = 18432 // tp
        reduce_dtype = torch.bfloat16 if tp == 1 else torch.float32
        draft = {
            "draft_silu": lambda width=draft_inter: p.compile_post_silu_split_aot(width=width, limit=1e30),
            "draft_proj_gate_up": lambda outputs=draft_inter: p.compile_bf16_projection_aot(
                width=6144, outputs=outputs, output_dtype=torch.bfloat16
            ),
            "draft_proj_down": lambda width=draft_inter, dtype=reduce_dtype: p.compile_bf16_projection_aot(
                width=width, outputs=6144, output_dtype=dtype
            ),
        }
        for kv in ("bf16", "fp8"):
            g = mla.Hy4MlaGeometry(
                heads=dsa_heads, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache=kv
            )
            draft[f"draft_attention_{kv}"] = lambda g=g: mla.compile_hy4_mla_attention_aot(
                g, max_rows=7 * 64, max_context=2048 + 7, mode="decode", page_size=1
            )
            if tp == 1:
                draft[f"draft_gather_{kv}"] = lambda g=g: compile_paged_staging_gather_aot(
                    row_bytes=g.record_bytes, page_rows=1
                )
        if tp == 1:
            draft["draft_gated_residual"] = lambda: p.compile_gated_residual_bf16_aot(width=6144)
            draft["draft_correction_silu"] = lambda: p.compile_post_silu_split_aot(width=6144, limit=1e30)
            for name, width, outputs in (
                ("join", 12288, 6144),
                ("correction_down", 6144, 6144),
            ):
                draft[f"draft_proj_{name}"] = lambda width=width, outputs=outputs: p.compile_bf16_projection_aot(
                    width=width, outputs=outputs
                )
        return draft

    raise ValueError(f"unknown Hy4 export group: {group}")


def hy4_programs(tp: int, decode_rows: int, max_rows: int, max_context: int, records=()):
    """Entries for the shared Programs dispatcher in export_b12x_dsv4_aot.py (Hy4; ``records``
    as ``programs``)."""
    def capacity(name):
        if name.startswith("draft_"):
            return 7 * 64
        if name in ("index_topk_decode", "scored_index_topk_decode"):
            return decode_rows
        return max_rows

    return [
        (name, name, {"max_rows": capacity(name)}, build)
        for group in HY4_GROUPS
        for name, build in hy4_builders(
            tp, group, decode_rows=decode_rows, max_rows=max_rows, max_context=max_context
        ).items()
    ] + bms_programs("hy4", tp, decode_rows, max_rows) + [
        (name, name, {"max_rows": capacity(name), "kv_cache": kv_cache}, build)
        for name, (kv_cache, build) in kv_builders(
            "hy4", tp, records, decode_rows=decode_rows, max_rows=max_rows, max_context=max_context).items()]


def wide_decode_programs(family: str, tp: int, decode_rows: int, wide_rows: int, max_context: int, records=()):
    """Additive ``*_m128`` decode/verify programs for Hy4 (``hy4``) and Hy4-flash (``hy4f``).

    Appended after all existing m64 / KV entries so shipped program indices stay untouched.
    Every m128 export preserves the exact m64 decode reduction order across rows 1..=128.
    """
    if wide_rows <= decode_rows:
        return []
    r = int(wide_rows)
    if r != WIDE_DECODE_ROWS:
        raise ValueError(f"Hy4 wide decode expects {WIDE_DECODE_ROWS} rows, got {r}")
    if family not in ("hy4f", "hy4") or tp not in (1, 2):
        raise ValueError(f"unsupported Hy4 wide decode target family={family!r} tp={tp}")

    flash = family == "hy4f"
    dsa_heads = (32 if flash else 64) // tp
    dims = () if flash else (("q_lora_rank", 2048), ("norm_eps", 1e-6))
    pages = (max_context + 63) // 64

    experts, hidden = (512, 3072) if flash else (256, 6144)
    out = [
        (f"router_m{r}", "router", {"max_rows": r, "skinny_max_rows": r},
         partial(compile_hy4_router_scores_aot, experts=experts, hidden=hidden, max_skinny_rows=r)),
        (f"mla_sink_gate_uv_dsa_m{r}", "mla_sink_gate_uv_dsa", {"max_rows": r},
         partial(_hy4_wide_sink_gate_uv, dims, dsa_heads, None)),
    ]
    if flash:
        out.append((f"mla_sink_gate_uv_swa_m{r}", "mla_sink_gate_uv_swa", {"max_rows": r},
                    partial(_hy4_wide_sink_gate_uv, dims, 64 // tp, 512)))
        for kv_cache, tag in (("bf16", "bf16"), ("fp8", "fp8")):
            out.append((f"mla_swa_decode_{tag}_m{r}", f"mla_swa_decode_{tag}", {"max_rows": r},
                        partial(_hy4_wide_swa_decode, tp, r, dims, kv_cache)))
        for kv_cache in dict.fromkeys("i8:i8" if kv.endswith(":i8") else "i8:bf16" for kv, _ in records):
            tag = "i8_i8" if kv_cache == "i8:i8" else "i8"
            out.append((f"mla_swa_decode_{tag}_m{r}", f"mla_swa_decode_{tag}",
                        {"max_rows": r, "kv_cache": kv_cache},
                        partial(_hy4_wide_swa_decode, tp, r, dims, kv_cache)))
    else:
        out.append((f"index_topk_decode_m{r}", "index_topk_decode", {"max_rows": r},
                    partial(_hy4_wide_index_topk, r, pages)))
        if tp == 2:
            out.append((f"scored_index_topk_decode_m{r}", "scored_index_topk_decode", {"max_rows": r},
                        partial(_hy4_wide_scored_topk, r, pages)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--family", choices=("hy4f", "hy4"), default="hy4f")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--group", choices=GROUPS, default="ihc")
    parser.add_argument("--decode-rows", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=4096)
    parser.add_argument("--max-context", type=int, default=262144)
    parser.add_argument("--only", help="comma-separated program names within --group (diagnostics)")
    parser.add_argument(
        ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG,
        action="store_true",
        help="allow non-deterministic arrival-order DSA index_topk / paged_fused exports for non-shipping --only diagnostic A/B runs (#564)",
    )
    args = parser.parse_args()

    destination = args.output_dir
    tag = args.family if args.tp == 1 else f"{args.family}2"
    allow_nondet = bool(args.allow_nondeterministic_dsa_topk)
    diagnostic_manifest_name = f"{tag}_{args.group}.nondeterministic-diagnostic.json"
    if allow_nondet:
        shipping_files = (
            "PROGRAMS.json",
            "dsv4_programs.json",
            "dsv4_programs.h",
            *(
                f"{family_tag}_{grp}.json"
                for family_tag in ("hy4", "hy42", "hy4f", "hy4f2")
                for grp in GROUPS
            ),
        )
        _validate_nondeterministic_dsa_topk_output_dir(
            destination,
            only=args.only,
            shipping_files=shipping_files,
            diagnostic_manifest=diagnostic_manifest_name,
        )
    selected = None
    if args.only is not None:
        selected = {item.strip() for item in args.only.split(",") if item.strip()}
        if not selected:
            raise SystemExit("no programs selected")

    from b12x._lib.aot_target import describe_target
    import torch

    describe_target("sm120")
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / (diagnostic_manifest_name if allow_nondet else f"{tag}_{args.group}.json")
    manifest.unlink(missing_ok=True)
    records = []
    builder_fn = hy4_builders if args.family == "hy4" else builders
    items = builder_fn(
        args.tp, args.group, decode_rows=args.decode_rows, max_rows=args.max_rows, max_context=args.max_context
    )
    needs_dsa_scope = allow_nondet or any(
        _is_dsa_topk_candidate(f"{tag}_{name}", op=name, family=tag)
        for name in items
        if selected is None or name in selected or f"{tag}_{name}" in selected
    )
    nondet_ctx = _dsa_topk_nondet_scope(allow_nondet) if needs_dsa_scope else contextlib.nullcontext()
    with nondet_ctx:
        for name, build in items.items():
            label = f"{tag}_{name}"
            if selected is not None and name not in selected and label not in selected:
                continue
            _validate_dsa_topk_env_if_needed(
                label,
                op=name,
                family=tag,
                allow_nondeterministic=allow_nondet,
            )
            with exportable_compilation():
                program = build()
            _validate_dsa_topk_program_if_needed(
                label,
                getattr(program, "geometry", None),
                op=name,
                family=tag,
                allow_nondeterministic=allow_nondet,
            )
            program.export_to_c(str(destination), label, "cuteafd_" + label)
            validate_exported_header(program, destination / (label + ".h"), "cuteafd_" + label)
            artifacts = {
                label + ext: hashlib.sha256((destination / (label + ext)).read_bytes()).hexdigest()
                for ext in (".o", ".h")
            }
            records.append(
                dict(
                    label=label,
                    geometry=dict(program.geometry),
                    abi=program.abi,
                    scratch_bytes_per_row=program.scratch_bytes(1),
                    artifacts=artifacts,
                )
            )
            print(f"exported {label}", flush=True)
    if not records:
        raise SystemExit("no programs selected")
    if allow_nondet:
        manifest_payload = dict(
            diagnostic_schema=1,
            non_shipping_diagnostic=True,
            allow_nondeterministic_dsa_topk=True,
            sparkinfer=_pinned_sparkinfer.LOCK_DATA,
            programs=records,
        )
    else:
        manifest_payload = dict(schema=1, sparkinfer=_pinned_sparkinfer.LOCK_DATA, programs=records)
    manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline Hy4 export initialized CUDA")


if __name__ == "__main__":
    main()
