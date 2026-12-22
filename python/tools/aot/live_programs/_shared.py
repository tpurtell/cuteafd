"""Shared zero-waste ``*_live`` twins of family-neutral coordinator programs (#309).

Not a ``--live-rows`` namespace (the leading underscore keeps it out of the
registry). A family namespace module calls :func:`append_live_twins` from its
``append_live_work`` to export the live twin of every shared program its
bucketed decode graphs launch:

- ``native_attention_n{N}_k{K}_m{64|128|4096}{_f32}_live``: block-128 FP8 projection
  (``Fp8Projections``); ``m128`` keeps the canonical GEMV route across all 1..=128 rows
  (zero row-65 GEMV->TMA crossover), while ``m4096`` serves wide buckets for legacy callers.
- ``draft_bf16_k{K}_n{N}{_f32}_live``: ordered-K16 BF16 projection (``DraftProjections``).
- ``trellis_{shape}_{book}{_k8}_live`` plus ``trellis_input_k{K}_bf16[_fitq2]_live``: the
  non-fused K4/K6/K8 trellis core (``DenseTrellis``), compiled at 64 rows, the live
  decode limit. K8 shapes with a fused program keep the fused K8 live route instead.
  FITQ cores pair with the ``_fitq2_live`` (``fitq2_order=True``) input twin.
- ``trellis_{shape}_{book}{_k8}_g4_live``, ``trellis_input_k{K}_bf16_g4_live``, and
  ``trellis_output_n{N}_{dtype}_g4_live``: the 4-way grouped trellis chain
  (``GroupedTrellis``, K6 and K8), compiled at 64 rows for the core and 4096 rows
  for the input/output transforms, preserving ``bucket_rows`` as the partial stride.
- ``trellis_output_n{N}_{dtype}_live``: live H128/svh egress of a caller-owned F32
  accumulator (``DenseTrellis::output_live``), also after a fused core or a K-split meet.

A twin is ``{exact program}_live``: the exact program's operands plus a trailing
``live_rows_ptr`` and its geometry plus ``live_rows: true``. The bucket ``rows``
scalar still picks every route, tile, split-K and K fold, and ``*live_rows_ptr``
only bounds trip counts and masked stores, so a live row keeps the bits of an
exact-row launch. The TP2 combine sum (``cuteafd_rtx_tp2_sum_live_async``) is
native CUDA in ``libcuteafd_native.so`` and needs no export.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
import re
import sys

NATIVE_FP8_SUFFIX = re.compile(r"^n(\d+)_k(\d+)_m(64|128|4096)(_f32)?$")
WIDE_DECODE_ROWS = 128
DRAFT_BF16_SUFFIX = re.compile(r"^k(\d+)_n(\d+)(_f32)?$")
# ``b12x.gemm.trellis_linear._native.LIVE_DECODE_MAX_ROWS``.
TRELLIS_LIVE_MAX_ROWS = 64
SHARED_LIVE_OPS = frozenset({
    "attention_projection",
    "bf16_projection",
    "trellis_linear",
    "trellis_linear_fitq_a8_decode",
    "trellis_input",
    "trellis_output",
})
MLA_KV_FORMATS = {
    "bf16": (("bf16", "bf16"), ("bf16", "bf16")),
    "i8": (("i8", "i8:bf16"), ("i8", "i8")),
    "i8:i8": (("i8_i8", "i8:i8"), ("i8", "i8")),
    "i4": (("i4", "i4:bf16"), ("i4", "i4")),
    "i4:i8": (("i4_i8", "i4:i8"), ("i4", "i4")),
}

WorkItem = tuple


def _bootstrap_pinned_sparkinfer() -> None:
    """Verify and prepend CUTEAFD's pinned SparkInfer tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401


def mla_kv_live_variants(entries, kv_caches, *, rope: bool):
    """Clone KV-dependent ``*_live`` entries per non-FP8 K2 record.

    Follows ``cuteafd-core::coordinator_programs::mla_record`` naming:
    ``_kv{tag}`` is inserted immediately before ``_m{rows}`` (or before ``_live``
    if unshaped) and trailing ``_live`` is preserved. NoPE records sharing one
    kernel (``i8`` / ``i8:i8``, ``i4`` / ``i4:i8``) deduplicate cleanly.
    """
    out, seen = [], set()
    for kv in kv_caches:
        if kv == "fp8":
            continue
        tag, kernel = MLA_KV_FORMATS[kv][0 if rope else 1]
        for stem, op, params, compile_ in entries:
            if not stem.endswith("_live"):
                raise ValueError(f"expected *_live stem, got {stem!r}")
            core = stem[:-5]
            base, capacity = re.fullmatch(r"(.*?)(_m\d+)?", core).groups()
            name = f"{base}_kv{tag}{capacity or ''}_live"
            if name not in seen:
                seen.add(name)
                out.append((
                    name,
                    op,
                    {**params, "kv_cache": kernel},
                    partial(compile_, kv_cache=kernel),
                ))
    return out


def _ensure_cute_globals():
    """Bind CuTe JIT annotation globals needed under ``from __future__ import annotations``."""
    global cute, cuda, Int32, Int64
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64


def _is_stub(mod) -> bool:
    """True only when offline unit tests replace ``b12x.integration.cuteafd.*`` with stub modules."""
    return getattr(mod, "__file__", None) is None


def compile_native_fp8_projection_128(n: int, k: int, output: str = "bf16", *, live_rows: bool = False):
    """Canonical block-128 FP8 decode projection invariant across rows 1..=128 (exact and ``_live``)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import native_projection
    if _is_stub(native_projection):
        kw = {"input_features": k, "output_features": n, "max_rows": WIDE_DECODE_ROWS, "output": output}
        if live_rows:
            kw["live_rows"] = True
        return native_projection.compile_native_fp8_projection_aot(**kw)
    _ensure_cute_globals()
    import cutlass
    import torch
    from b12x.integration.cuteafd._common import Scalar, compile_program
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection
    from b12x.integration.cuteafd.native_projection import native_fp8_projection_operands

    if output not in ("bf16", "f32"):
        raise ValueError("projection output is bf16 or f32")
    n, k = int(n), int(k)
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    cute_dtype = cutlass.BFloat16 if output == "bf16" else cutlass.Float32
    cap = WIDE_DECODE_ROWS

    class _Fp8Launch128:
        def __init__(self):
            self.projection = Fp8Projection(n, k, decode_rows=cap, out_dtype=cute_dtype)

        @cute.jit
        def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
            self.projection(x, weight, scales, out, rows, Int32(cap), Int64(scratch.toint()), stream)

    class _Fp8Launch128Live(_Fp8Launch128):
        @cute.jit
        def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                     rows: Int32, stream: cuda.CUstream):
            self.projection(x, weight, scales, out, rows, Int32(cap), Int64(scratch.toint()),
                            stream, live_rows_ptr=live_rows_ptr)

    launch = _Fp8Launch128Live() if live_rows else _Fp8Launch128()
    return compile_program(
        launch, name="native_attention_projection",
        operands=native_fp8_projection_operands(n, k, dtype, live_rows),
        scalars=(Scalar("rows"),),
        key=(n, k, cap, output, launch.projection.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: max(256, launch.projection.prefill_scratch_bytes(rows))},
        geometry=dict(input_features=k, output_features=n, output_dtype=str(dtype),
                      max_rows=cap, scale_block=128, storage="row_major_e4m3",
                      decode_rows=cap, reduction="canonical_fp8_gemv128_w8a16",
                      **({"live_rows": True} if live_rows else {})),
    )


def compile_native_fp8_projection_live(n: int, k: int, rows: int, output: str):
    if int(rows) == WIDE_DECODE_ROWS:
        return compile_native_fp8_projection_128(n, k, output, live_rows=True)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.native_projection import compile_native_fp8_projection_aot
    return compile_native_fp8_projection_aot(
        input_features=k, output_features=n, max_rows=rows, output=output, live_rows=True)


def context_split_partial_plans(g, decode_rows: int, head_count: int):
    """Plan context-split partial split counts for ``decode_rows``.

    At 128 decode rows, keep the exact 64-row numerical split recipe over ``(1, 8, 64)``
    and expose ``128`` in ``row_caps`` under the 64-row split count so ``spec == decode``
    stays bitwise invariant across ``1..=128`` and avoids SM170/SM188 split blowups.
    """
    from b12x.integration.cuteafd import context_split as split

    r = int(decode_rows)
    base_cap = min(r, 64)
    plan_caps = sorted({cap for cap in (1, 8) if cap < base_cap} | {base_cap})
    plans = {
        (sms, cap): split.sparse_mla_partial_split_plan(
            g, max_rows=cap, head_count=head_count, sm_count=sms
        )
        for sms in (170, 188)
        for cap in plan_caps
    }
    if r > 64:
        for sms in (170, 188):
            plans[(sms, r)] = plans[(sms, 64)]
    return plans


def compile_router_scores_m128(g, *, name: str, live_rows: bool = False):
    """Skinny-only FP32 router scores invariant across rows 1..=128 (zero TMA MMA switch)."""
    _bootstrap_pinned_sparkinfer()
    if name.startswith("dsv4"):
        from b12x.integration.cuteafd import dsv4_ffn as _mod
        if _is_stub(_mod):
            return _mod.compile_dsv4_router_scores_aot(g, **({"live_rows": True} if live_rows else {}))
    else:
        from b12x.integration.cuteafd import glm_ffn as _mod
        if _is_stub(_mod):
            return _mod.compile_glm_router_scores_aot(g, **({"live_rows": True} if live_rows else {}))
    _ensure_cute_globals()
    import torch
    from b12x.gemm.bf16_gemv._skinny import router_skinny
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    e, h = int(g.routed_experts), int(g.hidden)
    note = "ffn.gate.weight" if name.startswith("dsv4") else "mlp.gate.weight"
    skinny = router_skinny(e, h)
    cap = WIDE_DECODE_ROWS

    class _SkinnyRouterExact:
        def __init__(self, inner):
            self.skinny = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer,
                     live_rows: Int32, stream: cuda.CUstream):
            self.skinny(x, w, logits, live_rows, stream)

    class _SkinnyRouterLive:
        def __init__(self, inner):
            self.skinny = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer,
                     live_rows_ptr: cute.Pointer, live_rows: Int32, stream: cuda.CUstream):
            self.skinny(x, w, logits, live_rows, stream, live_rows_ptr=live_rows_ptr)

    launch = _SkinnyRouterLive(skinny) if live_rows else _SkinnyRouterExact(skinny)
    return compile_program(
        launch, name=name,
        operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("w", torch.bfloat16, f"[{e},{h}]", note=note),
            Operand("logits", torch.float32, f"[rows,{e}]", "out"),
        ), live_rows),
        scalars=(Scalar("live_rows"),),
        key=(name, e, h, cap, skinny.tiles_by_rows) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "experts": e, "max_rows": cap,
                  "skinny_max_rows": cap, "exact_row_cap": cap,
                  **({"live_rows": True} if live_rows else {})},
    )


def compile_dsv4_compressor_m128(g, *, ratio: int, mode: str, live_rows: bool = False):
    """DeepSeek V4 decode/continuation compressor invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import dsv4_compressor as comp
    if _is_stub(comp):
        return comp.compile_dsv4_compressor_aot(
            g, ratio=ratio, mode=mode, **({"live_rows": True} if live_rows else {}))
    from b12x.gemm.bf16_gemv._skinny import RoutedBf16Projection
    from b12x.integration.cuteafd._common import Scalar

    if mode not in ("decode", "continuation"):
        raise ValueError(f"m128 compressor requires mode decode or continuation, got {mode!r}")
    ratio = int(ratio)
    cap = WIDE_DECODE_ROWS
    if mode == "decode":
        inner = (comp._DecodeC4 if ratio == 4 else comp._DecodeC128)(g, ratio, "decode")
        inner.gemm = RoutedBf16Projection(inner.w, inner.h, max_skinny_rows=cap)
        launch = (comp._DecodeC4Live if ratio == 4 else comp._DecodeC128Live)(inner) if live_rows else inner
        metadata = (comp._i32("positions", "[rows]"), comp._i32("sequence_ids", "[rows]"),
                    comp._i32("compressed_slots", "[rows]"))
        scalars = (Scalar("rows"),)
    else:
        inner = (comp._ContinuationC4 if ratio == 4 else comp._ContinuationC128)(g, ratio, "continuation")
        inner.gemm = RoutedBf16Projection(inner.w, inner.h, max_skinny_rows=cap)
        launch = ((comp._ContinuationC4Live if ratio == 4 else comp._ContinuationC128Live)(inner)
                  if live_rows else inner)
        metadata = (comp._i32("active_groups", "[1]"), comp._i32("group_sequence_slots", "[G]"),
                    comp._i32("group_source_positions", "[G]"), comp._i32("group_rope_positions", "[G]"),
                    comp._i32("compressed_slots", "[G]"), comp._i32("active_sequences", "[1]"),
                    comp._i32("sequence_offsets", "[C+1]"), comp._i32("sequence_start_positions", "[C]"),
                    comp._i32("state_sequence_ids", "[C]"))
        scalars = (Scalar("rows"), Scalar("groups"), Scalar("sequences"))
    program = comp._compile(
        launch, geometry=g, ratio=ratio, mode=mode, metadata=metadata,
        scalars=scalars, gemm=inner.gemm, live_rows=live_rows,
    )
    import dataclasses
    return dataclasses.replace(program, geometry={**program.geometry, "max_rows": cap})


def compile_dsv4_sparse_mla_decode_m128(
    g,
    *,
    indexed_width: int,
    indexed_page_rows: int,
    sm_count: int | None = None,
    precision: str = "fp8",
    live_rows: bool = False,
):
    """DeepSeek V4 m128 decode sparse MLA preserving the exact m64 split plan."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import dsv4_sparse_mla as mla
    if _is_stub(mla):
        kw = dict(route="decode", max_rows=WIDE_DECODE_ROWS, indexed_width=indexed_width,
                  indexed_page_rows=indexed_page_rows, sm_count=sm_count, precision=precision)
        if live_rows:
            kw["live_rows"] = True
        return mla.compile_dsv4_sparse_mla_aot(g, **kw)
    import torch
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    if precision not in ("bf16", "fp8"):
        raise ValueError("precision must be 'bf16' or 'fp8'")
    width = int(indexed_width)
    page_rows = int(indexed_page_rows)
    precision_args = {"precision": "bf16"} if precision == "bf16" else {}
    # Plan splits at 64 rows so m128 preserves m64's exact softmax reduction & avoids SM170/SM188 blowup.
    inner = mla._Decode(g, 64, width, page_rows, sm_count, **precision_args)
    launch = mla._DecodeLive(inner) if live_rows else inner
    splits = inner.splits
    n = g.heads
    pb = mla._indexed_page_bytes(page_rows) if width else 0
    cap = WIDE_DECODE_ROWS
    operands = with_live_rows((
        Operand("q", torch.bfloat16, f"[rows,{n},512]"),
        Operand("swa_cache", torch.uint8, "[pages,149760]"),
        Operand("swa_indices", torch.int32, "[rows,128]", align=4),
        Operand("swa_lengths", torch.int32, "[rows]", align=4),
        Operand("indexed_cache", torch.uint8, f"[pages_c,{pb}]"),
        Operand("indexed_indices", torch.int32, f"[rows,{width}]", align=4),
        Operand("indexed_lengths", torch.int32, "[rows]", align=4),
        Operand("attn_sink", torch.float32, f"[{n}]", align=4),
        Operand("out", torch.bfloat16, f"[rows,{n},512]", "out"),
        Operand("scratch", torch.uint8, "[sparse_mla_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        launch, name="dsv4_sparse_mla_decode", operands=operands, scalars=(Scalar("rows"),),
        key=(n, width, page_rows if width else 0, inner.key, "plan64", cap)
        + (("live_rows",) if live_rows else ()),
        geometry={"heads": n, "route": "decode", "max_rows": cap, "plan_capacity_rows": 64,
                  "indexed_width": width, "indexed_page_rows": page_rows if width else 0,
                  "indexed_page_bytes": pb, "num_splits": splits,
                  **({"attention_precision": "bf16"} if precision == "bf16" else {}),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: mla.sparse_mla_scratch_bytes(
            route="decode", heads=n, rows=rows, num_splits=splits)},
    )


def compile_glm_w8_m128(kind: str, g, *, kv_cache: str = "fp8", live_rows: bool = False):
    """GLM 5.3 FP8-only m128 decode producer/index_producer/o invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_attention as attn
    if _is_stub(attn):
        kw = {"max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if kind == "producer" and kv_cache != "fp8":
            kw["kv_cache"] = kv_cache
        if live_rows:
            kw["live_rows"] = True
        fn = {"producer": attn.compile_glm_producer_aot,
              "index_producer": attn.compile_glm_index_producer_aot,
              "o": attn.compile_glm_o_aot}[kind]
        return fn(g, **kw)
    _ensure_cute_globals()
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._fp8_weights import (
        Fp8Projection, fp8_only_operands, w8_scalars,
    )
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    h, q, n, i = g.hidden, g.q_lora_rank, g.heads, g.index_heads
    w8 = lambda nm, n_, k_: fp8_only_operands(nm, n_, k_, row_scales=False, prefill=False)  # noqa: E731
    if kind == "producer":
        base = attn._ProducerW8(g, None, None, kv_cache=kv_cache)
        base.qkv_a = Fp8Projection(g.qkv_a_width, h, decode_rows=cap)
        base.q_b = Fp8Projection(n * g.qk_head_dim, q, decode_rows=cap)

        class _Prod128:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                         cos_sin: cute.Pointer, w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer,
                         q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer,
                         w_q_b_scale: cute.Pointer, w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer,
                         kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                         scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
                self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                                kv_a_norm, w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache,
                                query, q_resid, scratch, rows, Int32(cap), stream)

        class _Prod128Live:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, x: cute.Pointer, positions: cute.Pointer, kv_slots: cute.Pointer,
                         cos_sin: cute.Pointer, w_qkv_a_fp8: cute.Pointer, w_qkv_a_scale: cute.Pointer,
                         q_a_norm: cute.Pointer, kv_a_norm: cute.Pointer, w_q_b_fp8: cute.Pointer,
                         w_q_b_scale: cute.Pointer, w_uk_fp8: cute.Pointer, w_uk_scale: cute.Pointer,
                         kv_cache: cute.Pointer, query: cute.Pointer, q_resid: cute.Pointer,
                         scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                         stream: cuda.CUstream):
                self.inner.body(x, positions, kv_slots, cos_sin, w_qkv_a_fp8, w_qkv_a_scale, q_a_norm,
                                kv_a_norm, w_q_b_fp8, w_q_b_scale, w_uk_fp8, w_uk_scale, kv_cache,
                                query, q_resid, scratch, rows, Int32(cap), stream,
                                live_rows_ptr=live_rows_ptr)

        launch = _Prod128Live(base) if live_rows else _Prod128(base)
        kv_page_bytes = g.page_rows * base.pack.record_bytes
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("cos_sin", torch.float32, "[P,64]", align=4),
            *w8("w_qkv_a", g.qkv_a_width, h),
            Operand("q_a_norm", torch.bfloat16, f"[{q}]"),
            Operand("kv_a_norm", torch.bfloat16, "[512]"),
            *w8("w_q_b", n * g.qk_head_dim, q),
            *attn.kv_b_fp8_operands("w_uk", g),
            Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"),
            Operand("query", torch.bfloat16, f"[rows,{n},{g.latent_dim}]", "out"),
            Operand("q_resid", torch.bfloat16, f"[rows,{q}]", "out"),
            Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        ), live_rows)
        name, geometry = "glm_producer", {"hidden": h, "q_lora_rank": q, "heads": n,
                                          "record_bytes": base.pack.record_bytes,
                                          "page_rows": g.page_rows, "eps": g.norm_eps}
        if base.pack.kv_layout.content_fmt != "fp8":
            geometry["kv_cache"] = base.pack.kv_cache
    elif kind == "index_producer":
        base = attn._IndexProducerW8(g, None)
        base.wq = Fp8Projection(i * 128, q, decode_rows=cap)

        class _Idx128:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                         index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer,
                         w_iq_scale: cute.Pointer, w_ik: cute.Pointer, k_norm_w: cute.Pointer,
                         k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
                         head_weights: cute.Pointer, scratch: cute.Pointer, rows: Int32,
                         stream: cuda.CUstream):
                self.inner.body(x, q_resid, positions, index_slots, cos_sin, w_iq_fp8, w_iq_scale,
                                w_ik, k_norm_w, k_norm_b, index_cache, q_fp8, head_weights, scratch,
                                rows, Int32(cap), stream)

        class _Idx128Live:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, x: cute.Pointer, q_resid: cute.Pointer, positions: cute.Pointer,
                         index_slots: cute.Pointer, cos_sin: cute.Pointer, w_iq_fp8: cute.Pointer,
                         w_iq_scale: cute.Pointer, w_ik: cute.Pointer, k_norm_w: cute.Pointer,
                         k_norm_b: cute.Pointer, index_cache: cute.Pointer, q_fp8: cute.Pointer,
                         head_weights: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                         rows: Int32, stream: cuda.CUstream):
                self.inner.body(x, q_resid, positions, index_slots, cos_sin, w_iq_fp8, w_iq_scale,
                                w_ik, k_norm_w, k_norm_b, index_cache, q_fp8, head_weights, scratch,
                                rows, Int32(cap), stream, live_rows_ptr=live_rows_ptr)

        launch = _Idx128Live(base) if live_rows else _Idx128(base)
        operands = with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("q_resid", torch.bfloat16, f"[rows,{q}]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("index_slots", torch.int64, "[rows]", align=8),
            Operand("cos_sin", torch.float32, "[P,64]", align=4),
            *w8("w_iq", i * 128, q),
            Operand("w_ik", torch.bfloat16, f"[{128 + i},{h}]",
                    note="cat(wk, weights_proj): BF16 (mixed in the release)"),
            Operand("k_norm_w", torch.bfloat16, "[128]"),
            Operand("k_norm_b", torch.bfloat16, "[128]"),
            Operand("index_cache", torch.uint8, f"[pages,{g.index_page_bytes}]", "inout"),
            Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
            Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
            Operand("scratch", torch.uint8, "[index_producer_scratch_bytes]", "scratch"),
        ), live_rows)
        name, geometry = "glm_index_producer", {"hidden": h, "q_lora_rank": q, "index_heads": i,
                                                "eps": g.index_norm_eps}
    elif kind == "o":
        base = attn._OutputW8(g, None)
        base.o = Fp8Projection(h, n * g.v_head_dim, decode_rows=cap)

        class _Out128:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer,
                         w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer, out: cute.Pointer,
                         scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
                self.inner.body(attn, w_uv_fp8, w_uv_scale, w_o_fp8, w_o_scale, out, scratch,
                                rows, Int32(cap), stream)

        class _Out128Live:
            def __init__(self, inner):
                self.inner = inner

            @cute.jit
            def __call__(self, attn: cute.Pointer, w_uv_fp8: cute.Pointer, w_uv_scale: cute.Pointer,
                         w_o_fp8: cute.Pointer, w_o_scale: cute.Pointer, out: cute.Pointer,
                         scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                         stream: cuda.CUstream):
                self.inner.body(attn, w_uv_fp8, w_uv_scale, w_o_fp8, w_o_scale, out, scratch,
                                rows, Int32(cap), stream, live_rows_ptr=live_rows_ptr)

        launch = _Out128Live(base) if live_rows else _Out128(base)
        operands = with_live_rows((
            Operand("attn", torch.bfloat16, f"[rows,{n},512]"),
            *attn.kv_b_fp8_operands("w_uv", g),
            *w8("w_o", h, n * g.v_head_dim),
            Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
            Operand("scratch", torch.uint8, "[o_scratch_bytes]", "scratch"),
        ), live_rows)
        name, geometry = "glm_o", {"hidden": h, "heads": n, "v_head_dim": g.v_head_dim}
    else:
        raise ValueError(f"unsupported glm w8 kind: {kind!r}")
    geometry.update(max_rows=cap, fp8_weights="only", mode="decode", decode_gemv_rows=cap)
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(
        launch, name=name, operands=operands, scalars=w8_scalars(False),
        key=(cap, "decode", base.key()) + (("live_rows",) if live_rows else ()),
        geometry=geometry, scratch={"scratch": base.scratch_bytes},
    )


def compile_glm_ffn_w8_m128(g, *, inter: int, live_rows: bool = False):
    """GLM 5.3 FP8-only m128 decode FFN invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_ffn as ffn
    if _is_stub(ffn):
        kw = {"inter": inter, "max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if live_rows:
            kw["live_rows"] = True
        return ffn.compile_glm_ffn_aot(g, **kw)
    _ensure_cute_globals()
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection, fp8_only_operands, w8_scalars
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    h, i = g.hidden, int(inter)
    base = ffn._FfnW8(g, i, None)
    base.gate_up = Fp8Projection(2 * i, h, decode_rows=cap)
    base.down = Fp8Projection(h, i, decode_rows=cap)

    class _Ffn128:
        def __init__(self, inner):
            self.inner = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w_gate_up_fp8: cute.Pointer, w_gate_up_scale: cute.Pointer,
                     w_down_fp8: cute.Pointer, w_down_scale: cute.Pointer, out: cute.Pointer,
                     scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
            self.inner.body(x, w_gate_up_fp8, w_gate_up_scale, w_down_fp8, w_down_scale, out, scratch,
                            rows, Int32(cap), stream)

    class _Ffn128Live:
        def __init__(self, inner):
            self.inner = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w_gate_up_fp8: cute.Pointer, w_gate_up_scale: cute.Pointer,
                     w_down_fp8: cute.Pointer, w_down_scale: cute.Pointer, out: cute.Pointer,
                     scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                     stream: cuda.CUstream):
            self.inner.body(x, w_gate_up_fp8, w_gate_up_scale, w_down_fp8, w_down_scale, out, scratch,
                            rows, Int32(cap), stream, live_rows_ptr=live_rows_ptr)

    launch = _Ffn128Live(base) if live_rows else _Ffn128(base)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *fp8_only_operands("w_gate_up", 2 * i, h, prefill=False),
        *fp8_only_operands("w_down", h, i, prefill=False),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[ffn_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        launch, name="glm_ffn", operands=operands, scalars=w8_scalars(False),
        key=(cap, "decode", base.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "inter": i, "max_rows": cap, "fp8_weights": "only",
                  "mode": "decode", "decode_gemv_rows": cap,
                  "exact_row_cap": min(base.gate_up.exact_row_cap, base.down.exact_row_cap),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": base.scratch_bytes},
    )


def compile_ml4_index_q_w8_m128(g, *, live_rows: bool = False):
    """Mistral Large 4 FP8-only m128 decode indexer query invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import mistral_large4 as ml4
    if _is_stub(ml4):
        kw = {"max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if live_rows:
            kw["live_rows"] = True
        return ml4.compile_ml4_index_q_aot(g, **kw)
    _ensure_cute_globals()
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection, fp8_only_operands, w8_scalars
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    n, k = g.index_heads * g.index_head_dim, g.hidden
    base = ml4._IndexQueryFp8(g, None)
    base.proj = Fp8Projection(n, k, decode_rows=cap)

    class _IndexQ128:
        def __init__(self, inner):
            self.inner = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
            self.inner.body(x, w_iq_fp8, w_iq_scale, out, scratch, rows, Int32(cap), stream)

    class _IndexQ128Live:
        def __init__(self, inner):
            self.inner = inner

        @cute.jit
        def __call__(self, x: cute.Pointer, w_iq_fp8: cute.Pointer, w_iq_scale: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, live_rows_ptr: cute.Pointer,
                     rows: Int32, stream: cuda.CUstream):
            self.inner.body(x, w_iq_fp8, w_iq_scale, out, scratch, rows, Int32(cap), stream,
                            live_rows_ptr=live_rows_ptr)

    launch = _IndexQ128Live(base) if live_rows else _IndexQ128(base)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        *fp8_only_operands("w_iq", n, k, prefill=False),
        Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[index_q_scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        launch, name="ml4_index_q", operands=operands, scalars=w8_scalars(False),
        key=(cap, "decode", base.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": base.scratch_bytes},
        geometry=dict(outputs=n, width=k, max_rows=cap, fp8_weights="only", mode="decode",
                      decode_gemv_rows=cap, **({"live_rows": True} if live_rows else {})),
    )


def compile_glmf_kda_w8_m128(
    g,
    *,
    output_dtype: str = "bfloat16",
    output_kind: str = "projection",
    state_dtype: str = "float32",
    state_rounding: str = "window",
    live_rows: bool = False,
):
    """GLM Flash FP8-only m128 decode KDA invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf
    if _is_stub(glmf):
        kw = {"max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if output_dtype != "bfloat16":
            kw["output_dtype"] = output_dtype
        if output_kind != "projection":
            kw["output_kind"] = output_kind
        if state_dtype != "float32":
            kw["state_dtype"] = state_dtype
            kw["state_rounding"] = state_rounding
        elif state_rounding != "window":
            kw["state_rounding"] = state_rounding
        if live_rows:
            kw["live_rows"] = True
        return glmf.compile_glmf_kda_aot(g, **kw)
    import cutlass
    import torch
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._fp8_weights import fp8_only_operands
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    state_torch = glmf._kda_state(state_dtype, state_rounding)[1]
    types = {"bfloat16": (cutlass.BFloat16, torch.bfloat16),
             "float32": (cutlass.Float32, torch.float32)}
    cute_dtype, torch_dtype = types[output_dtype]
    launch = glmf._KdaW8(
        g, cap, False, cute_dtype, False, output_kind, state_dtype, state_rounding,
        seq_ctas=1, decode_rows=cap,
    )
    chunked = 0 if launch.chunked is None else launch.chunked.nbytes
    h, d, p, heads = g.hidden, g.kda_width, g.kda_in_width, g.kda_heads
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *fp8_only_operands("w_in", p, h, row_scales=True, prefill=False, kmajor=True),
        Operand("w_fg", torch.bfloat16, f"[{glmf.kda_layout(g)['fg_batch']},{d},{g.kda_head_dim}]"),
        Operand("conv_w", torch.float32, f"[{3 * d},4]", align=4),
        Operand("a_log", torch.float32, f"[{heads}]", align=4),
        Operand("dt_bias", torch.float32, f"[{d}]", align=4),
        Operand("o_norm", getattr(torch, glmf.kda_layout(g)["o_norm_dtype"]), f"[{g.kda_head_dim}]"),
        *fp8_only_operands("w_o", h, d, row_scales=True, prefill=False, kmajor=True),
        Operand("conv_state", torch.bfloat16, f"[slots,3,{3 * d}]", "inout", align=2),
        Operand("state", state_torch, f"[slots,{heads},128,128]", "inout"),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("out", torch_dtype, f"[rows,{d if output_kind == 'norm' else h}]", "out"),
        Operand("replay", torch.float32, f"[{glmf.kda_replay_layout(heads, 3 * d, launch.replay_rows)[2] // 4}]",
                "inout"),
        Operand("scratch", torch.uint8, "[kda_scratch_bytes]", "scratch"),
    ), live_rows)
    scalars = (Scalar("rows"), Scalar("fp8_rows", note="rows up to this (<= 128) run FP8 GEMV tiles"),
               Scalar("spec"))
    program_launch = glmf._KdaW8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name="glmf_kda", operands=operands, scalars=scalars,
        key=(cap, "w8", "decode", launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"hidden": h, "heads": heads, "head_dim": g.kda_head_dim, "max_rows": cap,
                  "in_width": p, "lower_bound": g.gate_lower_bound, "eps": g.norm_eps,
                  "fp8_weights": "only", "output_dtype": output_dtype, "output_kind": output_kind,
                  "prefill_expanded": False, "decode_gemv_rows": cap,
                  "chunked_min_rows": glmf.CHUNKED_MIN_ROWS if chunked else None,
                  **glmf._state_geometry(state_dtype, state_rounding),
                  **glmf._replay_geometry(launch),
                  **glmf._seq_geometry(launch), **glmf._kda_geometry(g),
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: glmf.kda_scratch_bytes(g, rows, chunked, False, False)},
    )


def compile_glmf_mla_producer_w8_m128(g, *, kv_cache: str = "fp8", live_rows: bool = False):
    """GLM Flash FP8-only m128 decode MLA producer invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf
    if _is_stub(glmf):
        kw = {"max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if kv_cache != "fp8":
            kw["kv_cache"] = kv_cache
        if live_rows:
            kw["live_rows"] = True
        return glmf.compile_glmf_mla_producer_aot(g, **kw)
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    launch = glmf._MlaProducerW8(g, cap, False, kv_cache=kv_cache)
    launch.qkv_a = glmf._w8(g.qkv_a_width, g.hidden, None, decode_rows=cap)
    launch.q_b = glmf._w8(g.heads * g.qk_head_dim, g.q_lora_rank, None, decode_rows=cap)
    h, q, n = g.hidden, g.q_lora_rank, g.heads
    kv_page_bytes = g.page_rows * launch.pack.record_bytes
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        *glmf._w8_operands("w_qkv_a", g.qkv_a_width, h, False),
        Operand("q_a_norm", torch.bfloat16, f"[{q}]"),
        Operand("kv_a_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
        *glmf._w8_operands("w_q_b", n * g.qk_head_dim, q, False),
        Operand("w_uk", torch.bfloat16, f"[{n},{g.kv_lora_rank},{g.qk_nope_dim}]"),
        Operand("kv_cache", torch.uint8, f"[pages,{kv_page_bytes}]", "inout"),
        Operand("query", torch.bfloat16, f"[rows,{n},{g.latent_dim}]", "out"),
        Operand("q_resid", torch.bfloat16, f"[rows,{q}]", "out"),
        Operand("scratch", torch.uint8, "[mla_producer_scratch_bytes]", "scratch"),
    ), live_rows)
    geometry = {"exact_row_cap": min(launch.qkv_a.exact_row_cap, launch.q_b.exact_row_cap),
                "hidden": h, "q_lora_rank": q, "heads": n, "max_rows": cap,
                "fp8_weights": "only", "decode_gemv_rows": cap,
                "record_bytes": launch.pack.record_bytes, "page_rows": g.page_rows, "eps": g.norm_eps,
                **({"live_rows": True} if live_rows else {})}
    if launch.pack.kv_layout.content_fmt != "fp8":
        geometry["kv_cache"] = launch.pack.kv_cache
    program_launch = glmf._MlaProducerW8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name="glmf_mla_producer", operands=operands,
        scalars=glmf._fp8_scalars(True, False),
        key=(cap, "w8", "decode", launch.key()) + (("live_rows",) if live_rows else ()),
        geometry=geometry,
        scratch={"scratch": lambda rows: glmf.mla_producer_scratch_bytes(g, rows, False)},
    )


def compile_glmf_o_w8_m128(g, *, live_rows: bool = False):
    """GLM Flash FP8-only m128 decode o_proj invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf
    if _is_stub(glmf):
        kw = {"max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if live_rows:
            kw["live_rows"] = True
        return glmf.compile_glmf_o_aot(g, **kw)
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.glm_attention import o_scratch_bytes

    cap = WIDE_DECODE_ROWS
    launch = glmf._GlmfOutputW8(g, cap, False)
    launch.o = glmf._w8(g.hidden, launch.width, None, decode_rows=cap)
    h, n, v = g.hidden, g.heads, g.v_head_dim
    operands = with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{n},{g.kv_lora_rank}]"),
        Operand("w_uv", torch.bfloat16, f"[{n},{v},{g.kv_lora_rank}]"),
        *glmf._w8_operands("w_o", h, n * v, False),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[o_scratch_bytes]", "scratch"),
    ), live_rows)
    program_launch = glmf._GlmfOutputW8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name="glmf_o", operands=operands, scalars=glmf._fp8_scalars(True, False),
        key=(cap, "w8", "decode", launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"exact_row_cap": launch.o.exact_row_cap, "hidden": h, "heads": n, "v_head_dim": v,
                  "max_rows": cap, "fp8_weights": "only", "decode_gemv_rows": cap,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: o_scratch_bytes(g, rows)},
    )


def compile_glmf_ffn_w8_m128(g, *, inter: int, live_rows: bool = False):
    """GLM Flash FP8-only m128 decode FFN invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf
    if _is_stub(glmf):
        kw = {"inter": inter, "max_rows": WIDE_DECODE_ROWS, "fp8_only": "decode"}
        if live_rows:
            kw["live_rows"] = True
        return glmf.compile_glmf_ffn_aot(g, **kw)
    import torch
    from b12x.integration.cuteafd._common import Operand, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.glm_ffn import ffn_scratch_bytes

    cap = WIDE_DECODE_ROWS
    h, i = g.hidden, int(inter)
    launch = glmf._GlmfFfnW8(g, i, cap, False)
    launch.gate_up = glmf._w8(2 * i, h, None, decode_rows=cap)
    launch.down = glmf._w8(h, i, None, decode_rows=cap)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        *glmf._w8_operands("w_gate_up", 2 * i, h, False),
        *glmf._w8_operands("w_down", h, i, False),
        Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        Operand("scratch", torch.uint8, "[ffn_scratch_bytes]", "scratch"),
    ), live_rows)
    program_launch = glmf._GlmfFfnW8Live(launch) if live_rows else launch
    return compile_program(
        program_launch, name="glmf_ffn", operands=operands, scalars=glmf._fp8_scalars(True, False),
        key=(cap, "w8", "decode", launch.key()) + (("live_rows",) if live_rows else ()),
        geometry={"exact_row_cap": min(launch.gate_up.exact_row_cap, launch.down.exact_row_cap),
                  "hidden": h, "inter": i, "max_rows": cap, "swiglu_limit": g.swiglu_limit,
                  "fp8_weights": "only", "decode_gemv_rows": cap,
                  **({"live_rows": True} if live_rows else {})},
        scratch={"scratch": lambda rows: ffn_scratch_bytes(i, rows)},
    )


def compile_glmf_kda_output_rows_m128(g_half):
    """GLM Flash TP2 m128 decode KDA output rows invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf
    if _is_stub(glmf):
        return glmf.compile_glmf_kda_output_rows_aot(g_half, max_rows=WIDE_DECODE_ROWS, fp8_only="decode")
    _ensure_cute_globals()
    import torch
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection

    cap = WIDE_DECODE_ROWS
    n, k = g_half.hidden, 2 * g_half.kda_width

    class _OutputRows128:
        def __init__(self):
            self.proj = Fp8Projection(n, k, prefill_rows=None, row_scales=True, kmajor=True,
                                      warps=8, groups=2, prefill_mask=0, decode_rows=cap)

        def key(self):
            return ("output_rows_128", self.proj.key())

        @cute.jit
        def __call__(self, x: cute.Pointer, w_fp8: cute.Pointer, w_kscale: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, owned_rows: Int32,
                     total_rows: Int32, stream: cuda.CUstream):
            if owned_rows > Int32(0):
                self.proj(x, w_fp8, w_kscale, out, owned_rows, Int32(cap), Int64(scratch.toint()), stream)

    fn = _OutputRows128()
    return compile_program(
        fn, name="glmf_kda_output_rows",
        operands=(Operand("x", torch.bfloat16, f"[owned_rows,{k}]"),
                  Operand("w_fp8", torch.float8_e4m3fn, f"[{n},{k}]"),
                  Operand("w_kscale", torch.float32, f"[{k // 128},{n}]"),
                  Operand("out", torch.bfloat16, f"[owned_rows,{n}]", "out"),
                  Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")),
        scalars=(Scalar("owned_rows"), Scalar("total_rows")),
        key=(cap, "decode", fn.key()),
        geometry={"n": n, "k": k, "max_rows": cap, "fp8_only": "decode",
                  "prefill_expanded": False, "decode_gemv_rows": cap, "scratch_rows": "total_rows"},
        scratch={"scratch": lambda total_rows: 0},
    )


def compile_glmf_fp8_linear_m128(*, input_features: int, output_features: int, live_rows: bool = False):
    """GLM Flash standalone stage FP8 linear m128 invariant across rows 1..=128."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf, glmf_split
    if _is_stub(glmf_split):
        kw = {"input_features": input_features, "output_features": output_features,
              "max_rows": WIDE_DECODE_ROWS, "decode": True}
        if live_rows:
            kw["live_rows"] = True
        return glmf_split.compile_glmf_fp8_linear_aot(**kw)
    import torch
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    cap = WIDE_DECODE_ROWS
    k, n = int(input_features), int(output_features)
    launch = glmf_split._Fp8Linear(n, k, cap, True)
    launch.projection = glmf._w8(n, k, None, decode_rows=cap)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("weight", torch.uint8, f"[{n},{k}]"),
        Operand("scales", torch.float32, f"[{n // 128},{k // 128}]"),
        Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[projection_scratch]", "scratch"),
    ), live_rows)
    program_launch = glmf_split._Fp8LinearLive(launch) if live_rows else launch
    return compile_program(
        program_launch, name="glmf_fp8_linear", operands=operands,
        scalars=(Scalar("rows"), Scalar("fp8_rows")),
        key=(k, n, cap, True, launch.projection.key()) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: max(256, launch.projection.prefill_scratch_bytes(rows))},
        geometry=dict(input_features=k, output_features=n, max_rows=cap, decode=True,
                      scale_block=128, storage="row_major_e4m3", decode_gemv_rows=cap,
                      **({"live_rows": True} if live_rows else {})),
    )


def compile_bf16_projection_live(k: int, n: int, output: str):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.native_projection import compile_bf16_projection_aot
    return compile_bf16_projection_aot(input_features=k, output_features=n, output=output, live_rows=True)


def compile_trellis_linear_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    return compile_trellis_linear_aot(**params)


def compile_trellis_linear_a8_decode_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_aot
    return compile_trellis_linear_a8_decode_aot(**params)


def compile_trellis_input_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot
    return compile_trellis_input_aot(**params)


def compile_trellis_output_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot
    return compile_trellis_output_aot(**params)


def compile_dense_mxfp8_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.dense_mxfp8 import compile_dense_mxfp8_aot
    return compile_dense_mxfp8_aot(**params)


def compile_dense_mxfp8_quant_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.dense_mxfp8 import compile_dense_mxfp8_quant_aot
    return compile_dense_mxfp8_quant_aot(**params)


def compile_ergo_wire_quantizer_live():
    _bootstrap_pinned_sparkinfer()
    from dataclasses import replace
    from b12x.integration.cuteafd import MIMO_V2_FLASH
    from b12x.integration.cuteafd.mimo_ffn import compile_mimo_expert_input_quant_aot
    return compile_mimo_expert_input_quant_aot(replace(MIMO_V2_FLASH, hidden=8192), live_rows=True)


def compile_ergo_static_bf16_projection_live(k: int, n: int, output: str):
    """Ergo's ``draft_bf16_k{K}_n{N}{_f32}_static_live``: the static schedule (the
    ``ergo_static_tiles`` MMA row tiles of the K16 prefill accumulation) with a trailing
    ``live_rows_ptr``; key and geometry are the exact ``_static`` program's plus the live marker."""
    _bootstrap_pinned_sparkinfer()
    import cutlass
    import torch
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, ergo_static_tiles
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.native_projection import _Bf16LaunchLive

    if output not in ("bf16", "f32"):
        raise ValueError("projection output is bf16 or f32")
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    tiles = ergo_static_tiles(n, k)
    projection = TmaBf16Projection(n, k, out_dtype=cutlass.BFloat16 if output == "bf16" else cutlass.Float32,
                                   tiles_by_rows=tiles)
    launch = _Bf16LaunchLive(projection)
    key = (output, launch.key()) if output != "bf16" else launch.key()
    return compile_program(launch, name="draft_bf16_projection", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("w", torch.bfloat16, f"[{n},{k}]"),
        Operand("out", dtype, f"[rows,{n}]", "out")), True),
        scalars=(Scalar("rows"),), key=key + ("live_rows",), geometry=dict(
            width=k, outputs=n, output_dtype=str(dtype), reduction="ordered_k16",
            tiles_by_rows=tiles, live_rows=True))


def _trellis_core_live_unsupported(params: dict, fused_stems: frozenset[str], stem: str) -> str | None:
    """Mirror of ``b12x.gemm.trellis_linear._native.live_rows_unsupported`` on export params."""
    groups = params.get("groups", 1)
    if groups not in (1, 4):
        return "grouped live trellis decode supports groups in (1, 4)"
    if groups != 1 and params.get("sharded_side", 1) != 1:
        return "grouped live trellis decode requires sharded_side == 1"
    if params.get("codebook", "e4m3") not in ("mcg", "mul1", "fitq_t4", "fitq_q4k6", "fitq_plain8"):
        return "live trellis decode requires the mcg, mul1 or a fitq codebook"
    if params.get("compact_head_shard") or (
            (params["input_features"], params["output_features"], params.get("sharded_side", 1))
            == (4608, 201088, 1) and params.get("bits", 4) in (6, 8)
            and params.get("input_dtype") == "bf16" and params.get("codebook") == "mcg"):
        return "compact vocabulary heads have no live-rows route"
    if params.get("bits", 4) == 8 and f"{stem}_fused" in fused_stems:
        return "K8 shapes with a fused program decode through the fused K8 live program"
    return None


def live_twin(entry: WorkItem, fused_stems: frozenset[str] = frozenset()) -> WorkItem | None:
    """The ``*_live`` twin of one exact-row worklist entry, or ``None`` when it has none.

    ``fused_stems`` holds the worklist's ``trellis_linear_fused`` suffixes, so a K8
    trellis core whose shape decodes through a fused K8 program gets no twin.
    """
    family, suffix, op, params, _factory = entry
    if params.get("live_rows") or suffix.endswith("_live"):
        return None
    live_params = {**params, "live_rows": True}
    if op == "attention_projection" and family == "native_attention":
        match = NATIVE_FP8_SUFFIX.fullmatch(suffix)
        if match is None:  # _a8 prefill and _static schedules have no live route
            return None
        n, k, rows = (int(v) for v in match.group(1, 2, 3))
        output = "f32" if match.group(4) else "bf16"
        return (family, f"{suffix}_live", op, live_params,
                partial(compile_native_fp8_projection_live, n, k, rows, output))
    if op == "bf16_projection" and family == "draft_bf16":
        match = DRAFT_BF16_SUFFIX.fullmatch(suffix)
        if match is None:  # _static schedules: a family namespace twins its own (live_programs.ergo)
            return None
        k, n = int(match.group(1)), int(match.group(2))
        output = "f32" if match.group(3) else "bf16"
        return (family, f"{suffix}_live", op, live_params, partial(compile_bf16_projection_live, k, n, output))
    if op == "trellis_linear":
        if _trellis_core_live_unsupported(params, fused_stems, suffix) is not None:
            return None
        kwargs = {**live_params, "max_rows": min(int(params.get("max_rows", 4096)), TRELLIS_LIVE_MAX_ROWS)}
        return (family, f"{suffix}_live", op, kwargs, partial(compile_trellis_linear_live, **kwargs))
    if op == "trellis_linear_fitq_a8_decode":
        kwargs = {**live_params, "max_rows": min(int(params.get("max_rows", TRELLIS_LIVE_MAX_ROWS)), TRELLIS_LIVE_MAX_ROWS)}
        return (family, f"{suffix}_live", op, kwargs, partial(compile_trellis_linear_a8_decode_live, **kwargs))
    if op in ("trellis_input", "trellis_output"):
        if params.get("groups", 1) not in (1, 4):
            return None
        build = compile_trellis_input_live if op == "trellis_input" else compile_trellis_output_live
        return (family, f"{suffix}_live", op, live_params, partial(build, **live_params))
    return None


def live_twins(work: Iterable[WorkItem], select: Callable[[WorkItem], bool]) -> list[WorkItem]:
    """Live twins of the selected exact-row shared entries, in worklist order, deduplicated.

    Trellis twins follow what the runtime binds (``DenseTrellis`` / ``GroupedTrellis``): a core
    twin needs its matching-group input twin (the non-fused or grouped live chain), an ungrouped
    output twin stands alone as the live egress of a caller-owned F32 accumulator (a fused K8
    core or a K-split rank meet), and a grouped input/output twin is exported only for a
    (width, groups) served by some selected grouped core twin.
    """
    work = list(work)
    fused_stems = frozenset(suffix for _family, suffix, op, *_ in work if op == "trellis_linear_fused")
    existing = {(family, suffix) for family, suffix, *_ in work}
    selected = [(entry, live_twin(entry, fused_stems)) for entry in work
                if entry[2] in SHARED_LIVE_OPS and select(entry)]
    core_inputs = {
        (entry[0], entry[3]["input_features"], entry[3].get("groups", 1),
         str(entry[3].get("codebook", "")).startswith("fitq_"))
        for entry, twin in selected
        if twin is not None and entry[2] in ("trellis_linear", "trellis_linear_fitq_a8_decode")
    }
    grouped_core_outputs = {(entry[0], entry[3]["output_features"], entry[3].get("groups", 1))
                            for entry, twin in selected
                            if twin is not None and entry[2] == "trellis_linear" and entry[3].get("groups", 1) != 1}
    out = []
    for entry, twin in selected:
        if twin is None or (twin[0], twin[1]) in existing:
            continue
        groups = entry[3].get("groups", 1)
        if (entry[2] == "trellis_input"
                and (entry[0], entry[3]["features"], groups, bool(entry[3].get("fitq2_order"))) not in core_inputs):
            continue
        if (entry[2] == "trellis_output" and groups != 1
                and (entry[0], entry[3]["features"], groups) not in grouped_core_outputs):
            continue
        existing.add((twin[0], twin[1]))
        out.append(twin)
    return out


def append_live_twins(work: list, select: Callable[[WorkItem], bool]) -> list[str]:
    """Append the selected shared live twins after every existing program; return their names."""
    twins = live_twins(work, select)
    work += twins
    return [f"{family}_{suffix}" for family, suffix, *_ in twins]
