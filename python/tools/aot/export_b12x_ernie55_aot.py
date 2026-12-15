"""Target-only standalone ERNIE 5.5 Flash programs for the generic AOT table.

Both rank geometries share all non-head-shaped programs. No draft phase,
speculator, shared MLA kernel, or runtime projection conversion is exported.
"""
from collections.abc import Mapping
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer

WIDE_DECODE_ROWS = 128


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


def _validate_dsa_topk_program_if_needed(
    stem: str,
    geometry: Mapping | None = None,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping | None = None,
) -> None:
    if not _is_dsa_topk_candidate(stem, op=op, family=family, params=params, geometry=geometry):
        return
    import _dsa_topk_guard
    _dsa_topk_guard.validate_dsa_topk_program(stem, geometry, op=op, family=family, params=params)


def compile_ernie55_hca_m128_aot(*, heads: int = 64):
    """Compile ERNIE target HCA for decode/verify rows 1..=128 without the row-65 prefill crossover."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass import Float32, Int32, Int64
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd import ernie55_hca as hca

    if heads not in (32, 64):
        raise ValueError("ERNIE target HCA requires 32 or 64 local heads")
    max_splits = hca.DEFAULT_HCA_MAX_SPLITS
    split_chunk = hca.DEFAULT_HCA_SPLIT_CHUNK
    partial_fmt = hca.DEFAULT_HCA_PARTIAL_FMT
    per_row, _, _ = hca.scratch_per_row_bytes(heads, hca.MAIN_HEAD, max_splits, partial_fmt)
    inner = hca._HCALaunch(heads, max_splits=max_splits, split_chunk=split_chunk, partial_fmt=partial_fmt)

    class _HCALaunchM128:
        def __init__(self, base):
            self.hca = base.hca
            self.merge = base.merge
            self.acc_bytes_per_row = base.acc_bytes_per_row

        @cute.jit
        def __call__(
            self,
            q: cute.Pointer,
            positions: cute.Pointer,
            sequence_ids: cute.Pointer,
            compressed_pages: cute.Pointer,
            compressed_cache: cute.Pointer,
            swa_slots: cute.Pointer,
            swa_cache: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            lse: cute.Pointer,
            scratch: cute.Pointer,
            rows: Int32,
            table_stride: Int32,
            device_sm_count: Int32,
            stream: cuda.CUstream,
        ):
            scratch_base = Int64(scratch.toint())
            acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
            lse_part = cute.make_ptr(
                Float32,
                scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.hca(
                q, positions, sequence_ids, compressed_pages, compressed_cache,
                swa_slots, swa_cache, sink, out, lse, acc_part, lse_part,
                rows, table_stride, device_sm_count, stream,
            )
            if cutlass.const_expr(self.merge is not None):
                self.merge(acc_part, lse_part, positions, sink, out, lse, rows, device_sm_count, stream)

    operands = (
        Operand("q", torch.bfloat16, f"[rows,{heads},512]"),
        Operand("positions", torch.int32, "[rows]"),
        Operand("sequence_ids", torch.int32, "[rows]"),
        Operand("compressed_pages", torch.int32, "[sequences,table_stride]"),
        Operand("compressed_cache", torch.uint8, f"[pages,{hca._PAGE_BYTES}]"),
        Operand("swa_slots", torch.int32, f"[rows,{hca._WINDOW}]"),
        Operand("swa_cache", torch.uint8, f"[slots,{hca._WINDOW_SLOT}]"),
        Operand("sink", torch.float32, f"[{heads}]"),
        Operand("out", torch.bfloat16, f"[rows,{heads},512]", "out"),
        Operand("lse", torch.float32, f"[rows,{heads}]", "out"),
        Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch"),
    )
    return compile_program(
        _HCALaunchM128(inner),
        name=f"ernie55_hca_h{heads}_m{WIDE_DECODE_ROWS}",
        operands=operands,
        scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("device_sm_count")),
        geometry={
            "heads": heads,
            "compress_ratio": hca._CHUNK,
            "window": hca._WINDOW,
            "max_splits": max_splits,
            "split_chunk": split_chunk,
            "partial_fmt": partial_fmt,
            "runtime_sm_count": True,
            "max_rows": WIDE_DECODE_ROWS,
        },
        key=(heads, max_splits, split_chunk, partial_fmt, "m128"),
        scratch={"scratch": lambda rows, pr=per_row: int(rows) * pr},
        doc=__doc__,
    )


def compile_ernie55_mla_attention_m128_aot(*, kind):
    """Compile ERNIE MLA-DSA split-K attention for decode/verify rows 1..=128 without row-65 prefill crossover."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from b12x.integration.cuteafd._common import Operand
    from b12x.integration.cuteafd import ernie55_mla_dsa as mla

    kind = mla.canonical_mla_kv_cache(kind)
    layout, dtype, shape = mla._cache_kind(kind)
    max_splits = mla.DEFAULT_MLA_MAX_SPLITS
    split_chunk = mla.DEFAULT_MLA_SPLIT_CHUNK
    partial_fmt = mla.DEFAULT_MLA_PARTIAL_FMT
    per_row, _, _ = mla.scratch_per_row_bytes(mla.HEADS, 512, max_splits, partial_fmt)
    inner = mla._AttentionLaunch(layout, max_splits=max_splits, split_chunk=split_chunk, partial_fmt=partial_fmt)

    class _AttentionLaunchM128:
        def __init__(self, base):
            self.attn = base.attn
            self.merge = base.merge
            self.acc_bytes_per_row = base.acc_bytes_per_row

        @cute.jit
        def __call__(
            self,
            query: cute.Pointer,
            cache: cute.Pointer,
            selected: cute.Pointer,
            lengths: cute.Pointer,
            sink: cute.Pointer,
            latent: cute.Pointer,
            lse: cute.Pointer,
            scratch: cute.Pointer,
            rows: Int32,
            device_sm_count: Int32,
            stream: cuda.CUstream,
        ):
            scratch_base = Int64(scratch.toint())
            acc_part = cute.make_ptr(Float32, scratch_base, cute.AddressSpace.gmem, assumed_align=16)
            lse_part = cute.make_ptr(
                Float32,
                scratch_base + Int64(rows) * Int64(self.acc_bytes_per_row),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.attn(
                query, cache, selected, lengths, sink, latent, lse, acc_part, lse_part,
                rows, device_sm_count, stream,
            )
            if cutlass.const_expr(self.merge is not None):
                self.merge(acc_part, lse_part, lengths, sink, latent, lse, rows, device_sm_count, stream)

    operands = (
        mla._op("query", mla.BF, "[rows,64,576]"),
        mla._op("cache", dtype, shape),
        mla._op("selected", mla.I, "[rows,2176]"),
        mla._op("lengths", mla.I, "[rows]"),
        mla._op("sink", mla.BF, "[64]"),
        mla._op("latent", mla.BF, "[rows,64,512]", "out"),
        mla._op("lse", mla.FP, "[rows,64]", "out"),
        Operand("scratch", mla.U, "[scratch_bytes]", "scratch"),
    )
    return mla._compile(
        _AttentionLaunchM128(inner),
        f"mla_attention_{mla.mla_kv_cache_tag(layout)}_m{WIDE_DECODE_ROWS}",
        operands,
        geometry={
            "heads": 64, "latent": 512, "rope": 64, "union": mla.UNION, "scale": 256 ** -0.5,
            "record_bytes": layout.record_bytes, "kv_cache": kind,
            "max_splits": max_splits, "split_chunk": split_chunk,
            "partial_fmt": partial_fmt, "runtime_sm_count": True,
            "max_rows": WIDE_DECODE_ROWS,
        },
        key=(kind, "m128"),
        scalars=("rows", "device_sm_count"),
        scratch={"scratch": lambda rows, pr=per_row: int(rows) * pr},
    )


def compile_ernie55_index_select_m128_aot(*, max_rows: int = WIDE_DECODE_ROWS, max_context: int):
    """Compile ERNIE top-k index selector locked on decode scorer + 8K folder across rows 1..=128."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from b12x.integration.cuteafd import ernie55_mla_dsa as mla

    if not 1 <= max_rows <= WIDE_DECODE_ROWS or not 1 <= max_context <= 1048576:
        raise ValueError("unsupported m128 selector capacity")

    class _SelectM128(mla._Select):
        @cute.jit
        def __call__(
            self,
            query: cute.Pointer,
            weights: cute.Pointer,
            cache: cute.Pointer,
            positions: cute.Pointer,
            sequence_ids: cute.Pointer,
            pages: cute.Pointer,
            logits: cute.Pointer,
            prefix: cute.Pointer,
            values: cute.Pointer,
            indices: cute.Pointer,
            values_alt: cute.Pointer,
            indices_alt: cute.Pointer,
            selected: cute.Pointer,
            lengths: cute.Pointer,
            rows: Int32,
            width: Int32,
            table_stride: Int32,
            stream: cuda.CUstream,
        ):
            chunk_step = Int32(mla._SELECT_SUPER_CHUNK)
            chunks = (width + chunk_step - Int32(1)) // chunk_step
            for chunk in range(chunks):
                offset = chunk * chunk_step
                extent = cutlass.min(width - offset, chunk_step)
                dec_k_tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
                self.score_decode(
                    query, weights, cache, positions, sequence_ids, pages,
                    logits, values, values_alt, indices_alt, selected, prefix,
                    offset, extent, table_stride, Int32(0),
                ).launch(grid=(dec_k_tiles, rows, 1), block=(128, 1, 1), stream=stream)
                if chunk == 0:
                    self.seed_select_8k(
                        query, weights, cache, sequence_ids, pages,
                        logits, values_alt, indices_alt, selected, prefix,
                        values, indices, extent, width, table_stride, Int32(self.DECODE_BK),
                        cache, values,
                    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
                else:
                    self.fold_chunk_8k(
                        query, weights, cache, sequence_ids, pages,
                        logits, values_alt, indices_alt, selected, prefix,
                        values, indices, offset, extent, width, table_stride, cache,
                    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
            self.union_sorted(
                positions, sequence_ids, pages, indices, selected, lengths, table_stride,
            ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    launch = _SelectM128()
    return mla._compile(
        launch,
        f"index_select_m{max_rows}",
        (
            mla._op("query", mla.BF, "[rows,64,128]"), mla._op("weights", mla.FP, "[rows,64]"),
            mla._op("cache", mla.U, "[pool_tokens,132]"), mla._op("positions", mla.I, "[rows]"),
            mla._op("sequence_ids", mla.I, "[rows]"), mla._op("pages", mla.I, "[sequences,table_stride]"),
            mla._op("logits", mla.FP, f"[rows,{mla.SELECT_CHUNK}]", "scratch"),
            mla._op("prefix", mla.I, "[rows]", "scratch"),
            mla._op("values", mla.FP, "[rows,2048]", "scratch"),
            mla._op("indices", mla.I, "[rows,2048]", "scratch"),
            mla._op("values_alt", mla.FP, "[rows,2048]", "scratch"),
            mla._op("indices_alt", mla.I, "[rows,2048]", "scratch"),
            mla._op("selected", mla.I, "[rows,2176]", "out"),
            mla._op("lengths", mla.I, "[rows]", "out"),
        ),
        geometry={
            "heads": 64, "page_rows": mla.PAGE, "topk": mla.TOPK, "window": mla.WINDOW, "union": mla.UNION,
            "max_rows": max_rows, "max_context": max_context, "smem_candidates": launch.candidates,
            "score_chunk": mla.SELECT_CHUNK, "deterministic": True, "carry_banks": 2,
        },
        key=("chunk_fold_v2_m128", max_rows, max_context, mla.SELECT_CHUNK, launch.candidates),
        scalars=("rows", "width", "table_stride"),
        scratch={
            "logits": lambda rows: max_rows * mla.SELECT_CHUNK * 4,
            "prefix": lambda rows: max_rows * 4,
            "values": lambda rows: max_rows * mla.TOPK * 4,
            "indices": lambda rows: max_rows * mla.TOPK * 4,
            "values_alt": lambda rows: max_rows * mla.TOPK * 4,
            "indices_alt": lambda rows: max_rows * mla.TOPK * 4,
        },
    )


def compile_ernie55_context_score_m128_aot():
    from b12x.integration.cuteafd import ernie55_context as ctx
    geom = {**ctx._selector_geometry(), "max_rows": WIDE_DECODE_ROWS}
    return ctx._compile(
        ctx._Score(parity=True),
        f"context_score_m{WIDE_DECODE_ROWS}",
        (
            ctx._op("query", ctx.BF, "[rows,64,128]"), ctx._op("weights", ctx.FP, "[rows,64]"),
            ctx._op("local_cache", ctx.U, "[local_tokens,132]"), ctx._op("positions", ctx.I, "[rows]"),
            ctx._op("sequence_ids", ctx.I, "[rows]"), ctx._op("pages", ctx.I, "[sequences,table_stride]"),
            ctx._op("logits", ctx.FP, "[rows,2048]", "inout"), ctx._op("tile_bounds", ctx.FP, "[rows,128]", "inout"),
            ctx._op("values_alt", ctx.FP, "[rows,2048]", "inout"),
            ctx._op("indices_alt", ctx.I, "[rows,2048]", "inout"),
            ctx._op("selected", ctx.I, "[rows,2176]", "inout"), ctx._op("prefix", ctx.I, "[rows]", "inout"),
        ),
        scalars=("rows", "width", "table_stride", "offset", "rank"),
        geometry=geom,
        key=("m128",),
    )


def compile_ernie55_context_fold_m128_aot():
    from b12x.integration.cuteafd import ernie55_context as ctx
    geom = {**ctx._selector_geometry(), "max_rows": WIDE_DECODE_ROWS}
    return ctx._compile(
        ctx._Fold(parity=True),
        f"context_fold_m{WIDE_DECODE_ROWS}",
        (
            ctx._op("query", ctx.BF, "[rows,64,128]"), ctx._op("weights", ctx.FP, "[rows,64]"),
            ctx._op("cache0", ctx.U, "[local_tokens,132]"), ctx._op("cache1", ctx.U, "[local_tokens,132]"),
            ctx._op("positions", ctx.I, "[rows]"), ctx._op("sequence_ids", ctx.I, "[rows]"),
            ctx._op("pages", ctx.I, "[sequences,table_stride]"), ctx._op("logits", ctx.FP, "[rows,2048]"),
            ctx._op("tile_bounds", ctx.FP, "[rows,128]"), ctx._op("prefix", ctx.I, "[rows]"),
            ctx._op("values", ctx.FP, "[rows,2048]", "inout"), ctx._op("indices", ctx.I, "[rows,2048]", "inout"),
            ctx._op("values_alt", ctx.FP, "[rows,2048]", "inout"),
            ctx._op("indices_alt", ctx.I, "[rows,2048]", "inout"),
            ctx._op("selected", ctx.I, "[rows,2176]", "inout"), ctx._op("lengths", ctx.I, "[rows]", "out"),
        ),
        scalars=("rows", "width", "table_stride", "offset"),
        geometry=geom,
        key=("m128",),
    )


def compile_ernie55_context_partial_m128_aot(*, kind):
    from b12x.integration.cuteafd import ernie55_context as ctx
    from b12x.integration.cuteafd._common import Operand
    kind = ctx.canonical_mla_kv_cache(kind)
    layout, dtype, shape = ctx._cache_kind(kind)
    per_row, _, _ = ctx.scratch_per_row_bytes(ctx.HEADS, 512, ctx.DEFAULT_MLA_MAX_SPLITS, ctx.DEFAULT_MLA_PARTIAL_FMT)
    return ctx._compile(
        ctx._Partial(layout),
        f"context_partial_{ctx.mla_kv_cache_tag(layout)}_m{WIDE_DECODE_ROWS}",
        (
            ctx._op("query", ctx.BF, "[rows,64,576]"), ctx._op("cache", dtype, shape),
            ctx._op("selected", ctx.I, "[rows,2176]"), ctx._op("lengths", ctx.I, "[rows]"),
            ctx._op("latent", ctx.BF, "[rows,64,512]", "out"), ctx._op("lse", ctx.FP, "[rows,64]", "out"),
            Operand("scratch", ctx.U, "[scratch_bytes]", "scratch"),
        ),
        scalars=("rows", "device_sm_count"),
        geometry={
            "heads": ctx.HEADS, "max_rows": WIDE_DECODE_ROWS, "kv_cache": kind,
            "record_bytes": layout.record_bytes, "max_splits": ctx.DEFAULT_MLA_MAX_SPLITS,
            "split_chunk": ctx.DEFAULT_MLA_SPLIT_CHUNK, "runtime_sm_count": True,
            "partial_fmt": ctx.DEFAULT_MLA_PARTIAL_FMT, "lse_base": 2, "has_sink": False,
        },
        key=(kind, "m128"),
        scratch={"scratch": lambda rows, pr=per_row: int(rows) * pr},
    )


def programs(max_rows, max_context):
    from b12x.integration.cuteafd import (
        dsv4_mhc,
        ernie55_compressor as compressor,
        ernie55_hca as hca,
        ernie55_mhc as mhc,
        ernie55_output as output,
        ernie55_router as router,
    )

    from b12x.integration.cuteafd._common import FLASH

    def entry(name, op, factory, **params):
        return name, op, dict(max_rows=max_rows, **params), partial(factory, **params)

    out = [
        entry("mhc_pre", "mhc_pre", mhc.compile_ernie55_mhc_pre_aot),
        entry("mhc_post", "mhc_post", partial(dsv4_mhc.compile_dsv4_mhc_post_aot, FLASH)),
        entry("mhc_post_pre", "mhc_post_pre", mhc.compile_ernie55_mhc_post_pre_aot),
        entry("mhc_head", "mhc_head", mhc.compile_ernie55_mhc_head_aot),
        entry("swa", "swa_write", compressor.compile_ernie55_swa_write_aot),
        entry("pool", "compressor_pool", compressor.compile_ernie55_compressor_pool_aot),
        entry("commit", "compressor_commit", compressor.compile_ernie55_compressor_commit_aot),
        ("phase_target", "phase", dict(max_rows=max_context, mode="target"),
         partial(output.compile_ernie55_phase_aot, mode="target")),
        entry("router", "router", router.compile_ernie55_router_aot),
        entry("multimax", "multimax", output.compile_ernie55_multimax_aot),
    ]
    for heads in (64, 32):
        out.append(entry(f"hca{heads}", "hca", hca.compile_ernie55_hca_aot, heads=heads))
        for dim in (512, 256):
            for op in ("partial", "apply"):
                out.append(entry(f"vha_{op}_{heads}_{dim}", f"vha_{op}",
                                 getattr(output, f"compile_ernie55_vha_{op}_aot"),
                                 heads=heads, dim=dim))
    for width in (4096, 8192, 16384):
        out.append(entry(f"gate{width}", "gate", output.compile_ernie55_gate_aot, width=width))
    return out


def mla_programs(max_rows, max_context):
    """Published ERNIE MLA/DSA and HCA query ABIs consumed by the resident target."""
    from b12x.integration.cuteafd import ernie55_mla_dsa as mla
    from b12x.integration.cuteafd import ernie55_context as context

    def entry(name, factory, *, capacity=max_rows, **kwargs):
        return "ernie55", name, name, dict(max_rows=capacity, **kwargs), partial(factory, **kwargs)

    out = []
    for stride in (576, 640):
        for kind in mla.MLA_KV_CACHES:
            suffix = f"_s{stride}" if stride == 640 else ""
            out.append(entry(f"mla_rank_pack_{mla.mla_kv_cache_tag(kind)}{suffix}", mla.compile_ernie55_mla_rank_pack_aot,
                             kind=kind, kv_a_stride=stride))
    out.extend([
        entry("mla_phase", mla.compile_ernie55_mla_phase_aot, capacity=max_context),
        entry("mla_q_absorb", mla.compile_ernie55_mla_q_absorb_aot),
        entry("index_project", mla.compile_ernie55_index_project_aot),
        entry("index_post", mla.compile_ernie55_index_post_aot),
        ("ernie55", "index_select", "index_select", dict(max_rows=max_rows, max_context=max_context),
         partial(mla.compile_ernie55_index_select_aot, max_rows=max_rows, max_context=max_context)),
        entry("mla_uv", mla.compile_ernie55_mla_uv_aot),
    ])
    for kind in mla.MLA_KV_CACHES:
        out.append(entry(f"mla_attention_{mla.mla_kv_cache_tag(kind)}", mla.compile_ernie55_mla_attention_aot, kind=kind))
    for op in ("scatter", "score", "fold", "partition", "gather", "combine"):
        capacity = max_rows if op in ("scatter", "gather") else min(64, max_rows)
        out.append(entry(f"context_{op}", getattr(context, f"compile_ernie55_context_{op}_aot"), capacity=capacity))
    for kind in mla.MLA_KV_CACHES:
        out.append(entry(f"context_partial_{mla.mla_kv_cache_tag(kind)}", context.compile_ernie55_context_partial_aot,
                         capacity=min(64, max_rows), kind=kind))
    for heads in (32, 64):
        out.append(entry(f"hca_query_h{heads}", mla.compile_ernie55_hca_query_aot, heads=heads))
    return out + bms_programs(mla, max_rows)


def bms_programs(mla, max_rows):
    """Opt-in BMS pages (``MLA_KV_CACHE=i4m`` / ``i4m:i8``, RFC #402, #418): the latent pre-pass
    per KV-A stride, then per record the shared open-page writer, both seals, the sparse MLA-DSA
    reader and the ContextSplit decode partial and page gather (#482), exactly the names the
    daemon binds (``ernie55_flash/kv.rs`` ``mla_program_names`` and ``mla_bms_programs``,
    ``programs.rs`` ``context_contracts``). ERNIE takes no ``*_live`` twins. A pin without the
    ERNIE BMS kernels exports none of them, so a BMS launch keeps failing closed."""
    if not hasattr(mla, "ernie55_bms_program_inventory"):
        return []
    inventory = mla.ernie55_bms_program_inventory(include_bms=True, max_rows=max_rows,
                                                  decode_rows=min(64, max_rows), include_live=False)
    return [("ernie55", name.removeprefix("ernie55_"), name.removeprefix("ernie55_"), dict(max_rows=capacity), build)
            for name, (capacity, build) in inventory.items()]


def wide_decode_programs(wide_rows, max_context):
    """Additive ``ernie55f_*_m128`` target decode programs preserving split-K HCA across 1..=128."""
    r = int(wide_rows)
    if r != WIDE_DECODE_ROWS:
        raise ValueError(f"ERNIE wide decode expects {WIDE_DECODE_ROWS} rows, got {r}")
    del max_context
    return [
        (f"hca{heads}_m{r}", "hca", dict(max_rows=r, heads=heads),
         partial(compile_ernie55_hca_m128_aot, heads=heads))
        for heads in (64, 32)
    ]


def mla_wide_decode_programs(wide_rows, max_context):
    """Additive ``ernie55_*_m128`` MLA/DSA + ContextSplit decode programs invariant across 1..=128."""
    from b12x.integration.cuteafd import ernie55_context as context
    from b12x.integration.cuteafd import ernie55_mla_dsa as mla

    r = int(wide_rows)
    if r != WIDE_DECODE_ROWS:
        raise ValueError(f"ERNIE MLA wide decode expects {WIDE_DECODE_ROWS} rows, got {r}")

    def entry(name, op, factory, **kwargs):
        return "ernie55", name, op, dict(max_rows=r, **kwargs), partial(factory, **kwargs)

    out = [
        ("ernie55", f"index_select_m{r}", "index_select", dict(max_rows=r, max_context=max_context),
         partial(compile_ernie55_index_select_m128_aot, max_rows=r, max_context=max_context)),
    ]
    for kind in mla.MLA_KV_CACHES:
        tag = mla.mla_kv_cache_tag(kind)
        out.append(entry(f"mla_attention_{tag}_m{r}", f"mla_attention_{tag}",
                         compile_ernie55_mla_attention_m128_aot, kind=kind))
    out.extend([
        entry(f"context_score_m{r}", "context_score", compile_ernie55_context_score_m128_aot),
        entry(f"context_fold_m{r}", "context_fold", compile_ernie55_context_fold_m128_aot),
        entry(f"context_partition_m{r}", "context_partition", context.compile_ernie55_context_partition_aot),
        entry(f"context_combine_m{r}", "context_combine", context.compile_ernie55_context_combine_aot),
    ])
    for kind in mla.MLA_KV_CACHES:
        tag = mla.mla_kv_cache_tag(kind)
        out.append(entry(f"context_partial_{tag}_m{r}", f"context_partial_{tag}",
                         compile_ernie55_context_partial_m128_aot, kind=kind))
    return out


def main():
    """Emit a standalone native-table package pending the serialized F4 merge.

    Use the shared ABI validation and table conventions; do not change the
    global exporter or enable release/default production scopes here.
    """
    import argparse
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capability", type=int, choices=(120, 121), required=True)
    parser.add_argument("--max-rows", type=int, default=4096)
    parser.add_argument("--max-context", type=int, default=1048576)
    parser.add_argument("--dense-trellis", action="store_true", help="include SM120 target K6/K8 projections")
    args = parser.parse_args()
    if not 0 < args.max_rows <= 4096 or not 0 < args.max_context <= 1048576:
        parser.error("unsupported row or position capacity")
    if args.dense_trellis and args.max_rows != 4096:
        parser.error("dense trellis uses the shared 4096-row contract")
    if args.dense_trellis and args.capability != 120:
        parser.error("dense coordinator projections are SM120 only")
    if os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        parser.error("offline export requires CUDA_VISIBLE_DEVICES to be empty")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    from export_b12x_dsv4_aot import native_scalar_abi, program_minimum_sms, validate_table_residency
    import torch

    describe_target(args.capability)
    capability = [12, args.capability % 10]
    manifest = {
        "schema": 1, "capability": capability,
        "sparkinfer_revision": _pinned_sparkinfer.REVISION,
        "capacities": {"decode_rows": args.max_rows, "prefill_rows": args.max_rows,
                       "max_context": args.max_context},
        "families": {"ernie55f": {"hidden": 4096, "local_heads": [64, 32],
                                 "hca_dim": 512, "mla_value_dim": 256, "target_only": True}},
        "family_capacities": {"ernie55f": {"max_context": args.max_context}},
        "programs": [],
    }
    work = [("ernie55f", *item) for item in programs(args.max_rows, args.max_context)]
    if args.dense_trellis:
        from export_b12x_dense_trellis_k6_aot import ERNIE55F_TARGET_SHAPES, programs_for_shapes, row_policies, shapes_for
        target_geometry = {shape[1:4] for shape in ERNIE55F_TARGET_SHAPES}
        shapes = [shape for shape in shapes_for(("ernie55f",)) if shape[1:4] in target_geometry]
        rows = [row for row in row_policies(("ernie55f",))
                if (row["input_features"], row["output_features"], row["sharded_side"]) in target_geometry]
        manifest["families"]["dense_trellis_k6"] = {
            "abi_version": 1, "architectures": ["ernie55f"],
            "row_policies": rows, "measured_not_exported": ["tiled_mcg"],
        }
        work += [("dense_trellis_k6", *item) for item in programs_for_shapes(shapes, input_dtype="bf16")]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    includes, entries = [], []
    for family, suffix, op, params, factory in work:
        label = f"{family}_{suffix}"
        if len(label.encode("utf-8")) >= 128:
            raise ValueError(f"{label}: native program name exceeds the 127-byte ABI")
        capacity = params["max_rows"]
        with exportable_compilation():
            program = factory()
            scratch = program.scratch_bytes(capacity)
            raw_geometry = getattr(program, "geometry", None)
            geometry = dict(raw_geometry) if isinstance(raw_geometry, Mapping) else None
            if geometry is not None:
                validate_table_residency(label, geometry)
            _validate_dsa_topk_program_if_needed(label, geometry, op=op, family=family, params=params)
            if geometry is None:
                geometry = dict(program.geometry)
            program.export_to_c(str(output), label, "cuteafd_" + label)
        header = output / f"{label}.h"
        checked = validate_exported_header(program, header, "cuteafd_" + label)
        abi = program.abi
        kinds, scalars = native_scalar_abi(label, geometry, abi["scalars"])
        if checked["argument_count"] != len(abi["pointers"]) + len(kinds) + 1:
            raise ValueError(f"{label}: header argument count disagrees with ABI")
        manifest["programs"].append({
            "name": label, "family": family, "op": op, "params": params, "geometry": geometry,
            "pointers": [dict(zip(("name", "dtype", "shape", "role"), p)) for p in abi["pointers"]],
            "scalars": [dict(zip(("name", "type"), s)) for s in scalars],
            "scratch_bytes_at_capacity": scratch, "capacity_rows": capacity,
            "entry": checked["symbol"],
            "object_sha256": hashlib.sha256((output / f"{label}.o").read_bytes()).hexdigest(),
        })
        includes.append(f'#include "{label}.h"')
        entries.append(f'{{"{label}", _mlir_cuteafd_{label}_cuda_init, '
                       f'_mlir_cuteafd_{label}_cuda_load_to_device, {checked["symbol"]}, '
                       f'{len(abi["pointers"])}, "{kinds}", {program_minimum_sms(label, geometry)}}}')
        print(f"exported {label}", flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline ERNIE AOT export initialized CUDA")
    (output / "dsv4_programs.h").write_text("\n".join([
        "#pragma once", *includes, f"#define CUTEAFD_DSV4_CC_MINOR {capability[1]}",
        "#define CUTEAFD_DSV4_PROGRAMS " + ", ".join(entries), "",
    ]))
    (output / "dsv4_programs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
