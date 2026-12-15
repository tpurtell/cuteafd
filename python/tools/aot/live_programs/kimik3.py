"""Zero-waste ``*_live`` decode/verify AOT program definitions for Kimi K3 / K3.1 (#300 / #316).

Namespace ``kimik3`` (``--live-rows kimik3``; in the default ``CUTEAFD_LIVE_ROW_FAMILIES`` since
``#316`` qualification).
"""

from __future__ import annotations

import dataclasses
from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext

# Canonical K2 integer MLA KV formats (matching export_b12x_dsv4_aot.MLA_KV_FORMATS).
# Kimi uses BF16 and FP8 as baseline records; integer records insert ``_{tag}``
# where FP8 uses ``_fp8``.
_KIMI_INT_KV_FORMATS = {
    "i8": ("i8:bf16", "i8"),
    "i8:i8": ("i8:i8", "i8_i8"),
    "i4": ("i4:bf16", "i4"),
    "i4:i8": ("i4:i8", "i4_i8"),
}

_KIMI_WIDE_BF16_SHAPES = frozenset({
    (6144, 7168),
    (7168, 3072),
    (7168, 6144),
})

# Kimi vocabulary head runs eager outside bucketed decode graphs (ExactRowOutsideGraph).
_KIMI_LM_HEAD_OUTPUTS = 163840


def _bootstrap_pinned_sparkinfer() -> None:
    """Verify and prepend CUTEAFD's pinned SparkInfer tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401


def _guarded_dsa_topk_compile(compile_fn, geometry, /, **kwargs):
    """Lazy-import ``_dsa_topk_guard`` strictly on DSA top-k compilation paths."""
    import _dsa_topk_guard
    return _dsa_topk_guard.guarded_dsa_topk_compile(compile_fn, geometry, **kwargs)


def _kimi_int_records(kv_caches) -> list[tuple[str, str]]:
    """Return requested K2 integer MLA records as ``(canonical_kv_cache, rust_tag)``."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for kv in kv_caches:
        if kv in ("bf16", "fp8"):
            continue
        if kv not in _KIMI_INT_KV_FORMATS:
            raise ValueError(f"unsupported Kimi MLA KV cache format: {kv!r}")
        if kv not in seen:
            seen.add(kv)
            out.append(_KIMI_INT_KV_FORMATS[kv])
    return out


def _decode_caps(decode_rows: int) -> list[int]:
    """Exported Kimi decode/verify row capacities (``decode_rows`` plus additive ``128``)."""
    rows = int(decode_rows)
    if rows <= 0:
        raise ValueError(f"invalid Kimi decode_rows: {decode_rows!r}")
    return [rows, 128] if rows < 128 else [rows]


def _require_packed_integer_cache_operand(g, operand) -> None:
    import torch

    if (
        operand is None
        or operand.name != "cache"
        or operand.dtype != torch.uint8
        or operand.role != "inout"
        or operand.shape != f"[pages,64,{g.record_bytes}]"
    ):
        raise RuntimeError("Kimi packed integer rank-norm live requires the format-aware cache ABI")


def kimik3_shared_live_programs():
    """Shared K3 / K3.1 residual, Situ, BF16 FFN, RMSNorm, and latent ``*_live`` programs.

    Router scores and expert input quantization remain eager outside CUDA graphs
    (per #316 / AUDIT.md) and intentionally have no ``*_live`` entries.
    """
    _bootstrap_pinned_sparkinfer()

    def build_residual(params):
        from b12x.integration.cuteafd import kimi_residual

        return kimi_residual.compile_kimi_attn_res_rmsnorm_aot(**params)

    def build_stream(params):
        from b12x.integration.cuteafd import kimi_residual

        return kimi_residual.compile_kimi_attn_res_stream_aot(**params)

    def build_situ(width: int):
        from b12x.integration.cuteafd import kimi_residual

        return kimi_residual.compile_kimi_situ_aot(intermediate=width, live_rows=True)

    def build_projection(params):
        from b12x.integration.cuteafd import pointwise

        return pointwise.compile_bf16_projection_aot(**params)

    def build_norm(width: int):
        from b12x.integration.cuteafd import kimi_residual

        return kimi_residual.compile_kimi_rmsnorm_aot(hidden=width, live_rows=True)

    out = []
    sites = [(1, "keep", True, False)]
    sites.extend(
        (c, mode, append, True)
        for c in range(2, 10)
        for mode, append in (("add", False), ("replace", False), ("keep", False))
    )
    sites.extend((c, "add", True, True) for c in range(2, 9))
    for candidates, mode, append, mix in sites:
        params = dict(
            hidden=7168,
            candidates=candidates,
            prefix_mode=mode,
            append=append,
            has_mix=mix,
            live_rows=True,
        )
        name = f"attn_res_c{candidates}_{mode}" + ("_append" if append else "") + "_live"
        out.append((name, "attn_res_rmsnorm", params, lambda kw=params: build_residual(kw)))
    for candidates in range(2, 10):
        params = dict(hidden=7168, candidates=candidates, live_rows=True)
        out.append((
            f"attn_res_stream_c{candidates}_live",
            "attn_res_stream",
            params,
            lambda kw=params: build_stream(kw),
        ))
    for width in (3072, 6144, 16896, 33792):
        out.append((
            f"situ_i{width}_live",
            "situ",
            {"intermediate": width, "live_rows": True},
            lambda w=width: build_situ(w),
        ))
        for op, base in (
            ("gate_up", {"width": 7168, "outputs": 2 * width}),
            ("down", {"width": width, "outputs": 7168}),
        ):
            params = {**base, "live_rows": True}
            if (params["outputs"], params["width"]) in _KIMI_WIDE_BF16_SHAPES:
                params["wide"] = True
            out.append((
                f"ffn_{op}_i{width}_live",
                "bf16_projection",
                params,
                lambda kw=params: build_projection(kw),
            ))
        comp_params = {"width": 7168, "outputs": 2 * width, "compensated": True, "live_rows": True}
        out.append((
            f"ffn_gate_up_i{width}_comp_live",
            "bf16_projection",
            comp_params,
            lambda kw=comp_params: build_projection(kw),
        ))
    for width in (3584, 7168):
        out.append((
            f"rmsnorm_h{width}_live",
            "rmsnorm",
            {"hidden": width, "live_rows": True},
            lambda w=width: build_norm(w),
        ))
    for stem, width, outputs in (
        ("latent_down_live", 7168, 3584),
        ("latent_up_live", 3584, 7168),
    ):
        params = {"width": width, "outputs": outputs, "wide": True, "live_rows": True}
        out.append((stem, "bf16_projection", params, lambda kw=params: build_projection(kw)))
    return out


def kimik3_stock_projection_live_programs(decode_rows: int):
    """Shared K3 / K3.1 stock BF16 MLA decode/verify projection ``*_live`` programs."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.kimi_mla import (
        compile_kimi_mla_stock_qkv_aot,
        compile_kimi_mla_stock_query_aot,
    )

    out = []
    for rows in _decode_caps(decode_rows):
        qkv_params = {"max_rows": rows, "live_rows": True}
        out.append((
            f"mla_stock_qkv_m{rows}_live",
            "mla_stock_qkv",
            qkv_params,
            partial(compile_kimi_mla_stock_qkv_aot, **qkv_params),
        ))
        for heads in (48, 96):
            q_params = {"max_rows": rows, "heads": heads, "live_rows": True}
            out.append((
                f"mla_stock_query_h{heads}_m{rows}_live",
                "mla_stock_query",
                q_params,
                partial(compile_kimi_mla_stock_query_aot, **q_params),
            ))
    return out


def kimik3_stock_packed_rank_norm_live_programs(k31: bool, kv_caches=("fp8",)):
    """Stock packed rank-norm ``*_live`` writers (BF16, FP8, plus requested K2 integer records)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_mla_packed_rank_norm_aot,
    )

    eps = 1e-5 if k31 else 1e-6
    out = []
    for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
        g = KimiMlaGeometry(norm_eps=eps, kv_cache=cache)
        out.append((
            f"mla_packed_rank_norm{suffix}_m4096_live",
            "mla_packed_rank_norm",
            {"max_rows": 4096, "kv_cache": cache, "norm_eps": eps, "live_rows": True},
            partial(compile_kimi_mla_packed_rank_norm_aot, g, max_rows=4096, live_rows=True),
        ))

    def build_int(cache: str):
        g = KimiMlaGeometry(norm_eps=eps, kv_cache=cache)
        program = compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096, live_rows=True)
        operand = next((o for o in program.operands if o.name == "cache"), None)
        _require_packed_integer_cache_operand(g, operand)
        return program

    for cache, tag in _kimi_int_records(kv_caches):
        out.append((
            f"mla_packed_rank_norm_{tag}_m4096_live",
            "mla_packed_rank_norm",
            {"max_rows": 4096, "kv_cache": cache, "norm_eps": eps, "live_rows": True},
            partial(build_int, cache),
        ))
    return out


def kimik3_context_live_programs(decode_rows: int, max_context: int, kv_caches=("fp8",)):
    """K3 context-split ``*_live`` programs: h48 combine plus owned-page h96->h48 partials."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split, kimi_mla

    tiles = (8, 16)
    caches = [("bf16", ""), ("fp8", "_fp8")] + [
        (kernel, f"_{tag}") for kernel, tag in _kimi_int_records(kv_caches)
    ]

    def build_partial(cache: str, rows: int, begin: int, tile: int, routes: list[int]):
        g = kimi_mla.KimiMlaGeometry(kv_cache=cache)
        program = kimi_mla.compile_kimi_mla_partial_aot(
            g,
            max_rows=rows,
            max_context=max_context,
            head_begin=begin,
            head_count=48,
            num_splits=16,
            device_splits=True,
            per_row_splits=True,
            heads_per_tile=tile,
            live_rows=True,
        )
        return dataclasses.replace(
            program,
            geometry={**program.geometry, "context_heads_per_tile": routes},
        )

    out = [
        (
            "lse_combine2_live",
            "lse_combine2",
            {"heads": 48, "has_sink": False, "live_rows": True},
            lambda: context_split.compile_lse_combine2_aot(
                heads=48, has_sink=False, live_rows=True
            ),
        ),
    ]
    for rows in _decode_caps(decode_rows):
        routes = [kimi_mla.kimi_context_heads_per_tile(rows=r) for r in range(1, rows + 1)]
        if not routes or any(tile != 8 for tile in routes):
            raise ValueError("Kimi Context tile policy must be constant t8")
        for cache, cache_suffix in caches:
            for begin in (0, 48):
                for tile in tiles:
                    out.append((
                        f"mla_partial{cache_suffix}_h{begin}_t{tile}_m{rows}_live",
                        "mla_partial",
                        {
                            "max_rows": rows,
                            "max_context": max_context,
                            "head_begin": begin,
                            "head_count": 48,
                            "num_splits": 16,
                            "device_splits": True,
                            "per_row_splits": True,
                            "heads_per_tile": tile,
                            "kv_cache": cache,
                            "live_rows": True,
                        },
                        partial(build_partial, cache, rows, begin, tile, routes),
                    ))
    return out


def kimik3_live_decode_programs(g, decode_rows: int, max_context: int, kv_caches=("fp8",)):
    """Zero-waste ``*_live`` decode/verify programs for Kimi K3 (``kimik3_*_live``)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf, kimi_mla

    caches = [("bf16", ""), ("fp8", "_fp8")] + [
        (kernel, f"_{tag}") for kernel, tag in _kimi_int_records(kv_caches)
    ]
    out = []
    for rows in _decode_caps(decode_rows):
        kda_params = {
            "max_rows": rows,
            "output_kind": "norm",
            "decode": True,
            "bf16_wide": False,
            "live_rows": True,
        }
        out.append((
            f"kda_m{rows}_live",
            "kda",
            kda_params,
            lambda kw=kda_params: glmf.compile_glmf_kda_aot(g, **kw),
        ))
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            mla_out_g = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache="bf16")
            out.append((
                f"mla_output{suffix}_m{rows}_live",
                "mla_output",
                {"max_rows": rows, "heads": heads, "live_rows": True},
                lambda r=rows, geom=mla_out_g: kimi_mla.compile_kimi_mla_output_aot(
                    geom, max_rows=r, live_rows=True
                ),
            ))
            for cache, cache_suffix in caches:
                for mode in ("decode", "verify"):
                    out.append((
                        f"dense_mla_{mode}{suffix}{cache_suffix}_m{rows}_live",
                        "dense_mla",
                        {
                            "mode": mode,
                            "max_rows": rows,
                            "heads": heads,
                            "kv_cache": cache,
                            "live_rows": True,
                        },
                        lambda m=mode, r=rows, h=heads, c=cache: kimi_mla.compile_kimi_dense_mla_aot(
                            kimi_mla.KimiMlaGeometry(heads=h, kv_cache=c),
                            max_rows=r,
                            max_context=max_context,
                            mode=m,
                            live_rows=True,
                        ),
                    ))
    out.extend(kimik3_context_live_programs(decode_rows, max_context, kv_caches))
    out.extend(kimik3_shared_live_programs())
    out.extend(kimik3_stock_projection_live_programs(decode_rows))
    out.extend(kimik3_stock_packed_rank_norm_live_programs(False, kv_caches))
    return out


def kimik31_live_decode_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` decode/verify programs for Kimi K3.1 (``kimik31_*_live``)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split, glmf, kimi_dsa, kimi_mla

    index = kimi_dsa.KimiDsaGeometry()
    pages = (int(max_context) + int(page_rows) - 1) // int(page_rows)
    caches = [("bf16", ""), ("fp8", "_fp8")] + [
        (kernel, f"_{tag}") for kernel, tag in _kimi_int_records(kv_caches)
    ]

    def selector(compile_topk, params, *, stem):
        program = _guarded_dsa_topk_compile(
            compile_topk,
            index,
            stem=stem,
            scored_logical=stem.startswith("scored_index_topk"),
            **params,
        )
        return dataclasses.replace(program, geometry={**program.geometry, **params})

    out = [
        (
            "lse_combine2_live",
            "lse_combine2",
            {"heads": 48, "has_sink": False, "live_rows": True},
            lambda: context_split.compile_lse_combine2_aot(
                heads=48, has_sink=False, live_rows=True
            ),
        ),
        (
            "dsa_candidate_merge_live",
            "dsa_candidate_merge",
            {"topk": 2048, "live_rows": True},
            lambda: context_split.compile_dsa_candidate_merge_aot(topk=2048, live_rows=True),
        ),
    ]
    for rows in _decode_caps(decode_rows):
        kda_params = {
            "max_rows": rows,
            "output_kind": "norm",
            "decode": True,
            "bf16_wide": False,
            "live_rows": True,
        }
        out.append((
            f"kda_m{rows}_live",
            "kda",
            kda_params,
            lambda kw=kda_params: glmf.compile_glmf_kda_aot(g, **kw),
        ))
        out.append((
            f"index_producer_m{rows}_live",
            "index_producer",
            {"max_rows": rows, "live_rows": True},
            lambda r=rows: kimi_dsa.compile_kimi_index_producer_aot(
                index, max_rows=r, live_rows=True
            ),
        ))
        for stem, compile_topk in (
            ("index_topk", kimi_dsa.compile_kimi_index_topk_aot),
            ("scored_index_topk", kimi_dsa.compile_kimi_context_index_topk_aot),
        ):
            params = {
                "max_rows": rows,
                "max_pages": pages,
                "mode": "decode",
                "live_rows": True,
            }
            out.append((
                f"{stem}_decode_m{rows}_live",
                stem,
                params,
                lambda fn=compile_topk, kw=params, label=f"{stem}_decode_m{rows}_live": selector(
                    fn, kw, stem=label
                ),
            ))
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            mla_out_g = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache="bf16", norm_eps=1e-5)
            out.append((
                f"mla_output{suffix}_m{rows}_live",
                "mla_output",
                {"max_rows": rows, "heads": heads, "kv_cache": "bf16", "live_rows": True},
                lambda r=rows, geom=mla_out_g: kimi_mla.compile_kimi_mla_output_aot(
                    geom, max_rows=r, live_rows=True
                ),
            ))
            for cache, cache_suffix in caches:
                params = {
                    "max_rows": rows,
                    "heads": heads,
                    "kv_cache": cache,
                    "live_rows": True,
                }
                out.append((
                    f"sparse_mla{suffix}{cache_suffix}_m{rows}_live",
                    "sparse_mla",
                    params,
                    lambda r=rows, h=heads, c=cache: kimi_dsa.compile_kimi_sparse_mla_aot(
                        kimi_mla.KimiMlaGeometry(heads=h, kv_cache=c, norm_eps=1e-5),
                        max_rows=r,
                        row_chunk_size=index.sparse_mla_row_chunk_size,
                        live_rows=True,
                    ),
                ))
                if heads == 96:
                    for begin in (0, 48):
                        out.append((
                            f"sparse_mla_partial{cache_suffix}_h{begin}_m{rows}_live",
                            "sparse_mla_partial",
                            {**params, "head_begin": begin, "head_count": 48},
                            lambda r=rows, c=cache, b=begin: kimi_dsa.compile_kimi_sparse_mla_partial_aot(
                                kimi_mla.KimiMlaGeometry(heads=96, kv_cache=c, norm_eps=1e-5),
                                max_rows=r,
                                head_begin=b,
                                row_chunk_size=index.sparse_mla_row_chunk_size,
                                live_rows=True,
                            ),
                        ))
    out.extend(kimik3_stock_packed_rank_norm_live_programs(True, kv_caches))
    return out


def kimi_split_live_programs(decode_rows: int, kv_caches=("fp8",)):
    """Unprefixed ``kimi_split`` ``*_live`` decode/verify programs.

    Uses ``family="kimi_split"`` so ``export_b12x_dsv4_aot.program_stem`` emits
    each suffix verbatim without adding a family prefix.
    """
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd._kda_contract import KDAGeometry
    from b12x.integration.cuteafd.glmf import compile_glmf_kda_aot
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry
    from b12x.integration.cuteafd.kimi_split import (
        compile_kimi_kda_core_aot,
        compile_kimi_mla_gate_output_aot,
        compile_kimi_mla_query_aot,
        compile_kimi_mla_rank_norm_aot,
    )
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    caps = _decode_caps(decode_rows)
    caches = [("bf16", ""), ("fp8", "_fp8")] + [
        (kernel, f"_{tag}") for kernel, tag in _kimi_int_records(kv_caches)
    ]
    out = [
        (
            "kda_output_h96_live",
            "kimi_split",
            {"max_rows": 4096, "width": 12288, "outputs": 7168, "live_rows": True},
            partial(compile_bf16_projection_aot, width=12288, outputs=7168, live_rows=True),
        ),
    ]
    for rows in caps:
        kg96 = KDAGeometry(hidden=7168, kda_heads=96)
        out.append((
            f"kda_fused_h96_m{rows}_live",
            "kimi_split",
            {"max_rows": rows, "heads": 96, "decode": True, "live_rows": True},
            partial(
                compile_glmf_kda_aot,
                kg96,
                max_rows=rows,
                output_kind="norm",
                decode=True,
                live_rows=True,
            ),
        ))
        for heads in (48, 96):
            kg = KDAGeometry(hidden=7168, kda_heads=heads)
            out.append((
                f"kda_core_h{heads}_m{rows}_live",
                "kimi_split",
                {"max_rows": rows, "heads": heads, "decode": True, "live_rows": True},
                partial(compile_kimi_kda_core_aot, kg, max_rows=rows, decode=True, live_rows=True),
            ))
            for prefix, eps in (("", 1e-6), ("kimik31_", 1e-5)):
                mg = KimiMlaGeometry(heads=heads, norm_eps=eps)
                for stem, compiler in (
                    ("mla_query", compile_kimi_mla_query_aot),
                    ("mla_gate_output", compile_kimi_mla_gate_output_aot),
                ):
                    out.append((
                        f"{prefix}{stem}_h{heads}_m{rows}_live",
                        "kimi_split",
                        {"max_rows": rows, "heads": heads, "norm_eps": eps, "live_rows": True},
                        partial(compiler, mg, max_rows=rows, live_rows=True),
                    ))
    for prefix, eps in (("", 1e-6), ("kimik31_", 1e-5)):
        for cache, cache_suffix in caches:
            for stride in (576, 640):
                out.append((
                    f"{prefix}mla_rank_norm_kv{stride}{cache_suffix}_m4096_live",
                    "kimi_split",
                    {
                        "max_rows": 4096,
                        "kv_stride": stride,
                        "kv_cache": cache,
                        "norm_eps": eps,
                        "live_rows": True,
                    },
                    lambda c=cache, e=eps, s=stride: compile_kimi_mla_rank_norm_aot(
                        KimiMlaGeometry(kv_cache=c, norm_eps=e),
                        max_rows=4096,
                        kv_stride=s,
                        live_rows=True,
                    ),
                ))
    return out


def kimik3_fused_k8_live_programs(*, families=("kimik3",), max_rows: int = 4096):
    """Zero-waste ``*_live`` fused K8 decode programs for Kimi ``k8-compact`` body cores.

    Mirrors ``glm.glm_fused_k8_live_programs`` over Kimi's fused K8 body geometries
    (excluding ``lm_head``, which runs eager outside bucketed decode graphs) without
    modifying the shared trellis exporter.
    """
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    import export_b12x_dense_trellis_k6_aot as dense_aot

    built = tuple(f for f in families if f != "ergo")
    kimi_keys = {
        dense_aot._key(item)
        for item in dense_aot.shapes_for(("kimik3",))
        if dense_aot._bits(item) == 8 and item[2] != _KIMI_LM_HEAD_OUTPUTS
    }
    shared = dense_aot.shared_codebooks(built)
    result = []
    seen: set[str] = set()
    fused_rows = min(max_rows, dense_aot.FUSED_K8_MAX_ROWS)
    for item in dense_aot.shapes_for(built):
        if dense_aot._key(item) not in kimi_keys:
            continue
        name, k, n, side = item[:4]
        if dense_aot._bits(item) != 8 or (k, n, side) in dense_aot.FUSED_K8_EXCLUDED:
            continue
        fused_odt = (
            "raw_f32"
            if side == 2
            else dense_aot.output_dtype(k, n, side, dense_aot.F32_OUTPUTS)
        )
        for codebook in dense_aot._fused_codebooks(name, shared):
            stem = f"trellis_{name}_{codebook}_k8_fused_live"
            if stem in seen:
                continue
            seen.add(stem)
            params = dict(
                input_features=k,
                output_features=n,
                bits=8,
                codebook=codebook,
                sharded_side=side,
                max_rows=fused_rows,
                input_dtype="bf16",
                output_dtype=fused_odt,
                live_rows=True,
            )
            result.append((
                stem,
                "trellis_linear_fused",
                params,
                partial(compile_trellis_linear_fused_aot, **params),
            ))
    return result


def _kimik3_shared_live_selector(*, include_native: bool, include_dense: bool):
    """Build a selector for ``live_programs._shared.append_live_twins`` (#309).

    Selects Kimi body shapes across:
    - ``native_attention`` (FP8 W8A16 body projections, ``m64`` and ``m4096``, BF16/F32),
    - ``draft_bf16`` (partial-MC BF16 ``q_b_proj`` / ``o_proj`` body projections), and
    - ``dense_trellis_k6`` (non-fused K6 body cores, grouped KDA ``_g4_live`` K6/K8 cores,
      input widths, and body output egress including ``_g4_live``).
    Excludes ``lm_head`` (``output_features == 163840``), prefill ``_a8`` / ``_static``
    schedules, and ungrouped K8 cores covered by fused K8 programs.
    """
    from live_programs._shared import DRAFT_BF16_SUFFIX, NATIVE_FP8_SUFFIX

    fp8_body_shapes: set[tuple[int, int]] = set()
    bf16_body_shapes: set[tuple[int, int]] = set()
    if include_native:
        import export_b12x_dsv4_aot as dsv4_aot

        native_attn = dsv4_aot.native_attention_shapes()["kimik3"]
        fp8_body_shapes = native_attn | dsv4_aot.mc_fp8_core_shapes()["kimik3"]
        bf16_body_shapes = {(k, n) for n, k in native_attn}

    trellis_body_keys: set[tuple[int, int, int, int]] = set()
    trellis_body_inputs: set[int] = set()
    trellis_body_outputs: set[tuple[int, str]] = set()
    if include_dense:
        import export_b12x_dense_trellis_k6_aot as dense_aot

        for item in dense_aot.shapes_for(("kimik3",)):
            _name, k, n, side = item[:4]
            if n == _KIMI_LM_HEAD_OUTPUTS:
                continue
            bits = dense_aot._bits(item)
            trellis_body_keys.add((k, n, side, bits))
            trellis_body_inputs.add(k)
            trellis_body_outputs.add((n, dense_aot.output_dtype(k, n, side, dense_aot.F32_OUTPUTS)))

    def select(entry) -> bool:
        family, suffix, op, params, *_ = entry
        if include_native and family == "native_attention" and op == "attention_projection":
            match = NATIVE_FP8_SUFFIX.fullmatch(suffix)
            return match is not None and (int(match.group(1)), int(match.group(2))) in fp8_body_shapes
        if include_native and family == "draft_bf16" and op == "bf16_projection":
            match = DRAFT_BF16_SUFFIX.fullmatch(suffix)
            return match is not None and (int(match.group(1)), int(match.group(2))) in bf16_body_shapes
        if include_dense and family == "dense_trellis_k6":
            if op == "trellis_linear":
                key = (
                    params.get("input_features"),
                    params.get("output_features"),
                    params.get("sharded_side", 1),
                    params.get("bits", 6),
                )
                return key in trellis_body_keys
            if op == "trellis_input":
                return params.get("features") in trellis_body_inputs
            if op == "trellis_output":
                return (params.get("features"), params.get("output_dtype")) in trellis_body_outputs
        return False

    return select


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append Kimi K3 / K3.1 ``*_live`` decode programs for the active geometries."""
    geometries = ctx.geometries
    wants_k3 = "kimik3" in geometries
    wants_k31 = "kimik31" in geometries
    wants_split = "kimi_split" in geometries
    wants_dense = "dense_trellis_k6" in geometries and "kimik3" in ctx.dense_families
    wants_native = "native_attention" in geometries or wants_k3 or wants_k31
    if not (wants_k3 or wants_k31 or wants_split or wants_dense or wants_native):
        return
    _bootstrap_pinned_sparkinfer()
    context_split_only = bool(getattr(ctx.args, "context_split_only", False))
    existing = {(family, stem) for family, stem, *_ in work}

    def extend_unique(family: str, items) -> None:
        for item in items:
            key = (family, item[0])
            if key not in existing:
                work.append((family, *item))
                existing.add(key)

    if wants_k3 or wants_k31:
        from b12x.integration.cuteafd._kda_contract import KDAGeometry

        kimi_kda = KDAGeometry(hidden=7168, kda_heads=48)
        if wants_k3:
            extent = ctx.geometry_context("kimik3", ctx.max_context)
            kv = ctx.kv_caches.get("kimik3", ("fp8",))
            if context_split_only:
                extend_unique("kimik3", kimik3_context_live_programs(ctx.decode_rows, extent, kv))
            else:
                extend_unique(
                    "kimik3",
                    kimik3_live_decode_programs(kimi_kda, ctx.decode_rows, extent, kv),
                )
        if wants_k31:
            extent = ctx.geometry_context("kimik31", ctx.max_context)
            kv = ctx.kv_caches.get("kimik31", ("fp8",))
            if not context_split_only:
                extend_unique(
                    "kimik31",
                    kimik31_live_decode_programs(
                        kimi_kda,
                        ctx.decode_rows,
                        extent,
                        kv,
                        page_rows=ctx.page_rows,
                    ),
                )
                if not wants_k3:
                    extend_unique("kimik3", kimik3_shared_live_programs())
                    extend_unique("kimik3", kimik3_stock_projection_live_programs(ctx.decode_rows))
    if wants_split and not context_split_only:
        kv = ctx.kv_caches.get("kimi_split", ("fp8",))
        extend_unique("kimi_split", kimi_split_live_programs(ctx.decode_rows, kv))
    if wants_dense and not context_split_only:
        extend_unique("dense_trellis_k6", kimik3_fused_k8_live_programs(families=ctx.dense_families))
    if (wants_native or wants_dense) and not context_split_only:
        from live_programs._shared import append_live_twins

        append_live_twins(
            work,
            _kimik3_shared_live_selector(include_native=wants_native, include_dense=wants_dense),
        )
