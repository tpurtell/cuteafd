"""Zero-waste ``*_live`` Muse Spark decode section programs (#649, #300 W2).

Namespace ``muse`` (``--live-rows muse``): without it Muse exports are unchanged.
For the Muse coordinator geometries (``muse`` 128 query heads on one RTX,
``muse2`` 64 per GPU of the head split) this appends the ``*_live`` twin of
every program a bucketed decode section launches (``cuteafd-daemon``
``families/muse_spark/live_rows.rs``):

- the section norms, the gated residual, the router and its selection, and the
  expert wire quantizer (geometry-free, ``muse_*`` only: both prefixes bind them
  under ``muse_``);
- per prefix, the q/k norm writers (+RoPE on sliding layers), the decode
  attention of both layer kinds and the sliding ring commit in every K1 cache
  format the worklist carries, the output gate and the BF16 ``gate_proj``;
- the shared #309 twins of the Muse core projections (``_shared.append_live_twins``):
  the BF16 ``draft_bf16`` rows of the original core, the FP8 ``native_attention``
  m64/m4096 rows of the fp8-compact core and the non-fused K6 trellis chain of the
  compact views, plus the fused K8 live twins of the k8-compact core
  (:func:`muse_fused_k8_live_programs`).

Never a twin: prefill attention (the compilers refuse ``live_rows`` off the
decode route), the rotary table builder (load time), the embedding norm, the
final norm and softcap (eager head, ``ExactRowOutsideGraph``), the TP2 combine
(the Spark combine runs eagerly after the wave lands; an onboarded layer keeps
exact-row graphs), the BMS page writers, readers and seals (BMS full pages stay
exact-row) and every K-split (input-split) projection, whose peer meet runs
eagerly between the graphed sections.

A twin is the exact entry's own factory with ``live_rows=True`` and the exact
params plus ``live_rows: true``. It keeps the exact program's operands plus a
trailing ``live_rows_ptr`` (``validate_live_twin`` in cuteafd-ffi); the bucket
``rows`` scalar still picks every route and ``*live_rows_ptr`` only bounds trip
counts, row skips and masked stores, so a live row keeps the bits of an
exact-row launch.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext
from live_programs._shared import append_live_twins

GEOMETRIES = ("muse", "muse2")
# Geometry-free programs a bucketed section launches; bound as ``muse_{stem}`` on both prefixes.
POINTWISE = frozenset({"input_norm", "post_attn_norm", "pre_ffn_norm", "pre_expert_norm", "post_ffn_norm",
                       "residual_gate", "router", "route_select", "expert_input_quant"})
# Per-heads stems (each K1 cache format is the stem plus ``_kv_<format>``).
PER_HEADS = ("qk_norm_rope_swa", "qk_norm_nope_full", "attention_full_decode", "attention_swa_decode",
             "swa_commit", "attention_output", "gate_proj")
# BMS full pages (``GQA_KV_CACHE=i4m``, ``i8:i4m``) have no live twins.
BMS_SUFFIXES = ("_kv_i4m", "_kv_i8_i4m")
# Section core projections (whole and output-split; the K-split o_proj and
# post_expert_proj of a pair meet eagerly): BF16 [K, N], FP8 [N, K] and K6/K8
# trellis (K, N, side) geometries of ``export_b12x_dense_trellis_k6_aot.MUSE_SHAPES``.
BF16_SHAPES = frozenset({(8192, 8192), (8192, 1024), (8192, 4096), (4096, 8192), (8192, 512), (8192, 2048)})
FP8_SHAPES = frozenset((n, k) for k, n in BF16_SHAPES)
TRELLIS_GEOMETRIES = frozenset((k, n, 1) for k, n in BF16_SHAPES)


def _bootstrap_pinned_sparkinfer() -> None:
    """Verify and prepend CUTEAFD's pinned SparkInfer tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401


def _aot_path() -> None:
    aot = str(Path(__file__).resolve().parents[1])
    if aot not in sys.path:
        sys.path.insert(0, aot)


def section_stem(family: str, suffix: str) -> str | None:
    """The section stem an exact Muse worklist entry builds, or ``None`` when it has no twin."""
    if suffix.endswith("_live") or suffix.endswith(BMS_SUFFIXES):
        return None
    if suffix in POINTWISE:
        return suffix if family == "muse" else None
    for stem in PER_HEADS:
        if suffix == stem or suffix.startswith(f"{stem}_kv_"):
            return stem
    return None


def compile_expert_input_quant_live():
    """The ``*_live`` twin of ``export_b12x_muse_aot.compile_expert_input_quant_aot``: the
    same FP8 K32 Spark wire quantizer with the trailing ``live_rows_ptr`` operand. Kept
    here, not as a parameter of the exact compiler, so the exact export sources (and the
    placement inputs keyed on them) stay unchanged."""
    _bootstrap_pinned_sparkinfer()
    _aot_path()
    from b12x.integration.cuteafd._common import AotProgram, Operand, Scalar
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    import torch
    from export_b12x_muse_aot import EXPERT_WIDTH as h

    compiled = compile_mxfp8_rows_quant_aot(size_k=h, expected_m=80, amax_floor=1e-4, wire_rows=True,
                                            live_rows=True)
    operands = with_live_rows((
        Operand("source_ptr", torch.bfloat16, f"[rows,{h}]"),
        Operand("values_ptr", torch.uint32, f"[rows,{(h + h // 32) // 4}] (u8 [rows,{h + h // 32}])", "out"),
        Operand("scale_rows_ptr", torch.uint8, "values_ptr + H", "out"),
        Operand("scale_mma_ptr", torch.uint8, "unused", "in")), True)
    return AotProgram(
        name="muse_expert_input_quant_live", compiled=compiled, operands=operands,
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry={"hidden": h, "row_bytes": h + h // 32, "expected_m": 80, "amax_floor": 1e-4,
                  "exact_row_cap": 2**31 - 1, "live_rows": True},
        doc=compile_expert_input_quant_live.__doc__,
    )


# Exact compilers without a ``live_rows`` parameter, by section stem: their twin compiler.
LIVE_COMPILERS = {"expert_input_quant": compile_expert_input_quant_live}


def _twin_factory(name: str, factory, stem: str | None = None):
    if stem in LIVE_COMPILERS:
        return LIVE_COMPILERS[stem]
    if not isinstance(factory, partial):
        return partial(factory, live_rows=True)
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **factory.keywords, live_rows=True)


def muse_live_twins(work) -> list:
    """Live twins of the worklist's Muse section entries, in worklist order, deduplicated."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if family not in GEOMETRIES or params.get("live_rows") or section_stem(family, suffix) is None:
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        out.append((family, twin[1], op, {**params, "live_rows": True},
                    _twin_factory(f"{family}_{suffix}", factory, section_stem(family, suffix))))
    return out


def compile_trellis_linear_fused_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    return compile_trellis_linear_fused_aot(**params)


def muse_fused_k8_live_programs(families) -> list:
    """``{fused_program}_live`` twins of the section K8 cores (``k8-compact``).

    Stems follow ``shapes_for(families)`` canonical names, as ``row_policies(families)``
    names the exact fused program; the vocabulary head runs eager and gets none.
    """
    _aot_path()
    import export_b12x_dense_trellis_k6_aot as dense_aot

    keys = {(*geometry, 8) for geometry in TRELLIS_GEOMETRIES}
    fused_rows = min(4096, dense_aot.FUSED_K8_MAX_ROWS)
    out, seen = [], set()
    for item in dense_aot.shapes_for(families):
        name, k, n, side = item[:4]
        if (dense_aot._bits(item) != 8 or dense_aot._key(item) not in keys
                or (k, n, side) in dense_aot.FUSED_K8_EXCLUDED):
            continue
        output = dense_aot.output_dtype(k, n, side, dense_aot.F32_OUTPUTS)
        for codebook in dense_aot._codebooks(name):
            stem = f"trellis_{name}_{codebook}_k8_fused_live"
            if stem in seen:
                continue
            seen.add(stem)
            params = dict(input_features=k, output_features=n, bits=8, codebook=codebook, sharded_side=side,
                          max_rows=fused_rows, input_dtype="bf16", output_dtype=output, live_rows=True)
            out.append((stem, "trellis_linear_fused", params, partial(compile_trellis_linear_fused_live, **params)))
    return out


def _parse_pair(text: str, first: str, second: str) -> tuple[int, int] | None:
    a, sep, rest = text.removeprefix(first).partition(second)
    b = rest.partition("_")[0]
    return (int(a), int(b)) if sep and a.isdigit() and b.isdigit() else None


def is_section_projection(entry) -> bool:
    """Whether a shared worklist entry is one of the Muse sections' core projections."""
    family, suffix, op, params, _factory = entry
    if op == "attention_projection" and family == "native_attention":
        # The rank registry binds one row-tiled stage for decode and prefill (m4096 at a
        # prefill unit, m64 below it); the _a8 prefill and _f32 K-split rows never twin.
        shape = _parse_pair(suffix, "n", "_k")
        return shape in FP8_SHAPES and suffix.endswith(("_m64", "_m4096"))
    if op == "bf16_projection" and family == "draft_bf16":
        shape = _parse_pair(suffix, "k", "_n")
        return shape in BF16_SHAPES and not suffix.endswith("_f32") and not suffix.endswith("_static")
    if op == "trellis_linear":
        return params.get("bits", 6) in (6, 8) and (
            params["input_features"], params["output_features"], params.get("sharded_side", 1)) in TRELLIS_GEOMETRIES
    if op == "trellis_input":
        return params["features"] in {k for k, _, _ in TRELLIS_GEOMETRIES}
    if op == "trellis_output":
        return params["features"] in {n for _, n, _ in TRELLIS_GEOMETRIES}
    return False


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append the Muse section twins when the export carries a Muse coordinator geometry."""
    muse = "muse" in ctx.dense_families and "dense_trellis_k6" in ctx.geometries
    if not set(GEOMETRIES).intersection(ctx.geometries) and not muse:
        return
    work += muse_live_twins(work)
    if muse:
        existing = {(family, suffix) for family, suffix, *_ in work}
        work += [("dense_trellis_k6", *item) for item in muse_fused_k8_live_programs(ctx.dense_families)
                 if ("dense_trellis_k6", item[0]) not in existing]
    append_live_twins(work, is_section_projection)
