"""Shared zero-waste ``*_live`` twins of family-neutral coordinator programs (#309).

Not a ``--live-rows`` namespace (the leading underscore keeps it out of the
registry). A family namespace module calls :func:`append_live_twins` from its
``append_live_work`` to export the live twin of every shared program its
bucketed decode graphs launch:

- ``native_attention_n{N}_k{K}_m{64|128|4096}{_f32}_live``: block-128 FP8 projection
  (``Fp8Projections``); ``m128`` keeps the canonical GEMV route across all 1..=128 rows
  (zero row-65 GEMV->TMA crossover), while ``m4096`` serves wide buckets for legacy callers.
- ``draft_bf16_k{K}_n{N}{_f32}_live``: ordered-K16 BF16 projection (``DraftProjections``).
- ``trellis_{shape}_{book}{_k8}_live`` plus ``trellis_input_k{K}_bf16_live``: the
  non-fused K4/K6/K8 trellis core (``DenseTrellis``), compiled at 64 rows, the live
  decode limit. K8 shapes with a fused program keep the fused K8 live route instead.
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
SHARED_LIVE_OPS = frozenset(
    {"attention_projection", "bf16_projection", "trellis_linear", "trellis_input", "trellis_output"})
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


def compile_bf16_projection_live(k: int, n: int, output: str):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.native_projection import compile_bf16_projection_aot
    return compile_bf16_projection_aot(input_features=k, output_features=n, output=output, live_rows=True)


def compile_trellis_linear_live(**params):
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    return compile_trellis_linear_aot(**params)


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


def _trellis_core_live_unsupported(params: dict, fused_stems: frozenset[str], stem: str) -> str | None:
    """Mirror of ``b12x.gemm.trellis_linear._native.live_rows_unsupported`` on export params."""
    if params.get("groups", 1) != 1:
        return "grouped trellis projections have no live-rows route"
    if params.get("codebook", "e4m3") not in ("mcg", "mul1"):
        return "live trellis decode requires the mcg or mul1 codebook"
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
        if match is None:  # _static schedules have no live route
            return None
        k, n = int(match.group(1)), int(match.group(2))
        output = "f32" if match.group(3) else "bf16"
        return (family, f"{suffix}_live", op, live_params, partial(compile_bf16_projection_live, k, n, output))
    if op == "trellis_linear":
        if _trellis_core_live_unsupported(params, fused_stems, suffix) is not None:
            return None
        kwargs = {**live_params, "max_rows": min(int(params.get("max_rows", 4096)), TRELLIS_LIVE_MAX_ROWS)}
        return (family, f"{suffix}_live", op, kwargs, partial(compile_trellis_linear_live, **kwargs))
    if op in ("trellis_input", "trellis_output"):
        if params.get("groups", 1) != 1:
            return None
        build = compile_trellis_input_live if op == "trellis_input" else compile_trellis_output_live
        return (family, f"{suffix}_live", op, live_params, partial(build, **live_params))
    return None


def live_twins(work: Iterable[WorkItem], select: Callable[[WorkItem], bool]) -> list[WorkItem]:
    """Live twins of the selected exact-row shared entries, in worklist order, deduplicated.

    Trellis twins follow what the runtime binds (``DenseTrellis``): a core twin needs its input
    twin (the non-fused live chain), an output twin stands alone as the live egress of a
    caller-owned F32 accumulator (a fused K8 core or a K-split rank meet), and an input twin
    is exported only for an input width some selected non-fused core twin reads.
    """
    work = list(work)
    fused_stems = frozenset(suffix for _family, suffix, op, *_ in work if op == "trellis_linear_fused")
    existing = {(family, suffix) for family, suffix, *_ in work}
    selected = [(entry, live_twin(entry, fused_stems)) for entry in work
                if entry[2] in SHARED_LIVE_OPS and select(entry)]
    core_inputs = {(entry[0], entry[3]["input_features"]) for entry, twin in selected
                   if twin is not None and entry[2] == "trellis_linear"}
    out = []
    for entry, twin in selected:
        if twin is None or (twin[0], twin[1]) in existing:
            continue
        if entry[2] == "trellis_input" and (entry[0], entry[3]["features"]) not in core_inputs:
            continue
        existing.add((twin[0], twin[1]))
        out.append(twin)
    return out


def append_live_twins(work: list, select: Callable[[WorkItem], bool]) -> list[str]:
    """Append the selected shared live twins after every existing program; return their names."""
    twins = live_twins(work, select)
    work += twins
    return [f"{family}_{suffix}" for family, suffix, *_ in twins]
