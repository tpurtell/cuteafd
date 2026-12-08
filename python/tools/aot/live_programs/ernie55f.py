"""Zero-waste ``*_live`` decode programs for ERNIE 5.5 Flash (#314, #300 W1).

The twins of the SM120 coordinator programs an ERNIE bucketed decode/verify
section launches (``cuteafd-daemon`` ``families/ernie55_flash``), already in the
worklist from ``export_b12x_ernie55_aot``:

- every ``ernie55f_*`` target program (mHC pre/post/post_pre/head, SWA write,
  compressor pool/commit, router, multimax, HCA, VHA partial/apply, gate) and
  every ``ernie55_*`` MLA/DSA and HCA query program, except the immutable phase
  tables (``ernie55f_phase_target``, ``ernie55_mla_phase``: their extents are
  context lengths, not step rows), the context-split ``ernie55_context_*``
  programs (the live runtime refuses context-split placement) and the #437
  ``DECODE_ROWS=128`` wide-decode ``*_m128`` programs (see ``WIDE_SUFFIX``);
- the shared ``draft_bf16`` / ``native_attention`` projection twins and the
  non-fused MUL1 ``dense_trellis_k6`` live chain of the ERNIE target shapes
  (``live_programs._shared``);
- the fused K8 ``*_k8_fused_live`` twin of every ERNIE target shape the union
  worklist decodes through a fused MUL1 K8 program, under the union entry's own
  name (a shared geometry may carry another family's stem).

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``,
its scalars, capacity, scratch and geometry plus ``live_rows: true``
(``validate_live_twin`` in cuteafd-ffi). The bucket ``rows`` scalar still picks
every route; ``*live_rows_ptr`` only bounds trip counts, row skips and masked
stores, so a live row keeps the bits of an exact-row launch.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext
from live_programs._shared import append_live_twins

NATIVE_FAMILIES = ("ernie55f", "ernie55")
# Startup/context-extent tables: no per-step rows to bound.
PHASE_TABLES = frozenset({("ernie55f", "phase_target"), ("ernie55", "mla_phase")})
CONTEXT_PREFIX = "context_"
# BMS MLA programs (#418) stay exact-row and export no *_live twins.
BMS_PREFIX = "mla_bms_"
BMS_SUFFIXES = ("_i4m", "_i4m_i8")
# #437 DECODE_ROWS=128 wide-decode programs (``export_b12x_ernie55_aot`` ``wide_decode_programs``
# ``hca{64,32}_m128`` and ``mla_wide_decode_programs`` ``*_m128``) stay exact-row: the runtime
# loads them only when DECODE_ROWS > 64, and live buckets refuse any decode capacity above 64
# (``families/ernie55_flash/graphs.rs`` ``validate_live_target_buckets``: head_rows == decode_rows),
# so no live section ever launches an m128 program. Their builders take no ``live_rows`` either.
# The suffix is ``export_b12x_ernie55_aot.WIDE_DECODE_ROWS`` (not imported: this module never
# imports the exporter); scripts/tests/test_live_programs_ernie55f.py pins the two together.
WIDE_SUFFIX = "_m128"
# ERNIE target trellis projections are MUL1 only (``RankProjections`` refuses any other).
CODEBOOK = "mul1"


def _twin_factory(name: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **factory.keywords, live_rows=True)


def native_live(family: str, suffix: str) -> bool:
    """Whether an exact ERNIE target program has a live twin."""
    return (family in NATIVE_FAMILIES and (family, suffix) not in PHASE_TABLES
            and not suffix.startswith(CONTEXT_PREFIX) and not suffix.startswith(BMS_PREFIX)
            and not suffix.endswith(BMS_SUFFIXES) and not suffix.endswith(WIDE_SUFFIX)
            and not suffix.endswith("_live"))


def target_shapes() -> frozenset[tuple[int, int, int]]:
    from export_b12x_dense_trellis_k6_aot import ERNIE55F_TARGET_SHAPES
    return frozenset((k, n, side) for _name, k, n, side in ERNIE55F_TARGET_SHAPES)


def projection_suffixes(shapes) -> frozenset[tuple[str, str]]:
    """The shared BF16 / block-FP8 projection entries ``append_ernie55_native_projections`` adds."""
    names = set()
    for k, n, side in shapes:
        suffix = "_f32" if side == 2 else ""
        names.add(("draft_bf16", f"k{k}_n{576 if n == 640 else n}{suffix}"))
        for capacity in (64, 4096):
            names.add(("native_attention", f"n{n}_k{k}_m{capacity}{suffix}"))
    return frozenset(names)


def _shape(params: dict) -> tuple:
    return params.get("input_features"), params.get("output_features"), params.get("sharded_side", 1)


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append ERNIE ``*_live`` twins when an SM120 export carries the ERNIE target programs."""
    if "ernie55f" not in ctx.geometries or (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    present = {(family, suffix) for family, suffix, *_ in work}
    for family, suffix, op, params, factory in tuple(work):
        if not native_live(family, suffix) or params.get("live_rows") or (family, f"{suffix}_live") in present:
            continue
        present.add((family, f"{suffix}_live"))
        work.append((family, f"{suffix}_live", op, {**params, "live_rows": True},
                     _twin_factory(f"{family}_{suffix}", factory)))

    shapes = target_shapes()
    projections = projection_suffixes(shapes)

    def selected(entry) -> bool:
        family, suffix, op, params, _factory = entry
        if (family, suffix) in projections:
            return True
        if family != "dense_trellis_k6":
            return False
        if op == "trellis_linear":
            return _shape(params) in shapes and params.get("codebook") == CODEBOOK
        if op == "trellis_input":
            return any(k == params.get("features") for k, _n, _side in shapes)
        if op == "trellis_output":
            return any(n == params.get("features") for _k, n, _side in shapes)
        return False

    append_live_twins(work, selected)
    if "ernie55f" not in ctx.dense_families:
        return
    present = {(family, suffix) for family, suffix, *_ in work}
    for family, suffix, op, params, factory in tuple(work):
        if (family != "dense_trellis_k6" or op != "trellis_linear_fused" or params.get("live_rows")
                or suffix.endswith("_live") or _shape(params) not in shapes
                or params.get("codebook") != CODEBOOK
                or (family, f"{suffix}_live") in present):
            continue
        present.add((family, f"{suffix}_live"))
        work.append((family, f"{suffix}_live", op, {**params, "live_rows": True},
                     _twin_factory(f"{family}_{suffix}", factory)))
