"""ERNIE zero-waste target decode exports from the same rank/format inventory.

Do not export immutable phase tables: their extents are context lengths, not
step rows. Draft and eager commit policy belong to the runtime.
"""
from functools import partial
from live_programs import LiveExportContext


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if "ernie55f" not in ctx.geometries or ctx.props.minor != 0:
        return
    # The existing ERNIE section scratch and ABI contracts are capacity-bound;
    # retain the original capacity and format inventory rather than creating
    # a second, incompatible per-bucket projection plan.
    from export_b12x_ernie55_aot import programs, mla_programs
    rows = max(ctx.decode_rows, ctx.prefill_rows)
    extent = min(ctx.max_context, 1048576)
    legacy = [("ernie55f", *entry) for entry in programs(rows, extent)]
    legacy.extend(mla_programs(rows, extent))
    for family, name, op, params, factory in legacy:
        if name in ("phase_target", "mla_phase") or name.startswith("context_"):
            continue
        work.append((family, name + "_live", op,
                     {**params, "live_rows": True},
                     partial(factory, live_rows=True)))

    # Shared #309 projection twins, restricted to ERNIE target shapes.
    from live_programs._shared import append_live_twins
    from export_b12x_dense_trellis_k6_aot import (
        ERNIE55F_TARGET_SHAPES,
    )
    shapes = {(k, n, side) for _, k, n, side in ERNIE55F_TARGET_SHAPES}
    projection_names = set()
    for k, n, side in shapes:
        suffix = "_f32" if side == 2 else ""
        projection_names.add(("draft_bf16", f"k{k}_n{576 if n == 640 else n}{suffix}"))
        for capacity in (64, 4096):
            projection_names.add(("native_attention", f"n{n}_k{k}_m{capacity}{suffix}"))

    def selected(entry):
        family, suffix, op, params, _ = entry
        if (family, suffix) in projection_names:
            return True
        if family != "dense_trellis_k6":
            return False
        if op == "trellis_linear":
            return (params.get("input_features"), params.get("output_features"),
                    params.get("sharded_side", 1)) in shapes
        if op == "trellis_input":
            return any(k == params.get("features") for k, _, _ in shapes)
        if op == "trellis_output":
            return any(n == params.get("features") for _, n, _ in shapes)
        return False

    append_live_twins(work, selected)
    if "ernie55f" in ctx.dense_families:
        # Use the exact union entry, including its alias, raw-F32 vs BF16
        # output ABI and physical capacity. The old GLMF-only shape filter
        # misses ERNIE-exclusive K8 shapes and can pick the wrong alias.
        present = {(family, suffix) for family, suffix, *_ in work}
        for family, suffix, op, params, factory in tuple(work):
            if (family != "dense_trellis_k6" or op != "trellis_linear_fused"
                    or params.get("live_rows")
                    or (params.get("input_features"), params.get("output_features"),
                        params.get("sharded_side", 1)) not in shapes):
                continue
            name = (family, suffix + "_live")
            if name not in present:
                work.append((*name, op, {**params, "live_rows": True},
                             partial(factory, live_rows=True)))
                present.add(name)
