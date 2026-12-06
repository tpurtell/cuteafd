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
        if name in ("phase_target", "mla_phase"):
            continue
        work.append((family, name + "_live", op,
                     {**params, "live_rows": True},
                     partial(factory, live_rows=True)))
