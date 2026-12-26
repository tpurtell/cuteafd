"""Ling-3.3 SM120 coordinator union for the target and the official dSpark drafter."""

from __future__ import annotations

from live_programs import LiveExportContext


def programs(*, live: bool, prefill_rows: int = 4096):
    """KDA splits on TP2. MLA stays whole, so its 64-head programs are shared.

    Keep sparse decode split selection in the common exporter: it applies
    sm_count=170/188 to the compiler and writes both plans under one stem.
    The BMS paths use a single plan on both cards.
    """
    from b12x.integration.cuteafd.ling33_csa import ling33_core_program_inventory
    from b12x.integration.cuteafd.ling33_dspark import ling33_dspark_program_inventory

    target = ling33_core_program_inventory(tp=1, heads=64, include_live=live, prefill_rows=prefill_rows)
    split = ling33_core_program_inventory(tp=2, heads=64, include_live=live, prefill_rows=prefill_rows)
    draft = ling33_dspark_program_inventory(prefill_rows=prefill_rows)
    for inventory, prefix in ((target, "ling33_"), (split, "ling332_"), (draft, "ling33_dspark_")):
        for name, (rows, compile_program) in inventory.items():
            if name.endswith("_live") != live:
                continue
            if inventory is split and name in target:
                continue
            if not name.startswith(prefix):
                raise ValueError(f"unexpected Ling-3.3 program {name} for {prefix}")
            family, suffix = name.split("_", 1)
            params = {"max_rows": rows}
            op = "ling33_core"
            if name.startswith("ling33_sparse_mla_decode_") and not compile_program.args[0].is_bms:
                op = "sparse_mla"
                params["route"] = "decode"
            elif name.startswith("ling33_index_topk_"):
                op = "index_topk"
                params["mode"] = "decode" if "_decode_" in name else "prefill"
            elif inventory is draft:
                op = "ling33_dspark"
            yield family, suffix, op, params, compile_program


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if "ling33" in ctx.geometries:
        work.extend(programs(live=True, prefill_rows=ctx.prefill_rows))
