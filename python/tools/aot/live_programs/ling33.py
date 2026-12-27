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


def bf16_shapes():
    from export_b12x_dense_trellis_k6_aot import LING33_SHAPES, LM_HEADS

    # Exact cores plus KDA beta, decoded kv_a, head gate, index_q and joined
    # index_k + gate + weights. KDA f/g reuse the corresponding qkv shapes.
    return {(k, n) for name, k, n, _ in LING33_SHAPES if not name.endswith(LM_HEADS)} | {
        (4096, 64), (4096, 32), (4096, 576), (1536, 4096), (4096, 288),
    }


def fp8_shapes():
    """``(N, K, output)`` of the official checkpoint's dense FP8 matrices on one and two cards.

    Ling-3.2's shapes, but MLA stays whole on two cards and reads q_a and kv_a from two pointers, so there is
    no joined qkv_a and no head-split q_b; the drafter has no FP8 gate. kv_a's last scale block has 64 rows.
    """
    from export_b12x_ling3_aot import fp8_projection_shapes

    ling32_only = {(2176, 4096, "bf16"), (64, 4096, "bf16"), (6144, 1536, "bf16")}
    return ((1536, 4096, "bf16"), (576, 4096, "bf16"),
            *(shape for shape in fp8_projection_shapes((1, 2)) if shape not in ling32_only))


def fp8_program_names():
    """The programs of :func:`fp8_shapes`, live twins included. The release and WIP checks want each of them."""
    from export_b12x_ling3_aot import append_ling3_native_fp8_projections

    exact = append_ling3_native_fp8_projections([], compile_fp8=lambda *_, **__: None, shapes=fp8_shapes())
    return {*exact, *(f"{name}_live" for name in exact if not name.endswith("_static"))}


def shared_ffn(*, live):
    from export_b12x_ling3_aot import coordinator_ffn_programs, expert_wire_programs

    for tp in (1, 2):
        if not live:
            yield from expert_wire_programs(tp=tp)
        for entry in coordinator_ffn_programs(tp=tp, include_live=live):
            _, suffix, op, params, _ = entry
            if suffix.endswith("_live") == live and (op in ("swiglu_split", "post_silu_split")
                                                     or params.get("compensated")):
                yield entry


def append_projections(work, compile_bf16, compile_fp8):
    from functools import partial

    from export_b12x_ling3_aot import append_ling3_native_fp8_projections

    existing = {entry[:2] for entry in work}
    work.extend(entry for entry in shared_ffn(live=False) if entry[:2] not in existing)
    for k, n in sorted(bf16_shapes()):
        suffix = f"k{k}_n{n}"
        if ("draft_bf16", suffix) not in existing:
            work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": 4096}, partial(compile_bf16, k, n)))
    # Prefill always runs m4096_static, which takes any smaller unit, like the BF16 programs above.
    append_ling3_native_fp8_projections(work, compile_fp8=compile_fp8, shapes=fp8_shapes())


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    from live_programs import _shared

    if "ling33" in ctx.geometries:
        work.extend(programs(live=True, prefill_rows=ctx.prefill_rows))
        existing = {entry[:2] for entry in work}
        work.extend(entry for entry in shared_ffn(live=True) if entry[:2] not in existing)
        twinned = {f"draft_bf16_k{k}_n{n}_live" for k, n in bf16_shapes()} | fp8_program_names()
        _shared.append_live_twins(work, lambda entry: f"{entry[0]}_{entry[1]}_live" in twinned)
    if "ling33" in ctx.dense_families:
        from export_b12x_dense_trellis_k6_aot import LING33_SHAPES, output_dtype

        outputs = {n for _, k, n, side in LING33_SHAPES if output_dtype(k, n, side) == "bf16"}
        _shared.append_live_twins(work, lambda entry: entry[0] == "dense_trellis_k6" and entry[2] == "trellis_output"
                                  and entry[3]["features"] in outputs and entry[3]["output_dtype"] == "bf16")
