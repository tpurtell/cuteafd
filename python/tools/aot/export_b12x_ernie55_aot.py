"""Target-only standalone ERNIE 5.5 Flash programs for the generic AOT table.

Both rank geometries share all non-head-shaped programs. No draft phase,
speculator, shared MLA kernel, or runtime projection conversion is exported.
"""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer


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
    per KV-A stride, then per record the shared open-page writer, both seals and the sparse
    MLA-DSA reader, exactly the names the daemon binds (``ernie55_flash/kv.rs``
    ``mla_program_names`` and ``mla_bms_programs``). BMS launches refuse ContextSplit, so its
    partials and gathers are not exported, and ERNIE takes no ``*_live`` twins. A pin without
    the ERNIE BMS kernels exports none of them, so a BMS launch keeps failing closed."""
    if not hasattr(mla, "ernie55_bms_program_inventory"):
        return []
    inventory = mla.ernie55_bms_program_inventory(include_bms=True, max_rows=max_rows,
                                                  decode_rows=min(64, max_rows), include_live=False)
    return [("ernie55", name.removeprefix("ernie55_"), name.removeprefix("ernie55_"), dict(max_rows=capacity), build)
            for name, (capacity, build) in inventory.items() if not name.startswith("ernie55_context_")]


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
            geometry = dict(program.geometry)
            validate_table_residency(label, geometry)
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
