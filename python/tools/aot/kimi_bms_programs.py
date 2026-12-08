"""Kimi BMS family AOT entries for the landed Wave D ABI.

The coordinator union carries a fixed candidate inventory, excluded from
serving until admission and end-to-end cross-route fidelity qualify.
"""
from __future__ import annotations

import functools

FORMATS = (
    ("i4m", "i4m:bf16", "bf16", 416, 27712),
    ("i4m_i8", "i4m:i8", "i8", 352, 23616),
)


def candidate_variants(decode_rows=64, prefill_rows=4096, max_context=1048576):
    from b12x.integration.cuteafd import kimi_mla, kimi_split, kimi_dsa, mla_bms

    for tag, kernel, rope, _, stride in FORMATS:
        for prefix, eps, sparse in (("kimik3", 1e-6, False), ("kimik31", 1e-5, True)):
            geo = lambda heads: kimi_mla.KimiMlaGeometry(
                name=f"kimi_{'k31' if sparse else 'k3'}_mla", heads=heads,
                norm_eps=eps, kv_cache=kernel)
            for heads in (48, 96):
                h = "_h96" if heads == 96 else ""
                if sparse:
                    for rows in (decode_rows, prefill_rows):
                        yield f"{prefix}_sparse_mla{h}_{tag}_m{rows}", rows, stride, functools.partial(
                            kimi_dsa.compile_kimi_sparse_mla_aot, geo(heads), max_rows=rows, row_chunk_size=64)
                else:
                    for mode, rows in (("decode", decode_rows), ("verify", decode_rows), ("extend", prefill_rows)):
                        yield f"{prefix}_dense_mla_{mode}{h}_{tag}_m{rows}", rows, stride, functools.partial(
                            kimi_mla.compile_kimi_dense_mla_aot, geo(heads),
                            max_rows=rows, max_context=max_context, mode=mode)
            for begin in (0, 48):
                if sparse:
                    for rows in (decode_rows, prefill_rows):
                        yield f"{prefix}_sparse_mla_partial_{tag}_h{begin}_m{rows}", rows, stride, functools.partial(
                            kimi_dsa.compile_kimi_sparse_mla_partial_aot, geo(96),
                            max_rows=rows, head_begin=begin, row_chunk_size=64)
                else:
                    for tile in (8, 16):
                        # Export both candidates; the BMS route may not select a
                        # kernel based on batch width. Cross-route qualification
                        # must freeze the actual selector before serving.
                        yield f"{prefix}_mla_partial_{tag}_h{begin}_t{tile}_m{decode_rows}", decode_rows, stride, functools.partial(
                            kimi_mla.compile_kimi_mla_partial_aot, geo(96), max_rows=decode_rows,
                            max_context=max_context, head_begin=begin, head_count=48,
                            num_splits=16, device_splits=True, heads_per_tile=tile)

            yield f"{prefix}_mla_packed_rank_norm_{tag}_m{prefill_rows}", prefill_rows, stride, functools.partial(
                kimi_mla.compile_kimi_mla_packed_rank_norm_aot, geo(96), max_rows=prefill_rows)
            for kv_stride in (576, 640):
                # Match the already-established CuteAFD split writer stem,
                # avoiding a second spelling solely for the BMS record.
                split_prefix = f"{prefix}_" if sparse else ""
                yield f"{split_prefix}mla_rank_norm_kv{kv_stride}_{tag}_m{prefill_rows}", prefill_rows, stride, functools.partial(
                    kimi_split.compile_kimi_mla_rank_norm_aot, geo(96), max_rows=prefill_rows, kv_stride=kv_stride)

            yield f"{prefix}_paged_staging_gather_{tag}", prefill_rows, stride, functools.partial(
                kimi_mla.compile_kimi_bms_page_gather_aot, kv_cache=kernel)
            name = f"{prefix}_bms_page_commit_{tag}"
            yield name, prefill_rows, stride, functools.partial(kimi_mla.compile_kimi_bms_page_commit_aot,
                                                               kv_cache=kernel, name=name)
            # Actual distinct Option (a) programs: open, persistent staging
            # sealer, and the complete-page launch-row sealer.
            for stem, cap, compile_ in (
                ("open_write", prefill_rows, mla_bms.compile_mla_bms_open_write_aot),
                ("seal", decode_rows, mla_bms.compile_mla_bms_seal_aot),
                ("seal_from", prefill_rows, mla_bms.compile_mla_bms_seal_from_launch_rows_aot),
            ):
                name = f"{prefix}_mla_bms_{stem}_kv{tag}"
                yield name, cap, stride, functools.partial(compile_, rope_fmt=rope, name=name)



def canonical_work():
    """One complete private qualification inventory, independent of other row budgets.

    Use the established family stems and separate op type, so generic
    decode/card-specific planning does not alter the reviewed Wave D ABI.
    """
    for name, rows, stride, compiler in candidate_variants():
        family, _, suffix = name.partition("_")
        if family == "mla":
            family, suffix = "kimi_split", name
        yield family, suffix, "kimi_bms_candidate", {
            "max_rows": rows, "page_stride_bytes": stride, "bms_version": 1,
        }, compiler

def main():
    """Emit a diagnostic manifest with actual objects/headers, never a serving table."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
    import _pinned_sparkinfer
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, choices=(120, 121), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    describe_target(args.arch)
    args.output.mkdir(parents=True, exist_ok=True)
    entries, includes, registry = [], [], []
    for name, rows, stride, thunk in candidate_variants():
        with exportable_compilation():
            program = thunk()
            program.export_to_c(str(args.output), name, name,
                                host_machine="x86_64" if args.arch == 120 else "aarch64")
        checked = validate_exported_header(program, args.output / f"{name}.h", name)
        geometry, abi = program.geometry, program.abi
        if "paged_staging_gather" not in name:
            if geometry.get("bms_version") != 1 or geometry.get("page_stride_bytes") != stride:
                raise ValueError(f"{name}: not a BMS reader geometry")
        elif geometry.get("page_bytes") != stride:
            raise ValueError(f"{name}: not a complete BMS page gather")
        kinds = "".join({"int32": "i", "int64": "l", "float32": "f"}[t]
                        for _, t in abi["scalars"])
        if checked["argument_count"] != len(abi["pointers"]) + len(kinds) + 1:
            raise ValueError(f"{name}: header argument count differs")
        includes.append(f'#include "{name}.h"')
        registry.append(f'{{"{name}", _mlir_{name}_cuda_init, _mlir_{name}_cuda_load_to_device, '
                        f'{checked["symbol"]}, {len(abi["pointers"])}, "{kinds}", 0}}')
        family = name.split("_", 1)[0]
        if family == "mla":
            family = "kimi_split"
        entries.append({
            "name": name, "family": family, "capacity_rows": rows, "geometry": geometry,
            "pointers": [{"name": n, "dtype": d, "shape": s, "role": r}
                         for n, d, s, r in abi["pointers"]],
            "scalars": [{"name": n, "type": t} for n, t in abi["scalars"]],
            "scratch_bytes_at_capacity": program.scratch_bytes(rows),
            "entry": checked["symbol"],
            "object_sha256": hashlib.sha256((args.output / f"{name}.o").read_bytes()).hexdigest(),
        })
        if torch.cuda.is_initialized():
            raise RuntimeError("Offline Kimi BMS candidate export initialized CUDA")
        print(name, flush=True)
    (args.output / "PROGRAMS.json").write_text(json.dumps(
        {"schema": 1, "diagnostic_only": True, "arch": args.arch,
         "sparkinfer_revision": _pinned_sparkinfer.REVISION,
         "source_tree_sha256": _pinned_sparkinfer.LOCK_DATA["source_tree_sha256"],
         "programs": entries}, indent=2) + "\n")
    # Table fragment for a private native role. Never published by the serving union.
    (args.output / "kimi_bms_programs.h").write_text("\n".join([
        "#pragma once", *includes,
        "#define CUTEAFD_KIMI_BMS_PROGRAMS " + ", ".join(registry), ""
    ]))


if __name__ == "__main__":
    main()
