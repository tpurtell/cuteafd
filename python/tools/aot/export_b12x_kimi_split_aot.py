#!/usr/bin/env python3
"""Opt-in Kimi K6 projection seams; does not replace fused BF16 exports."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer


def programs(records=()):
    """``records``: (canonical K2 kv_cache, Rust MlaKvLayout::program_tag) integer MLA records
    whose replicated rank-norm writers follow every existing program (``_{tag}`` stems)."""
    from b12x.integration.cuteafd._kda_contract import KDAGeometry
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry
    from b12x.integration.cuteafd.glmf import compile_glmf_kda_aot, compile_glmf_kda_commit_aot
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot
    from b12x.integration.cuteafd.kimi_split import (
        compile_kimi_kda_core_aot, compile_kimi_mla_rank_norm_aot,
        compile_kimi_mla_query_aot, compile_kimi_mla_gate_output_aot)
    result = []
    for heads in (48, 96):
        kg = KDAGeometry(hidden=7168, kda_heads=heads)
        mg = KimiMlaGeometry(heads=heads)
        if heads == 96:
            result.append(("kda_commit_h96", partial(compile_glmf_kda_commit_aot, kg), 64))
            result.append(("kda_output_h96", partial(compile_bf16_projection_aot,
                           width=12288, outputs=7168), 4096))
            for rows in (64, 4096):
                result.append((f"kda_fused_h96_m{rows}", partial(compile_glmf_kda_aot,
                               kg, max_rows=rows, output_kind="norm", decode=rows == 64), rows))
        for rows in (64, 4096):
            params = dict(max_rows=rows, decode=rows == 64)
            result.append((f"kda_core_h{heads}_m{rows}",
                           partial(compile_kimi_kda_core_aot, kg, **params), rows))
            for name, compiler in (("mla_query", compile_kimi_mla_query_aot),
                                   ("mla_gate_output", compile_kimi_mla_gate_output_aot)):
                result.append((f"{name}_h{heads}_m{rows}", partial(compiler, mg, max_rows=rows), rows))
    # K3.1 shares projected math but has a distinct rank-norm epsilon.
    for heads in (48, 96):
        mg = KimiMlaGeometry(heads=heads, norm_eps=1e-5)
        for rows in (64, 4096):
            for name, compiler in (("mla_query", compile_kimi_mla_query_aot),
                                   ("mla_gate_output", compile_kimi_mla_gate_output_aot)):
                result.append((f"kimik31_{name}_h{heads}_m{rows}", partial(compiler, mg, max_rows=rows), rows))
    # Additive 128-row decode/verify query/gate and KDA stems.
    wide = 128
    for heads in (48, 96):
        kg = KDAGeometry(hidden=7168, kda_heads=heads)
        mg = KimiMlaGeometry(heads=heads)
        if heads == 96:
            result.append((f"kda_commit_h96_m{wide}",
                           partial(compile_glmf_kda_commit_aot, kg, replay_rows=wide), wide))
            result.append((f"kda_fused_h96_m{wide}", partial(compile_glmf_kda_aot,
                           kg, max_rows=wide, output_kind="norm", decode=True), wide))
        result.append((f"kda_core_h{heads}_m{wide}",
                       partial(compile_kimi_kda_core_aot, kg, max_rows=wide, decode=True), wide))
        for name, compiler in (("mla_query", compile_kimi_mla_query_aot),
                               ("mla_gate_output", compile_kimi_mla_gate_output_aot)):
            result.append((f"{name}_h{heads}_m{wide}", partial(compiler, mg, max_rows=wide), wide))
    for heads in (48, 96):
        mg = KimiMlaGeometry(heads=heads, norm_eps=1e-5)
        for name, compiler in (("mla_query", compile_kimi_mla_query_aot),
                               ("mla_gate_output", compile_kimi_mla_gate_output_aot)):
            result.append((f"kimik31_{name}_h{heads}_m{wide}", partial(compiler, mg, max_rows=wide), wide))
    # Replicated rank norm is independent of query heads and specialized row
    # buckets. Eight physical formats/strides/epsilons cover both target families.
    for prefix, eps in (("", 1e-6), ("kimik31_", 1e-5)):
        for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
            cg = KimiMlaGeometry(kv_cache=cache, norm_eps=eps)
            for stride in (576, 640):
                result.append((f"{prefix}mla_rank_norm_kv{stride}{suffix}_m4096",
                    partial(compile_kimi_mla_rank_norm_aot, cg, max_rows=4096, kv_stride=stride), 4096))
    # Geometries over the K2 records are built at compile time (listing needs no K2 kernels).
    def rank_norm(cache, eps, stride):
        return compile_kimi_mla_rank_norm_aot(KimiMlaGeometry(kv_cache=cache, norm_eps=eps), max_rows=4096,
                                              kv_stride=stride)
    for prefix, eps in (("", 1e-6), ("kimik31_", 1e-5)):
        for cache, tag in records:
            for stride in (576, 640):
                result.append((f"{prefix}mla_rank_norm_kv{stride}_{tag}_m4096",
                    partial(rank_norm, cache, eps, stride), 4096))
    return result


def stock_producer_programs(k31, decode_rows, prefill_rows):
    """K3/K3.1 stock BF16 producer seams; shared projection table in kimik3."""
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry, compile_kimi_mla_stock_qkv_aot,
        compile_kimi_mla_packed_rank_norm_aot, compile_kimi_mla_stock_query_aot)
    out = []
    if not k31:
        # Shared projection arithmetic: keep original 64/128/4096 wide-capacity
        # choices, independent of cache format and rank norm epsilon.
        for rows in sorted({decode_rows, prefill_rows} | ({128} if decode_rows < 128 else set())):
            params = {"max_rows": rows}
            out.append((f"mla_stock_qkv_m{rows}", "mla_stock_qkv", params,
                        partial(compile_kimi_mla_stock_qkv_aot, **params)))
            for heads in (48, 96):
                params = {"max_rows": rows, "heads": heads}
                out.append((f"mla_stock_query_h{heads}_m{rows}", "mla_stock_query", params,
                            partial(compile_kimi_mla_stock_query_aot, **params)))
    eps = 1e-5 if k31 else 1e-6
    for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
        g = KimiMlaGeometry(norm_eps=eps, kv_cache=cache)
        # The writer takes live rows, so one capacity serves all row buckets.
        out.append((f"mla_packed_rank_norm{suffix}_m4096", "mla_packed_rank_norm",
                    {"max_rows": 4096, "kv_cache": cache, "norm_eps": eps},
                    partial(compile_kimi_mla_packed_rank_norm_aot, g, max_rows=4096)))
    return out


def _require_packed_integer_cache_operand(g, operand):
    import torch
    if (operand is None or operand.name != "cache" or operand.dtype != torch.uint8
            or operand.role != "inout" or operand.shape != f"[pages,64,{g.record_bytes}]"):
        raise RuntimeError("Kimi packed integer rank-norm needs the format-aware cache ABI (Pin Bump #2b)")


def check_stock_integer_rank_norm_abi(records):
    """Check the static operand used by the compiler, without compiling a kernel."""
    from b12x.integration.cuteafd import kimi_mla
    describe = getattr(kimi_mla, "kimi_mla_packed_rank_norm_cache_operand", None)
    if not callable(describe):
        raise RuntimeError("Kimi packed integer rank-norm needs the format-aware cache ABI (Pin Bump #2b)")
    for cache, _ in records:
        g = kimi_mla.KimiMlaGeometry(kv_cache=cache)
        _require_packed_integer_cache_operand(g, describe(g))


def stock_integer_rank_norm_programs(k31, records):
    """Append F4 packed writers for explicitly requested K2 integer records.

    Recheck the compiled cache operand before export as well as the upfront
    static ABI check used to build the catalog.
    """
    def build(cache, eps):
        from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_mla_packed_rank_norm_aot
        g = KimiMlaGeometry(norm_eps=eps, kv_cache=cache)
        program = compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096)
        operand = next((o for o in program.operands if o.name == "cache"), None)
        _require_packed_integer_cache_operand(g, operand)
        return program

    eps = 1e-5 if k31 else 1e-6
    return [(f"mla_packed_rank_norm_{tag}_m4096", "mla_packed_rank_norm",
             {"max_rows": 4096, "kv_cache": cache, "norm_eps": eps}, partial(build, cache, eps))
            for cache, tag in records]


def stock_projection_programs(decode_rows, prefill_rows):
    """K3.1-only packages need the shared projections, but not K3's writers."""
    return [item for item in stock_producer_programs(False, decode_rows, prefill_rows)
            if item[1] != "mla_packed_rank_norm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated export names")
    args = parser.parse_args()
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target("sm120")
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selected = set(args.only.split(",")) if args.only else None
    table = programs()
    if selected and selected - {name for name, _, _ in table}:
        parser.error("unknown split program")
    includes, entries, records = [], [], []
    for name, compile_, capacity in table:
        if selected is not None and name not in selected:
            continue
        with exportable_compilation():
            p = compile_()
        prefix = "cuteafd_" + name
        p.export_to_c(str(output), name, prefix)
        checked = validate_exported_header(p, output / f"{name}.h", prefix)
        abi = p.abi
        kinds = "".join({"int32": "i", "int64": "l", "float32": "f"}[kind] for _, kind in abi["scalars"])
        if checked["argument_count"] != len(abi["pointers"]) + len(kinds) + 1:
            raise ValueError(f"{name}: header argument count differs")
        includes.append(f'#include "{name}.h"')
        entries.append(f'{{"{name}", _mlir_{prefix}_cuda_init, _mlir_{prefix}_cuda_load_to_device, {checked["symbol"]}, {len(abi["pointers"])}, "{kinds}", 0}}')
        records.append(dict(name=name, family="kimi_split", geometry=dict(p.geometry),
            pointers=[dict(zip(("name", "dtype", "shape", "role"), op)) for op in abi["pointers"]],
            scalars=[dict(zip(("name", "type"), op)) for op in abi["scalars"]],
            capacity_rows=capacity, scratch_bytes_at_capacity=p.scratch_bytes(capacity),
            entry=checked["symbol"], object_sha256=hashlib.sha256((output / f"{name}.o").read_bytes()).hexdigest()))
        print(f"exported {name}", flush=True)
    (output / "kimi_split_programs.json").write_text(json.dumps(dict(
        abi_version=1, sparkinfer_revision=_pinned_sparkinfer.REVISION,
        source_tree_sha256=_pinned_sparkinfer.LOCK_DATA["source_tree_sha256"], programs=records), indent=2) + "\n")
    (output / "kimi_split_programs.h").write_text("\n".join([
        "#pragma once", *includes, "#define CUTEAFD_KIMI_SPLIT_PROGRAMS " + ", ".join(entries), ""]))
    if torch.cuda.is_initialized():
        raise RuntimeError("offline Kimi split export initialized CUDA")


if __name__ == "__main__":
    main()
