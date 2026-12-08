#!/usr/bin/env python3
"""Export native Step-5 pointwise and staged attention ABIs from the verified fork."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer


def builders(heads, group, summary_capacity=131072, max_staged_regions=513, *, live=False):
    """Shared compiler definitions for diagnostics and the generic native table.

    ``live`` builds each program's zero-waste ``*_live`` twin instead (the same
    compiler and arguments plus ``live_rows=True``, #319). Load-time rope tables
    have no live route and are omitted; the exact programs are unchanged.
    """
    if heads not in (32, 64) or min(summary_capacity, max_staged_regions) <= 0:
        raise ValueError("Step-5 requires heads32/64 and positive summary capacities")
    groups = heads // 16
    kw = {"live_rows": True} if live else {}
    if group in ("attention", "region-scores"):
        from b12x.integration.cuteafd import region_attention as a
        if group == "region-scores":
            return {"region_scores": lambda: a.compile_region_scores_aot(
                groups=groups, capacity=summary_capacity, **kw)}
        result = {
            "region_compress": lambda: a.compile_region_compress_aot(**kw),
            "region_scores": lambda: a.compile_region_scores_aot(groups=groups, capacity=summary_capacity, **kw),
        }
        for kv_format in ("bf16", "fp8"):
            suffix = "_fp8" if kv_format == "fp8" else ""
            result[f"swa_attention{suffix}"] = lambda kv_format=kv_format: a.compile_selected_gqa_aot(
                query_heads=heads, kv_heads=groups, selection_width=512, selection_groups=1,
                kv_format=kv_format, **kw)
            result[f"csa_attention{suffix}"] = lambda kv_format=kv_format: a.compile_selected_gqa_aot(
                query_heads=heads, kv_heads=groups, kv_format=kv_format, **kw)
        return result
    if group == "metadata":
        from b12x.integration.cuteafd import cache_transactions as c, region_selection as s
        return {
            "sliding_positions": lambda: s.compile_sliding_positions_aot(**kw),
            "region_selection": lambda: s.compile_region_selection_aot(groups=groups, capacity=summary_capacity, **kw),
            "sliding_commit": lambda: c.compile_sliding_commit_aot(kv_heads=groups, **kw),
            "region_commit": lambda: c.compile_region_commit_aot(
                max_staged_regions=max_staged_regions, capacity=summary_capacity, **kw),
        }
    if group == "native":
        # Native K6/K4 gate and up are separate projections; this group is last,
        # so every earlier program keeps its table index and object.
        from b12x.integration.cuteafd import pointwise as p
        return {f"post_silu_split_w{width}_c{int(limit)}": (
                    lambda width=width, limit=limit: p.compile_post_silu_split_aot(width=width, limit=limit, **kw))
                for width in (1536, 13824) for limit in (7.0, 10.0)}
    if group not in ("pointwise", "projections"):
        raise ValueError(f"unknown Step-5 export group: {group}")
    import torch
    from b12x.integration.cuteafd import pointwise as p
    if group == "projections":
        shapes = {
            "attn_q": (4096, heads * 192, torch.bfloat16),
            "attn_kv": (4096, groups * 192, torch.bfloat16),
            "attn_gate": (4096, heads, torch.bfloat16),
            "attn_out": (heads * 192, 4096, torch.bfloat16),
            "attn_out_partial": (heads * 192, 4096, torch.float32),
            "index_q": (4096, groups * 4 * 256, torch.bfloat16),
            "index_kz": (4096, 256, torch.bfloat16),
            "router": (4096, 352, torch.float32),
            "dense_gate_up": (4096, 2 * 13824, torch.bfloat16),
            "dense_down": (13824, 4096, torch.bfloat16),
            "shared_gate_up": (4096, 2 * 1536, torch.bfloat16),
            "shared_down": (1536, 4096, torch.bfloat16),
            "mtp_eh": (8192, 4096, torch.bfloat16),
        }
        return {name: (lambda width=width, outputs=outputs, dtype=dtype:
                p.compile_bf16_projection_aot(width=width, outputs=outputs, output_dtype=dtype, **kw))
                for name, (width, outputs, dtype) in shapes.items()}
    from types import SimpleNamespace
    from b12x.integration.cuteafd.dsv4_ffn import compile_dsv4_expert_input_quant_aot
    result = {
        "expert_input_quant": lambda: compile_dsv4_expert_input_quant_aot(SimpleNamespace(hidden=4096), **kw),
        "pack_fp8_kv_plane": lambda: p.compile_pack_fp8_kv_plane_aot(kv_heads=groups, head_dim=192, **kw),
        "residual_bf16": lambda: p.compile_residual_add_aot(width=4096, **kw),
        "residual_f32": lambda: p.compile_residual_add_aot(width=4096, delta_dtype=torch.float32, **kw),
        "hidden_norm": lambda: p.compile_affine_norm_aot(width=4096, zero_centered=True, eps=None, **kw),
        "final_norm": lambda: p.compile_affine_norm_aot(width=4096, zero_centered=True,
            eps=None, input_dtype=torch.bfloat16, **kw),
        "index_q_norm": lambda: p.compile_affine_norm_aot(width=256, heads=groups * 4,
            eps=None, zero_centered=True, rotary=32,
            input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **kw),
        "index_k_norm": lambda: p.compile_affine_norm_aot(width=256, eps=None,
            subtract_mean=True, bias=True, rotary=32,
            input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, **kw),
        "index_weight": lambda: p.compile_bf16_scaled_projection_aot(width=4096, outputs=groups * 4, prescale=0.5, **kw),
        "head_gate": lambda: p.compile_head_gate_aot(heads=heads, dim=192, **kw),
        "route_weights": lambda: p.compile_route_weights_aot(experts=352, topk=8, **kw),
    }
    for span in (32, 64, 192) if not live else ():
        for scaling in (False, True):
            def table(span=span, scaling=scaling):
                from b12x.integration.cuteafd.rope import compile_rope_tables_aot
                return compile_rope_tables_aot(rotary_span=span, llama3=scaling)
            result[f"rope_s{span}_{'llama3' if scaling else 'plain'}"] = table
    for kind, rotary in (("swa", 192), ("csa", 64)):
        for name, count in (("q", heads), ("k", groups)):
            result[f"{kind}_{name}_norm_rope"] = lambda count=count, rotary=rotary: p.compile_affine_norm_aot(
                width=192, heads=count, rotary=rotary, zero_centered=True, eps=None, input_dtype=torch.bfloat16,
                **kw)
    for width in (1536, 13824):
        for limit in (7.0, 10.0):
            result[f"post_silu_w{width}_c{int(limit)}"] = lambda width=width, limit=limit: p.compile_post_silu_aot(
                width=width, limit=limit, **kw)
    return result


def k3_kv_programs(heads, max_rows, *, live=False):
    """Additional K3 selected GQA readers and independently packed K/V planes.

    ``live`` returns the readers' ``*_live`` twins (the packers run in eager staging)."""
    from functools import partial
    from b12x.integration.cuteafd import region_attention as a, pointwise as p
    groups = heads // 16
    out = []
    for code in ("i8", "i4") if not live else ():
        name = f"pack_int_kv_plane_{code}"
        out.append((name, name, {"max_rows": max_rows, "kv_format": code},
                    partial(p.compile_pack_int_kv_plane_aot, kv_heads=groups, head_dim=192, kv_format=code)))
    for kind, choices in (("swa", ("i8",)), ("csa", ("i8", "i8:i4", "i4"))):
        for kv in choices:
            name = f"{kind}_attention_kv_{kv.replace(':','_')}" + ("_live" if live else "")
            kwargs = {"selection_width": 512, "selection_groups": 1} if kind == "swa" else {}
            kwargs.update({"live_rows": True} if live else {})
            out.append((name, name, {"max_rows": max_rows, "kv_format": kv, **({"live_rows": True} if live else {})},
                        partial(a.compile_selected_gqa_aot, query_heads=heads, kv_heads=groups, kv_format=kv, **kwargs)))
    return out + bms_kv_programs(a, heads, max_rows, live=live)


# Opt-in BMS page values of the CSA layers (`GQA_KV_CACHE=i4m`, `i8:i4m`; RFC #402, #417).
BMS_FORMATS = ("i4m", "i8:i4m")


def bms_kv_programs(a, heads, max_rows, *, live=False):
    """The CSA BMS programs the daemon binds (`step5/bms.rs` `programs`): per value the selected
    reader (and its ``*_live`` twin) and both seals, from staging and from the launch rows. Their
    plane writers are the K1 ``pack_int_kv_plane_{i8,i4}`` above. CSA runs on a whole owner, never
    head-split, so only the 64-head ``step5`` family has them. A pin without the Step-5 BMS
    kernels exports none, so a launch keeps failing closed."""
    from functools import partial
    if heads != 64 or not hasattr(a, "step5_bms_seal_programs"):
        return []
    groups = heads // 16
    seals = {} if live else a.step5_bms_seal_programs(kv_heads=groups, head_dim=192)
    out = []
    for kv in BMS_FORMATS:
        tag = kv.replace(":", "_")
        name = f"csa_attention_kv_{tag}" + ("_live" if live else "")
        extra = {"live_rows": True} if live else {}
        out.append((name, name, {"max_rows": max_rows, "kv_format": kv, **extra},
                    partial(a.compile_selected_gqa_aot, query_heads=heads, kv_heads=groups, kv_format=kv, **extra)))
        for stem in () if live else ("bms_seal", "bms_seal_from"):
            seal = f"{stem}_kv_{tag}"
            out.append((seal, stem, {"kv_format": kv}, seals[f"step5_{seal}"]))
    return out


def programs(heads, max_rows, max_context, *, p3c_k3_kv=False):
    """Entries for the existing Programs dispatcher; no separate native ABI."""
    capacity = (max_context + 7) // 8
    maximum = (max_rows + 14) // 8
    out = [(name, name, {"max_rows": max_rows}, build)
            for group in ("pointwise", "projections", "attention", "metadata", "native")
            for name, build in builders(heads, group, capacity, maximum).items()]
    return out + k3_kv_programs(heads, max_rows) if p3c_k3_kv else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(32, 64), default=64)
    parser.add_argument("--group", choices=("pointwise", "projections", "attention", "metadata", "region-scores", "native"), default="pointwise")
    parser.add_argument("--summary-capacity", type=int, default=131072)
    parser.add_argument("--max-staged-regions", type=int, default=513)
    parser.add_argument("--p3c-k3-kv", action="store_true")
    args = parser.parse_args()
    if args.p3c_k3_kv:
        from export_b12x_dsv4_aot import require_p3c_k3_kv
        require_p3c_k3_kv()
    if min(args.summary_capacity, args.max_staged_regions) <= 0:
        parser.error("summary and staged-region capacities must be positive")
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target("sm120")
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / f"step5_h{args.heads}_{args.group}.json"
    manifest.unlink(missing_ok=True)
    records = []
    selected = builders(args.heads, args.group, args.summary_capacity, args.max_staged_regions)
    if args.p3c_k3_kv:
        selected.update((name, build) for name, _, _, build in k3_kv_programs(args.heads, 4096)
                        if args.group == ("pointwise" if name.startswith("pack_") else "attention"))
    for name, build in selected.items():
        label = f"step5_h{args.heads}_{name}"
        with exportable_compilation():
            program = build()
        program.export_to_c(str(destination), label, "cuteafd_" + label)
        validate_exported_header(program, destination / (label + ".h"), "cuteafd_" + label)
        artifacts = {label + ext: hashlib.sha256((destination / (label + ext)).read_bytes()).hexdigest()
                     for ext in (".o", ".h")}
        records.append(dict(label=label, geometry=dict(program.geometry), abi=program.abi,
                            scratch_bytes_per_row=program.scratch_bytes(1), artifacts=artifacts))
        print(f"exported {label}", flush=True)
    manifest.write_text(json.dumps(dict(schema=1, sparkinfer=_pinned_sparkinfer.LOCK_DATA,
                                        programs=records), indent=2) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline Step-5 export initialized CUDA")


if __name__ == "__main__":
    main()
