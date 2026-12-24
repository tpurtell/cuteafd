#!/usr/bin/env python3
"""Compare the Hy4 Flash TP3 rank-zero m80 baseline and persistent decode.

Run --offline in the CPU dev image first. Use --device only on a
leased Spark with one visible GPU. This measures a single layer with real
weights and the pinned benchmark's inputs, not generated-row fidelity.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/tools/aot"))
sys.path.insert(0, str(ROOT / "scripts/lib"))
import spark_timing  # noqa: E402

PROFILE = "tp3-width512"
ROWS = (1, 2, 4, 8, 16, 32, 63, 64)
WIDTH = 512
CAP = 80


def audit(bench, program):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        program.export_to_c(directory, "decode", "audit_decode")
        cubins = bench._extract_embedded_cubins((path / "decode.o").read_bytes())
        if not cubins:
            raise RuntimeError("Missing embedded cubin")
        hashes = []
        for image in cubins:
            binary = path / "decode.cubin"
            binary.write_bytes(image)
            resources = subprocess.check_output(["cuobjdump", "-res-usage", binary], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", binary], text=True)
            rows = [line for line in resources.splitlines() if line.strip().startswith("REG:")]
            if (not rows or "Function :" not in sass or re.search(r"\b(?:LDL|STL)\b", sass)
                    or any(not re.search(r"\bSTACK:0\b", r) or not re.search(r"\bLOCAL:0\b", r)
                           for r in rows)):
                raise RuntimeError(f"Spill or missing SASS/resource data: {resources}")
            hashes.append(hashlib.sha256(image).hexdigest())
        return hashes


def compile_pair(bench, props, mul1_decode_override):
    import torch
    from package_exl3_aot import default_decode_schedule, shard_profiles

    spec = bench.FAMILIES["hy4f"]
    profile = next(p for p in shard_profiles("hy4f", "spark") if p[0] == PROFILE)
    if profile[1:5] != (WIDTH, spec.num_experts, spec.top_k, "bf16"):
        raise RuntimeError(f"Unexpected Spark geometry {profile}")
    cc = (props.major, props.minor)
    sms = bench.EXL3_AOT_MAX_SMS[cc]
    slots = bench.route_pack_capacity(CAP * spec.top_k, 8, spec.num_experts, topk=spec.top_k)[1]
    # The pinned real-weight loader binds all 512 K4 experts and one unused K5 slot.
    arms = []
    for candidate in (False, True):
        override = mul1_decode_override(cc, sm120=False, sm121=candidate, compiler=bench.compile_mixed_trellis)
        launch = bench.compile_mixed_trellis(
            size_m=CAP, hidden_size=spec.hidden_size, intermediate_size=WIDTH,
            tier0_num_experts=spec.num_experts, tier1_num_experts=1,
            top_k=spec.top_k, route_num_experts=spec.num_experts, max_m_blocks=(slots + 7) // 8,
            sms=sms, workspace_sms=sms, max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=bench._projection_mixed_tile_config(
                None, hidden_size=spec.hidden_size, intermediate_size=WIDTH,
                token_count=CAP, direct_topk_routes=False),
            tier0_bits=4, tier1_bits=5, trellis_codebook="mul1", swiglu_limit=spec.swiglu_limit,
            activation=spec.activation, moe_block_size=8, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", route_ids_dtype=torch.int32, direct_topk_routes=False,
            decode_schedule=default_decode_schedule("hy4f", "spark", PROFILE, CAP, list(spec.bits), codebook="mul1"),
            **override)
        if launch.v41_mul1_inline_route_pack != candidate or (candidate and launch.v41_mul1_fc1_split_k != 2):
            raise RuntimeError("Unexpected dispatch or split-K")
        arms.append(launch)
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", action="store_true", help="run one matched SM121 device comparison")
    mode.add_argument("--offline", action="store_true", help="CPU checkpoint and SM121 cubin checks only")
    parser.add_argument("--hub", type=Path, default=Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
    args = parser.parse_args()
    if args.device:
        cores = spark_timing.pin_process()
    # The exporter verifies and selects the pinned SparkInfer before b12x loads.
    from export_b12x_exl3_aot import mul1_decode_override
    import torch
    from b12x.integration.cuteafd._common import exportable_compilation

    if args.offline:
        from b12x._lib.aot_target import describe_target
        props = describe_target(121)
        device = torch.device("cpu")
    else:
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
            raise RuntimeError("Expected one SM121 device")
        props = torch.cuda.get_device_properties(0)
        device = torch.device("cuda", 0)
        # One process shares the real layer between all graphs. Match the
        # #1069 repeat's single-worker allocator limit and check unified RAM.
        limit = int(0.20 * props.total_memory)
        memory = spark_timing.check_memory(os.uname().nodename, spark_timing.available_bytes(), [limit])
        torch.cuda.set_per_process_memory_fraction(limit / props.total_memory)
        print(json.dumps(dict(cores=cores, memory=memory, base_limit_percent=spark_timing.BASE_LIMIT_PERCENT)),
              flush=True)
    sys.path.insert(0, str(ROOT / "third_party/sparkinfer/benchmarks"))
    import bench_k4_mul1_crossfamily as bench
    spec = bench.FAMILIES["hy4f"]
    raw = bench.load_real_layer_shard(spec, hf_hub=args.hub, intermediate_size=WIDTH, device=device)
    receipt = dict(profile=PROFILE, rank=0, checkpoint=spec.checkpoint_rel, layer=spec.layer_idx,
                   experts=raw["num_experts"], offline=args.offline,
                   pin=json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())["revision"])
    with exportable_compilation():
        arms = compile_pair(bench, props, mul1_decode_override)
        receipt["cubins"] = [
            dict(core=audit(bench, launch.compiled), sum=audit(bench, launch.topk_sum.compiled))
            for launch in arms
        ]
    print(json.dumps(receipt), flush=True)
    x = bench.make_inputs(64, spec.hidden_size, device=device, seed=4026)
    ids, weights = bench.make_routes(64, spec.num_experts, spec.top_k, device=device, seed=5036)
    # Bound the independent FP32 decode to the first row's 16 real experts.
    oracle = bench.pytorch_clamped_swiglu_oracle(
        x[:1], ids[:1], weights[:1], raw, spec=spec, output_dtype="fp32")
    if not torch.isfinite(oracle).all() or not oracle.any():
        raise RuntimeError("Invalid reference row")
    print(json.dumps({"oracle_norm": float(oracle.norm())}), flush=True)
    if not args.offline:
        bundle = bench.build_two_tier_bundle(spec, raw, device=device)
        pair = []
        for launch in arms:
            binding = bench.bind_mixed_trellis(
                bundle["tier0"], bundle["tier1"], bundle["global_to_combined"],
                bundle["descriptor_map"], bundle["rotations"], launch,
                gate_experts=bundle["proj_counts"], up_experts=bundle["proj_counts"])
            buffers = bench.make_mixed_trellis_buffers(launch, device=device, sms=launch.workspace_sms)
            if not launch.v41_mul1_inline_route_pack:
                bench.warmup_mixed_trellis_route_pack(launch, buffers, expert_map=bundle["global_to_combined"])
            pair.append((binding, buffers))
        compare(bench, pair, x, weights, ids, oracle)


def relative_error(actual, reference):
    error = float((actual.float() - reference.float()).norm() / reference.float().norm())
    if not error < .005:
        raise RuntimeError(f"Relative L2 {error} exceeds kernel tolerance")
    return error


def time_pair(graphs, flush, cuda):
    # Two independent samples of the very same base graph, under separate
    # labels. Each label occupies each position equally often.
    arms = dict(base=graphs[0], candidate=graphs[1], base_check=graphs[0])
    samples = {name: [] for name in arms}
    for order in itertools.permutations(arms):
        for name in order:
            graph = arms[name]
            events = [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
                      for _ in range(16)]
            graph.replay()  # untimed warm-up on the same stream, no idle gap
            for i, (start, stop) in enumerate(events):
                flush.fill_(i)
                start.record()
                graph.replay()
                stop.record()
            cuda.synchronize()
            samples[name].append(statistics.median(a.elapsed_time(b) * 1000 for a, b in events))
    return {name: statistics.median(values) for name, values in samples.items()}


def compare(bench, pair, x, weights, ids, oracle):
    import torch

    print(json.dumps(bench.query_gpu_telemetry()), flush=True)
    flush = torch.empty(96 * 1024 * 1024, dtype=torch.uint8, device=x.device)
    results = []
    previous = None
    for m in ROWS:
        inputs = x[:m], weights[:m], ids[:m]
        eager = torch.stack([bench.run_bound_mixed_trellis(*inputs, *arm).clone() for arm in pair])
        relative = relative_error(eager[1], eager[0])
        for result in eager:
            relative_error(result[:1], oracle)
        bits = eager.view(torch.int16)
        if previous is not None and not torch.equal(previous, bits[:, :previous.shape[1]]):
            raise RuntimeError(f"Prefix drift at {m} rows")
        previous = bits
        graphs = []
        outputs = []
        for arm in pair:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = bench.run_bound_mixed_trellis(*inputs, *arm)
            graphs.append(graph)
            outputs.append(output)
            output.fill_(float("nan"))
            graph.replay()
        if not torch.equal(bits, torch.stack(outputs).view(torch.int16)):
            raise RuntimeError(f"Graph replay drift at {m} rows")
        times = time_pair(graphs, flush, torch.cuda)
        if not torch.equal(bits, torch.stack(outputs).view(torch.int16)):
            raise RuntimeError(f"Timed graph drift at {m} rows")
        if not all(math.isfinite(t) and t > 0 for t in times.values()):
            raise RuntimeError("Invalid CUDA event timing")
        results.append(dict(rows=m, relative_l2=relative, baseline_us=times["base"],
                            base_check_us=times["base_check"], candidate_us=times["candidate"]))
    report(results, bench.query_gpu_telemetry())


def report(results, end):
    check = spark_timing.check_bases(sum(r["baseline_us"] for r in results),
                                    sum(r["base_check_us"] for r in results))
    print(json.dumps(dict(base_check=check)), flush=True)
    if not check["valid"]:
        print(json.dumps(dict(screen="inconclusive", end=end)), flush=True)
        raise SystemExit(1)
    speeds = []
    for result in results:
        speeds.append(result["baseline_us"] / result["candidate_us"])
        print(json.dumps(dict(result, speedup=speeds[-1])), flush=True)
    gm = statistics.geometric_mean(speeds)
    print(json.dumps(dict(geomean=gm, minimum=min(speeds), end=end,
                          screen="advance" if gm >= 1.10 and min(speeds) >= .97 else "hold")))


if __name__ == "__main__":
    main()
