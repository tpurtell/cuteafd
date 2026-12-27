#!/usr/bin/env python3
"""Compare CPU-only SM120 AOT exports, including their embedded CUDA images.

Run in the coordinator compiler image without --gpus. Differences are evidence
for review, not proof of incompatibility; --require-identical is an optional
strict gate. Reports include exact object bytes, cubins, headers and metadata.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
import functools
import hashlib
import importlib.util
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import re
import runpy
import shutil
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load the helper from the selected checkout, not a module cached by an
# orchestrator inspecting another checkout (nor the script-only worker copy).
paths_root = Path(os.environ.get("CUTEAFD_SOURCE_ROOT") or Path(__file__).resolve().parents[2]).expanduser().resolve()
cuteafd_paths = load_file("comparison_paths", paths_root / "scripts/lib/cuteafd_paths.py")


def resolve_source_root(path: Path | str | None = None, env=os.environ) -> Path:
    if path is None and env.get("CUTEAFD_SOURCE_ROOT"):
        return Path(env["CUTEAFD_SOURCE_ROOT"]).expanduser().resolve()
    root = Path(path or Path(__file__).resolve().parents[2]).expanduser().resolve()
    worktree = cuteafd_paths.linked_worktree_root(root)
    if worktree is not None:
        return worktree
    if path is None and env.get("CUTEAFD_SPARKINFER_SOURCE_DIR"):
        sparkinfer = Path(env["CUTEAFD_SPARKINFER_SOURCE_DIR"]).expanduser().resolve()
        if sparkinfer.name == "sparkinfer" and sparkinfer.parent.name == "third_party" and sparkinfer.parents[1].is_dir():
            return sparkinfer.parents[1]
    return root


ROOT = resolve_source_root()
PROGRAM_RECORDER = None
PROGRAM_PLANS = None  # this worker's comparison-plans.json, by object name


def recorded_construction(function, *args, **kwargs):
    if PROGRAM_RECORDER is not None:
        return PROGRAM_RECORDER.construct(function, *args, **kwargs)
    return function(*args, **kwargs)


class ProgramRecords:
    """The exporter's view of this worker's IR records, for programs it reuses whole.

    export_b12x_dsv4_aot.py stores a program's record with its cached object and
    hands it back here on a hit, so the publication keeps one record per object.
    """

    def record(self, output, label):
        if PROGRAM_RECORDER is None:
            return None
        path = (Path(output) / (label + ".o")).relative_to(PROGRAM_RECORDER.output).as_posix()
        record = PROGRAM_RECORDER.exports.get(path)
        return json.loads(json.dumps(record)) if record is not None else None

    def restore_plan(self, label, geometry, abi):
        # The plan export_to_c would have captured (worker's export_with_plan).
        if PROGRAM_PLANS is not None:
            PROGRAM_PLANS[label] = {"geometry": dict(geometry), "abi": abi}

    def restore(self, output, label, record):
        if PROGRAM_RECORDER is None:
            return
        path = (Path(output) / (label + ".o")).relative_to(PROGRAM_RECORDER.output).as_posix()
        # The reads it recorded, hashed as they are now (the export cache matched them).
        record = dict(record, source_reads_sha256={
            name: sha((ROOT / name).read_bytes()) for name in record.get("source_reads_sha256", {})
            if (ROOT / name).is_file()})
        PROGRAM_RECORDER.exports[path] = record

    @property
    def active(self):
        return PROGRAM_RECORDER is not None
GEOMETRIES = ("flash", "pro", "flash2", "pro2", "glm", "glm2", "glmf", "glmf2",
              "mimo", "mimo2", "mimop", "mimop2", "mimof", "mimof2", "qwen4", "qwen42", "qwen35", "qwen38", "step5", "step52")
CAPACITIES = "1,16,80,256,1024,4096"
FP8_MOE_CAPACITIES = "1,16,80,128,256,1024,4096"
_spec = importlib.util.spec_from_file_location("v41_capacities", ROOT / "python/tools/lib/v41_capacities.py")
_v41 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v41)
V41_CAPACITIES = ",".join(map(str, _v41.TARGET_CAPACITIES))
V41_DRAFT_CAPACITIES = ",".join(map(str, _v41.DRAFT_CAPACITIES))
V41_PROJECTION_CAPACITIES = ",".join(map(str, _v41.PROJECTION_CAPACITIES))
# EXL3 packages also carry the prefill wave units (#762): 2048 and 2752 rows.
EXL3_CAPACITIES = "1,16,80,128,256,1024,2048,2752,4096"
# Kimi K3 merges up to three 2752-row wave units, so its packed extents reach
# 8256 rows and its warp-specialized cells cover every capacity above 2752.
EXL3_CAPACITIES_KIMIK3 = EXL3_CAPACITIES + ",5504,8256"
_packages = load_file("spark_packages", ROOT / "python/tools/lib/spark_packages.py")
LING33_FP8_GEOMETRIES = _packages.LING33_FP8_GEOMETRIES
LING33_FP8_CAPACITIES = _packages.LING33_FP8_CAPACITIES
ROUTED_GEOMETRIES = (*LING33_FP8_GEOMETRIES, "mimo", "mimop", "mimof", "glm", "glmf", "qwen4",
                     "glm_nvfp4", "glmf_nvfp4", "qwen4_nvfp4", "glmfdense_nvfp4",
                     "glm_nvfp4a4", "glmf_nvfp4a4", "qwen4_nvfp4a4", "glmfdense_nvfp4a4",
                     "step5", "step5_nvfp4", "step5_bf16", "minimax_nvfp4a4")
EXL3_GEOMETRIES = ("dsv4p", "glm", "glmf", "qwen4", "kimik3", "ml4")


def routed_capacities(geometry, default=FP8_MOE_CAPACITIES):
    return LING33_FP8_CAPACITIES if geometry in LING33_FP8_GEOMETRIES else default


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dense_geometry_jobs():
    # Read literal geometry requests without importing CUDA or the exporter.
    path = ROOT / "python/tools/aot/export_b12x_exlr8_dense_aot.py"
    wanted = {"NATIVE_TRELLIS_GEOMETRIES", "NATIVE_MXFP8_GEOMETRIES", "TRELLIS_SHAPES", "SCALED_SHAPES"}
    shapes = {node.targets[0].id: ast.literal_eval(node.value)
              for node in ast.parse(path.read_text()).body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in wanted}
    trellis = sorted(set(shapes["NATIVE_TRELLIS_GEOMETRIES"])
                     - {shape[1:] for shape in shapes["TRELLIS_SHAPES"]})
    scaled = sorted(set(shapes["NATIVE_MXFP8_GEOMETRIES"])
                    - {(k, n, side) for _, k, n, encoding, side in shapes["SCALED_SHAPES"]
                       if encoding == "mxfp8"})
    cores = [f"trellis_k{k}_n{n}_s{s}{dtype}" for k, n, s in trellis for dtype in ("", "_bf16")]
    scaled = [f"mxfp8_k{k}_n{n}_s{s}" for k, n, s in scaled]
    glue = [f"trellis_input_k{k}_{dtype}"
            for k in sorted({k for k, _, _ in trellis} - {shape[1] for shape in shapes["TRELLIS_SHAPES"]})
            for dtype in ("f16", "bf16")]
    glue += [f"trellis_output_n{n}"
             for n in sorted({n for _, n, _ in trellis} - {shape[2] for shape in shapes["TRELLIS_SHAPES"]})]
    glue += ["fp8_row_k4096_n154880_s1", "fp8_row_embedding_k4096_n154880",
             "f32_narrow_pack_n1536_p2048", "f32_narrow_pack_n512_p2048",
             "f32_narrow_pack_n128_p288", "f32_narrow_pack_n32_p288",
             "bf16_projection_k4096_n32", "bf16_projection_k4096_n128",
             "bf16_projection_k4096_n288"]
    return [(f"exlr8-dense-geometry-{label}", "export_b12x_dsv4_aot.py",
             ["--geometry", "exlr8_dense", "--only", ",".join(names),
              "--dense-trellis-families", "glm,glmf"])
            for label, names in (("trellis", cores),
                                 ("mxfp8", scaled), ("glue", glue))]


def jobs(scope):
    result = []
    drafter = load_file("compare_draft_bf16", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    result.append(("draft-bf16", "export_b12x_dsv4_aot.py",
                   ["--geometry", "qwen38", "--only", ",".join(
                       f"k{k}_n{n}" for k, n in sorted(drafter.draft_bf16_shapes()))]))
    native_bf16 = drafter.native_attention_bf16_shapes()
    native_names = [f"k{k}_n{n}" for k, n in sorted(native_bf16)]
    native_names += [f"k{k}_n{n}_f32" for n, k in sorted(drafter.native_attention_bf16_f32_shapes())]
    result.append(("native-attention-bf16", "export_b12x_dsv4_aot.py",
                   ["--geometry", "muse", "--only", ",".join(native_names)]))
    result.append(("native-attention-fp8", "export_b12x_dsv4_aot.py",
                   ["--geometry", "native_attention", "--only", ",".join(
                       item[0] for item in drafter.native_attention_programs())]))
    result.append(("native-attention-prefill-fp8", "export_b12x_dsv4_aot.py",
                   ["--geometry", "native_attention", "--only", ",".join(
                       item[0] for item in drafter.native_attention_prefill_programs())]))
    # Small-row top-k deliberately exercises the fused persistent route, which
    # the production m64 table does not select.
    for geometry in ("flash", "pro", "glm", "glmf"):
        for rows in (1, 16):
            result.append((f"suspect-{geometry}-m{rows}", "export_b12x_dsv4_aot.py",
                           ["--geometry", geometry, "--decode-rows", str(rows),
                            "--only", f"index_topk_decode_m{rows}"]))
        # The production decode table selects the tiled m64 route; it must stay
        # identical across SM counts.
        result.append((f"production-indexer-{geometry}-m64", "export_b12x_dsv4_aot.py",
                       ["--geometry", geometry, "--decode-rows", "64",
                        "--only", "index_topk_decode_m64"]))
        mla = [f"sparse_mla_{mode}{kind}_m{rows}"
               for mode, rows in (("decode", 64), ("prefill", 4096))
               for kind in (("_win", "_c4", "_c128") if geometry in ("flash", "pro") else ("",))]
        result.append((f"suspect-{geometry}-mla", "export_b12x_dsv4_aot.py",
                       ["--geometry", geometry, "--only", ",".join(mla)]))
    for geometry in ("glmf", "glmf2", "kimik3"):
        for label, names in (("decode", "kda_m64"), ("prefill", "kda_m4096"), ("commit", "kda_commit")):
            result.append((f"kda-{geometry}-{label}", "export_b12x_dsv4_aot.py",
                           ["--geometry", geometry, "--only", names]))
    for heads in (48, 96):
        suffix = "" if heads == 48 else "_h96"
        names = [f"mla_output{suffix}_m{rows}" for rows in (64, 4096)]
        names += [f"mla_stock_query_h{heads}_m{rows}" for rows in (64, 4096)]
        if heads == 48:  # The projection and writer are shared across heads.
            names += [f"mla_stock_qkv_m{rows}" for rows in (64, 4096)]
            names += ["mla_packed_rank_norm_m4096", "mla_packed_rank_norm_fp8_m4096"]
        names += [f"dense_mla_{mode}{suffix}{cache}_m{rows}"
                  for cache in ("", "_fp8")
                  for mode, rows in (("decode", 64), ("verify", 64), ("extend", 4096))]
        result.append((f"kimi-mla-h{heads}", "export_b12x_dsv4_aot.py",
                       ["--geometry", "kimik3", "--only", ",".join(names)]))
    kimi_sparse = [f"sparse_mla{heads}{cache}_m{rows}"
                   for rows in (64, 4096) for heads in ("", "_h96") for cache in ("", "_fp8")]
    kimi_sparse += [f"sparse_mla_partial{cache}_h{begin}_m{rows}"
                    for rows in (64, 4096) for cache in ("", "_fp8") for begin in (0, 48)]
    result.append(("kimi-k31-sparse-mla", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik31", "--only", ",".join(kimi_sparse)]))
    result.append(("ml4-draft-context-fc", "export_b12x_dsv4_aot.py",
                   ["--geometry", "ml4", "--only", "draft_context_fc"]))
    result.append(("ml4-index", "export_b12x_dsv4_aot.py",
                   ["--geometry", "ml4", "--only", ",".join(
                       f"index_post{suffix}_m{rows}" for rows in (64, 4096) for suffix in ("", "_nope"))]))
    result.append(("mla-draft-h64", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join([
                       "mla_draft_producer_m64", "mla_draft_producer_fp8_m64", "mla_draft_output_m64",
                       "mla_draft_attention_full_m64", "mla_draft_attention_w4096_m64",
                       "mla_draft_attention_full_fp8_m64", "mla_draft_attention_w4096_fp8_m64",
                       "mla_draft_partial_full_m64", "mla_draft_partial_w4096_m64",
                       "mla_draft_partial_full_fp8_m64", "mla_draft_partial_w4096_fp8_m64",
                       "mla_draft_lse_combine2"])]))
    result.append(("kimi-residual", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join([
                       "attn_res_c1_keep_append", "attn_res_c2_add_append",
                       "attn_res_c4_add", "attn_res_c5_add",
                       "attn_res_c9_add", "attn_res_c9_replace", "attn_res_c9_keep"])]))
    result.append(("kimi-latent", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", "rmsnorm_h3584,rmsnorm_h7168,latent_down,latent_up"]))
    result.append(("kimi-situ", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join(
                       f"situ_i{width}" for width in (3072, 6144, 16896, 33792))]))
    result.append(("kimi-ffn", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", ",".join(
                       f"ffn_{op}_i{width}" for width in (3072, 6144, 16896, 33792)
                       for op in ("gate_up", "down")) + "," + ",".join(
                       f"ffn_gate_up_i{width}_comp" for width in (3072, 6144, 16896, 33792))]))
    result.append(("kimi-routing", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--only", "router_scores,expert_input_quant"]))
    # Match the shipping Context decode table, including its wide GLM Flash shape.
    for geometry in ("flash", "pro", "glm", "glmf", "ml4", "kimik31"):
        for rows in ((64, 128) if geometry == "glmf" else (64,)):
            names = [f"index_topk_decode_m{rows}"]
            if rows == 64:
                names.append(f"scored_index_topk_decode_m{rows}")
            result.append((f"dsa-decode-{geometry}-m{rows}", "export_b12x_dsv4_aot.py",
                           ["--geometry", geometry, "--decode-rows", str(rows),
                            "--max-context", "1048576", "--context-split", "on", "--only", ",".join(names)]))
    # Isolate callers of the shared contiguous prefill scorer for targeted changes.
    for geometry in ("flash", "pro", "glm", "glmf", "ml4", "kimik31", "minimax"):
        names = ["index_prefill"] if geometry == "minimax" else ["index_topk_prefill_m4096"]
        if geometry == "kimik31":
            names.append("scored_index_topk_prefill_m4096")
        result.append((f"dsa-prefill-{geometry}", "export_b12x_dsv4_aot.py",
                       ["--geometry", geometry, "--prefill-rows", "4096", "--only", ",".join(names)]))
    for label, names in (
        ("attention", "attention_decode,attention_extend,attention_decode_h32,attention_extend_h32"),
        ("kv-pack", "kv_pack,kv_pack_h2"),
        ("index-producer", "index_producer"),
        ("indexer", "index_decode,index_prefill"),
    ):
        result.append((f"minimax-{label}", "export_b12x_dsv4_aot.py",
                       ["--geometry", "minimax", "--decode-rows", "64",
                        "--prefill-rows", "4096", "--only", names]))
    minimax_dense_shapes = ((6144, 8192), (6144, 512), (6144, 128), (8192, 6144),
                            (6144, 12288), (12288, 6144), (6144, 3072), (3072, 6144),
                            (6144, 4096), (6144, 256), (6144, 6144), (6144, 1536),
                            (4096, 6144), (1536, 6144))
    minimax_dense = [f"mxfp8_k{k}_n{n}_s1_a8" for k, n in minimax_dense_shapes]
    minimax_dense += [f"quant_k{k}_bf16_a8" for k in (1536, 3072, 4096, 6144, 8192, 12288)]
    result.append(("minimax-dense", "export_b12x_dsv4_aot.py",
                   ["--geometry", "minimax", "--only", ",".join(minimax_dense)]))
    if scope == "suspects":
        return result
    # Inkling 2 Small: biased-sink GQA attention and the coordinator MXFP8 W8A8 expert package.
    result.append(("inkling2-attention", "export_b12x_dsv4_aot.py",
                   ["--geometry", "inkling2", "--decode-rows", "64", "--prefill-rows", "4096"]))
    result.extend((f"routed-{geometry}", "package_fp8_moe_aot.py",
                   ["--geometry", geometry, "--capacities", FP8_MOE_CAPACITIES, "--layouts", "tp1,tp2"])
                  for geometry in ("inkling2_mxfp8", "inkling2_nvfp4"))
    result.append(("inkling2-mini-attention", "export_b12x_dsv4_aot.py",
                   ["--geometry", "inkling2_mini", "--decode-rows", "64", "--prefill-rows", "4096"]))
    result.extend((f"routed-{geometry}", "package_fp8_moe_aot.py",
                   ["--geometry", geometry, "--capacities", FP8_MOE_CAPACITIES, "--layouts", "tp1"])
                  for geometry in ("inkling2_mini_mxfp8", "inkling2_mini_nvfp4"))
    for geometry in ("mimo", "mimof"):
        result.append((f"routed-{geometry}-row-addresses", "package_fp8_moe_aot.py",
                       ["--geometry", geometry, "--capacities", "2752", "--layouts", "tp2", "--row-addresses"]))
    result.append(("kimi-split", "export_b12x_kimi_split_aot.py", []))
    result.extend((geometry, "export_b12x_dsv4_aot.py", ["--geometry", geometry])
                  for geometry in GEOMETRIES)
    for family in ("dsv4f", "dsv4p"):
        for role in ("rtx_backbone", "rtx_tp2"):
            name = f"{family}-slices" + ("-rtx_tp2" if role == "rtx_tp2" else "")
            result.append((name, "export_b12x_slices_aot.py",
                           ["--geometry", family, "--role", role, "--rows", CAPACITIES,
                            "--width", "1:128,16:128,80:128,256:128,1024:128,4096:128",
                            *(["--atomic-min-capacity", "256"] if family == "dsv4p" else []), "--standard-names"]))
    for family in ("v41", "dsv4f", "dsv4p"):
        packages = load_file("compare_spark_packages", ROOT / "python/tools/lib/spark_packages.py")
        artifacts = {artifact.name: artifact for values in packages.native_spark_artifacts(family).values()
                     for artifact in values}
        for role, artifact in artifacts.items():
            width = 192 if family == "v41" and (
                not role.startswith("spark_w") or artifact.logical % 192 == 0) else 128
            rows = ",".join(map(str, _v41.spark_target_capacities(role))) if family == "v41" else CAPACITIES
            result.append((f"{family}-{role}", "export_b12x_slices_aot.py",
                           ["--geometry", family, "--role", role, "--rows", rows,
                            "--width", ",".join(f"{capacity}:{width}" for capacity in rows.split(",")),
                            *(["--atomic-min-capacity", "256"] if family == "dsv4p" and not role.startswith("spark_w") else []),
                            "--standard-names"]))
    result.extend([
        ("v41-fp8", "export_b12x_v41_fp8_aot.py", ["--rows", V41_PROJECTION_CAPACITIES]),
        ("v41-experts", "export_b12x_v41_experts_aot.py",
         ["--role", "coordinator", "--input-format", "bf16", "--rows", V41_DRAFT_CAPACITIES]),
        ("v41-index", "export_b12x_v41_index_aot.py", []),
        ("v41-router", "export_b12x_v41_router_aot.py", []),
        ("v41-attention", "export_b12x_v41_attention_aot.py", []),
        ("v41-attention-tp2", "export_b12x_v41_attention_aot.py", ["--heads", "32"]),
        ("step5-pointwise", "export_b12x_step5_aot.py", ["--heads", "64"]),
        ("step5-pointwise-tp2", "export_b12x_step5_aot.py", ["--heads", "32"]),
        ("step5-projections", "export_b12x_step5_aot.py", ["--heads", "64", "--group", "projections"]),
        ("step5-projections-tp2", "export_b12x_step5_aot.py", ["--heads", "32", "--group", "projections"]),
        ("step5-attention", "export_b12x_step5_aot.py", ["--heads", "64", "--group", "attention"]),
        ("step5-attention-tp2", "export_b12x_step5_aot.py", ["--heads", "32", "--group", "attention"]),
        ("step5-region-scores", "export_b12x_step5_aot.py", ["--heads", "64", "--group", "region-scores"]),
        ("step5-region-scores-tp2", "export_b12x_step5_aot.py", ["--heads", "32", "--group", "region-scores"]),
        ("step5-metadata", "export_b12x_step5_aot.py", ["--heads", "64", "--group", "metadata"]),
        ("step5-metadata-tp2", "export_b12x_step5_aot.py", ["--heads", "32", "--group", "metadata"]),
    ])
    for heads, suffix in ((128, ""), (64, "-tp2")):
        for group in ("pointwise", "projections", "attention"):
            result.append((f"muse-{group}{suffix}", "export_b12x_muse_aot.py",
                           ["--heads", str(heads), "--group", group]))
    result.append(("ergo-attention", "export_b12x_dsv4_aot.py", ["--geometry", "ergo_attention"]))
    result.append(("ergo-exl3-rank", "export_b12x_dsv4_aot.py", ["--geometry", "ergo_exl3"]))
    result.append(("ergo-experts", "export_b12x_dsv4_aot.py", ["--geometry", "ergo_mxfp4,ergo_tp"]))
    result.append(("muse-tp-combine", "export_b12x_muse_aot.py", ["--group", "tp-combine"]))
    result.append(("expert-partial", "export_b12x_expert_partial_aot.py", []))
    result.append(("expert-reply", "export_b12x_dsv4_aot.py", ["--geometry", "expert_reply"]))
    # The exporter derives every segment width from native_spark_artifacts.
    result.append(("native-experts", "export_b12x_dsv4_aot.py", ["--geometry", "native_experts"]))
    result.append(("muse-k6-dense", "export_b12x_dsv4_aot.py",
                   ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "muse"]))
    for role in ("rtx_backbone", "rtx_tp2", "dspark_tp2"):
        args = ["--role", role, "--rows", V41_DRAFT_CAPACITIES if role == "dspark_tp2" else V41_CAPACITIES, "--width", "192", "--standard-names"]
        result.append((f"v41-slices-{role}", "export_b12x_slices_aot.py", args))
    result.append(("v41-slices-rtx_tp2-hybrid", "export_b12x_slices_aot.py",
                   ["--role", "rtx_tp2", "--rows", "1,2,16,80", "--width", "192",
                    "--compact-max-capacity", "80", "--compact-live-rows", "8",
                    "--standard-names"]))
    for role in ("rtx_backbone", "rtx_tp2", "dspark_tp2"):
        result.append((f"v41-nvfp4-{role}", "export_b12x_v41_nvfp4_aot.py",
                       ["--role", role, "--rows", V41_CAPACITIES, "--tile-m", "16", "--output-shards", "0"]))
    result.extend((f"routed-{geometry}", "package_fp8_moe_aot.py",
                   ["--geometry", geometry, "--capacities", routed_capacities(geometry)])
                  for geometry in ROUTED_GEOMETRIES)
    result.extend((f"routed-{geometry}-tp2", "package_fp8_moe_aot.py",
                   ["--geometry", geometry, "--capacities", routed_capacities(geometry), "--layouts", "tp2", "--exact-slices"])
                  for geometry in ROUTED_GEOMETRIES if not geometry.startswith("glmfdense"))
    result.append(("routed-mimop-tp6", "package_fp8_moe_aot.py",
                   ["--geometry", "mimop", "--capacities", FP8_MOE_CAPACITIES,
                    "--layouts", "tp6", "--exact-slices"]))
    geometry_worlds = _packages.geometry_worlds
    for geometry in (geometry for geometry in ROUTED_GEOMETRIES if not geometry.startswith("glmfdense")):
        layouts = ",".join(f"tp{world}" for world in geometry_worlds(geometry))
        bf16_only = geometry.endswith(("_bf16", "_nvfp4", "_nvfp4a4"))
        for input_format in (("bf16",) if bf16_only else ("wire", "bf16")):
            result.append((f"routed-{geometry}-spark-{input_format}", "package_fp8_moe_aot.py",
                           ["--geometry", geometry, "--capacities", routed_capacities(geometry),
                            "--layouts", layouts, "--exact-slices", "--role", "spark",
                            "--input", input_format]))
    for geometry, bits in (("qwen4", "4,5"), ("glm", "4,5"), ("glmf", "3,4"),
                           ("dsv4p", "2,3"), ("kimik3", "2,3")):
        capacities = EXL3_CAPACITIES_KIMIK3 if geometry == "kimik3" else EXL3_CAPACITIES
        result.append((f"exl3-compact-{geometry}-k{bits.replace(',', '')}", "package_exl3_aot.py",
                       ["--geometry", geometry, "--capacities", capacities, "--bits", bits,
                        "--compact-companions"]))
    exl3_capacity_args = {geometry: EXL3_CAPACITIES_KIMIK3 if geometry == "kimik3"
                          else EXL3_CAPACITIES for geometry in EXL3_GEOMETRIES}
    result.extend((f"exl3-{geometry}", "package_exl3_aot.py",
                   ["--geometry", geometry, "--capacities", exl3_capacity_args[geometry]])
                  for geometry in EXL3_GEOMETRIES)
    result.extend((f"exl3-{geometry}-k23", "package_exl3_aot.py",
                   ["--geometry", geometry, "--capacities", exl3_capacity_args[geometry],
                    "--bits", "2,3"])
                  for geometry in EXL3_GEOMETRIES)
    for geometry, bits in (("glm", "4,5"), ("qwen4", "4,5"), ("step5", "4,6"), ("ml4", "4,5")):
        result.append((f"exl3-{geometry}-k" + bits.replace(",", ""), "package_exl3_aot.py",
                       ["--geometry", geometry, "--capacities", EXL3_CAPACITIES, "--bits", bits]))
    # Muse Spark: TP-resident K4/K5 experts; the generic partial epilogue is separate.
    result.append(("exl3-muse-k45", "package_exl3_aot.py",
                   ["--geometry", "muse", "--capacities", EXL3_CAPACITIES, "--bits", "4,5"]))
    # Include ordinary Spark programs and their additive row-address siblings
    # for every sum-epilogue EXL3 family (Muse replies per-expert partials).
    # Keep baseline packages free to use their own layout inventory and API.
    result.extend((name + '-spark', exporter, [*args, '--role', 'spark', '--source-package-layouts'])
                  for name, exporter, args in list(result)
                  if exporter == 'package_exl3_aot.py' and not name.startswith('exl3-compact-')
                  and args[args.index('--geometry') + 1] != 'muse')
    result.extend((f"context-split-{geometry}", "export_b12x_dsv4_aot.py",
                   ["--geometry", geometry, "--context-split-only"])
                  for geometry in ("flash", "pro", "glm", "glmf"))
    kimi_context = [f"mla_partial{cache}_h{begin}_t{tile}_m64"
                    for cache in ("", "_fp8") for begin in (0, 48) for tile in (8, 16)]
    kimi_context += ["paged_staging_gather", "paged_staging_gather_fp8", "lse_combine2"]
    result.append(("context-split-kimik3", "export_b12x_dsv4_aot.py",
                   ["--geometry", "kimik3", "--context-split", "on", "--only", ",".join(kimi_context)]))
    result.extend((f"exl3-routes-{geometry}", "export_b12x_exl3_routes_aot.py",
                   ["--geometry", geometry, "--capacities", exl3_capacity_args[geometry]])
                  for geometry in EXL3_GEOMETRIES)
    result.extend([
        ("kimi-k6-dense", "export_b12x_dsv4_aot.py", ["--geometry", "dense_trellis_k6,kimi_split"]),
        ("ml4-k6-dense", "export_b12x_dsv4_aot.py",
         ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "ml4"]),
        ("ml4", "export_b12x_dsv4_aot.py", ["--geometry", "ml4"]),
        # With its head split (ml42) and the token-split extras, as context-enabled images build.
        ("ml4-context", "export_b12x_dsv4_aot.py", ["--geometry", "ml4", "--context-split", "on"]),
        ("glm-k6-dense", "export_b12x_dsv4_aot.py",
         ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "glm"]),
        ("glmf-k6-dense", "export_b12x_dsv4_aot.py",
         ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "glmf"]),
        ("step5-dense-trellis", "export_b12x_dsv4_aot.py",
         ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "step5"]),
        ("inkling2-dense-trellis", "export_b12x_dsv4_aot.py",
         ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "inkling2"]),
        ("glmf-stage", "export_b12x_dsv4_aot.py", ["--geometry", "glmf_stage"]),
        ("glmf2-stage", "export_b12x_dsv4_aot.py", ["--geometry", "glmf2_stage"]),
        ("exlr8", "export_b12x_dsv4_aot.py", ["--geometry", "exlr8", "--exlr8-family", "glm"]),
        ("exlr8-glmf", "export_b12x_dsv4_aot.py", ["--geometry", "exlr8", "--exlr8-family", "glmf"]),
        ("glm-stage", "export_b12x_dsv4_aot.py", ["--geometry", "glm_stage"]),
        ("glm2-stage", "export_b12x_dsv4_aot.py", ["--geometry", "glm2_stage"]),
        ("exlr8-dense-trellis", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only",
          "trellis_q_b,trellis_o,trellis_gate_up,trellis_down"]),
        ("exlr8-dense-trellis-tp2", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only",
          "trellis_q_b_tp2,trellis_o_tp2,trellis_gate_up_tp2,trellis_down_tp2"]),
        ("exlr8-dense-trellis-bf16", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", ",".join(
             f"trellis_{name}{tp}_bf16" for tp in ("", "_tp2")
             for name in ("q_b", "o", "gate_up", "down"))]),
        ("exlr8-dense-a8", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", ",".join(
             [f"trellis_{name}{tp}_a8" for tp in ("", "_tp2")
              for name in ("q_b", "o", "gate_up", "down")]
             + [f"quant_k{k}_a8" for k in (2048, 6144, 8192, 12288, 16384)])]),
        ("exlr8-dense-mxfp8", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only",
          "mxfp8_q_a,mxfp8_kv_a,mxfp8_index_q,mxfp8_index_k"]),
        ("exlr8-dense-int4", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", "int4_q_b,int4_o"]),
        ("exlr8-dense-int4-tp2", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", "int4_q_b_tp2,int4_o_tp2"]),
        ("exlr8-dense-fp8-row", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", "fp8_row_lm_head,fp8_row_embedding"]),
        ("exlr8-dense-transforms", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", ",".join(
             [f"trellis_input_k{k}_{dt}" for k in (2048, 6144, 8192, 12288, 16384)
              for dt in ("f16", "bf16")]
             + [f"trellis_output_n{n}" for n in (6144, 8192, 12288, 16384)])]),
        ("exlr8-dense-glue", "export_b12x_dsv4_aot.py",
         ["--geometry", "exlr8_dense", "--only", ",".join(
             [f"swiglu_split_i{i}" for i in (12288, 6144)]
             + [f"f32_narrow_pack_n{n}_p{p}" for n, p in
                ((2048, 2624), (576, 2624), (128, 160), (32, 160))]
             + ["bf16_index_weights"])]),
        ("audio", "export_b12x_audio_aot.py", ["--capability", "120"]),
        ("vision-attention", "export_b12x_vision_aot.py", ["--capability", "120"]),
        ("vision-d96-pointwise", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "pointwise", "--learned-position"]),
        ("vision-d128-pointwise", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "pointwise", "--head-dim", "128", "--hidden", "2048", "--bf16-products", "--bf16-before-gamma"]),
        ("vision-d96-attention", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "attention"]),
        ("vision-d96-windows", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "attention", "--windowed"]),
        # Covers Muse transformer programs using the exporter's shared geometry.
        ("vision-transformer", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "transformer"]),
        ("vision-d128-attention", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "attention", "--head-dim", "128"]),
        ("vision-tower-kimi", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "tower", "--tower", "kimi",
            "--omit-program", "vision_projection_h4096_o4096", "--omit-program", "vision_gelu_h4096"]),
        ("vision-tower-minimax", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "tower", "--tower", "minimax"]),
        ("vision-tower-hy4f", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "tower", "--tower", "hy4f"]),
        ("vision-perception-inkling2", "export_b12x_vision_aot.py", ["--capability", "120", "--group", "perception", "--perception", "inkling2",
            "--omit-program", "vision_gelu_h4096"]),
        ("hy4f", "export_b12x_dsv4_aot.py", ["--geometry", "hy4f", "--decode-rows", "64", "--prefill-rows", "4096"]),
        ("hy4f2", "export_b12x_dsv4_aot.py", ["--geometry", "hy4f2", "--decode-rows", "64", "--prefill-rows", "4096"]),
        ("audio-pcm", "export_b12x_audio_aot.py", ["--capability", "120", "--group", "pcm"]),
    ])
    for name, _, args in result:
        if name.startswith("exlr8-dense-"):
            args.extend(["--dense-trellis-families", "glm"])
    result.extend(dense_geometry_jobs())
    result.extend((f"exlr8-dense-scope-{family}", "export_b12x_dsv4_aot.py",
                   ["--geometry", "exlr8_dense", "--dense-trellis-families", family])
                  for family in ("glm", "glmf"))
    return result


def opt_in_jobs(scope="all"):
    if scope == "suspects":
        return []
    result = [(f"{name}-mul1", exporter, [*args, "--codebook", "mul1"])
              for name, exporter, args in jobs(scope)
              if exporter == "package_exl3_aot.py"]
    result.append(("exl3-inkling2-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "inkling2", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--codebook", "mul1"]))
    result.append(("exl3-inkling2-k45-spark-mul1", "package_exl3_aot.py",
                   ["--geometry", "inkling2", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--role", "spark", "--source-package-layouts",
                    "--codebook", "mul1"]))
    result.append(("exl3-hy4f-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--codebook", "mul1"]))
    result.append(("exl3-hy4f-k45-spark-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--role", "spark", "--source-package-layouts",
                    "--codebook", "mul1"]))
    result.append(("exl3-compact-hy4f-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--compact-companions", "--codebook", "mul1"]))
    result.append(("exl3-hy4-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--codebook", "mul1"]))
    result.append(("exl3-hy4-k45-spark-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--role", "spark", "--source-package-layouts",
                    "--codebook", "mul1"]))
    result.append(("exl3-compact-hy4-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "hy4", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--compact-companions", "--codebook", "mul1"]))
    result.append(("exl3-ernie55f-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "ernie55f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--codebook", "mul1"]))
    result.append(("exl3-ernie55f-k45-spark-mul1", "package_exl3_aot.py",
                   ["--geometry", "ernie55f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--role", "spark", "--source-package-layouts",
                    "--codebook", "mul1"]))
    result.append(("exl3-compact-ernie55f-k45-mul1", "package_exl3_aot.py",
                   ["--geometry", "ernie55f", "--capacities", EXL3_CAPACITIES,
                    "--bits", "4,5", "--compact-companions", "--codebook", "mul1"]))
    result.append(("v41-dense-trellis", "export_b12x_dsv4_aot.py",
                   ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "v41"]))
    result.append(("exl3-v41-k2p53-mul1", "package_exl3_aot.py",
                   ["--geometry", "v41", "--capacities", EXL3_CAPACITIES,
                    "--bits", "25,3", "--codebook", "mul1"]))
    result.append(("exl3-v41-k2p53-spark-mul1", "package_exl3_aot.py",
                   ["--geometry", "v41", "--capacities", EXL3_CAPACITIES,
                    "--bits", "25,3", "--role", "spark", "--source-package-layouts",
                    "--codebook", "mul1"]))
    result.append(("exl3-compact-v41-k2p53-mul1", "package_exl3_aot.py",
                   ["--geometry", "v41", "--capacities", EXL3_CAPACITIES,
                    "--bits", "25,3", "--compact-companions", "--codebook", "mul1"]))
    result.append(("exl3-v41_dspark-k34-mul1", "package_exl3_aot.py",
                   ["--geometry", "v41_dspark", "--capacities", EXL3_CAPACITIES,
                    "--bits", "3,4", "--codebook", "mul1"]))
    result.append(("ling3", "export_b12x_dsv4_aot.py",
                   ["--geometry", "ling3", "--decode-rows", "64", "--prefill-rows", "4096",
                    "--max-context", "1048576", "--live-rows", "ling3"]))
    result.append(("ling32", "export_b12x_dsv4_aot.py",
                   ["--geometry", "ling32", "--decode-rows", "64", "--prefill-rows", "4096",
                    "--max-context", "1048576", "--live-rows", "ling3"]))
    result.append(("ling3-census", "export_b12x_ling3_aot.py",
                   ["--tp", "1,2", "--census-profile"]))
    result.append(("nemochonk-dense-trellis", "export_b12x_dsv4_aot.py",
                   ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "nemochonk"]))
    result.append(("glm54", "export_b12x_dsv4_aot.py",
                   ["--geometry", "glm54,glm54_tp2", "--decode-rows", "64", "--prefill-rows", "4096",
                    "--max-context", "1048576", "--context-split", "on", "--live-rows", "glm54"]))
    result.append(("glm54-dense-trellis", "export_b12x_dsv4_aot.py",
                   ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "glm54",
                    "--fitq-a8-decode", "--fitq-a8-decode-families", "glm54"]))
    result.append(("vision-tower-glm54", "export_b12x_vision_aot.py",
                   ["--capability", "120", "--group", "tower", "--tower", "glm54"]))
    # GLM-5.4's experts have GLM 5.3's shapes: slot class M holds the 3-bit package, H the 4-bit one.
    slots = load_file("comparison_fitq", ROOT / "python/tools/lib/_fitq_aot.py").FITQ_SLOT_CLASSES
    for name in ("M", "H"):
        args = ["--geometry", "glm", "--capacities", EXL3_CAPACITIES,
                "--bits", ",".join(map(str, slots[name])), "--codebook", "fitq"]
        result.append((f"exl3-glm54-{name}", "package_exl3_aot.py", args))
        result.append((f"exl3-glm54-{name}-spark", "package_exl3_aot.py",
                       [*args, "--role", "spark", "--source-package-layouts"]))
    return result


def routed_package_layouts(package, geometry, base, role):
    """Evaluate this checkout's shipped layout policy without entering its compiler."""
    requested = None
    if role == "spark":
        shared = ROOT / "python/tools/lib/spark_packages.py"
        if shared.is_file():
            worlds = load_file("source_spark_packages", shared).geometry_worlds(geometry)
        else:
            scope = load_file("source_release_scope", ROOT / "scripts/build/release-scope.py")
            family = geometry.partition('_')[0]
            worlds = sorted({int(item.split('=')[1])
                             for item in scope.PREVIOUS_RELEASE_FLOOR['GENERIC_SPARK_COUNTS']
                             if item.split('=')[0] == family})
            if not worlds:
                # A family absent from release scope must use its own planner's
                # registered worlds, never the exporter's unused geometric defaults.
                source = (ROOT / "rust/crates/cuteafd-loader/src/plan/experts.rs").read_text()
                import re
                match = re.search(r'if family == "' + re.escape(family)
                                  + r'" \{ matches!\(world, ([0-9 |]+)\)', source)
                if not match:
                    raise ValueError(f"{geometry}: no shipped release or planner world witness")
                worlds = [int(value.strip()) for value in match[1].split('|')]
        requested = ','.join(f'tp{world}' for world in worlds)
    path = Path(package.__file__)
    tree = ast.parse(path.read_text())
    build = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build")
    selected = []
    for node in build.body:
        # The layout policy ends where the input-format/wire selection begins.
        if isinstance(node, ast.Assign) and any(
                isinstance(name, ast.Name) and name.id in ("kind", "wire")
                for target in node.targets
                for name in (target.elts if isinstance(target, ast.Tuple) else [target])):
            break
        if node.lineno > next(item.lineno for item in build.body if isinstance(item, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == "capacities"
                                      for target in item.targets)):
            selected.append(node)
    else:
        raise ValueError(f"{path}: production layout policy has no compiler boundary")
    args = argparse.Namespace(geometry=geometry, role=role, layouts=requested, exact_slices=True,
                              all_spark_counts=False)
    namespace = {**vars(package), "args": args, "base": base}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    layouts = namespace.get("layouts")
    if not isinstance(layouts, list) or not layouts:
        raise ValueError(f"{path}: production layout policy returned no layouts")
    return layouts


def routed_core_variants(package, role, weights):
    """Read the compared checkout's production policy, including old baselines."""
    path = Path(package.__file__)
    tree = ast.parse(path.read_text())
    policy = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "core_variants"), None)
    if policy is None:
        return (False,)
    namespace = {}
    exec(compile(ast.Module(body=[policy], type_ignores=[]), str(path), "exec"), namespace)
    select = namespace["core_variants"]
    variants = (select(role, weights, os.environ.get("CUTEAFD_BUILD_KIND", "development"))
                if len(policy.args.args) > 2 else
                select(role, weights) if len(policy.args.args) > 1 else select(role))
    if not variants or any(type(value) is not bool for value in variants) or len(set(variants)) != len(variants):
        raise ValueError(f"{path}: invalid production core-variant policy")
    return variants


def export_routed(extra, output, selected_objects=None):
    """Use the package's exact compiler/form policy without linking its DSOs."""
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.fp8_moe import (
        GEOMETRIES, compile_fp8_moe_aot, fp8_moe_scratch_bytes, prefill_forms,
    )
    import package_fp8_moe_aot as package
    geometry = extra[extra.index("--geometry") + 1]
    capacities = sorted({int(item) for item in extra[extra.index("--capacities") + 1].split(",")})
    base = GEOMETRIES[geometry]
    role = extra[extra.index("--role") + 1] if "--role" in extra else "coordinator"
    source_policy = "--source-package-layouts" in extra
    layouts = (routed_package_layouts(package, geometry, base, role) if source_policy else
               extra[extra.index("--layouts") + 1].split(",") if "--layouts" in extra else ["tp1"])
    if "--exact-slices" in extra and not source_policy:
        for layout in list(layouts):
            tp = int(layout.removeprefix("tp"))
            widths = sorted(set(package.exact_widths(base.intermediate, tp)), reverse=True)
            if tp > 1 and widths and base.with_tp(tp).slice * tp > base.intermediate:
                layouts += [f"tp{tp}-w{width}" for width in widths]
            if base.weights == "mxfp4" and base.intermediate // 128 % tp:
                layouts += [f"tp{tp}-w{width}" for width in sorted(
                    set(package.exact_widths(base.intermediate, tp, 32)), reverse=True)]
    indirect = "--row-addresses" in extra
    role = extra[extra.index("--role") + 1] if "--role" in extra else "coordinator"
    requested_input = extra[extra.index("--input") + 1] if "--input" in extra else None
    wire = indirect or package.input_kind(role, base.weights, requested_input) == "wire"
    # Spark packages carry the row-addressed programs the exporter emits
    # (`segmented_forms`); coordinator and --row-addresses runs need only the
    # segment API, so a baseline fork without it still compares ordinary programs.
    segment_forms = ()
    if role == "spark" or indirect:
        from b12x.integration.cuteafd.fp8_moe import fp8_moe_segment_scratch_bytes
    if role == "spark" and not indirect:
        if hasattr(package, "segmented_forms"):
            from b12x.integration.cuteafd.fp8_moe import nvfp4_a4_fused
            segment_forms = package.segmented_forms(base, wire, nvfp4_a4_fused())
        elif wire and base.weights in ("fp8", "mxfp4"):
            # A baseline package that predates per-format segment programs
            # exported every form of FP8/MXFP4 wire streams only.
            segment_forms = package.FORMS
    records = []
    layout_metadata = {}
    for layout in dict.fromkeys(layouts):
        tp, g = package.layout_geometry(base, layout)
        layout_metadata[layout] = {
            "tp": tp, **{key: getattr(g, key) for key in
                ("hidden", "slice", "experts", "top_k", "intermediate", "weights")},
            "input": "wire" if wire else "bf16",
            "abi_version": package.ABI_VERSION, "activation": g.activation,
            "projection": g.projection, "swiglu_limit": g.swiglu_limit,
            **({"scale_convention": getattr(g, "scale_convention", "multiplier")} if g.weights == "nvfp4" and not getattr(g, "dynamic_nvfp4", False) else {}),
            **dict(zip(("swiglu_alpha", "swiglu_beta"), package.activation_params(
                g.activation, g.weights, getattr(g, "swiglu_alpha", None),
                getattr(g, "swiglu_beta", None), g.swiglu_limit))),
        }
        forms = [(rows, "auto", indirect) for rows in capacities]
        forms += [(rows, form, indirect) for rows in capacities for form in prefill_forms(g, rows, wire)]
        if not indirect:
            forms += [(package.SEGMENT_MAX_ROWS, form, True) for form in segment_forms]
        # Segment programs get a compressed-reply producer only where the package says so.
        segment_replies = getattr(package, "segment_replies", None)
        forms = [(rows, form, addresses, core) for rows, form, addresses in forms
                 for core in routed_core_variants(package, role, g.weights)
                 if not (core and addresses and not indirect and segment_replies and not segment_replies(g.weights))]
        for rows, form, row_addresses, core_only in forms:
            stem = f"fp8moe_{geometry}_{layout.replace('-', '_')}_m{rows}" + ("" if form == "auto" else "_" + form)
            if row_addresses and not indirect:
                stem += "_segments"
            if core_only:
                stem += "_core"
            if selected_objects is not None and stem not in selected_objects:
                continue
            def construct():
                with exportable_compilation():
                    program = compile_fp8_moe_aot(g, route="stream" if row_addresses else "auto",
                        max_rows=package.SEGMENT_MAX_ROWS if row_addresses else rows, wire=wire, prefill=form,
                        **({"row_addresses": True} if row_addresses else {}),
                        **({"core_only": True} if core_only else {}))
                if not row_addresses:
                    scratch = fp8_moe_scratch_bytes(g, "auto", rows, wire, form)
                elif hasattr(package, "segment_scratch_bytes") and not indirect:
                    scratch = package.segment_scratch_bytes(g, rows, form, wire)
                else:
                    scratch = fp8_moe_segment_scratch_bytes(g, rows, package.SEGMENT_MAX_ROWS, form,
                                                            **({} if wire else {"wire": False}))
                return program, scratch
            program, scratch = recorded_construction(construct)
            program.export_to_c(str(output), stem, "cuteafd_" + stem)
            checked = validate_exported_header(program, output / f"{stem}.h", "cuteafd_" + stem)
            if checked["argument_count"] != package.POINTERS + 2:
                raise ValueError(f"{stem}: unexpected routed expert ABI")
            records.append({"name": stem, "layout": layout, "capacity": rows, "form": form, "abi": checked,
                            **({"core_only": True} if core_only else {}),
                            "scratch_bytes": scratch})
            print(f"exported {stem}", flush=True)
    (output / "routed.json").write_text(json.dumps({"programs": records, "layouts": layout_metadata}, indent=2) + "\n")


@contextmanager
def cpu_trellis_luts(modules, cpu_device):
    # Each tier module binds the helper independently. The LUT is a runtime
    # buffer, not a compiler input; retain its values without initializing CUDA.
    originals = [(module, module._trellis256_execution_lut) for module in modules]
    try:
        for module, original in originals:
            module._trellis256_execution_lut = lambda device, codebook, original=original: original(cpu_device, codebook)
        yield
    finally:
        for module, original in originals:
            module._trellis256_execution_lut = original


def _policy_role_args(policy, role):
    """Role argument for a loaded package's policy function.

    Every package that accepts a role is called with it explicitly; a baseline
    from before the role split takes two arguments and is called without one.
    """
    return (role,) if getattr(getattr(policy, "__code__", None), "co_argcount", 0) >= 3 else ()


def sparkinfer_supports_routed_mul1(checkout_root: Path) -> tuple[bool, str]:
    override_src = os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR")
    override_lock = os.environ.get("CUTEAFD_SPARKINFER_LOCK_FILE")
    if checkout_root.resolve() == ROOT.resolve() and override_src:
        source = Path(override_src).expanduser().resolve()
        lock = Path(override_lock).expanduser().resolve() if override_lock else checkout_root / "third_party/sparkinfer.lock.json"
    else:
        source = checkout_root / "third_party/sparkinfer"
        lock = checkout_root / "third_party/sparkinfer.lock.json"
    revision = json.loads(lock.read_text()).get("revision", "unknown") if lock.is_file() else "unknown"
    codebooks = source / "b12x/moe/_shared/trellis_codebooks.py"
    mixed = source / "b12x/moe/_shared/kernels/w4a16/mixed_trellis.py"
    if not codebooks.is_file() or not mixed.is_file():
        return False, str(revision)
    spec = importlib.util.spec_from_file_location("_compare_sm_trellis_codebooks_probe", codebooks)
    if spec is None or spec.loader is None:
        return False, str(revision)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    supported = (getattr(module, "MUL1", None) == "mul1"
                 and "mul1" in getattr(module, "CODEBOOKS", ())
                 and "MUL1" in mixed.read_text(encoding="utf-8"))
    return bool(supported), str(revision)


def require_routed_mul1_pin(checkout_root: Path) -> None:
    supported, revision = sparkinfer_supports_routed_mul1(checkout_root)
    if not supported:
        raise ValueError(
            f"EXL3 routed-expert MUL1 requires a newer SparkInfer pin (current revision {revision})"
        )


def sparkinfer_supports_routed_fitq(checkout_root: Path) -> tuple[bool, str]:
    override_src = os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR")
    override_lock = os.environ.get("CUTEAFD_SPARKINFER_LOCK_FILE")
    if checkout_root.resolve() == ROOT.resolve() and override_src:
        source = Path(override_src)
        lock = Path(override_lock) if override_lock else checkout_root / "third_party/sparkinfer.lock.json"
    else:
        source = checkout_root / "third_party/sparkinfer"
        lock = checkout_root / "third_party/sparkinfer.lock.json"
    revision = json.loads(lock.read_text()).get("revision", "unknown") if lock.is_file() else "unknown"
    codebooks = source / "b12x/moe/_shared/trellis_codebooks.py"
    mixed = source / "b12x/moe/_shared/kernels/w4a16/mixed_trellis.py"
    if not codebooks.is_file() or not mixed.is_file():
        return False, str(revision)
    spec = importlib.util.spec_from_file_location("_compare_sm_trellis_codebooks_fitq_probe", codebooks)
    if spec is None or spec.loader is None:
        return False, str(revision)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    supported = (getattr(module, "FITQ", None) == "fitq"
                 and hasattr(module, "normalize_mixed_codebook")
                 and "def fitq_row_scale_table(" in mixed.read_text(encoding="utf-8"))
    return bool(supported), str(revision)


def require_routed_fitq_pin(checkout_root: Path) -> None:
    supported, revision = sparkinfer_supports_routed_fitq(checkout_root)
    if not supported:
        raise ValueError(
            f"EXL3 routed-expert FITQ requires a newer SparkInfer pin (current revision {revision})"
        )


def exl3_cpu_lut_scope():
    import torch
    from b12x.moe._shared import trellis_codebooks
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis
    luts = [mixed_trellis]
    if getattr(trellis_codebooks, "MUL1", None) == "mul1":
        from b12x.moe._shared.kernels.w4a16 import mixed_trellis4
        luts.append(mixed_trellis4)
    return cpu_trellis_luts(tuple(luts), torch.device("cpu"))


def export_exl3(extra, output):
    """Follow production coordinator profiles and tuning, but allocate no CUDA buffers."""
    if "--codebook" in extra:
        requested_cb = extra[extra.index("--codebook") + 1]
        if requested_cb == "mul1":
            require_routed_mul1_pin(ROOT)
        elif requested_cb == "fitq":
            require_routed_fitq_pin(ROOT)
    import torch
    with exl3_cpu_lut_scope():
        _export_exl3(extra, output, tuple(torch.cuda.get_device_capability()))


def export_ling_decode(ling, identity, output):
    """Apply the same runtime LUT CPU scope as the existing EXL3 capture."""
    if identity.format == ling.FORMATS[0]:
        require_routed_mul1_pin(ROOT)
        with exl3_cpu_lut_scope():
            recorded_construction(ling.export_exl3_decode, identity, output)
    else:
        recorded_construction(ling.export_fp8_decode, identity, output)


def _export_exl3(extra, output, compute=None):
    import package_exl3_aot as package
    from export_b12x_exl3_aot import export
    geometry = extra[extra.index("--geometry") + 1]
    requested = extra[extra.index("--capacities") + 1]
    capacities = (package.package_capacities(geometry, requested) if hasattr(package, "package_capacities")
                  else sorted({int(item) for item in requested.split(",")}))
    bits = tuple(int(item) for item in extra[extra.index("--bits") + 1].split(",")) if "--bits" in extra else (3, 4)
    codebook = extra[extra.index("--codebook") + 1] if "--codebook" in extra else "mcg"
    if codebook not in ("mcg", "mul1", "fitq"):
        raise ValueError(f"unsupported EXL3 codebook: {codebook}")
    compact = "--compact-companions" in extra
    role = extra[extra.index("--role") + 1] if "--role" in extra else "coordinator"
    # Ungated NemoChonk FITQ coordinator Q pairs (#1114), and MUL1 K=2.5 outside its warp-specialized cells
    # run the cooperative kernel only (#631, #796, #887, #898); older baselines run cooperative for all
    # FITQ coordinator Q pairs and all MUL1 K=2.5.
    def cooperative_cell(width, capacity):
        if hasattr(package, "mul1_k2p5") and package.mul1_k2p5(codebook, bits):
            if not hasattr(package, "MUL1_K2P5_WS_WIDTHS"):
                return True
            geom_kw = ({"geometry": geometry}
                       if "geometry" in inspect.signature(package.cooperative_only_export).parameters else {})
            return package.cooperative_only_export(
                codebook, bits, role, width=width, capacity=capacity, compact=compact, **geom_kw)
        if not hasattr(package, "fitq_cooperative_only"):
            return False
        if "geometry" in inspect.signature(package.fitq_cooperative_only).parameters:
            return package.fitq_cooperative_only(codebook, bits, role, geometry)
        return package.fitq_cooperative_only(codebook, bits, role)
    fitq_q = hasattr(package, "fitq_q") and package.fitq_q(codebook, bits)
    q_a8 = "--fitq-q-a8" in extra
    if q_a8 and not fitq_q:
        raise ValueError("--fitq-q-a8 requires a FITQ Q pair")
    a8_decode = "--fitq-a8-decode" in extra
    # A baseline package that predates the FITQ 2.0 slot packages (#1053) has no selector.
    slot_class = package.fitq_slot_class(codebook, bits) if hasattr(package, "fitq_slot_class") else None
    if a8_decode and (role != "coordinator" or compact or not (
            package.fitq_slot_a8_decode(geometry, slot_class) if slot_class else
            codebook == "fitq" and geometry in package.FITQ_A8_DECODE_GEOMETRIES and bits in package.FITQ_A8_DECODE_PAIRS)):
        raise ValueError("--fitq-a8-decode requires a supported coordinator FITQ pair or slot class")
    if compact:
        if len(bits) != 2:
            raise ValueError("compact companions require two-tier Spark exports")
        role = "spark"
        profiles = package.compact_profiles(geometry, package.build_profiles(role, geometry))
    else:
        profiles = (package.build_profiles(role, geometry) if "--source-package-layouts" in extra
                    else package.profiles_for_role(role, geometry))
        if codebook == "fitq" and role == "spark" and hasattr(package, "even_world"):
            profiles = [entry for entry in profiles
                        if package.even_world(geometry, int(entry[0].split("-")[0][2:]))]
    qualify = "--qualify-mul1-a8" in extra
    if qualify:
        package.check_mul1_a8_qualification(geometry, role, codebook, bits, capacities)
        if compute != (12, 0) or compact:
            raise ValueError("MUL1 A8 qualification requires canonical SM120 profiles")
    if slot_class:
        from export_b12x_exl3_aot import export_slots
        for profile, width, experts, topk, dtype, _ in profiles:
            for rows, schedule, options in package.slot_exports(
                    geometry, role, width, slot_class, capacities, a8_decode=a8_decode):
                recorded_construction(export_slots, output / profile / (f"m{rows}" + (f"-{schedule}" if schedule else "")),
                                      width, experts, rows, topk=topk, output_dtype=dtype, **options)
        return
    schedule_params = inspect.signature(package.default_decode_schedule).parameters
    schedule_kwargs = {k: v for k, v in dict(codebook=codebook, compute=compute).items() if k in schedule_params}
    for profile, width, experts, topk, dtype, _ in profiles:
        for rows in capacities:
            cooperative_only = cooperative_cell(width, rows)
            options = {"compile_only": True}
            if codebook != "mcg":
                options["codebook"] = codebook
            if compact:
                options["compact_weights"] = True
            tile = ((64, 128, 64, 128) if compact else
                    package.decode_tile(geometry, width, rows, codebook=codebook, bits=bits))
            if tile is not None:
                options["tile"] = tile
            options["hidden"] = package.GEOMETRIES[geometry][0]
            if package.activation(geometry) != "silu":
                options["activation"] = package.activation(geometry)
            block = (package.cooperative_route_block(geometry, rows, role)
                     if cooperative_only else
                     package.route_block(geometry, rows, *_policy_role_args(package.route_block, role)))
            # A baseline package that predates the measured-tier gate only has
            # the width/capacity predicate; keep its exports loadable.
            compact_ws = compact and len(bits) == 2 and (
                package.compact_ws_export(geometry, role, width, rows, bits)
                if hasattr(package, 'compact_ws_export') else
                package.compact_warp_specialized(geometry, role, width, rows))
            # Baselines retain their measured-tier filter; current packages use
            # every two-tier prefill cell except measured V4 Pro losses and Kimi RTX policy.
            ws_tiers = getattr(package, "WS_TIER_PAIRS", None)
            eligible = ((geometry, bits) in ws_tiers if ws_tiers is not None
                        else geometry != "kimik3" or bits == (2, 3))
            ws = compact_ws or (len(bits) == 2 and tile is None and not cooperative_only
                                and (role != "coordinator" or eligible)
                                and package.warp_specialized(geometry, role, width, rows))
            if ws:
                block = (package.compact_ws_route_block(geometry, role, width, rows)
                         if compact_ws else
                         package.ws_route_block(geometry, role, width, rows)
                         if hasattr(package, "ws_route_block") else 64)
                # The compact keyword only exists where the compact WS policy does;
                # never pass it to a baseline package that predates the policy.
                compact_kw = {"compact": True} if compact_ws else {}
                options["warp_specialized"] = True
                if codebook != "fitq" and package.wire_input(geometry, role, width, rows, **compact_kw):
                    options["wire_input"] = True
                stages = package.ws_input_stages(geometry, role, width, rows, **compact_kw)
                if stages is not None:
                    options["ws_input_stages"] = stages
                if hasattr(package, "ws_tiling_options"):
                    options.update(package.ws_tiling_options(
                        geometry, role, profile, width, rows, bits, codebook, compute, **compact_kw))
                else:
                    if package.ws_dynamic_tiles(geometry, role, width, rows, **compact_kw):
                        options["ws_dynamic_tiles"] = True
                    policy_tile = package.ws_tile(geometry, role, width, rows, **compact_kw)
                    if policy_tile is not None:
                        options["tile"] = policy_tile
            elif (len(bits) == 2 and tile is None and hasattr(package, "fused_input_rotation")
                  and package.fused_input_rotation(geometry, role, width, rows)):
                options["fused_input_rotation"] = True
            elif len(bits) == 2 and package.token_major_rotation(
                    geometry, rows, *_policy_role_args(package.token_major_rotation, role)):
                options["token_major_rotation"] = True
            if block != 8:
                options["route_block"] = block
            if (limit := package.swiglu_limit(geometry)) != 10.0:
                options["swiglu_limit"] = limit
            if (not ws and hasattr(package, "mul1_routed_decode_export")
                    and package.mul1_routed_decode_export(
                        geometry, role, codebook, bits, compact, rows, compute)):
                options["mul1_routed_decode"] = True
            default_options = dict(options)
            if (schedule := package.default_decode_schedule(
                    geometry, role, profile, rows, list(bits), **schedule_kwargs)) is not None:
                default_options["decode_schedule"] = schedule
            recorded_construction(export, output / profile / f"m{rows}", width, experts, rows, bits, "auto", topk, dtype, **default_options)
            if not compact and codebook != "fitq":
                for schedule, schedule_options in package.decode_schedule_variants(geometry, role, profile, rows):
                    recorded_construction(export, output / profile / f"m{rows}-{schedule}", width, experts, rows, bits, "auto", topk,
                           dtype, **{**options, **schedule_options})
            # FITQ WS A8 prefill siblings (#491) and the coordinator Q pair's (#830), exactly as
            # package_exl3_aot.py exports them; a baseline package that predates them has no selector.
            a8 = getattr(package, "fitq_ws_a8_export", None)
            if q_a8 and role == "coordinator" and rows > 128:
                activation = options.get("activation")
                routing = "packed" if activation in getattr(package, "UNGATED_ACTIVATIONS", ()) else "auto"
                recorded_construction(export, output / profile / f"m{rows}-a8", width, experts, rows, bits, routing, topk,
                       dtype, compile_only=True, hidden=options["hidden"], codebook=codebook,
                       swiglu_limit=package.swiglu_limit(geometry), warp_specialized=True, route_block=64,
                       ws_dynamic_tiles=True, activations="a8", broadcast_suh=True, fitq_q_geometry=geometry,
                       **({"activation": activation} if activation else {}))
            elif (not fitq_q or q_a8) and a8 is not None and a8(role, profile, codebook, compact, default_options):
                a8_options = getattr(package, "fitq_ws_a8_options",
                                     lambda _role, options: {**options, "activations": "a8"})
                if "geometry" in inspect.signature(a8_options).parameters:
                    a8_options = functools.partial(a8_options, geometry=geometry, width=width,
                                                   capacity=rows, bits=bits)
                recorded_construction(export, output / profile / f"m{rows}-a8", width, experts, rows, bits, "auto", topk,
                       dtype, **a8_options(role, default_options))
            elif qualify and rows > 128:
                recorded_construction(export, output / profile / f"m{rows}-{package.MUL1_A8_QUALIFICATION}",
                                      width, experts, rows, bits, "auto", topk, dtype, **package.mul1_a8_options(
                                          default_options, geometry=geometry, role=role, width=width, capacity=rows))
            elif (hasattr(package, "mul1_a8_export")
                  and package.mul1_a8_export(geometry, codebook, bits, compact, width, rows)):
                # V4.1's MUL1 K2.5 / K3 prefill siblings (#898).
                recorded_construction(export, output / profile / f"m{rows}-a8", width, experts, rows, bits, "auto",
                                      topk, dtype, **package.mul1_a8_options(
                                          default_options, geometry=geometry, role=role, width=width, capacity=rows))
        if a8_decode:
            options = package.a8_decode_options(geometry, width, bits)
            routing = options.pop("routing")
            for rows in package.FITQ_A8_DECODE_CAPACITIES:
                recorded_construction(export, output / profile / f"m{rows}-a8-decode", width, experts, rows,
                                      bits, routing, topk, dtype, compile_only=True, **options)
        # Baselines before row-address support must still export ordinary cells.
        if hasattr(package, 'segment_export_options') and 'row_addresses' in inspect.signature(export).parameters:
            options = package.segment_export_options(
                geometry, role, width, compact=compact,
                **({'world': int(profile.split('-')[0][2:])} if compact and
                   'world' in inspect.signature(package.segment_export_options).parameters else {}),
                **({'codebook': codebook} if codebook != 'mcg' else {}),
                **({'bits': bits} if 'bits' in inspect.signature(package.segment_export_options).parameters else {}))
            if options is not None:
                recorded_construction(export, output / profile / f'm{package.SEGMENT_MAX_ROWS}-segments',
                                      width, experts, package.SEGMENT_MAX_ROWS, bits, 'auto', topk,
                                      'bf16', compile_only=True, **options)
                # The FITQ merged-wave A8 twin (#659); a baseline that predates it has no selector.
                twin = getattr(package, 'fitq_segment_a8_options', None)
                if codebook == 'fitq' and twin is not None and (a8_options := twin(options)) is not None:
                    recorded_construction(export, output / profile / f'm{package.SEGMENT_MAX_ROWS}-segments-a8',
                                          width, experts, package.SEGMENT_MAX_ROWS, bits, 'auto', topk,
                                          'bf16', compile_only=True, **a8_options)


def export_exl3_routes(extra, output):
    """Cover every production route-block/capacity pair without linking its bridge."""
    import package_exl3_aot as package
    from export_b12x_exl3_routes_aot import export
    geometry = extra[extra.index("--geometry") + 1]
    capacities = sorted({int(item) for item in extra[extra.index("--capacities") + 1].split(",")})
    profiles = package.profiles_for_role("coordinator", geometry)
    _, _, experts, topk, _, _ = profiles[0]
    for rows in capacities:
        blocks = sorted({(package.ws_route_block(geometry, "coordinator", width, rows)
                          if hasattr(package, "ws_route_block") else 64)
                         if package.warp_specialized(geometry, "coordinator", width, rows)
                         else package.route_block(
                             geometry, rows, *_policy_role_args(package.route_block, "coordinator"))
                         for _, width, *_ in profiles})
        for block in blocks:
            stem = f"m{rows}" if len(blocks) == 1 else f"m{rows}-b{block}"
            export(output / stem, rows, experts, topk, block)


def comparison_job_args(exporter, extra, role):
    if exporter == "package_exl3_aot.py":
        return [*extra, "--role", role]
    if (exporter == "export_b12x_dsv4_aot.py" and "--geometry" in extra
            and extra[extra.index("--geometry") + 1] == "exlr8"):
        return [*extra, "--exlr8-role", role]
    return extra


def ling_decode_source():
    """Planning must read the selected checkout, not a cached exporter from
    another worker or the script's default checkout."""
    path = ROOT / "python/tools/aot/ling3_decode_package.py"
    name = "_comparison_ling_decode_source"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # dataclass uses its declaring module while constructing the type.
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous
    return module


def worker_capability(payload):
    if payload["exporter"] == "ling3_decode_package.py":
        identity, _, _ = ling_decode_source().validate_worker_payload(payload)
        return tuple(identity.compute)
    extra = payload["args"]
    native_spark = (payload["exporter"] == "export_b12x_slices_aot.py"
                    and any(role.startswith("spark") for role in extra))
    exl3_spark = payload["exporter"] == "package_exl3_aot.py" and (
        "--compact-companions" in extra or
        ("--role" in extra and extra[extra.index("--role") + 1] == "spark"))
    routed_spark = (payload["exporter"] == "package_fp8_moe_aot.py" and "--role" in extra
                    and extra[extra.index("--role") + 1] == "spark")
    segment_spark = (payload["exporter"] == "export_b12x_dsv4_aot.py" and "--geometry" in extra
                     and extra[extra.index("--geometry") + 1] in ("native_experts", "exlr8")
                     and (payload.get("role") == "spark" or
                          ("--exlr8-role" in extra and extra[extra.index("--exlr8-role") + 1] == "spark")))
    return (12, 1) if native_spark or exl3_spark or routed_spark or segment_spark else (12, 0)


def standalone_program_cache_guard(payload):
    """The selected checkout's standalone_program_cache_disabled() (#803), failing closed.

    Only a --baseline-source worker without program records, and with no active
    export-cache recorder, may run a checkout older than the guard unguarded.
    A helper, so worker()'s frame holds no _export_cache module for
    kernel_records to record as a job read."""
    foreign = payload.get("baseline_source") is True and not payload.get("program_records")
    try:
        import _export_cache
    except ImportError:
        if foreign:
            return nullcontext()
        raise
    disabled = getattr(_export_cache, "standalone_program_cache_disabled", None)
    if disabled is not None:
        return disabled()
    recorder = getattr(_export_cache, "ACTIVE", None)
    if foreign and not (recorder is not None and getattr(recorder, "active", False)):
        return nullcontext()
    raise RuntimeError(f"{_export_cache.__file__} has no standalone_program_cache_disabled(); "
                       "refusing to export without the standalone ProgramCache guard")


def worker(payload, *, placement_mode=False):
    global PROGRAM_RECORDER, PROGRAM_PLANS
    output = Path(payload["output"])
    ling_decode = payload["exporter"] == "ling3_decode_package.py"
    if ling_decode:
        ling = ling_decode_source()
        identity, revision, tree = ling.validate_worker_payload(payload)
        ling.require_candidate_source(ROOT, identity, revision, tree)
        load_file("ling_decode_filesystem", ROOT / "scripts/build/assert-build-filesystem.py").check_path(str(output))
        output.mkdir(parents=True, exist_ok=False)
    os.environ["TRITON_CACHE_DIR"] = str(output.parent / f".triton-cache-{payload['sms']}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"
    os.environ["CUTEAFD_EXPORT_NARROW_AOT"] = "1"
    os.environ["CUTEAFD_EXPORT_HC_LAGGED"] = "1"
    # As native/CMakeLists.txt: Triton line info embeds the checkout path (#1485).
    os.environ["TRITON_DISABLE_LINE_INFO"] = "1"
    sys.path[:0] = [str(ROOT / "python/tools/lib"), str(ROOT / "python/tools/aot")]
    import _pinned_sparkinfer
    capability = worker_capability(payload)
    try:
        from b12x._lib.aot_target import describe_target
    except ImportError:
        from b12x._lib.compile_pool import _initialize_worker
        _initialize_worker(0, capability, "sm-export-comparison", "sm-export-comparison",
                           payload["sms"], 101376, 102400, multiprocessing.Array("i", [0, 0]))
    else:
        l2_bytes = (96 << 20) if capability == (12, 0) and payload["sms"] == 170 else None
        describe_target(
            capability,
            device_uuid="sm-export-comparison",
            product_name="sm-export-comparison",
            sm_count=payload["sms"],
            l2_cache_size=l2_bytes,
            preserve_existing=False,
        )
    import torch
    import importlib.metadata
    toolchain = {name: importlib.metadata.version(name) for name in ("torch", "triton", "nvidia-cutlass-dsl")}
    from b12x.integration.cuteafd import AotProgram
    disable_standalone = standalone_program_cache_guard(payload)
    plans = PROGRAM_PLANS = {}
    original_export = AotProgram.export_to_c

    def export_with_plan(program, file_path, file_name, function_prefix):
        plans[file_name] = {"geometry": dict(program.geometry), "abi": program.abi}
        return original_export(program, file_path, file_name, function_prefix)

    AotProgram.export_to_c = export_with_plan
    recorder = None
    try:
        with disable_standalone:
            if payload.get("program_records"):
                # The ordinary cache fingerprints the package, not frontend semantics.
                # Warm that bookkeeping before observing actual recipe dependencies.
                from b12x._lib.compiler import b12x_package_fingerprint
                b12x_package_fingerprint()
                records_module = load_file("placement_kernel_records", ROOT / "scripts/build/kernel-records.py")
                backend_cache = records_module.install_backend_cache(payload.get("backend_cache"))
                recorder = records_module.Recorder(ROOT, output).install()
                recorder.scoped = payload["exporter"] == "export_b12x_dsv4_aot.py"
                PROGRAM_RECORDER = recorder
                # runpy exporters receive a worker-local hook, not a serving dependency.
            start = time.monotonic()
            path = ROOT / "python/tools/aot" / payload["exporter"]
            if ling_decode:
                # Import from the verified worker path so the exporter and its class
                # identity are the same Python type, not the planning-only module.
                import ling3_decode_package as ling
                identity, revision, tree = ling.validate_worker_payload(payload)
                if (_pinned_sparkinfer.REVISION != revision
                        or _pinned_sparkinfer.LOCK_DATA["source_tree_sha256"] != tree):
                    raise ValueError("verified Ling worker pin/tree differs from capture")
                export_ling_decode(ling, identity, output / "raw")
            elif payload["exporter"] == "package_fp8_moe_aot.py":
                export_routed(payload["args"], output, payload.get("selected_objects"))
            elif payload["exporter"] == "package_exl3_aot.py":
                export_exl3(payload["args"], output)
            elif payload["exporter"] == "export_b12x_exl3_routes_aot.py":
                export_exl3_routes(payload["args"], output)
            else:
                sys.argv = [str(path), "--output-dir", str(output), *payload["args"]]
                if payload["exporter"] in ("export_b12x_audio_aot.py", "export_b12x_vision_aot.py"):
                    # Older baselines initialize a one-SM offline target via compile_pool.
                    # Retain this worker's synthetic target so the comparison is meaningful.
                    from b12x._lib import compile_pool
                    previous_init = compile_pool._initialize_worker
                    def retain_target(ordinal, capability, *_):
                        if ordinal != 0 or capability != (12, 0):
                            raise ValueError("standalone exporter changed the comparison target")
                    compile_pool._initialize_worker = retain_target
                    try:
                        runpy.run_path(str(path), run_name="__main__", init_globals={"_disable_program_cache": True})
                    finally:
                        compile_pool._initialize_worker = previous_init
                else:
                    runpy.run_path(str(path), run_name="__main__", init_globals={
                        "_record_construction": recorded_construction,
                        "_program_records": ProgramRecords(),
                        "_disable_program_cache": recorder is not None,
                        "_placement_mode": placement_mode,
                        "_catalog_only": payload.get("catalog_only", False),
                        "_selected_object_labels": payload.get("selected_objects")})
            if torch.cuda.get_device_properties(0).multi_processor_count != payload["sms"]:
                raise RuntimeError("exporter changed the synthetic SM count")
            if torch.cuda.is_initialized():
                raise RuntimeError("SM comparison initialized CUDA")
            (Path(payload["output"]) / "comparison-plans.json").write_text(json.dumps(plans, indent=2) + "\n")
            # Fingerprint every exporter as provenance without recording them as this
            # job's source reads: a read here would make every job depend on every
            # exporter and defeat Stage-0 skipping (#2885).
            active = recorder.active if recorder is not None else False
            if recorder is not None:
                recorder.active = False
            try:
                export_sources = {str(source.relative_to(ROOT)): sha(source.read_bytes())
                                  for source in sorted((ROOT / "python/tools/aot").glob("*.py"))}
            finally:
                if recorder is not None:
                    recorder.active = active
            summary = {"sms": payload["sms"], "capability": list(capability), "cuda_initialized": False,
                       "sparkinfer_revision": _pinned_sparkinfer.REVISION,
                       "source_tree_sha256": _pinned_sparkinfer.LOCK_DATA["source_tree_sha256"],
                       "exporter": payload["exporter"], "args": payload["args"], "toolchain": toolchain,
                       "build_kind": os.environ.get("CUTEAFD_BUILD_KIND", "development"),
                       "environment": {key: os.environ[key] for key in ("CUTEAFD_EXPORT_NARROW_AOT", "CUTEAFD_EXPORT_HC_LAGGED")},
                       "exporter_sha256": sha(path.read_bytes()), "comparison_script_sha256": sha(Path(__file__).read_bytes()),
                       "export_sources_sha256": export_sources,
                       "max_shared_memory_per_block": 101376, "max_shared_memory_per_multiprocessor": 102400,
                       "seconds": time.monotonic() - start}
            if recorder is not None:
                inspector = load_file("placement_cuda_images", ROOT / "scripts/qualify/deepseek_v41/inspect-cute-object.py")
                program_records = recorder.finish(inspector, summary, plans)
                scoped = recorder.scoped
                recorder.scoped = False
                summary["source_reads_sha256"] = recorder.reads()
                if scoped:
                    # Worker import order and cache bookkeeping are not semantic inputs.
                    # A conservative job inventory makes its skip independent of shards.
                    inventory = [source for directory in ("python/tools", "third_party/sparkinfer/b12x")
                                 for source in (ROOT / directory).rglob("*.py")]
                    inventory += [ROOT / "rust/crates/cuteafd-core/src/dspark_verify.rs",
                                  ROOT / "scripts/build/verify-sparkinfer-source.py"]
                    summary["source_reads_sha256"].update({str(source.relative_to(ROOT)): sha(source.read_bytes())
                                                         for source in inventory if source.is_file()})
                    summary["source_reads_sha256"] = dict(sorted(summary["source_reads_sha256"].items()))
                recorder.scoped = scoped
                summary["stage0_inputs"] = records_module.stage0_inputs(ROOT, payload, capability)
                if backend_cache is not None:
                    summary["backend_reuse"] = {"hits": backend_cache.hits, "misses": backend_cache.misses}
            (Path(payload["output"]) / "comparison-context.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        AotProgram.export_to_c = original_export
        if recorder is not None and recorder.active:
            recorder.stop_monitoring()
            recorder.active = False
            for cls, method, original in reversed(recorder.restores):
                setattr(cls, method, original)
        PROGRAM_RECORDER = None
        PROGRAM_PLANS = None


def cuda_sections(blob):
    """Fingerprint device instructions separately from ELF names and launch info."""
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shsize, shcount, string_index = struct.unpack_from("<HHH", blob, 58)
    if string_index >= shcount:
        raise ValueError("invalid CUDA ELF section string table")
    string_pos, string_bytes = struct.unpack_from("<QQ", blob, shoff + string_index * shsize + 24)
    strings = blob[string_pos:string_pos + string_bytes]
    result = []
    for index in range(shcount):
        entry = shoff + index * shsize
        name_offset, kind = struct.unpack_from("<II", blob, entry)
        pos, size = struct.unpack_from("<QQ", blob, entry + 24)
        if kind == 8 or not size:
            continue
        end = strings.find(b"\0", name_offset)
        name = strings[name_offset:end if end >= 0 else len(strings)].decode("utf-8", errors="replace")
        result.append({"section": name, "bytes": size, "sha256": sha(blob[pos:pos + size])})
    return result


def clean_metadata(value):
    if isinstance(value, dict):
        return {key: clean_metadata(item) for key, item in value.items()
                if key not in ("artifacts", "artifact_sha256", "files", "object_sha256", "sha256", "device", "physical_sms")}
    if isinstance(value, list):
        return [clean_metadata(item) for item in value]
    return value


def metadata(directory, excluded=()):
    records = {}
    for path in sorted(directory.rglob("*.json")):
        if path.name == "comparison-context.json":
            continue
        value = json.loads(path.read_text())
        prefix = path.parent.relative_to(directory).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        if path.name == "comparison-plans.json":
            for name, record in value.items():
                if name not in excluded:
                    records[name] = {**records.get(name, {}), **clean_metadata(record)}
            continue
        # Drop only named deleted records, preserving every surviving contract
        # and table-level field while avoiding list-index shifts after deletion.
        value = dict(value)
        for field in ("programs", "variants", "objects"):
            if field in value:
                value[field] = [record for record in value[field]
                                if prefix + record.get("label", record.get("name", record.get("stage", "")))
                                not in excluded]
        for record in value.get("programs", value.get("variants", value.get("objects", []))):
            name = record.get("label", record.get("name", record.get("stage")))
            if name:
                key = prefix + name
                records[key] = {**records.get(key, {}), **clean_metadata(record)}
                if path.name == "v41_exl3.json":
                    records[key]["launch"] = clean_metadata({k: v for k, v in value.items() if k != "objects"})
        records[prefix + path.stem] = clean_metadata(value)
    return records


def metadata_key_for_program(stem, metas):
    keys = metas[0].keys() | metas[1].keys()
    if stem in keys:
        return stem
    # export_b12x_v41_fp8_aot.py stores one variant record per projection label
    # and emits <label>_{quant,quant_rope,gemm}.o with matching *_abi fields.
    for suffix, abi_field in (("_quant_rope", "quant_rope_abi"),
                              ("_quant", "quant_abi"),
                              ("_gemm", "gemm_abi")):
        if stem.endswith(suffix):
            base = stem.removesuffix(suffix)
            if any(isinstance(meta.get(base), dict) and abi_field in meta[base]
                   for meta in metas):
                return base
    return None


def differing_fields(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        return [field for key in sorted(left.keys() | right.keys())
                for field in differing_fields(left.get(key), right.get(key), prefix + "." + key)]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [field for i, (a, b) in enumerate(zip(left, right))
                for field in differing_fields(a, b, prefix + f"[{i}]")]
    return [] if left == right else [prefix.lstrip(".")]


def aggregate_header_after_removals(header, removed):
    """Edit only generated includes and initializer records for deleted objects."""
    text = header.decode("utf-8")
    for name in sorted(removed):
        include = f'#include "{name}.h"\n'
        if text.count(include) != 1:
            raise ValueError(f"aggregate header missing unique removed include: {name}")
        text = text.replace(include, "", 1)
    prefix = "#define CUTEAFD_DSV4_PROGRAMS "
    lines = text.splitlines(keepends=True)
    tables = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(tables) != 1:
        raise ValueError("aggregate header missing unique program table")
    index = tables[0]
    table = lines[index][len(prefix):].removesuffix("\n")
    entries = re.findall(r'\{"([^"\n]+)", [^{}\n]*\}', table)
    records = re.findall(r'\{"[^"\n]+", [^{}\n]*\}', table)
    if ", ".join(records) != table or any(entries.count(name) != 1 for name in removed):
        raise ValueError("aggregate header has invalid or missing removed program records")
    lines[index] = prefix + ", ".join(record for name, record in zip(entries, records)
                                    if name not in removed) + "\n"
    return "".join(lines).encode("utf-8")


def compare(left, right, *, source_comparison=False, expected_removals=None):
    inspector = load_file("cuteafd_cuda_images", ROOT / "scripts/qualify/deepseek_v41/inspect-cute-object.py")
    left_names = {path.relative_to(left).as_posix() for path in left.rglob("*") if path.suffix in (".o", ".cubin")}
    right_names = {path.relative_to(right).as_posix() for path in right.rglob("*") if path.suffix in (".o", ".cubin")}
    if not left_names or not right_names or (not source_comparison and left_names != right_names):
        raise ValueError(f"object set mismatch: {left_names ^ right_names}, left={len(left_names)}, right={len(right_names)}")
    added = sorted(right_names - left_names)
    removed = sorted(left_names - right_names)
    for directory, names in ((left, removed), (right, added)):
        for name in names:
            if not list(inspector.cuda_images((directory / name).read_bytes())):
                raise ValueError(f"{name}: no CUDA ELF images; cannot classify device-code differences")
            if name.endswith(".o") and not (directory / name).with_suffix(".h").is_file():
                raise ValueError(f"{name}: missing exported ABI header")
    contexts = [json.loads((directory / "comparison-context.json").read_text()) for directory in (left, right)]
    if any(context.get("cuda_initialized") is not False for context in contexts):
        raise ValueError("comparison context did not prove CPU-only export")
    for context in contexts:
        sms = context.get("sms")
        if type(sms) is not int or sms <= 0 or context.get("capability") not in ([12, 0], [12, 1]):
            raise ValueError("comparison context must identify positive SM count and compute 12.0")
    if source_comparison:
        if contexts[0]["sms"] != contexts[1]["sms"]:
            raise ValueError("source comparison contexts must have the same SM count")
    elif contexts[0]["sms"] == contexts[1]["sms"]:
        raise ValueError("comparison contexts must have two distinct SM counts")
    source_fields = {"sparkinfer_revision", "source_tree_sha256", "exporter_sha256",
                     "comparison_script_sha256", "export_sources_sha256"}
    for key in ("capability", "sparkinfer_revision", "source_tree_sha256", "exporter", "args",
                "toolchain", "environment", "exporter_sha256", "comparison_script_sha256", "export_sources_sha256",
                "max_shared_memory_per_block", "max_shared_memory_per_multiprocessor"):
        if any(key not in context for context in contexts):
            raise ValueError(f"comparison context missing provenance: {key}")
        if contexts[0][key] != contexts[1][key] and not (source_comparison and key in source_fields):
            raise ValueError(f"comparison target differs beyond {'source' if source_comparison else 'SM count'}: {key}")
    metas = [metadata(directory) for directory in (left, right)]
    if contexts[0]["exporter"] == "export_b12x_dsv4_aot.py" and "--only" not in contexts[0]["args"]:
        for target in metas:
            for name, record in target.items():
                if record.get("geometry", {}).get("route") == "paged_fused":
                    raise ValueError(f"{name}: default serving table contains co-resident paged_fused "
                                     "without a live-kernel residency gate/fallback")
    records = []
    for name in sorted(left_names & right_names):
        blobs = [(directory / name).read_bytes() for directory in (left, right)]
        images = [list(inspector.cuda_images(blob)) for blob in blobs]
        if any(not item for item in images):
            raise ValueError(f"{name}: no CUDA ELF images; cannot classify device-code differences")
        cubin_hashes = [[sha(blob) for _, blob in item] for item in images]
        sections = [[cuda_sections(blob) for _, blob in item] for item in images]
        text_hashes = [sorted(section["sha256"] for image in target for section in image
                              if section["section"].startswith(".text.")) for target in sections]
        stem = str(Path(name).with_suffix(""))
        meta_key = metadata_key_for_program(stem, metas)
        fields = (sorted(set(differing_fields(metas[0].get(meta_key), metas[1].get(meta_key), meta_key)))
                  if meta_key is not None else [])
        headers = [path.read_bytes() if path.exists() else None
                   for directory in (left, right) for path in [(directory / name).with_suffix(".h")]]
        if name.endswith(".o") and any(header is None for header in headers):
            raise ValueError(f"{name}: missing exported ABI header")
        same_object = blobs[0] == blobs[1]
        same_cubins = sorted(blob for _, blob in images[0]) == sorted(blob for _, blob in images[1])
        records.append({"program": stem, "artifact_kind": Path(name).suffix[1:], "object_identical": same_object,
                        "cubins_identical": same_cubins, "header_identical": headers[0] == headers[1],
                        "object_sha256": [sha(blob) for blob in blobs], "object_bytes": list(map(len, blobs)),
                        "cubin_sha256": cubin_hashes, "cubin_sections": sections,
                        "sass_identical": text_hashes[0] == text_hashes[1] if all(text_hashes) else None,
                        "metadata_changed_fields": fields,
                        "classification": "identical" if same_object else "host-only" if same_cubins else "cubin-bytes"})
    header_names = {path.relative_to(directory).as_posix()
                    for directory in (left, right) for path in directory.rglob("*.h")}
    headers_changed = [name for name in sorted(header_names)
                       if not all((directory / name).exists() for directory in (left, right))
                       or (left / name).read_bytes() != (right / name).read_bytes()]
    report = {"contexts": contexts, "programs": records,
              "added_programs": added, "removed_programs": removed,
              "manifest_changed_fields": differing_fields(*metas), "headers_changed": headers_changed}
    if expected_removals is not None:
        if not source_comparison:
            raise ValueError("expected removals require a baseline source comparison")
        removed_stems = {str(Path(name).with_suffix("")) for name in removed}
        common_stems = {row["program"] for row in records}
        if removed_stems & common_stems:
            raise ValueError(f"partially removed program artifacts: {sorted(removed_stems & common_stems)}")
        filtered = [metadata(directory, removed_stems) for directory in (left, right)]
        changed = differing_fields(*filtered)
        allowed_headers = {str(Path(name).with_suffix(".h")) for name in removed if name.endswith(".o")}
        changed_headers = set(headers_changed) - allowed_headers
        for name in sorted(changed_headers):
            path = Path(name)
            local_removals = {Path(artifact).stem for artifact in removed
                              if artifact.endswith(".o") and Path(artifact).parent == path.parent}
            if path.name == "dsv4_programs.h" and local_removals:
                if all((directory / name).is_file() for directory in (left, right)):
                    expected = aggregate_header_after_removals((left / name).read_bytes(), local_removals)
                    if expected == (right / name).read_bytes():
                        changed_headers.remove(name)
        survivors = [row["program"] for row in records if not all((row["object_identical"],
                     row["cubins_identical"], row["header_identical"], row["sass_identical"] is not False))
                     or row["metadata_changed_fields"]]
        if survivors or changed_headers or changed:
            raise ValueError(f"changed survivors: {survivors}; headers={sorted(changed_headers)}; metadata={changed}")
    return report


def read_expected_removals(path):
    names = path.read_text().splitlines()
    if not names or any(not name or name != name.strip() or Path(name).is_absolute()
                        or ".." in Path(name).parts or Path(name).suffix for name in names):
        raise ValueError("expected removals must list relative program stems, one per line without suffixes")
    if len(names) != len(set(names)):
        raise ValueError("duplicate expected removal")
    return set(names)


def validate_expected_removals(reports, expected):
    added = {name for report in reports for name in report["added_programs"]}
    removed = {str(Path(name).with_suffix("")) for report in reports for name in report["removed_programs"]}
    if added or removed != expected:
        raise ValueError(f"expected removals mismatch: extra={sorted(removed - expected)}, "
                         f"missing={sorted(expected - removed)}, added={sorted(added)}")


def parse_sms(value):
    try:
        sms = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("SM counts must be integers") from exc
    if len(sms) != 2 or min(sms) <= 0 or sms[0] == sms[1]:
        raise argparse.ArgumentTypeError("supply two distinct positive SM counts")
    return sms


def v4_export_jobs():
    """V4 case exports. Spark worlds charge native expert-wave segment programs
    from the case manifest, so the exported program set carries the dsv4f/dsv4p
    segments rather than only the Flash/Pro model programs."""
    exports = [(str(context), "export_b12x_dsv4_aot.py",
                ["--geometry", "flash,pro,flash2,pro2,native_experts",
                 "--native-expert-families", "dsv4f,dsv4p",
                 "--max-context", str(context),
                 "--decode-rows", "64", "--prefill-rows", "4096", "--context-split", "on"])
               for context in (131072, 1048576)]
    exports.append(("exl3", "package_exl3_aot.py",
                    ["--geometry", "dsv4p", "--capacities", EXL3_CAPACITIES,
                     "--bits", "2,3", "--role", "coordinator"]))
    return exports


def v4_placement_inputs(destination, staging, timeout, workers, previous=None, backend_cache=None,
                        verify_skips=False, expect=None):
    """Publish compiler-produced planner metadata, never inferred scratch sizes."""
    publisher = load_file("v4_publication_records", ROOT / "scripts/build/export-placement-inputs.py")
    publisher.refuse_current(destination, staging)  # only scripts/dev/land-pr flips current
    workers = publisher.admit_placement_workers(workers)
    filesystem = load_file("cuteafd_build_filesystem", ROOT / "scripts/build/assert-build-filesystem.py")
    for path in (destination, staging):
        filesystem.check_path(str(path))
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"output is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
    engine = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    publisher.require_job_specs()
    sources = publisher.source_hashes("v4")
    exports = v4_export_jobs()

    if backend_cache:
        filesystem.check_path(str(backend_cache))
    verify_skips = verify_skips or os.environ.get("CUTEAFD_BUILD_KIND") == "release"

    def compile_one(job):
        return publisher.compile_job(job, staging, previous, lock, timeout, backend_cache, verify_skips)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        summaries = list(pool.map(compile_one, exports))
    if sources != publisher.source_hashes("v4") or lock != json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text()):
        raise ValueError("V4 export sources changed during compilation")
    for summary in summaries:
        if (summary.get("sparkinfer_revision") != lock["revision"]
                or summary.get("source_tree_sha256") != lock["source_tree_sha256"]
                or summary.get("cuda_initialized") is not False):
            raise ValueError("V4 worker provenance differs from captured source lock or initialized CUDA")
    records = publisher.publication_records(staging, [(name, exporter, extra) for name, exporter, extra in exports])
    publisher.require_reads_hashed(summaries, records, sources["engine_sources_sha256"])
    for context in (131072, 1048576):
        for model in ("flash", "pro"):
            for rtx in (1, 2):
                target = destination / f"{model}-{rtx}-{context}"
                target.mkdir()
                programs = json.loads((staging / str(context) / "dsv4_programs.json").read_text())
                (target / "PROGRAMS.json").write_text(json.dumps(programs, indent=2) + "\n")
                if model == "pro":
                    package = target / "exl3/exl3-dsv4p-k23"
                    for source in (staging / "exl3").rglob("v41_exl3.json"):
                        copied = package / source.relative_to(staging / "exl3")
                        copied.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, copied)
    publisher.copy_replay_metadata(staging, destination, exports)
    files = {str(path.relative_to(destination)): sha(path.read_bytes())
             for path in sorted(destination.rglob("*.json"))}
    provenance = dict(schema=1, engine_commit=engine, sparkinfer_revision=lock["revision"],
                      source_tree_sha256=lock["source_tree_sha256"], **sources,
                      exports=summaries, files=files, program_records=records)
    (destination / "INPUTS.json").write_text(json.dumps(provenance, indent=2) + "\n")
    sm_report = publisher.kernel_records.change_report({}, records)
    if sm_report["sm170_mismatches"]:
        publisher.kernel_records.write_report(destination, sm_report)
        raise ValueError(f"SM 170 / 188 OBJECT MISMATCH: {sm_report['sm170_mismatches']}")
    if previous:
        records_module = load_file("v4_change_records", ROOT / "scripts/build/kernel-records.py")
        old = json.loads((previous / "INPUTS.json").read_text())["program_records"]
        expected = json.loads(expect.read_text()) if expect else None
        if isinstance(expected, dict):
            expected = expected["groups"]
        if expected is not None and (not isinstance(expected, list)
                                     or not all(isinstance(group, str) for group in expected)):
            raise ValueError("--expect must contain a JSON list of export groups, or {groups: [...]}")
        report = records_module.change_report(old, records, expected)
        records_module.write_report(destination, report)
        if report["leaks"]:
            raise ValueError(f"UNEXPECTED V4 KERNEL CHANGES outside --expect: {report['leaks']}")
    print(f"Published V4 placement inputs: {destination}; INPUTS.json sha256 "
          f"{sha((destination / 'INPUTS.json').read_bytes())}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sms", type=parse_sms, default=(188, 170))
    parser.add_argument("--role", choices=("coordinator", "spark"), default="coordinator",
                        help="role for non-compact EXL3 expert groups")
    parser.add_argument("--scope", choices=("suspects", "all"), default="all")
    parser.add_argument("--groups", help="comma-separated job names; --list prints available names")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=cuteafd_paths.builds_root() / "plat1-sm120/sm-exports")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--baseline-source", type=Path,
                        help="baseline engine checkout with pinned fork; compare sources at the first --sms count")
    parser.add_argument("--expected-removals", type=Path,
                        help="exact removed program stems, one per line; requires --baseline-source")
    parser.add_argument("--require-identical", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200, help="seconds per export context")
    parser.add_argument("--workers", type=int, default=1, help="independent CPU export groups in parallel")
    parser.add_argument("--v4-placement-inputs", type=Path,
                        help="CPU-only Flash/Pro 1/2-RTX x 128K/1M planner metadata; --output-dir is staging")
    parser.add_argument("--previous", type=Path, help="prior V4 publication for incremental job replay")
    parser.add_argument("--expect", type=Path,
                        help="JSON list of export job groups expected to change; requires --previous")
    parser.add_argument("--backend-cache", type=Path, help="content-addressed lowered-MLIR cache")
    parser.add_argument("--verify-skips", action="store_true", help="run skipped frontends and reject IR drift")
    parser.add_argument("--ling3-routed-decode", action="store_true",
                        help="list explicit Ling class capture worker payloads; never a default export group")
    parser.add_argument("--ling-format", choices=("exl3-k45-mul1", "fp8"))
    parser.add_argument("--ling-role", choices=("spark", "rtx"))
    parser.add_argument("--ling-world", type=int)
    parser.add_argument("--ling-width", type=int)
    parser.add_argument("--ling-class", choices=("once0-v1", "post10-v1"))
    parser.add_argument("--_worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    filters = dict(format=args.ling_format, role=args.ling_role, world=args.ling_world,
                   width=args.ling_width, activation_class=args.ling_class)
    if args.ling3_routed_decode:
        if (not args.list or args.groups or args._worker or args.v4_placement_inputs
                or args.baseline_source or args.compare_only or args.previous or args.expect):
            parser.error("Ling routed decode is an explicit candidate --list plan, not a default comparison/publication")
        lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
        try:
            payloads = ling_decode_source().candidate_worklist(args.output_dir, lock["revision"],
                                                                lock["source_tree_sha256"], **filters)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(payloads, indent=2))
        return 0
    if any(value is not None for value in filters.values()):
        parser.error("Ling filter requires --ling3-routed-decode --list")
    if args._worker:
        payload = json.loads(args._worker)
        if payload.get("host_admission"):
            sys.path.insert(0, str(ROOT / "python/tools/lib"))
            from _export_jobs import export_slot
            with export_slot():
                worker(payload)
        else:
            worker(payload)
        return 0
    if args.v4_placement_inputs:
        if args.workers < 1 or args.timeout < 1:
            parser.error("--workers and --timeout must be positive")
        if args.expect and not args.previous:
            parser.error("--expect requires --previous")
        load_file("v4_current_guard", ROOT / "scripts/build/export-placement-inputs.py").refuse_current(
            args.v4_placement_inputs.expanduser().absolute(), args.output_dir.expanduser().absolute())
        v4_placement_inputs(args.v4_placement_inputs.expanduser().resolve(),
                            args.output_dir.expanduser().resolve(), args.timeout, args.workers,
                            args.previous.expanduser().resolve() if args.previous else None,
                            args.backend_cache.expanduser().resolve() if args.backend_cache else None,
                            args.verify_skips,
                            args.expect.expanduser().resolve() if args.expect else None)
        return 0
    if args.expected_removals and not args.baseline_source:
        parser.error("--expected-removals requires --baseline-source")
    try:
        expected_removals = read_expected_removals(args.expected_removals) if args.expected_removals else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    selected_jobs = jobs(args.scope)
    if args.list:
        print("\n".join(name for name, _, _ in [*selected_jobs, *opt_in_jobs(args.scope)]))
        return 0
    if args.groups:
        available_jobs = [*selected_jobs, *opt_in_jobs(args.scope)]
        selected = set(args.groups.split(","))
        unknown = selected - {name for name, _, _ in available_jobs}
        if unknown:
            parser.error(f"unknown groups: {sorted(unknown)}")
        selected_jobs = [job for job in available_jobs if job[0] in selected]
    selected_jobs = [(name, exporter, comparison_job_args(exporter, extra, args.role))
                     for name, exporter, extra in selected_jobs]
    output = args.output_dir.expanduser().resolve()
    load_file("cuteafd_build_filesystem", ROOT / "scripts/build/assert-build-filesystem.py").check_path(str(output))
    output.mkdir(parents=True, exist_ok=True)
    if args.workers < 1 or args.timeout < 1:
        parser.error("--workers and --timeout must be positive")
    reports = []
    baseline_source = resolve_source_root(args.baseline_source) if args.baseline_source else None
    if baseline_source and not (baseline_source / "third_party/sparkinfer.lock.json").is_file():
        parser.error("--baseline-source must be an engine checkout with a pinned SparkInfer tree")
    if not args.compare_only and any(
        "--codebook" in extra and extra[extra.index("--codebook") + 1] == "mul1"
        for _, _, extra in selected_jobs
    ):
        for target_root in ([baseline_source, ROOT] if baseline_source else [ROOT]):
            try:
                require_routed_mul1_pin(target_root)
            except ValueError as exc:
                parser.error(str(exc))
    if not args.compare_only and any(
        "--codebook" in extra and extra[extra.index("--codebook") + 1] == "fitq"
        for _, _, extra in selected_jobs
    ):
        for target_root in ([baseline_source, ROOT] if baseline_source else [ROOT]):
            try:
                require_routed_fitq_pin(target_root)
            except ValueError as exc:
                parser.error(str(exc))

    def export_group(job):
        name, exporter, extra = job
        if baseline_source:
            directories = [output / name / "baseline", output / name / "candidate"]
            targets = [(args.sms[0], baseline_source), (args.sms[0], ROOT)]
        else:
            directories = [output / name / str(sms) for sms in args.sms]
            targets = [(sms, ROOT) for sms in args.sms]
        for (sms, source), directory in zip(targets, directories):
            if args.compare_only:
                continue
            # Never silently reuse stale objects after a partial or older run.
            if directory.exists() and any(directory.iterdir()):
                raise ValueError(f"output is not empty: {directory}; use --compare-only or a fresh output root")
            directory.mkdir(parents=True, exist_ok=True)
            context_args = list(extra)
            if baseline_source and exporter in ("package_fp8_moe_aot.py", "package_exl3_aot.py"):
                if "--layouts" in context_args:
                    index = context_args.index("--layouts")
                    del context_args[index:index + 2]
                context_args.append("--source-package-layouts")
            payload = dict(sms=sms, exporter=exporter, args=context_args, output=str(directory), role=args.role)
            if source != ROOT:
                payload["baseline_source"] = True
            print(f"export {name} SMs={sms}", flush=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_SOURCE_ROOT=str(source),
                       CUTEAFD_SPARKINFER_SOURCE_DIR=str(source / "third_party/sparkinfer"),
                       CUTEAFD_SPARKINFER_LOCK_FILE=str(source / "third_party/sparkinfer.lock.json"))
            # The EXL3 worker calls its own package's decode_tile API. A
            # baseline from before #929 has a different call signature.
            worker_script = (source / "scripts/build/compare-sm-exports.py"
                             if source != ROOT and exporter == "package_exl3_aot.py"
                             else Path(__file__).resolve())
            with (directory / "export.log").open("w") as log:
                try:
                    subprocess.run([sys.executable, str(worker_script), "--_worker", json.dumps(payload)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    log.flush()
                    print(f"{name} SMs={sms} failed; {(directory / 'export.log').read_text()[-12000:]}",
                          file=sys.stderr, flush=True)
                    raise
        options = {"expected_removals": expected_removals} if expected_removals is not None else {}
        report = compare(*directories, source_comparison=True, **options) if baseline_source else compare(*directories)
        report["comparison_axis"] = "source" if baseline_source else "sm_count"
        report["group"] = name
        if baseline_source and expected_removals is None and report["removed_programs"]:
            raise ValueError(f"shipped programs removed: {report['removed_programs']}")
        (output / name / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        for label in ("added", "removed"):
            for program in report[f"{label}_programs"]:
                print(f"{name}/{program}: {label}", flush=True)
        for record in report["programs"]:
            print(f"{name}/{record['program']}: {record['classification']}; "
                  f"header={'same' if record['header_identical'] else 'different'}; "
                  f"sass={record['sass_identical']}; metadata_fields={len(record['metadata_changed_fields'])}", flush=True)
        return report

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(export_group, job): job[0] for job in selected_jobs}
        failures = []
        for future in as_completed(futures):
            try:
                reports.append(future.result())
            except Exception as exc:
                failures.append({"group": futures[future], "error": str(exc)})
            reports.sort(key=lambda report: report["group"])
            (output / "comparison.json").write_text(json.dumps(
                {"sms": args.sms, "groups": reports, "failures": failures}, indent=2) + "\n")
    if failures:
        print(f"Failed export groups: {', '.join(row['group'] for row in failures)}", file=sys.stderr)
        return 1
    if expected_removals is not None:
        try:
            validate_expected_removals(reports, expected_removals)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    different = sum(not row["object_identical"] for report in reports for row in report["programs"])
    total = sum(len(report["programs"]) for report in reports)
    inventory_delta = sum(len(report[key]) for report in reports
                          for key in ("added_programs", "removed_programs"))
    # Source comparisons permit additive programs, but still report their inventory.
    gated_delta = sum(len(report["removed_programs"]) for report in reports) if baseline_source else inventory_delta
    print(f"Compared {total} common programs: {total - different} identical objects, {different} different, "
          f"{inventory_delta} added/removed. Report: {output / 'comparison.json'}")
    return int(args.require_identical and (different > 0 or (gated_delta > 0 and expected_removals is None)))


if __name__ == "__main__":
    raise SystemExit(main())
