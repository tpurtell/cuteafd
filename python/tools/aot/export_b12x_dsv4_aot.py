#!/usr/bin/env python3
"""Export the coordinator programs (b12x.integration.cuteafd): DeepSeek V4
(``--geometry flash,pro``, families ``dsv4f``/``dsv4p``), GLM 5.x
(``--geometry glm``, family ``glm``), MiMo V2 Flash (``--geometry mimo``,
family ``mimo``) and GLM 5.3 Flash (``--geometry glmf``, family ``glmf``), in
any combination, into one table.

One object and header per program, a manifest with every program's pointer
ABI and scratch sizes at its capacity, and ``dsv4_programs.h``: the table the
generic native shim (native/shared/src/dsv4_programs.cc) launches from. Capacities are
compile-time: decode programs cover ``--decode-rows``, prefill programs
``--prefill-rows``, and cache extents follow ``--max-context``. GLM 5.3 Flash also
exports its decode programs at ``--glmf-wide-decode-rows`` (wider verify steps), after
every other program.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), *(str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",))]  # sibling tool dirs

import argparse
import base64
from collections.abc import Mapping
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import functools
import gc
import hashlib
import inspect
import json
import multiprocessing
import os
import re
import signal
import tempfile
import time
from pathlib import Path

os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"
import _pinned_sparkinfer
ERGO_AOT_FAMILIES = ("ergo_attention", "ergo_exl3", "ergo_mxfp4", "ergo_tp")
import live_programs
import contextlib
# Present only when the export cache's recorder runs this process (sitecustomize).
_export_cache = _sys.modules.get("_export_cache")

from _dsa_topk_match import (
    ALLOW_NONDETERMINISTIC_FLAG as ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG,
    is_dsa_index_topk_program,
)


def _guarded_dsa_topk_compile(compile_fn, geometry, /, **kwargs):
    """Lazy-import ``_dsa_topk_guard`` strictly on DSA top-k compilation paths."""
    import _dsa_topk_guard
    return _dsa_topk_guard.guarded_dsa_topk_compile(compile_fn, geometry, **kwargs)


def _dsa_topk_nondet_scope(enabled: bool):
    import _dsa_topk_guard
    return _dsa_topk_guard.allow_nondeterministic_dsa_topk(enabled)


def _validate_nondeterministic_dsa_topk_output_dir(output_dir: Path, *, only: str | None) -> None:
    import _dsa_topk_guard
    _dsa_topk_guard.validate_nondeterministic_output_dir(
        output_dir,
        only=only,
        shipping_files=("PROGRAMS.json", "dsv4_programs.json", "dsv4_programs.h"),
        diagnostic_manifest="dsv4_programs.nondeterministic-diagnostic.json",
    )


def _validate_dsa_topk_env_if_needed(
    stem: str,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping | None = None,
    allow_nondeterministic: bool = False,
) -> None:
    if not is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params):
        return
    import _dsa_topk_guard
    _dsa_topk_guard.validate_dsa_topk_env(
        stem, op=op, family=family, params=params,
        allow_nondeterministic=allow_nondeterministic,
    )


def _validate_dsa_topk_program_if_needed(
    stem: str,
    geometry: Mapping | None = None,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping | None = None,
    allow_nondeterministic: bool = False,
) -> None:
    if not is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params, geometry=geometry):
        return
    import _dsa_topk_guard
    _dsa_topk_guard.validate_dsa_topk_program(
        stem, geometry, op=op, family=family, params=params,
        allow_nondeterministic=allow_nondeterministic,
    )


def _construct_program_with_scratch(nondet_ctx, exportable_compilation, thunk, sms, capacity):
    with nondet_ctx, exportable_compilation():
        prog = thunk() if sms is None else thunk(sm_count=sms)
    return prog, prog.scratch_bytes(capacity)

SCALAR_KINDS = {"int32": "i", "int64": "l", "float32": "f"}
# Matches CUTEAFD_DSV4_PROGRAM_NAME_MAX in native/shared/include/cuteafd_dsv4_programs.h.
NATIVE_PROGRAM_NAME_MAX = 128
PAGE_ROWS = 64
DEFAULT_MAX_CONTEXT = 1048576
# max_position_embeddings from these checkpoints' config.json. Head splits
# retain the same context geometry. MiMo has no compiled index extent.
CHECKPOINT_CONTEXTS = {
    "flash": ("deepseek-ai/DeepSeek-V4-Flash-0731", 1048576),
    "pro": ("deepseek-ai/DeepSeek-V4-Pro-0813", 1048576),
    "glm": ("zai-org/GLM-5.3", 1048576),
    "glmf": ("zai-org/GLM-5.3-Flash", 1048576),
    "glm54": ("zai-org/GLM-5.4", 1048576),
    "glm54_tp2": ("zai-org/GLM-5.4", 1048576),
    "qwen4": ("Qwen/Qwen3.8-Flash-Next", 262144),
    "qwen35": ("Qwen/Qwen3.5-9B", 262144),
    "qwen38": ("Qwen/Qwen3.8-27B", 262144),
    "step5": ("stepfun-ai/Step-5-Preview", 1048576),
    "kimik3": ("moonshotai/Kimi-K3", 1048576),
    "kimik31": ("moonshotai/Kimi-K3.1-Pro", 1048576),
    "ml4": ("mistralai/Mistral-Large-4-1T-A52B", 1048576),
}


def exl3_reply_programs(max_rows):
    """Model-shaped fused sums; expert counts and row count remain runtime bounds."""
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.moe._shared.kernels.w4a16.kernel import W4A16TopKSumKernel
    import torch

    shapes = ((2560, 10), (3584, 16), (4096, 6), (4096, 8), (4608, 8),
              (5120, 6), (6144, 4), (6144, 8), (7168, 6))

    def compile_one(width, topk, format):
        kernel = W4A16TopKSumKernel(topk=topk, hidden_size=width,
            element_dtype="fp16", full_rotation=True,
            full_rotation_output_dtype="bf16", num_experts=1,
            route_num_experts=1, use_expert_map=True, reply_format=format)
        row_bytes = width + width // 32 if format == 1 else width // 2 + width // 16
        return compile_program(kernel, name=f"expert_reply_exl3_h{width}_k{topk}_{format}",
            operands=(Operand("fc2_ptr", torch.float16, f"[rows,{topk},{width}]"),
                      Operand("output_ptr", torch.uint8, f"[rows,{row_bytes}]", "out"),
                      Operand("topk_weights_ptr", torch.float32, f"[rows,{topk}]", align=4),
                      Operand("route_expert_ids_ptr", torch.int32, f"[rows,{topk}]", align=4),
                      Operand("expert_map_ptr", torch.int32, "[experts]", align=4),
                      Operand("svh_ptr", torch.float16, f"[local_experts,{width}]")),
            scalars=tuple(Scalar(n) for n in ("weight_num_experts", "route_num_experts", "active_m")),
            key=(width, topk, format), geometry=dict(width=width, topk=topk,
                format=format, row_bytes=row_bytes))

    return [(f"exl3_h{width}_k{topk}_{format}", "expert_reply_exl3", {"max_rows": max_rows},
             lambda w=width, k=topk, f=format: compile_one(w, k, f))
            for width, topk in shapes for format in (1, 2)]


def flash_native_bf16_shapes():
    # GLM Flash native attention and dense/shared FFNs, whole/TP2 slices (K, N).
    return {(1536, 16384), (1536, 8192), (16384, 4096),
            (8192, 4096), (4096, 4096), (4096, 1536), (4096, 512),
            (4096, 12288), (4096, 6144), (12288, 4096), (6144, 4096),
            (4096, 2048), (4096, 1024), (2048, 4096), (1024, 4096)}


def append_ernie55_native_projections(work):
    """Share the coordinator BF16/block-FP8 ABIs with the selected core views."""
    from export_b12x_dense_trellis_k6_aot import ERNIE55F_TARGET_SHAPES
    existing = {(family, suffix): i for i, (family, suffix, *_) in enumerate(work)}
    for _, k, n, side in ERNIE55F_TARGET_SHAPES:
        output = "f32" if side == 2 else "bf16"
        logical_n = 576 if n == 640 else n
        suffix = f"k{k}_n{logical_n}" + ("_f32" if side == 2 else "")
        key = ("draft_bf16", suffix)
        if key not in existing:
            existing[key] = len(work)
            work.append((*key, "bf16_projection", {"max_rows": 4096},
                         functools.partial(compile_draft_bf16_projection, k, logical_n, output)))
        else:
            # A shared draft-only entry may originally have a smaller
            # row ceiling. ERNIE target units require the full 4096.
            i = existing[key]
            family, suffix, op, params, factory = work[i]
            work[i] = (family, suffix, op, {**params, "max_rows": max(4096, params["max_rows"])}, factory)
        for capacity in (64, 4096):
            suffix = f"n{n}_k{k}_m{capacity}" + ("_f32" if side == 2 else "")
            key = ("native_attention", suffix)
            if key not in existing:
                existing[key] = len(work)
                work.append((*key, "attention_projection", {"max_rows": capacity},
                             functools.partial(compile_native_attention_projection, n, k, capacity, output)))
    for _, k, n, side in ERNIE55F_TARGET_SHAPES:
        output = "f32" if side == 2 else "bf16"
        suffix = f"n{n}_k{k}_m128" + ("_f32" if side == 2 else "")
        key = ("native_attention", suffix)
        if key not in existing:
            existing[key] = len(work)
            work.append((*key, "attention_projection", {"max_rows": 128, "decode_rows": 128},
                         functools.partial(compile_native_attention_projection, n, k, 128, output)))
    # Original and fp8-compact keep the dSpark three-tap concatenation in
    # BF16. The selected draft arena owns [4096,12288] on each RTX, not a
    # target FP8 conversion or an input-split partial. Tap staging covers the
    # admitted prefill unit (128 minimum, 1024 automatic TP2, up to 4096).
    key = ("draft_bf16", "k12288_n4096")
    if key not in existing:
        work.append((*key, "bf16_projection", {"max_rows": 4096},
                     functools.partial(compile_draft_bf16_projection, 12288, 4096, "bf16")))
    else:
        i = existing[key]
        family, suffix, op, params, factory = work[i]
        work[i] = (family, suffix, op, {**params, "max_rows": max(4096, params["max_rows"])}, factory)


def native_attention_shapes():
    """Native core projection [N,K] shapes from the published tensor headers."""
    return {
        "glm": {(16384, 2048), (8192, 2048), (6144, 16384), (6144, 8192)},
        "kimik3": {(18432, 1536), (9216, 1536), (7168, 12288), (7168, 6144)},
        "step5": {(4096, 12288), (4096, 6144)},
        "muse": {(8192, 8192), (8192, 4096)},
        "ml4": {(8192, 6144), (4096, 6144), (6144, 8192), (6144, 4096),
                (24576, 6144), (12288, 6144), (6144, 6144), (3072, 6144),
                (6144, 24576), (6144, 12288), (6144, 3072)},
    }


def native_attention_f32_shapes():
    return {(7168, 6144), (4096, 6144), (8192, 4096), (6144, 8192), (6144, 4096),
            (6144, 12288), (6144, 3072)}


def native_attention_bf16_f32_shapes():
    # ML4 q/o and FFNs ship FP8; these split-output shapes need no BF16 fallback.
    return (native_attention_f32_shapes() - {(6144, 4096), (6144, 12288), (6144, 3072)}) | {(8192, 2048)}


def compile_native_attention_projection(n, k, max_rows, output="bf16", static=False):
    if max_rows == 128 and not static:
        from live_programs import _shared
        return _shared.compile_native_fp8_projection_128(n, k, output, live_rows=False)
    # CuTe resolves deferred JIT annotations in module globals, not this factory's locals.
    global cute, cuda, Int32, Int64
    import torch
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Int64
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection, fp8_scale_shape
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    allowed_rows = (64, 128, 4096) if static else (64, 4096)
    if output not in ("bf16", "f32") or max_rows not in allowed_rows:
        raise ValueError("native attention requires BF16/F32 output and capacity 64/4096 (or 128 static)")
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    cute_dtype = cutlass.BFloat16 if output == "bf16" else cutlass.Float32

    class Projection:
        def __init__(self):
            # Ergo selects the same native W8A16 projection at every live
            # row count. No activation quantization or batch-width crossover.
            self.projection = (Fp8Projection(n, k, prefill_rows=max_rows, prefill_mask=0, out_dtype=cute_dtype)
                               if static else Fp8Projection(n, k, decode_rows=64, out_dtype=cute_dtype))

        @cute.jit
        def __call__(self, x: cute.Pointer, weight: cute.Pointer, scales: cute.Pointer,
                     out: cute.Pointer, scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
            self.projection(x, weight, scales, out, rows, Int32(64), Int64(scratch.toint()), stream)

    launch = Projection()
    # The GEMV and W8A16 kernels read ceil(N/128) x ceil(K/128) block scales.
    scale_rows, scale_cols = fp8_scale_shape(n, k)
    return compile_program(launch, name="native_attention_projection", operands=(
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("weight", torch.uint8, f"[{n},{k}]"),
        Operand("scales", torch.float32, f"[{scale_rows},{scale_cols}]"),
        Operand("out", dtype, f"[rows,{n}]", "out"),
        Operand("scratch", torch.uint8, "[projection_scratch]", "scratch")),
        scalars=(Scalar("rows"),), key=(n, k, max_rows, output, launch.projection.key()),
        scratch={"scratch": lambda rows: 256 if static else max(256, launch.projection.prefill_scratch_bytes(rows))},
        geometry=dict(input_features=k, output_features=n, output_dtype=str(dtype),
            max_rows=max_rows, scale_block=128, storage="row_major_e4m3",
            **({"exact_row_cap": max_rows, "decode_route_thresholds": [],
                "reduction": "canonical_fp8_static_w8a16"} if static else
               {"decode_rows": 64, "reduction": "canonical_fp8_gemv64_w8a16"})))


def mc_fp8_core_shapes():
    """Additional coordinator-only [N,K] MC roles; never Spark geometries."""
    return {
        "glm": {(2048, 6144), (640, 6144), (12288, 6144), (6144, 6144),
                (6144, 12288), (1024, 6144), (6144, 2048), (6144, 1024)},
        "kimik3": {(1536, 7168), (640, 7168), (12288, 7168), (6144, 7168),
                   (3072, 7168), (7168, 3072), (3584, 7168), (7168, 3584),
                   (33792, 7168), (16896, 7168), (7168, 33792), (7168, 16896)},
        "step5": {(12288, 4096), (6144, 4096), (768, 4096), (384, 4096),
                  (1536, 4096), (4096, 1536), (13824, 4096), (4096, 13824),
                  (4096, 8192)},
    }


def mc_fp8_f32_shapes():
    # GLM shared down is K-split; dense down F32 shapes already exist.
    return {(6144, 2048), (6144, 1024), (6144, 6144), (7168, 3072), (7168, 16896)}


def muse_core_shapes():
    return {(4096, 8192), (1024, 8192), (512, 8192), (2048, 8192), (8192, 2048)}


def native_fp8_head_shapes():
    return {(202112, 8192), (154880, 6144), (128896, 4096), (163840, 7168)}


def native_attention_programs():
    from functools import partial
    out = []
    for n, k in sorted(set().union(*native_attention_shapes().values(), *mc_fp8_core_shapes().values()) | muse_core_shapes()):
        for output in (("bf16", "f32") if (n, k) in native_attention_f32_shapes() | mc_fp8_f32_shapes() | {(8192, 2048)} else ("bf16",)):
            for rows in (64, 4096):
                suffix = "_f32" if output == "f32" else ""
                out.append((f"n{n}_k{k}_m{rows}{suffix}", "attention_projection",
                    dict(max_rows=rows), partial(compile_native_attention_projection, n, k, rows, output)))
    for n, k in sorted(native_fp8_head_shapes()):
        out.append((f"n{n}_k{k}_m64_f32", "attention_projection", dict(max_rows=64),
            partial(compile_native_attention_projection, n, k, 64, "f32")))
    return out


def native_attention_prefill_shapes():
    """Currently executable FP8 groups only; [N,K], never the vocabulary head."""
    return {
        "glm": {(16384,2048),(8192,2048),(6144,16384),(6144,8192)},
        "kimik3": {(18432,1536),(9216,1536),(7168,12288),(7168,6144)},
        "step5": {(4096,12288),(4096,6144)},
        "muse": {(8192,8192),(4096,8192),(1024,8192),(512,8192),(8192,4096)},
    }


def native_attention_prefill_preference(n, k, output):
    """Full-band A8/A16 curves: fork#312, SM120/SM121, 2048..4096 plus tails."""
    shapes = set().union(*native_attention_prefill_shapes().values())
    expected = "f32" if (n, k) in native_attention_f32_shapes() else "bf16"
    if (n, k) not in shapes or output != expected:
        return {"12.0": False, "12.1": False}
    return {"12.0": True, "12.1": (n, k, output) != (512, 8192, "bf16")}


def compile_native_attention_prefill(n, k, output):
    from b12x.integration.cuteafd._fp8_weights import compile_native_fp8_prefill_aot
    program = compile_native_fp8_prefill_aot(input_features=k, output_features=n, max_rows=4096, output=output)
    return dataclasses.replace(program, geometry=dict(program.geometry,
        auto_prefill=native_attention_prefill_preference(n, k, output)))


def native_attention_prefill_programs():
    from functools import partial
    out = []
    for n,k in sorted(set().union(*native_attention_prefill_shapes().values())):
        output = "f32" if (n,k) in native_attention_f32_shapes() else "bf16"
        suffix = "_f32" if output == "f32" else ""
        out.append((f"n{n}_k{k}_m4096_a8{suffix}", "attention_projection",
            dict(max_rows=4096), partial(compile_native_attention_prefill, n, k, output)))
    return out


def native_attention_wide_decode_programs():
    """Canonical block-128 FP8 m128 decode projections for GLM 5.3, Mistral Large 4, Kimi K3 and Muse Spark.

    Appended after prefill programs so existing native_attention indices remain unchanged.
    Each m128 stem keeps the GEMV route across all 1..=128 rows (zero row-65 GEMV->TMA cliff).
    """
    from functools import partial
    out = []
    shapes = (native_attention_shapes()["glm"] | mc_fp8_core_shapes()["glm"]
              | native_attention_shapes()["ml4"])
    kimi_muse = (native_attention_shapes()["kimik3"] | mc_fp8_core_shapes()["kimik3"]
                 | native_attention_shapes()["muse"] | muse_core_shapes()) - shapes
    f32_shapes = native_attention_f32_shapes() | mc_fp8_f32_shapes() | {(8192, 2048)}
    for n, k in sorted(shapes) + sorted(kimi_muse):
        for output in (("bf16", "f32") if (n, k) in f32_shapes else ("bf16",)):
            suffix = "_f32" if output == "f32" else ""
            out.append((f"n{n}_k{k}_m128{suffix}", "attention_projection",
                        dict(max_rows=128, decode_rows=128),
                        partial(compile_native_attention_projection, n, k, 128, output)))
    return out


def inkling_native_fp8_programs():
    """Inkling 2 block-FP8 projections: FP32 target and BF16 drafter programs at 64 and 4096 rows, then the target
    body's decode programs to 128 rows (the vocabulary head runs in tiles of at most 64)."""
    from export_b12x_dense_trellis_k6_aot import INKLING_SHAPES, INKLING_TARGET_SHAPES
    heads = (201088, 100608, 100480)
    shapes = {(k, n, "f32") for _, k, n, _ in INKLING_TARGET_SHAPES}
    shapes.update((k, n, "bf16") for _, k, n, _ in INKLING_SHAPES if n not in heads)
    stages = [(k, n, output, rows, dict(max_rows=rows)) for k, n, output in sorted(shapes) for rows in (64, 4096)]
    stages += [(k, n, output, 128, dict(max_rows=128, decode_rows=128)) for k, n, output in sorted(shapes)
               if output == "f32" and n not in heads]
    return [(f"n{n}_k{k}_m{rows}" + ("_f32" if output == "f32" else ""), "attention_projection", params,
             functools.partial(compile_native_attention_projection, n, k, rows, output))
            for k, n, output, rows, params in stages]


def native_attention_bf16_shapes():
    # Muse original K/V are separate projections, whole and TP2 output splits.
    shapes = {(k, n) for family, operands in native_attention_shapes().items()
              if family != "ml4" for n, k in operands}
    # Partial MC selection stages unselected GLM group members as BF16.
    return shapes | {(6144, 512), (6144, 576), (8192, 1024), (8192, 512), (8192, 4096), (8192, 2048),
                     (1024, 6144), (6144, 6144), (6144, 12288)}


def draft_geometries():
    # hidden, query heads, KV heads, head width, MLP width, tap count
    return {
        "dspark-qwen": (5120, 40, 8, 128, 10240, 5),
        "dspark-kimi": (7168, 64, 16, 64, 14336, 5),
        "dspark-kimi-k31": (7168, 96, 16, 64, 14336, 5),
        "dspark-ergo": (8192, 64, 8, 128, 16384, 5),
        "dflash2-glm": (6144, 64, 8, 128, 12288, 6),
        "dflash2-glmf": (4096, 32, 8, 128, 12288, 5),
        "dflash-qwen27": (5120, 32, 8, 128, 17408, 5),
        "dflash-qwen35": (2048, 32, 8, 128, 6144, 8),
        "dflash-kimi-modal": (7168, 32, 8, 128, 14336, 6),
        "dflash-mimo-pro": (6144, 128, 8, 128, 16384, 5),
        "dflash-mimo-flash": (4096, 64, 8, 128, 16384, 5),
        "dflash2-muse-radix": (8192, 64, 8, 128, 28672, 5),
        "dflash2-muse-nvidia": (8192, 128, 16, 64, 24576, 5),
    }


def draft_body_shapes(geometry, ranks):
    h, heads, kv, d, inter, taps = geometry
    heads, kv, inter = heads // ranks, kv // ranks, inter // ranks
    return ((h * taps, h), (h, (heads + 2 * kv) * d), (h, 2 * kv * d),
            (heads * d, h), (h, 2 * inter), (inter, h))


def draft_bf16_shapes():
    families = draft_geometries()
    result = {}
    for family, geometry in families.items():
        for shape in draft_body_shapes(geometry, 1):
            result.setdefault(shape, []).append(family)
    for family in ("dflash-mimo-pro", "dflash-mimo-flash", "dflash2-glmf",
                   "dflash2-muse-radix", "dflash2-muse-nvidia", "dspark-kimi-k31"):
        for shape in draft_body_shapes(families[family], 2):
            result.setdefault(shape, []).append(f"{family}-tp2")
    for h in (2048, 4096, 5120, 6144, 7168, 8192):
        result.setdefault((h, h // 4), []).append("dflash-convolution")
        result.setdefault((h, 256), []).append("dflash-selector")
    for h, inter in ((7168, 14336), (6144, 24576), (6144, 12288)):
        result.setdefault((h, 2 * inter), []).append("mla-dflash/ml4-ffn")
        result.setdefault((inter, h), []).append("mla-dflash/ml4-ffn")
    for h in (2048, 4096, 5120, 6144):
        result.setdefault((2 * h, h), []).append("mimo/qwen-mtp")
    result.setdefault((30720, 6144), []).append("ml4-context-fc")
    for shape in flash_native_bf16_shapes():
        result.setdefault(shape, []).append("native-glmf")
    for shape in native_attention_bf16_shapes():
        result.setdefault(shape, []).append("native-core")
    return result


def append_glm_draft_projections(work, geometries):
    """Complete the shared table only on the coordinators that bind these programs."""
    shapes = set()
    if {"glmf", "glmf2"}.intersection(geometries):
        # RedHatAI dSpark stays whole, even on two cards.
        shapes.update(draft_body_shapes((4096, 64, 64, 64, 12288, 6), 1))
    if "glm2" in geometries:
        shapes.update(draft_body_shapes(draft_geometries()["dflash2-glm"], 2))
    if {"glm54", "glm54_tp2"}.intersection(geometries):
        # Both Inferact and RedHatAI keep the whole drafter on one card.
        shapes.update(draft_body_shapes((6144, 96, 12, 64, 12288, 5), 1))
    if not shapes:
        return
    existing = {suffix for family, suffix, *_ in work if family == "draft_bf16"}
    for k, n in sorted(shapes):
        suffix = f"k{k}_n{n}"
        if suffix not in existing:
            work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": 2048},
                         lambda k=k, n=n: compile_draft_bf16_projection(k, n)))


def qwen4moe_draft_bf16_shapes():
    """(K, N) of the external Qwen4 MoE DFlash2 drafter's BF16 projections
    (RadixArk/Qwen4-35B-A3B-Dflash2: hidden 2048, 16 query and 2 KV heads of 128,
    MLP 6144, five taps, conv width hidden/4, selector rank 256)."""
    h, heads, kv, d, inter, taps = 2048, 16, 2, 128, 6144, 5
    return {(h, 2 * inter), (inter, h), (h * taps, h), (h, h // 4), (h, 256),
            (h, (heads + 2 * kv) * d), (h, 2 * kv * d), (heads * d, h)}


# fp8-compact (#613): the Qwen4-35B-A3B MC keep-list converted at load to block FP8, [N, K].
# GDN in_proj_qkv / attention q_proj, GDN in_proj_z, GDN out_proj / attention o_proj,
# attention k/v_proj and shared gate/up_proj, the indexer's index_qk_proj, shared down_proj.
# Includes the square MTP feedback FCs.
QWEN4MOE_FP8_CORE_SHAPES = ((2048, 2048), (8192, 2048), (4096, 2048), (2048, 4096), (512, 2048), (640, 2048), (2048, 512))
QWEN4MOE_FP8_HEAD_SHAPE = (248320, 2048)


def qwen4moe_native_fp8_work(decode_rows, existing=()):
    """The shared block-128 W8A16 projections an fp8-compact Qwen4 MoE core binds (#613).

    Every keep-list shape exports its canonical GEMV decode stage (m64, plus m128 when the
    build's decode rows exceed 64) and its m4096 prefill stage with BF16 output; the F32
    vocabulary head exports the decode stages only (prefill logits run in head-width spans).
    Suffixes already in `existing` (another family's identical export) are not duplicated.
    """
    from functools import partial
    decode = (64, 128) if decode_rows > 64 else (64,)
    wanted = [(n, k, rows, "bf16") for n, k in QWEN4MOE_FP8_CORE_SHAPES for rows in (*decode, 4096)]
    wanted += [(*QWEN4MOE_FP8_HEAD_SHAPE, rows, "f32") for rows in decode]
    seen = set(existing)
    out = []
    for n, k, rows, output in wanted:
        suffix = f"n{n}_k{k}_m{rows}" + ("_f32" if output == "f32" else "")
        if suffix in seen:
            continue
        seen.add(suffix)
        params = {"max_rows": rows, "decode_rows": 128} if rows == 128 else {"max_rows": rows}
        out.append(("native_attention", suffix, "attention_projection", params,
                    partial(compile_native_attention_projection, n, k, rows, output)))
    return out


# fp8-compact (#993): the NemoChonk Flash/Nano MC keep-list converted at load to block-128 FP8, [N, K].
NEMOCHONK_FP8_CORE_SHAPES = (
    # Flash TP1 / TP2
    (5120, 5632), (2560, 5632), (15360, 5632), (7680, 5632), (3840, 5632), (1280, 5632),
    (5632, 2560), (5632, 1280),
    (8192, 5632), (256, 5632), (5632, 8192),
    (22528, 5632), (11264, 5632), (5632, 22528), (5632, 11264),
    (7168, 5632), (3584, 5632), (5632, 7168), (5632, 3584),
    # Nano TP1 / TP2
    (3072, 3072), (1536, 3072), (9216, 3072), (4608, 3072), (2304, 3072), (768, 3072),
    (3072, 1536), (3072, 768),
    (4096, 3072), (256, 3072), (3072, 4096),
    (12288, 3072), (6144, 3072), (3072, 12288), (3072, 6144),
    (2048, 3072), (3072, 2048),
)
NEMOCHONK_FP8_HEAD_SHAPES = ((262144, 5632), (262144, 3072))


def nemochonk_native_fp8_work(existing=()):
    """The shared block-128 W8A16 projections an fp8-compact NemoChonk MC core binds (#993).

    Always exports both m64 and m128 decode stages (plus m4096 prefill for body shapes)
    independently of DSV4 decode_rows, matching NemoChonk's 1..=128 decode capacity.
    """
    from functools import partial
    decode = (64, 128)
    wanted = [(n, k, rows, "bf16") for n, k in NEMOCHONK_FP8_CORE_SHAPES for rows in (*decode, 4096)]
    wanted += [(n, k, rows, "f32") for n, k in NEMOCHONK_FP8_HEAD_SHAPES for rows in decode]
    seen = set(existing)
    out = []
    for n, k, rows, output in wanted:
        suffix = f"n{n}_k{k}_m{rows}" + ("_f32" if output == "f32" else "")
        if suffix in seen:
            continue
        seen.add(suffix)
        params = {"max_rows": rows, "decode_rows": 128} if rows == 128 else {"max_rows": rows}
        out.append(("native_attention", suffix, "attention_projection", params,
                    partial(compile_native_attention_projection, n, k, rows, output)))
    return out


def glimmer_bf16_work():
    """Both TP layouts use the same ordered K16 program for every lane width."""
    from functools import partial
    from export_b12x_dense_trellis_k6_aot import GLIMMER_SHAPES
    # Input-sharded projections keep F32 through the sum. The exact BF16
    # head also writes F32 for logit finishing, including in FITQ2 packages.
    shapes = [(k, n, "f32" if side == 2 else "bf16", 4096) for _, k, n, side in GLIMMER_SHAPES]
    shapes.extend((6656, 202048 // world, "f32", 128) for world in (1, 2))
    return [("draft_bf16", f"k{k}_n{n}" + ("_f32" if output == "f32" else "") + "_static",
             "bf16_projection", {"max_rows": rows},
             partial(compile_draft_bf16_projection, k, n, output, static=True))
            for k, n, output, rows in shapes]


def glimmer_draft_bf16_shapes():
    """(K, N) BF16 projections for Muse-Glimmer-1.5-30B DFlash-2 drafters (#1098).

    Covers both the default ModelOpt W4A16_NVFP4 assistant (whose conv/selector
    projections `(6656, 1664)` and `(6656, 256)` stay BF16 while body linears run
    `nvfp4_w4a16_linear_bf16`) and BF16 assistant checkpoints on TP1 and TP2
    (hidden 6656, 32Q/8KV x 128, intermediate 19968, 5 taps).
    """
    h, heads, kv, d, inter, taps = 6656, 32, 8, 128, 19968, 5
    shapes = {(h, h // 4), (h, 256)}
    for world in (1, 2):
        q, kvh, mlp = heads // world, kv // world, inter // world
        shapes.update({
            (h * taps, h),
            (h, (q + 2 * kvh) * d),
            (h, 2 * kvh * d),
            (q * d, h),
            (h, 2 * mlp),
            (mlp, h),
        })
    return shapes


def glimmer_draft_bf16_work():
    """Shared `draft_bf16` projections for Muse-Glimmer DFlash-2 drafters (TP1 + TP2)."""
    return [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 2048},
             functools.partial(compile_draft_bf16_projection, k, n))
            for k, n in sorted(glimmer_draft_bf16_shapes())]


def ergo_only_draft_bf16_shapes():
    """Projection shapes only the Ergo dSpark drafter needs (#530)."""
    return sorted(shape for shape, families in draft_bf16_shapes().items() if families == ["dspark-ergo"])


def shared_draft_bf16_work(ergo=False):
    """The shared drafter BF16 projections in table order. The shared list keeps its
    pre-#530 shapes and order; `ergo` appends the Ergo-only shapes after them, so the
    Ergo coordinator is the only export that gains objects and no index moves."""
    shapes = draft_bf16_shapes()
    own = ergo_only_draft_bf16_shapes()
    order = sorted(shape for shape in shapes if shape not in own) + (own if ergo else [])
    return [("draft_bf16", f"k{k}_n{n}", "bf16_projection",
             {"max_rows": 4096 if (k, n) in flash_native_bf16_shapes()
                 or "native-core" in shapes[(k, n)] else 2048},
             lambda k=k, n=n: compile_draft_bf16_projection(k, n))
            for k, n in order]


def _supports_nvfp4_w4a16_linear() -> bool:
    """Lazy SparkInfer capability probe for ModelOpt ``W4A16_NVFP4`` dense linear AOT (#1098)."""
    import _sparkinfer_capabilities as caps

    probe = getattr(caps, "supports_nvfp4_w4a16_linear", None)
    if probe is None:
        raise AttributeError(
            f"{caps.__name__} ({getattr(caps, '__file__', 'no file')}) lacks supports_nvfp4_w4a16_linear"
        )
    return bool(probe())


def compile_nvfp4_w4a16_linear(
    output: str = "bf16",
    global_scale_kind: str = "multiplier",
    *,
    live_rows: bool = False,
):
    from b12x.integration.cuteafd.nvfp4_w4a16_linear import compile_nvfp4_w4a16_linear_aot

    return compile_nvfp4_w4a16_linear_aot(
        output=output,
        global_scale_kind=global_scale_kind,
        live_rows=live_rows,
    )


# Native #1405 packed plain8 (rot_in=128, rot_out=64) kv_a & V4.1 fq6 vision (rot_in=128, rot_out=1).
FITQ2_PLAIN8_ROT64_DECODE_ROWS = 129
FITQ2_V41_VISION_SPECS = (
    (1024, 3072, 9216, True),
    (1024, 1024, 9216, True),
    (1024, 5632, 9216, False),
    (2816, 1024, 9216, False),
    (9216, 5120, 1024, True),
    (5120, 5120, 1024, True),
)


def _compile_fitq2_plain8_rot64(
    k: int,
    n: int,
    phase: str,
    max_rows: int,
    precision: str,
    *,
    output_dtype: str = "bf16",
    prerotated: bool = False,
    live_rows: bool = False,
):
    from b12x.integration.cuteafd.fitq2_non128 import (
        compile_fitq2_plain8_rot64_decode_aot,
        compile_fitq2_plain8_rot64_prefill_aot,
    )
    fn = compile_fitq2_plain8_rot64_decode_aot if phase == "decode" else compile_fitq2_plain8_rot64_prefill_aot
    return fn(
        input_features=k,
        output_features=n,
        max_rows=max_rows,
        precision=precision,
        output_dtype=output_dtype,
        prerotated=prerotated,
        live_rows=live_rows,
    )


def _compile_fitq2_fq6_vision(**params):
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_fq6_vision_aot
    return compile_fitq2_fq6_vision_aot(**params)


def v41_fitq_vision_programs():
    """Shared V4.1 inventory for the native non-128 option and the routed FITQ package."""
    for k, n, rows, bias in FITQ2_V41_VISION_SPECS:
        params = dict(input_features=k, output_features=n, rot_in=128, max_rows=rows,
                      precision="a8", output_dtype="bf16", has_bias=bias)
        suffix = f"k{k}_n{n}_r128_a8_{'bias' if bias else 'nobias'}"
        yield suffix, "fitq2_fq6_vision", params, functools.partial(_compile_fitq2_fq6_vision, **params)


def _compile_fitq2_fq6_rot64(**params):
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_fq6_rot64_aot
    return compile_fitq2_fq6_rot64_aot(**params)


def fq6_rot64_work(dense_families, geometries, prefill_rows, existing=()):
    """DFly KV-A is whole on each rank, including TP2. Preserve its stored N576."""
    if "hy4f" not in dense_families or "dense_trellis_k6" not in geometries:
        return []
    from _sparkinfer_capabilities import supports_fitq2_fq6_rot64, supports_fitq2_fq6_rot64_a8_decode
    if not supports_fitq2_fq6_rot64():
        return []
    result = []
    modes = [("decode", "a16", False), ("decode", "a16", True),
             ("prefill", "a16", False), ("prefill", "a8", False)]
    if supports_fitq2_fq6_rot64_a8_decode():
        modes.extend([("decode", "a8", False), ("decode", "a8", True)])
    for phase, precision, live in modes:
        rows = 448 if phase == "decode" else prefill_rows  # 64 sequences x 7 draft slots
        suffix = f"fq6_rot64_{phase}_k3072_n576_{precision}" + ("_live" if live else "")
        if ("fitq2", suffix) in existing:
            continue
        params = dict(input_features=3072, output_features=576, phase=phase, precision=precision,
                      max_rows=rows, **({"live_rows": True} if live else {}))
        result.append(("fitq2", suffix, "fitq2_fq6_rot64", params,
                       functools.partial(_compile_fitq2_fq6_rot64, **params)))
    return result


def fitq2_non128_work(dense_families, geometries, *, prefill_rows: int = 4096) -> list:
    """Opt-in native #1405 FITQ 2.0 non-128x128 packed programs (plain8 rot_out=64 kv_a + V4.1 fq6 vision)."""
    out = []
    plain8_shapes: list[tuple[int, int]] = []
    if "ling33" in dense_families or "ling33" in geometries:
        plain8_shapes.append((4096, 576))
    if "glm54" in dense_families or "glm54" in geometries or "glm54_tp2" in geometries:
        plain8_shapes.append((6144, 576))
    for k, n in plain8_shapes:
        for live in (False, True):
            live_tag = "_live" if live else ""
            out.append((
                "fitq2",
                f"plain8_rot64_decode_k{k}_n{n}_a16{live_tag}",
                "fitq2_plain8_rot64",
                {"max_rows": FITQ2_PLAIN8_ROT64_DECODE_ROWS, **({"live_rows": True} if live else {})},
                functools.partial(
                    _compile_fitq2_plain8_rot64,
                    k, n, "decode", FITQ2_PLAIN8_ROT64_DECODE_ROWS, "a16", live_rows=live,
                ),
            ))
        for precision in ("a8", "a16"):
            out.append((
                "fitq2",
                f"plain8_rot64_prefill_k{k}_n{n}_{precision}",
                "fitq2_plain8_rot64",
                {"max_rows": prefill_rows},
                functools.partial(
                    _compile_fitq2_plain8_rot64,
                    k, n, "prefill", prefill_rows, precision,
                ),
            ))
    # The explicit geometry owns these same six stems on both architectures.
    # Preserve the option's original family, suffix and cache key when used alone.
    if "v41" in dense_families and "fitq2_fq6_vision" not in geometries:
        for suffix, op, params, build in v41_fitq_vision_programs():
            out.append(("fitq2", f"fq6_vision_{suffix}", op, {"max_rows": params["max_rows"]}, build))
    return out


def nvfp4_w4a16_linear_work(*, include_live: bool = True) -> list:
    """Dynamic-shape ModelOpt ``W4A16_NVFP4`` dense linear programs for DFlash2 drafters (#1098).

    Two general programs (exact + ``_live`` twin) cover every ``(rows, k, n, out_stride)``
    with ``k % 128 == 0`` and ``n <= 524280``, zero scratch, and strict single-kernel
    row-count bitwise invariance.
    """
    out = [
        (
            "nvfp4_w4a16",
            "linear_bf16",
            "nvfp4_w4a16_linear",
            {"max_rows": 4096, "output": "bf16", "global_scale_kind": "multiplier"},
            functools.partial(
                compile_nvfp4_w4a16_linear,
                output="bf16",
                global_scale_kind="multiplier",
                live_rows=False,
            ),
        ),
    ]
    if include_live:
        out.append((
            "nvfp4_w4a16",
            "linear_bf16_live",
            "nvfp4_w4a16_linear",
            {"max_rows": 4096, "output": "bf16", "global_scale_kind": "multiplier", "live_rows": True},
            functools.partial(
                compile_nvfp4_w4a16_linear,
                output="bf16",
                global_scale_kind="multiplier",
                live_rows=True,
            ),
        ))
    return out


def inkling_draft_programs():
    from functools import partial
    from b12x.integration.cuteafd import inkling_drafter as draft
    out = []
    for name in ("dflare_mix", "mask_init", "recurrent_gate", "head_fold", "logit_finish", "residual_norm"):
        out.append((name, name, {"max_rows": 64 if name in ("mask_init", "recurrent_gate")
                    else 448 if name == "logit_finish" else 4096}, getattr(draft, f"compile_inkling_{name}_aot")))
    for q, k in ((48, 8), (24, 4), (0, 8), (0, 4)):
        out.append((f"qk_norm_rope_q{q}_k{k}", "qk_norm_rope", {"max_rows": 4096},
                    partial(draft.compile_inkling_qk_norm_rope_aot, q_heads=q, kv_heads=k)))
    for width in (18432, 9216):
        out.append((f"silu_mul_i{width}", "silu_mul", {"max_rows": 4096},
                    partial(draft.compile_inkling_silu_mul_aot, intermediate=width)))
    for width in (768, 201024):
        suffix = "f32" if width == 768 else "bf16"
        out.append((f"bias_add_w{width}_{suffix}", "bias_add", {"max_rows": 448},
                    partial(draft.compile_inkling_bias_add_aot, width=width)))
    for heads in (8, 4):
        for kv_format in ("fp8", "bf16"):
            out.append((f"kv_store_k{heads}_{kv_format}", "kv_store", {"max_rows": 4096},
                        partial(draft.compile_inkling_kv_store_aot, kv_heads=heads, kv_format=kv_format)))
    return out


def inkling_fir_programs():
    from functools import partial
    from b12x.integration.cuteafd.fir_history import compile_fir_history_commit_aot
    from b12x.integration.cuteafd.inkling2_convolution_replay import compile_inkling2_convolution_replay_aot
    from b12x.integration.cuteafd.inkling2_convolution_strided import compile_inkling2_convolution_strided_aot
    out = [("fir_history_commit", "fir_history_commit", {"max_rows": 64}, compile_fir_history_commit_aot)]
    for width, dynamic in ((4608, False), (1024, False), (1024, True), (512, False), (512, True)):
        kind = "dynamic" if dynamic else "static"
        params = dict(width=width, heads=width // 128 if dynamic else 1, dynamic=dynamic)
        for suffix, capacity, compile_ in (("replay", 64, compile_inkling2_convolution_replay_aot),
                                          ("strided", 4096, compile_inkling2_convolution_strided_aot)):
            out.append((f"conv_{kind}_h{width}_f32_{suffix}", f"convolution_{suffix}", {"max_rows": capacity},
                        partial(compile_, **params)))
    out.append(("fir_history_commit_m128", "fir_history_commit", {"max_rows": 128},
                partial(compile_fir_history_commit_aot, max_rows=128)))
    for width, dynamic in ((4608, False), (1024, False), (1024, True), (512, False), (512, True)):
        kind = "dynamic" if dynamic else "static"
        params = dict(width=width, heads=width // 128 if dynamic else 1, dynamic=dynamic)
        out.append((f"conv_{kind}_h{width}_f32_replay_m128", "convolution_replay", {"max_rows": 128},
                    partial(compile_inkling2_convolution_replay_aot, max_rows=128, **params)))
    return out


def inkling_draft_projection_shapes(ranks):
    if ranks not in (1, 2):
        raise ValueError("recurrent draft projections require TP1 or TP2")
    h, q, kv, inter = 4608, 6144//ranks, 1024//ranks, 18432//ranks
    return {(h, q), (h, kv), (q, h), (h, inter), (inter, h),
            (9728, 768), (256, 201024), (4608, 201024)}


def inkling2_projection_shapes(parts=1):
    """(K,N) of native core operands, including small sink/tap projections."""
    if parts not in (1, 2):
        raise ValueError("Inkling target projections require one or two head parts")
    return {(4608, width // parts) for width in (6144, 768, 1024, 48, 32)} | {
        (6144 // parts, 4608), (4608, 384), (64, 1024)}


def compile_draft_bf16_projection(k, n, output="bf16", *, static=False):

    import torch
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles, ergo_static_tiles
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    import cutlass
    if output not in ("bf16", "f32"):
        raise ValueError("projection output is bf16 or f32")
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    # Static (Ergo's *_static): MMA row tiles of the same ordered K16 accumulation, never SIMT.
    tiles = ergo_static_tiles(n, k) if static else (decode_tma_tiles(n, k) or ((16, 1, 4, 16, 64, 6),))
    launch = TmaBf16Projection(n, k, out_dtype=cutlass.BFloat16 if output == "bf16" else cutlass.Float32,
                               tiles_by_rows=tiles)
    return compile_program(launch, name="draft_bf16_projection", operands=(
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("w", torch.bfloat16, f"[{n},{k}]"),
        Operand("out", dtype, f"[rows,{n}]", "out")),
        scalars=(Scalar("rows"),), key=(output, launch.key()) if output != "bf16" else launch.key(), geometry=dict(
            width=k, outputs=n, output_dtype=str(dtype),
            reduction="ordered_k16", tiles_by_rows=tiles))


def native_module(label, symbol):
    return f"_mlir_cuteafd_{label}_cuda_init, _mlir_cuteafd_{label}_cuda_load_to_device, {symbol}"


def native_table_entry(name, modules, pointers, kinds, minimum_sms):
    extra = ", " + modules[1] if len(modules) > 1 else ""
    return f'{{"{name}", {modules[0]}, {pointers}, "{kinds}", {minimum_sms}{extra}}}'


def native_table_header(labels, minor, entries):
    return "\n".join([
        "#pragma once",
        *(f'#include "{label}.h"' for label in labels),
        f"#define CUTEAFD_DSV4_CC_MINOR {minor}",
        "#define CUTEAFD_DSV4_PROGRAMS " + ", ".join(entries),
        "",
    ])


def native_scalar_abi(stem: str, geometry: dict, scalars: list) -> tuple[str, list]:
    # Old geometry has no flag; explicit false must generate the same native ABI.
    runtime_sms = geometry.get("runtime_sm_count", False)
    if type(runtime_sms) is not bool:
        raise ValueError(f"{stem}: runtime_sm_count must be a boolean")
    if runtime_sms and (not scalars or scalars[-1] != ("device_sm_count", "int32")
                        or sum(name == "device_sm_count" for name, _ in scalars) != 1):
        raise ValueError(f"{stem}: runtime SM count must be the last int32 scalar")
    public = scalars[:-1] if runtime_sms else scalars
    kinds = "".join(SCALAR_KINDS[kind] for _, kind in public)
    return kinds + ("s" if runtime_sms else ""), public


def geometry_context(name: str, requested: int) -> int:
    if requested <= 0:
        raise ValueError("max_context must be positive")
    base = name[:-1] if name.endswith("2") else name
    checkpoint = CHECKPOINT_CONTEXTS.get(base)
    return min(requested, checkpoint[1]) if checkpoint else requested


# K2 MLA records beyond the shipped FP8 one (``--mla-kv-caches``, the U0 launch spellings):
# ((RoPE stem tag, kv_cache), (NoPE stem tag, kv_cache)), matching Rust MlaKvLayout's
# fp8_base_program_suffix and kernel_kv_cache. A NoPE record has no RoPE to quantize: its
# ``i8:i8`` record is the ``i8`` one (and ``i4:i8`` the ``i4`` one).
MLA_KV_FORMATS = {
    "bf16": (("bf16", "bf16"), ("bf16", "bf16")),
    "i8": (("i8", "i8:bf16"), ("i8", "i8")),
    "i8:i8": (("i8_i8", "i8:i8"), ("i8", "i8")),
    "i4": (("i4", "i4:bf16"), ("i4", "i4")),
    "i4:i8": (("i4_i8", "i4:i8"), ("i4", "i4")),
    # Opt-in BMS pages (#419): the K1 ``i4`` records in 64-row pages with block headers. NoPE
    # layers store ``i4m`` in an ``i4m:i8`` launch.
    "i4m": (("i4m", "i4m:bf16"), ("i4m", "i4m")),
    "i4m:i8": (("i4m_i8", "i4m:i8"), ("i4m", "i4m")),
}
MLA_KV_ALIASES = {"i8:bf16": "i8", "i4:bf16": "i4", "i4m:bf16": "i4m"}
# The BMS page records, exported only on a SparkInfer pin with the MLA BMS kernels
# (:func:`mla_bms_kernels`); an older pin exports none of them, so a BMS launch keeps failing closed.
MLA_BMS_KV_CACHES = ("i4m", "i4m:i8")
# The records each geometry exports beside FP8 by default, for both the native build and the
# placement inputs. A launch takes one record's programs, so FP8 and BF16 launches of a family load
# none of the others. A geometry that isn't listed here exports none.
MLA_KV_FAMILY_CACHES = {
    **dict.fromkeys(("glm", "glm2", "glm_stage", "glm2_stage", "glm54", "glm54_tp2", "ml4"), ("bf16", "i8", "i8:i8", "i4", "i4:i8", *MLA_BMS_KV_CACHES)),
    **dict.fromkeys(("glmf", "glmf2", "glmf_stage", "glmf2_stage"), ("bf16", "i8", "i4", "i4m")),
    # BF16 and FP8 already ship for Kimi. Its drafter rings take only i8 (WINDOWED_DRAFT_KV_CACHES).
    **dict.fromkeys(("kimik3", "kimik31", "kimi_split"), ("i8", "i8:i8", "i4", "i4:i8")),
    # BF16 and FP8 already ship for Hy4 and Hy4-flash. Hy4-flash SWA-512 rings take only i8 / i8:i8.
    **dict.fromkeys(("hy4f", "hy4f2", "hy4", "hy42"), ("i8", "i8:i8", "i4", "i4:i8")),
    # Ling-3.2-flash (#503) exports all 8 MLA KV formats (bf16, fp8, i8, i8:i8, i4, i4:i8, i4m, i4m:i8).
    **dict.fromkeys(("ling3", "ling32"), ("bf16", "i8", "i8:i8", "i4", "i4:i8", *MLA_BMS_KV_CACHES)),
}
# The GLM-family geometries whose BMS records (#419 stage 1) decode graphless: no `*_live` exports.
GLM_BMS_GRAPHLESS = frozenset(("glm", "glm2", "glm_stage", "glm2_stage", "glm54", "glm54_tp2", "ml4", "ml42",
                               "glmf", "glmf2", "glmf_stage", "glmf2_stage"))
# Windowed drafter rings (ML4 mtp_dspark) take only these (Rust DraftIntKvLayout: no windowed i4).
WINDOWED_DRAFT_KV_CACHES = ("bf16", "i8")


def mla_kv_kernels(context_split: bool) -> bool:
    """Whether the importable SparkInfer has the K2 record entry points (and, for the
    token-split programs, K4's MLA record staging gather)."""
    from inspect import signature
    from b12x.integration.cuteafd import context_split as split, glm_sparse_mla
    return "kv_cache" in signature(glm_sparse_mla.compile_glm_sparse_mla_aot).parameters and (
        not context_split or hasattr(split, "compile_mla_paged_staging_gather_aot"))


def mla_kv_caches(spelling: str, geometries, context_split: bool) -> tuple[str, ...]:
    """``--mla-kv-caches``: ``fp8`` first (the existing programs), then each other record once."""
    requested = [MLA_KV_ALIASES.get(v, v) for v in map(str.strip, spelling.split(",")) if v]
    unknown = sorted(set(requested) - {"fp8", *MLA_KV_FORMATS})
    if unknown:
        raise SystemExit(f"--mla-kv-caches takes fp8, bf16, i8, i8:i8, i4, i4:i8, i4m and/or i4m:i8 "
                         f"(i8:bf16 / i4:bf16 / i4m:bf16 alias i8 / i4 / i4m), not {', '.join(unknown)}")
    kv_caches = tuple(dict.fromkeys(("fp8", *requested)))
    bms = [kv for kv in kv_caches if kv in MLA_BMS_KV_CACHES]
    if bms and not mla_bms_kernels():
        raise SystemExit(f"--mla-kv-caches {','.join(bms)} needs SparkInfer's MLA BMS kernels "
                         "(b12x.integration.cuteafd.mla_bms), which the importable SparkInfer lacks")
    rope_codes = [kv for kv in kv_caches if kv.endswith(":i8")]
    if rope_codes and any(name.startswith("glmf") for name in geometries):
        raise SystemExit(f"--mla-kv-caches {','.join(rope_codes)}: GLM 5.3 Flash records are NoPE "
                         "(no RoPE to quantize); use i8 / i4")
    if len(kv_caches) > 1 and not mla_kv_kernels(context_split):
        raise SystemExit(f"--mla-kv-caches {','.join(kv_caches[1:])} needs the K2 kernels (#2942 Pin Bump #2): "
                         "the importable SparkInfer's MLA entry points take no kv_cache"
                         + (" or lack K4's MLA staging gather" if context_split else ""))
    return kv_caches


def mla_bms_kernels() -> bool:
    """Whether the importable SparkInfer has the MLA BMS kernels: the shared open-page writer and
    both seals (``mla_bms.py``) behind the GLM-family BMS writers and readers."""
    try:
        from b12x.integration.cuteafd import mla_bms
    except ImportError:
        return False
    return hasattr(mla_bms, "mla_bms_seal_inventory")


def geometry_kv_caches(spelling: str, geometries, context_split: bool) -> dict[str, tuple[str, ...]]:
    """Each geometry's :func:`mla_kv_caches`: its own ``MLA_KV_FAMILY_CACHES`` for ``families``, else
    ``spelling``. ``families`` drops the BMS records on a pin without the MLA BMS kernels."""
    if spelling != "families":
        return dict.fromkeys(geometries, mla_kv_caches(spelling, geometries, context_split))
    bms = mla_bms_kernels() if any(set(MLA_KV_FAMILY_CACHES.get(name, ())) & set(MLA_BMS_KV_CACHES)
                                   for name in geometries) else False
    return {name: mla_kv_caches(",".join(kv for kv in MLA_KV_FAMILY_CACHES.get(name, ())
                                         if bms or kv not in MLA_BMS_KV_CACHES), [name], context_split)
            for name in geometries}


def live_kv_caches(kv_caches: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The records each geometry's zero-waste ``*_live`` programs take: GLM 5.3 / ML4 / GLM Flash
    BMS pages (#419 stage 1) decode without CUDA graphs, so no live program of theirs reads or
    writes them; every other record and geometry is unchanged."""
    return {name: tuple(kv for kv in records if name not in GLM_BMS_GRAPHLESS or kv not in MLA_BMS_KV_CACHES)
            for name, records in kv_caches.items()}


def mla_kv_variants(entries, kv_caches, rope: bool):
    """A copy of each KV-dependent entry (stem, op, params, compile) per non-FP8 record of
    ``kv_caches``: ``_kv{tag}`` before the stem's ``_m{rows}`` capacity (else at its end), the
    canonical K2 ``kv_cache`` in params, and ``compile`` bound to it (``compile`` takes the
    K2 ``kv_cache=`` keyword). NoPE records sharing a program (``i8`` / ``i8:i8``) export once."""
    out, seen = [], set()
    for kv in kv_caches:
        if kv == "fp8":
            continue
        tag, kernel = MLA_KV_FORMATS[kv][0 if rope else 1]
        for stem, op, params, compile_ in entries:
            base, capacity = re.fullmatch(r"(.*?)(_m\d+)?", stem).groups()
            name = f"{base}_kv{tag}{capacity or ''}"
            if name not in seen:
                seen.add(name)
                out.append((name, op, {**params, "kv_cache": kernel}, functools.partial(compile_, kv_cache=kernel)))
    return out


def mla_bms_seal_programs(prefix: str, kv_caches, *, rope: bool, nope: bool = False):
    """The shared MLA BMS programs of each BMS record of ``kv_caches`` (``mla_bms.py``): the
    open-page writer, the staging seal and the launch-row seal per latent page geometry, exactly
    the names the daemon binds (``glm5/bms.rs`` ``page_programs``): ``mla_bms_{stem}{tag}`` for
    RoPE (``rope``) or NoPE owners, and ``mla_bms_{stem}_nope_kvi4m`` for the NoPE owners of a
    family with both (``nope``, ML4). Params carry the canonical ``kv_cache`` of the page. None
    without a BMS record."""
    records = [kv for kv in kv_caches if kv in MLA_BMS_KV_CACHES]
    if not records:
        return []
    from b12x.integration.cuteafd.mla_bms import mla_bms_seal_inventory
    # (rope_fmt, NoPE suffix, canonical kv_cache) per page geometry, in first-use order.
    pages = list(dict.fromkeys((MLA_KV_FORMATS[kv][0][1].split(":")[1], "", MLA_KV_FORMATS[kv][0][1]) if rope
                               else (None, "", "i4m") for kv in records))
    if nope:
        pages.append((None, "_nope", "i4m"))
    out = []
    for rope_fmt, suffix, kernel in pages:
        items = mla_bms_seal_inventory(prefix, rope_fmts=[rope_fmt], mixed_nope=bool(suffix), include_bms=True)
        for name, (_, thunk) in items.items():
            stem = name.removeprefix(f"{prefix}_")
            op = stem.removeprefix("mla_bms_").split(f"{suffix}_kv")[0]
            out.append((stem, f"mla_bms_{op}", {"kv_cache": kernel, **({"rope": False} if suffix else {})}, thunk))
    return out


def minimax_sparse_programs(decode_rows: int, prefill_rows: int, max_context: int, *, wide_decode_rows: int = 128):
    from functools import partial
    from b12x.integration.cuteafd.minimax_indexer import compile_minimax_index_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot

    max_pages = (geometry_context("minimax", max_context) + 63) // 64
    result = []
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        params = dict(max_rows=rows, max_pages=max_pages, mode=mode)
        result.append((f"index_{mode}", "minimax_index", params,
                       partial(compile_minimax_index_aot, **params)))
    for mode, rows in (("decode", decode_rows), ("extend", prefill_rows)):
        params = dict(max_rows=rows, max_batch=decode_rows, mode=mode)
        result.append((f"attention_{mode}", "minimax_attention", params,
                       partial(compile_minimax_attention_aot, **params)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        params = dict(max_rows=rows, max_pages=max_pages, mode=mode, heads=2)
        result.append((f"index_{mode}_h2", "minimax_index", params,
                       partial(compile_minimax_index_aot, **params)))
    for mode, rows in (("decode", decode_rows), ("extend", prefill_rows)):
        params = dict(max_rows=rows, max_batch=decode_rows, mode=mode, query_heads=32, kv_heads=2)
        result.append((f"attention_{mode}_h32", "minimax_attention", params,
                       partial(compile_minimax_attention_aot, **params)))
    if wide_decode_rows > decode_rows:
        r = int(wide_decode_rows)
        for suffix, op, compiler, params in (
            (f"index_decode_m{r}", "minimax_index", compile_minimax_index_aot,
             dict(max_rows=r, max_pages=max_pages, mode="decode")),
            (f"attention_decode_m{r}", "minimax_attention", compile_minimax_attention_aot,
             dict(max_rows=r, max_batch=r, mode="decode")),
            (f"index_decode_h2_m{r}", "minimax_index", compile_minimax_index_aot,
             dict(max_rows=r, max_pages=max_pages, mode="decode", heads=2)),
            (f"attention_decode_h32_m{r}", "minimax_attention", compile_minimax_attention_aot,
             dict(max_rows=r, max_batch=r, mode="decode", query_heads=32, kv_heads=2)),
        ):
            result.append((suffix, op, params, partial(compiler, **params)))
    return result


def minimax_producer_programs(prefill_rows: int):
    from functools import partial
    from b12x.integration.cuteafd.minimax_producer import (
        compile_minimax_norm_rope_aot, compile_minimax_index_producer_aot,
        compile_minimax_oai_split_aot,
    )

    result = []
    for heads in (64, 4):
        result.append((f"norm_rope_h{heads}", "minimax_norm_rope",
                       dict(heads=heads, max_rows=prefill_rows),
                       partial(compile_minimax_norm_rope_aot, heads=heads)))
    result.append(("index_producer", "minimax_index_producer",
                   dict(max_rows=prefill_rows), compile_minimax_index_producer_aot))
    for width in (3072, 12288):
        result.append((f"oai_split_i{width}", "minimax_oai_split",
                       dict(width=width, max_rows=prefill_rows),
                       partial(compile_minimax_oai_split_aot, width=width)))
    for heads in (32, 2):
        result.append((f"norm_rope_h{heads}", "minimax_norm_rope",
                       dict(heads=heads, max_rows=prefill_rows),
                       partial(compile_minimax_norm_rope_aot, heads=heads)))
    result.append(("index_producer_h2", "minimax_index_producer",
                   dict(heads=2, max_rows=prefill_rows),
                   partial(compile_minimax_index_producer_aot, heads=2)))
    for width in (1536, 6144):
        result.append((f"oai_split_i{width}", "minimax_oai_split",
                       dict(width=width, max_rows=prefill_rows),
                       partial(compile_minimax_oai_split_aot, width=width)))
    return result


def minimax_forward_programs(prefill_rows: int):
    from functools import partial
    from b12x.integration.cuteafd.minimax import (
        compile_minimax_norm_aot, compile_minimax_router_scores_aot,
        compile_minimax_kv_pack_aot,
    )
    from b12x.integration.cuteafd.index_cache import compile_index_cache_gather_aot

    result = [(suffix, op, dict(max_rows=prefill_rows), compiler) for suffix, op, compiler in (
        ("residual_norm", "minimax_residual_norm", compile_minimax_norm_aot),
        ("router_scores", "minimax_router_scores", compile_minimax_router_scores_aot),
        ("kv_pack", "minimax_kv_pack", compile_minimax_kv_pack_aot),
        ("index_cache_gather", "index_cache_gather", compile_index_cache_gather_aot),
    )]
    result.append(("kv_pack_h2", "minimax_kv_pack", dict(heads=2, max_rows=prefill_rows),
                   partial(compile_minimax_kv_pack_aot, heads=2)))
    return result


def minimax_wire_programs(prefill_rows: int):
    """The exact NVFP4 expert-input wire quantizer (Spark ``SparkIngress::Nvfp4``): the
    calibrated W4A4 row quantizer of the Spark's ``fp8-minimax-nvfp4a4`` package, run once
    per token on the coordinator with the layer's one shared ``input_global_scale``."""
    from functools import partial
    from b12x.integration.cuteafd.nvfp4_wire import compile_nvfp4_wire_rows_aot

    params = dict(hidden=6144, max_rows=prefill_rows, mode="calibrated", scale_convention="divisor")
    return [("nvfp4_wire_rows", "nvfp4_wire_rows", params, partial(compile_nvfp4_wire_rows_aot, **params))]


def inkling2_attention_programs(decode_rows: int, prefill_rows: int):
    """Inkling biased-sink GQA, for a whole or half head set."""
    import dataclasses
    from functools import partial
    from b12x.integration.cuteafd import INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

    result = []
    for parts in (1, 2):
        g = dataclasses.replace(INKLING2_SMALL, heads=24, kv_heads=4) if parts == 2 else INKLING2_SMALL
        suffix = "_tp2" if parts == 2 else ""
        for kind in ("local", "global"):
            for kv_format in ("bf16", "fp8"):
                for route, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
                    params = dict(kind=kind, route=route, max_rows=rows, kv_format=kv_format)
                    compiler = partial(compile_inkling2_attention_aot, **params)
                    if parts == 2:
                        compiler = partial(compiler, g=g)
                    result.append((f"{kind}_attention_{route}_{kv_format}_v2_m{rows}{suffix}",
                                   "attention", params, compiler))
    if decode_rows < 128:
        for parts in (1, 2):
            g = dataclasses.replace(INKLING2_SMALL, heads=24, kv_heads=4) if parts == 2 else INKLING2_SMALL
            suffix = "_tp2" if parts == 2 else ""
            for kind in ("local", "global"):
                for kv_format in ("bf16", "fp8"):
                    params = dict(kind=kind, route="decode", max_rows=128, kv_format=kv_format)
                    compiler = partial(compile_inkling2_attention_aot, **params)
                    if parts == 2:
                        compiler = partial(compiler, g=g)
                    result.append((f"{kind}_attention_decode_{kv_format}_v2_m128{suffix}",
                                   "attention", params, compiler))
    return result


def inkling2_producer_programs(prefill_rows: int, parts=1):
    """Predeclared producer stems; never widen another family's program group."""
    from functools import partial
    import torch
    from b12x.integration.cuteafd.inkling2_convolution import compile_inkling2_convolution_aot
    from b12x.integration.cuteafd.inkling2_clip import compile_inkling2_clip_aot
    from b12x.integration.cuteafd.inkling2_residual import compile_inkling2_residual_aot
    from b12x.integration.cuteafd.inkling2_router import compile_inkling2_router_aot, compile_inkling2_gate_aot
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_norm_aot, compile_inkling2_kv_pack_aot
    if parts not in (1, 2):
        raise ValueError("Inkling producers require one or two head parts")
    result = []
    q_heads, kv_heads, kv_width, q_width = 48 // parts, 8 // parts, 1024 // parts, 6144 // parts
    def add(stem, op, compiler, **params):
        params = {**params, "max_rows": prefill_rows}
        serial = {key: str(value).removeprefix("torch.") if isinstance(value, torch.dtype) else value
                  for key, value in params.items()}
        result.append((stem, op, serial, partial(compiler, **params)))
    for dtype, suffix in [(torch.bfloat16, "bf16"), (torch.float32, "f32")]:
        conv = [(kv_width, False), (kv_width, True)]
        if parts == 1:
            conv.insert(0, (4608, False))
        for width, dynamic in conv:
            kind = "dynamic" if dynamic else "static"
            add(f"conv_{kind}_h{width}_{suffix}_v2", "convolution", compile_inkling2_convolution_aot,
                width=width, heads=kv_heads if dynamic else 1, dynamic=dynamic, dtype=dtype)
        tp = "_tp2" if parts == 2 else ""
        for local in [True, False]:
            for name, heads, dim, threshold, scaled in [("q", q_heads, 128, 128**.5*2, True),
                    ("k", kv_heads, 128, 128**.5*2, False), ("r", q_heads, 16, 8., True)]:
                if name == "k" and not local:
                    continue
                kind = "local" if local else "global"
                add(f"clip_{kind}_{name}_{suffix}{tp}", "l2_clip", compile_inkling2_clip_aot,
                    heads=heads, dim=dim, threshold=threshold, scaled=scaled, dtype=dtype,
                    log_floor=0 if local else 128000, log_alpha=0. if local else 0.1)
        add(f"gate_h{q_width}_{suffix}", "gate", compile_inkling2_gate_aot, width=q_width, dtype=dtype)
        if parts == 1:
            add(f"situ_h2304_{suffix}", "situ", compile_inkling2_gate_aot, width=2304, situ=True, dtype=dtype)
            add(f"norm_h4608_{suffix}", "rms_norm", compile_inkling2_norm_aot, output_dtype=dtype)
        add(f"norm_v_h{kv_heads}_d128_{suffix}", "rms_norm", compile_inkling2_norm_aot,
            width=128, heads=kv_heads, weighted=False, output_dtype=dtype)
        for kv_format in ("bf16", "fp8"):
            kw = dict(heads=kv_heads) if parts == 2 else {}
            add(f"kv_pack_{kv_format}_{suffix}_v2{tp}", "kv_pack", compile_inkling2_kv_pack_aot,
                input_dtype=dtype, kv_format=kv_format, **kw)
    if parts == 1:
        for queries in [1, 3]:
            for addend in [False, True]:
                add(f"residual_q{queries}_{'add' if addend else 'keep'}", "attn_res",
                    compile_inkling2_residual_aot, queries=queries, addend=addend)
        add("router_e384_k8", "router", compile_inkling2_router_aot, route_scale=8.)
    return result


def inkling2_load_programs():
    """Static-weight load transform; no request capacity or device geometry."""
    import torch
    from functools import partial
    from b12x.integration.cuteafd.inkling2_glue import compile_padded_transpose_aot
    transforms = (("bf16", "bfloat16", 16, 1024, 64),
                  ("bf16", "bfloat16", 4608, 256, 4608),
                  ("f32", "float32", 32, 201088, 32),
                  ("f32", "float32", 32, 100608, 32),
                  ("f32", "float32", 32, 100480, 32))
    return [(f"padded_transpose_{suffix}_r{r}_c{c}_p{p}", "padded_transpose",
             {"dtype": dtype, "rows": r, "cols": c, "padded_cols": p},
             partial(compile_padded_transpose_aot, dtype=getattr(torch, dtype), rows=r, cols=c, padded_cols=p))
            for suffix, dtype, r, c, p in transforms]


def inkling2_input_quant_program(*, live_rows: bool = False):
    """Reuse the native group32 quantizer with no foreign-family amax floor.

    ``live_rows`` builds the zero-waste ``*_live`` twin (#650, ``live_programs.inkling2``):
    the same quantizer plus a trailing ``live_rows_ptr``, as MiMo's expert input quant."""
    import torch
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    from b12x.integration.cuteafd._common import AotProgram, Operand, Scalar
    from b12x.integration.cuteafd._live_rows import with_live_rows
    compiled = compile_mxfp8_rows_quant_aot(size_k=4608, expected_m=80, amax_floor=0., wire_rows=True,
                                            live_rows=live_rows)
    return AotProgram(name="inkling2_expert_input_quant" + ("_live" if live_rows else ""), compiled=compiled,
        operands=with_live_rows((Operand("source_ptr", torch.bfloat16, "[rows,4608]"),
                  Operand("values_ptr", torch.uint32, "[rows,1188]", "out"),
                  Operand("scale_rows_ptr", torch.uint8, "values_ptr+4608", "out", align=1),
                  Operand("scale_mma_ptr", torch.uint8, "unused")), live_rows),
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry=dict(hidden=4608, row_bytes=4752, expected_m=80, amax_floor=0.,
                      exact_row_cap=2**31-1, **({"live_rows": True} if live_rows else {})))


def inkling2_mini_attention_programs(decode_rows: int, prefill_rows: int):
    """Inkling 2 Mini TP1 biased-sink GQA (24 Q / 8 KV heads, group 3, prefill_tokens 21)."""
    from functools import partial
    from b12x.integration.cuteafd import INKLING2_MINI
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

    result = []
    for kind in ("local", "global"):
        for kv_format in ("bf16", "fp8"):
            for route, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
                params = dict(kind=kind, route=route, max_rows=rows, kv_format=kv_format)
                result.append((f"{kind}_attention_{route}_{kv_format}_v2_m{rows}",
                               "attention", params,
                               partial(compile_inkling2_attention_aot, INKLING2_MINI, **params)))
    if decode_rows < 128:
        for kind in ("local", "global"):
            for kv_format in ("bf16", "fp8"):
                params = dict(kind=kind, route="decode", max_rows=128, kv_format=kv_format)
                result.append((f"{kind}_attention_decode_{kv_format}_v2_m128",
                               "attention", params,
                               partial(compile_inkling2_attention_aot, INKLING2_MINI, **params)))
    return result


def inkling2_mini_producer_programs(prefill_rows: int):
    """Inkling 2 Mini TP1 producers, 4-query cross-pass residual, and loop controllers."""
    from functools import partial
    import torch
    from b12x.integration.cuteafd.inkling2_convolution import compile_inkling2_convolution_aot
    from b12x.integration.cuteafd.inkling2_clip import compile_inkling2_clip_aot
    from b12x.integration.cuteafd.inkling2_residual import compile_inkling2_residual_aot
    from b12x.integration.cuteafd.inkling2_loop_controller import (
        compile_inkling2_loop_pair_norm_aot, compile_inkling2_loop_blend_norm_aot,
        compile_inkling2_mini_controller_down_aot, compile_inkling2_mini_controller_up_aot,
    )
    from b12x.integration.cuteafd.inkling2_router import compile_inkling2_router_aot, compile_inkling2_gate_aot
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_norm_aot, compile_inkling2_kv_pack_aot
    from b12x.integration.cuteafd.inkling2_mini_glue import (
        compile_inkling2_mini_fast_norm_aot,
        compile_inkling2_mini_residual_norm_aot,
        compile_inkling2_mini_loop_blend_norm_aot,
        compile_inkling2_mini_residual_pair_norm_aot,
        compile_inkling2_mini_attn_cross_pair_norm_aot,
        compile_inkling2_mini_attn_prep_aot,
        compile_inkling2_mini_post_attn_conv_aot,
        compile_inkling2_mini_post_mlp_conv_residual_aot,
        compile_inkling2_mini_fast_router_aot,
    )
    from b12x.integration.cuteafd.inkling2_mini_projections import (
        compile_inkling2_mini_attn_in_proj_global_aot,
        compile_inkling2_mini_attn_in_proj_local_aot,
    )

    result = []
    def add(stem, op, compiler, **params):
        params = {**params, "max_rows": prefill_rows}
        serial = {key: str(value).removeprefix("torch.") if isinstance(value, torch.dtype) else value
                  for key, value in params.items()}
        result.append((stem, op, serial, partial(compiler, **params)))

    for dtype, suffix in [(torch.bfloat16, "bf16"), (torch.float32, "f32")]:
        for width, dynamic in ((2304, False), (1024, False), (1024, True)):
            kind = "dynamic" if dynamic else "static"
            add(f"conv_{kind}_h{width}_{suffix}_v2", "convolution", compile_inkling2_convolution_aot,
                width=width, heads=8 if dynamic else 1, dynamic=dynamic, dtype=dtype)
        for local in (True, False):
            for name, heads, dim, threshold, scaled in (
                ("q", 24, 128, 128**.5*2, True),
                ("k", 8, 128, 128**.5*2, False),
                ("r", 24, 16, 8., True),
            ):
                if name == "k" and not local:
                    continue
                kind = "local" if local else "global"
                add(f"clip_{kind}_{name}_{suffix}", "l2_clip", compile_inkling2_clip_aot,
                    heads=heads, dim=dim, threshold=threshold, scaled=scaled, dtype=dtype,
                    log_floor=0 if local else 8192, log_alpha=0. if local else 0.1)
        add(f"gate_h3072_{suffix}", "gate", compile_inkling2_gate_aot, width=3072, dtype=dtype)
        add(f"norm_h2304_{suffix}", "rms_norm", compile_inkling2_norm_aot, width=2304, output_dtype=dtype)
        add(f"norm_v_h8_d128_{suffix}", "rms_norm", compile_inkling2_norm_aot,
            width=128, heads=8, weighted=False, output_dtype=dtype)
        for kv_format in ("bf16", "fp8"):
            add(f"kv_pack_{kv_format}_{suffix}_v2", "kv_pack", compile_inkling2_kv_pack_aot,
                heads=8, input_dtype=dtype, kv_format=kv_format)
    for queries, max_candidates in ((1, 5), (3, 5), (4, 2)):
        for addend in (False, True):
            add(f"residual_q{queries}_c{max_candidates}_{'add' if addend else 'keep'}", "attn_res",
                compile_inkling2_residual_aot, hidden=2304, queries=queries,
                max_candidates=max_candidates, addend=addend)
    for slots, bcast in ((1, False), (3, True), (3, False)):
        tag = "_bcast" if bcast else ""
        add(f"loop_pair_norm_s{slots}{tag}", "loop_pair_norm",
            compile_inkling2_loop_pair_norm_aot, hidden=2304, slots=slots, broadcast_dest=bcast)
        add(f"loop_blend_norm_s{slots}{tag}", "loop_blend_norm",
            compile_inkling2_loop_blend_norm_aot, hidden=2304, slots=slots,
            broadcast_dest=bcast, broadcast_weight=bcast)
    add("controller_down", "controller_down", compile_inkling2_mini_controller_down_aot)
    add("controller_up", "controller_up", compile_inkling2_mini_controller_up_aot)
    add("router_e128_k8", "router", compile_inkling2_router_aot, experts=128, topk=8, route_scale=8.)
    # Dedicated Mini fused per-visit glue programs (appended after existing Mini programs).
    add("fast_norm_h2304_bf16", "fast_norm", compile_inkling2_mini_fast_norm_aot, width=2304)
    for queries in (1, 3):
        add(f"residual_norm_q{queries}_c5", "residual_norm",
            compile_inkling2_mini_residual_norm_aot, hidden=2304, queries=queries, max_candidates=5)
    for slots, bcast in ((1, False), (3, True), (3, False)):
        tag = "_bcast" if bcast else ""
        add(f"loop_blend_norm_fast_s{slots}{tag}", "loop_blend_norm_fast",
            compile_inkling2_mini_loop_blend_norm_aot, hidden=2304, slots=slots,
            broadcast_dest=bcast, broadcast_weight=bcast)
    add("residual_pair_norm_s1", "residual_pair_norm",
        compile_inkling2_mini_residual_pair_norm_aot, hidden=2304, max_candidates=5)
    for bcast in (True, False):
        tag = "_bcast" if bcast else ""
        add(f"attn_cross_pair_norm{tag}", "attn_cross_pair_norm",
            compile_inkling2_mini_attn_cross_pair_norm_aot, hidden=2304,
            broadcast_dest=bcast, max_candidates=5)
    add("fast_router_e128_k8", "fast_router",
        compile_inkling2_mini_fast_router_aot, experts=128, topk=8, route_scale=8.)

    def add64(stem, op, compiler, **params):
        params = {**params, "max_rows": 64}
        result.append((stem, op, params, partial(compiler, **params)))

    for local, fp8 in ((True, False), (False, True), (False, False)):
        for replay in (True, False):
            loc_tag = "local" if local else "global"
            fmt_tag = "fp8" if fp8 else "bf16"
            rep_tag = "replay" if replay else "strided"
            add64(f"attn_prep_{loc_tag}_{fmt_tag}_{rep_tag}", "attn_prep",
                  compile_inkling2_mini_attn_prep_aot, local=local, fp8=fp8, replay=replay)
    for starts_block in (True, False):
        for replay in (True, False):
            blk_tag = "start" if starts_block else "cont"
            rep_tag = "replay" if replay else "strided"
            add64(f"post_attn_conv_{blk_tag}_{rep_tag}", "post_attn_conv",
                  compile_inkling2_mini_post_attn_conv_aot, starts_block=starts_block, replay=replay)
    for replay in (True, False):
        rep_tag = "replay" if replay else "strided"
        add64(f"post_mlp_conv_residual_{rep_tag}", "post_mlp_conv_residual",
              compile_inkling2_mini_post_mlp_conv_residual_aot, replay=replay)
    add("attn_in_proj_local", "attn_in_proj_local", compile_inkling2_mini_attn_in_proj_local_aot)
    add("attn_in_proj_global", "attn_in_proj_global", compile_inkling2_mini_attn_in_proj_global_aot)
    return result


def inkling2_mini_draft_programs():
    """Bundled 3-layer recurrent MTP primitives for Inkling 2 Mini (H=2304, taps=4, Q24/K8)."""
    from functools import partial
    from b12x.integration.cuteafd import inkling_drafter as draft
    out = [
        ("dflare_mix_h2304_t4", "dflare_mix", {"max_rows": 4096},
         partial(draft.compile_inkling_dflare_mix_aot, hidden=2304, taps=4)),
        ("mask_init_h2304", "mask_init", {"max_rows": 64},
         partial(draft.compile_inkling_mask_init_aot, hidden=2304)),
        ("head_fold_h2304", "head_fold", {"max_rows": 4096},
         partial(draft.compile_inkling_head_fold_aot, hidden=2304)),
        ("residual_norm_h2304", "residual_norm", {"max_rows": 4096},
         partial(draft.compile_inkling_residual_norm_aot, hidden=2304)),
        ("qk_norm_rope_q24_k8", "qk_norm_rope", {"max_rows": 4096},
         partial(draft.compile_inkling_qk_norm_rope_aot, q_heads=24, kv_heads=8)),
        ("recurrent_gate", "recurrent_gate", {"max_rows": 64}, draft.compile_inkling_recurrent_gate_aot),
        ("logit_finish", "logit_finish", {"max_rows": 448}, draft.compile_inkling_logit_finish_aot),
        ("qk_norm_rope_q0_k8", "qk_norm_rope", {"max_rows": 4096},
         partial(draft.compile_inkling_qk_norm_rope_aot, q_heads=0, kv_heads=8)),
        ("silu_mul_i9216", "silu_mul", {"max_rows": 4096},
         partial(draft.compile_inkling_silu_mul_aot, intermediate=9216)),
        ("bias_add_w768_f32", "bias_add", {"max_rows": 448},
         partial(draft.compile_inkling_bias_add_aot, width=768)),
        ("bias_add_w201024_bf16", "bias_add", {"max_rows": 448},
         partial(draft.compile_inkling_bias_add_aot, width=201024)),
        ("kv_store_k8_fp8", "kv_store", {"max_rows": 4096},
         partial(draft.compile_inkling_kv_store_aot, kv_heads=8, kv_format="fp8")),
        ("kv_store_k8_bf16", "kv_store", {"max_rows": 4096},
         partial(draft.compile_inkling_kv_store_aot, kv_heads=8, kv_format="bf16")),
    ]
    return out


def inkling2_mini_fir_programs():
    from functools import partial
    from b12x.integration.cuteafd.fir_history import compile_fir_history_commit_aot
    from b12x.integration.cuteafd.inkling2_convolution_replay import compile_inkling2_convolution_replay_aot
    from b12x.integration.cuteafd.inkling2_convolution_strided import compile_inkling2_convolution_strided_aot
    out = [("fir_history_commit", "fir_history_commit", {"max_rows": 64}, compile_fir_history_commit_aot)]
    for width, dynamic in ((2304, False), (1024, False), (1024, True)):
        kind = "dynamic" if dynamic else "static"
        params = dict(width=width, heads=width // 128 if dynamic else 1, dynamic=dynamic)
        for suffix, capacity, compile_ in (("replay", 64, compile_inkling2_convolution_replay_aot),
                                          ("strided", 4096, compile_inkling2_convolution_strided_aot)):
            out.append((f"conv_{kind}_h{width}_f32_{suffix}", f"convolution_{suffix}", {"max_rows": capacity},
                        partial(compile_, **params)))
    out.append(("fir_history_commit_m128", "fir_history_commit", {"max_rows": 128},
                partial(compile_fir_history_commit_aot, max_rows=128)))
    for width, dynamic in ((2304, False), (1024, False), (1024, True)):
        kind = "dynamic" if dynamic else "static"
        params = dict(width=width, heads=width // 128 if dynamic else 1, dynamic=dynamic)
        out.append((f"conv_{kind}_h{width}_f32_replay_m128", "convolution_replay", {"max_rows": 128},
                    partial(compile_inkling2_convolution_replay_aot, max_rows=128, **params)))
    return out


def inkling2_mini_input_quant_program(*, live_rows: bool = False):
    """Group-32 MXFP8 wire quantizer for Inkling 2 Mini layers 20-23 (H=2304, row_bytes=2376).

    ``live_rows`` builds the zero-waste ``*_live`` twin (#650, ``live_programs.inkling2_mini``):
    the same quantizer plus a trailing ``live_rows_ptr``, as Inkling 2 Small's."""
    import torch
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    from b12x.integration.cuteafd._common import AotProgram, Operand, Scalar
    from b12x.integration.cuteafd._live_rows import with_live_rows
    compiled = compile_mxfp8_rows_quant_aot(size_k=2304, expected_m=80, amax_floor=0., wire_rows=True,
                                            live_rows=live_rows)
    return AotProgram(name="inkling2_mini_expert_input_quant" + ("_live" if live_rows else ""), compiled=compiled,
        operands=with_live_rows((Operand("source_ptr", torch.bfloat16, "[rows,2304]"),
                  Operand("values_ptr", torch.uint32, "[rows,594]", "out"),
                  Operand("scale_rows_ptr", torch.uint8, "values_ptr+2304", "out", align=1),
                  Operand("scale_mma_ptr", torch.uint8, "unused")), live_rows),
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry=dict(hidden=2304, row_bytes=2376, expected_m=80, amax_floor=0.,
                      exact_row_cap=2**31-1, **({"live_rows": True} if live_rows else {})))


def inkling2_mini_projection_shapes():
    """(K, N, output) shapes for Mini target (f1940f40eb BF16/F32) and bundled 3-layer MTP."""
    bf16 = {
        # Target BF16 dense projections & controller down_proj
        (2304, 3072), (2304, 384), (2304, 1024), (2304, 24), (3072, 2304), (64, 1024), (4608, 64),
        # Bundled 3-layer MTP BF16 projections
        (2304, 9216), (9216, 2304), (2304, 201024), (256, 201024),
        # Standard GQA DFlash2: merged QKV/KV, output, convolution, selector, and MLP.
        (2304, 6144), (2304, 2048), (4096, 2304), (2304, 576), (2304, 256),
        (2304, 13824), (6912, 2304),
    }
    f32 = {
        # Target F32 islands: dynamic conv taps, router, controller [forget; gain], plus fallback F32
        (2304, 32), (2304, 128), (64, 4608),
        (2304, 3072), (2304, 384), (2304, 1024), (2304, 24), (3072, 2304), (64, 1024),
        # Bundled MTP Markov head F32 projections
        (5120, 768), (256, 201024),
    }
    return bf16, f32


def validate_table_residency(stem: str, geometry: dict, *, diagnostic: bool = False) -> None:
    # Fused top-k has fixed CTA-group spin barriers. The native table has no
    # loaded-kernel occupancy gate/fallback; even a new decode bucket must not
    # silently introduce this route into serving.
    if geometry.get("route") == "paged_fused" and not diagnostic:
        raise ValueError(f"{stem}: co-resident paged_fused program requires a live-kernel "
                         "residency gate and grid-agnostic fallback before entering the serving table")


def program_minimum_sms(stem: str, geometry: dict) -> int:
    minimum = geometry.get("minimum_sms", 0)
    if type(minimum) is not int or minimum < 0:
        raise ValueError(f"{stem}: invalid minimum_sms residency contract")
    if geometry.get("route") == "paged_fused" and "minimum_sms" not in geometry:
        raise ValueError(f"{stem}: paged_fused diagnostic is missing its minimum_sms residency contract")
    return minimum


def programs(g, decode_rows: int, prefill_rows: int, max_context: int):
    """(stem suffix, op, params, compile thunk) for every exported program."""
    from b12x.integration.cuteafd import dsv4_compressor as comp
    from b12x.integration.cuteafd import dsv4_ffn as ffn
    from b12x.integration.cuteafd import weights
    from b12x.integration.cuteafd import dsv4_indexer as idx
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import dsv4_producer as prod
    from b12x.integration.cuteafd import dsv4_sparse_mla as mla
    from b12x.integration.cuteafd import dsv4_wo as wo

    # Index cache: one row per four tokens, 64 rows per page.
    index_pages = -(-max_context // 4 // PAGE_ROWS)
    # C128 layers attend every completed compressed entry.
    c128_width = -(-max_context // 128 // 64) * 64
    out = [
        ("mhc_pre", "mhc_pre", {}, lambda: mhc.compile_dsv4_mhc_pre_aot(g)),
        ("mhc_post", "mhc_post", {}, lambda: mhc.compile_dsv4_mhc_post_aot(g)),
        ("mhc_head", "mhc_head", {}, lambda: mhc.compile_dsv4_mhc_head_aot(g)),
        ("router_scores", "router_scores", {}, lambda: ffn.compile_dsv4_router_scores_aot(g)),
        ("expert_input_quant", "expert_input_quant", {},
         lambda: ffn.compile_dsv4_expert_input_quant_aot(g)),
        # Load-time weight preparation (the rest of every weight is raw bytes).
        ("block_fp8_scale_prep", "block_fp8_scale_prep", {},
         lambda: weights.compile_dsv4_block_fp8_scale_prep_aot()),
        ("i64_to_i32", "i64_to_i32", {}, lambda: weights.compile_dsv4_i64_to_i32_aot()),
    ]
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        # Prefill mHC mixes run on TF32 tensor cores (split FP32 fn) from 384 rows, as GLM 5.3
        # Flash's; decode keeps the capacity's prepared route.
        mhc_route = {} if mode == "decode" else {"route": "tf32"}
        out += [
            (f"mhc_post_pre_m{rows}", "mhc_post_pre", {"max_rows": rows, **mhc_route},
             lambda r=rows, rt=mhc_route: mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=r, **rt)),
            (f"producer_m{rows}", "producer", {"max_rows": rows},
             lambda r=rows: prod.compile_dsv4_producer_aot(g, max_rows=r)),
            (f"index_producer_m{rows}", "index_producer", {"max_rows": rows},
             lambda r=rows: prod.compile_dsv4_index_producer_aot(g, max_rows=r)),
            (f"wo_m{rows}", "wo", {"max_rows": rows},
             lambda r=rows: wo.compile_dsv4_wo_projection_aot(g, max_rows=r)),
            (f"shared_ffn_m{rows}", "shared_ffn", {"max_rows": rows},
             lambda r=rows: ffn.compile_dsv4_shared_ffn_aot(g, max_rows=r)),
        ]
    for ratio in (4, 128):
        for mode in ("decode", "prefill", "continuation"):
            fn = getattr(comp, f"compile_dsv4_compressor_{mode}_aot")
            out.append((f"compressor_{mode}_c{ratio}", f"compressor_{mode}", {"ratio": ratio},
                        lambda fn=fn, ratio=ratio: fn(g, ratio=ratio)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        out.append((f"index_topk_{mode}_m{rows}", "index_topk",
                    {"mode": mode, "max_rows": rows, "max_pages": index_pages},
                    lambda mode=mode, rows=rows: _guarded_dsa_topk_compile(
                        idx.compile_dsv4_index_topk_aot, g, stem=f"index_topk_{mode}_m{rows}",
                        max_rows=rows, max_pages=index_pages, mode=mode)))
    attention = (("win", 0, 64), ("c4", g.index_topk, 64), ("c128", c128_width, 2))
    for route, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        for kind, width, page_rows in attention:
            out.append((f"sparse_mla_{route}_{kind}_m{rows}", "sparse_mla",
                        {"route": route, "max_rows": rows, "indexed_width": width,
                         "indexed_page_rows": page_rows},
                        lambda route=route, rows=rows, width=width, page_rows=page_rows, sm_count=None:
                            mla.compile_dsv4_sparse_mla_aot(
                                g, route=route, max_rows=rows, indexed_width=width,
                                indexed_page_rows=page_rows, sm_count=sm_count)))
    return out


def head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int):
    """One GPU's share of a two-GPU DeepSeek V4 head split (``g`` the half geometry: half the
    heads and output-projection groups, half the shared expert's intermediate): the producer
    (the replicated q_a / kv projection, its heads' queries), sparse MLA, wo (a partial over
    its groups) and the shared expert (a partial); mHC, the compressors, the indexer, router
    and expert input stay the whole model's programs."""
    keep = ("producer_m", "wo_m", "shared_ffn_m", "sparse_mla_")
    return [item for item in programs(g, decode_rows, prefill_rows, max_context) if item[0].startswith(keep)]


def dsv4_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int):
    """DeepSeek V4 m128 decode/verify programs preserving m64's numerical route across 1..=128."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import dsv4_ffn as ffn
    from b12x.integration.cuteafd import dsv4_indexer as idx
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import dsv4_producer as prod
    from b12x.integration.cuteafd import dsv4_wo as wo
    from live_programs import _shared

    r = int(wide_rows)
    if r != _shared.WIDE_DECODE_ROWS:
        raise ValueError(f"DeepSeek V4 wide decode expects {_shared.WIDE_DECODE_ROWS} rows, got {r}")
    index_pages = -(-max_context // 4 // PAGE_ROWS)
    c128_width = -(-max_context // 128 // 64) * 64
    out = [
        (f"router_scores_m{r}", "router_scores", {"max_rows": r, "skinny_max_rows": r},
         lambda: _shared.compile_router_scores_m128(g, name="dsv4_router_scores")),
        (f"mhc_post_pre_m{r}", "mhc_post_pre", {"max_rows": r, "route": "decode"},
         lambda: mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=r, route="decode")),
        (f"producer_m{r}", "producer", {"max_rows": r},
         lambda: prod.compile_dsv4_producer_aot(g, max_rows=r)),
        (f"index_producer_m{r}", "index_producer", {"max_rows": r},
         lambda: prod.compile_dsv4_index_producer_aot(g, max_rows=r)),
        (f"wo_m{r}", "wo", {"max_rows": r},
         lambda: wo.compile_dsv4_wo_projection_aot(g, max_rows=r)),
        (f"shared_ffn_m{r}", "shared_ffn", {"max_rows": r},
         lambda: ffn.compile_dsv4_shared_ffn_aot(g, max_rows=r)),
    ]
    for ratio in (4, 128):
        for mode in ("decode", "continuation"):
            out.append((f"compressor_{mode}_c{ratio}_m{r}", f"compressor_{mode}",
                        {"ratio": ratio, "max_rows": r},
                        lambda mode=mode, ratio=ratio: _shared.compile_dsv4_compressor_m128(
                            g, ratio=ratio, mode=mode)))
    out.append((f"index_topk_decode_m{r}", "index_topk",
                {"mode": "decode", "max_rows": r, "max_pages": index_pages},
                lambda: _guarded_dsa_topk_compile(
                    idx.compile_dsv4_index_topk_aot, g, stem=f"index_topk_decode_m{r}",
                    max_rows=r, max_pages=index_pages, mode="decode")))
    for kind, width, page_rows in (("win", 0, 64), ("c4", g.index_topk, 64), ("c128", c128_width, 2)):
        out.append((f"sparse_mla_decode_{kind}_m{r}", "sparse_mla",
                    {"route": "decode", "max_rows": r, "plan_capacity_rows": 64,
                     "indexed_width": width, "indexed_page_rows": page_rows},
                    lambda width=width, page_rows=page_rows, sm_count=None:
                        _shared.compile_dsv4_sparse_mla_decode_m128(
                            g, indexed_width=width, indexed_page_rows=page_rows, sm_count=sm_count)))
    return out


def dsv4_head_split_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int):
    """One GPU's share of DeepSeek V4 two-GPU m128 head-split decode programs."""
    keep = ("producer_m", "wo_m", "shared_ffn_m", "sparse_mla_")
    return [item for item in dsv4_wide_decode_programs(g, decode_rows, wide_rows, max_context)
            if item[0].startswith(keep)]


def glm_stage_geometry(g, split: bool):
    return dataclasses.replace(g, name="glm53_tp2", heads=g.heads // 2,
                               dense_inter=g.dense_inter // 2, moe_inter=g.moe_inter // 2) if split else g


def glm_stage_programs(g, decode_rows: int, prefill_rows: int, kv_caches=("fp8",)):
    """Dormant primitive boundaries; the official fused GLM table stays unchanged.
    ``kv_caches``: the record writer (``rank_pack``) again per K2 record, last."""
    from functools import partial
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot

    out = []
    for rows in (decode_rows, prefill_rows):
        mode = "decode" if rows == decode_rows else "prefill"
        for stage in ("rank_pack", "query_rope", "index_post", "absorb", "values"):
            modes = (None, mode) if stage in ("absorb", "values") else (None,)
            for weights in modes:
                params = dict(stage=stage, max_rows=rows, fp8_only=weights)
                suffix = "_bf16" if weights is None and stage in ("absorb", "values") else ""
                out.append((f"{stage}{suffix}_m{rows}", "attention_stage", params,
                            partial(compile_glm_attention_stage_aot, g, **params)))
        if g.heads == 32:
            for stage in ("query_rope", "absorb"):
                modes = (mode, None) if stage == "absorb" else (None,)
                for weights in modes:
                    params = dict(stage=stage, max_rows=rows, query_row=2 * g.heads * g.latent_dim)
                    if stage == "absorb":
                        params["fp8_only"] = weights
                    suffix = "_bf16" if stage == "absorb" and weights is None else ""
                    out.append((f"{stage}{suffix}_context_m{rows}", "attention_stage", params,
                                partial(compile_glm_attention_stage_aot, g, **params)))
    # The calibrated K6 gate/up projections stay separate through their BF16
    # egress. Reuse the existing format-neutral GLM SwiGLU boundary.
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot
    for inter in sorted({g.dense_inter, g.moe_inter}):
        params = dict(inter=inter)
        out.append((f"swiglu_i{inter}", "swiglu_split", params,
                    partial(compile_swiglu_split_aot, **params)))
    return out + mla_kv_variants([item for item in out if item[2].get("stage") == "rank_pack"], kv_caches, rope=True)


def glm_stage_wide_decode_programs(g, decode_rows: int, wide_rows: int, kv_caches=("fp8",)):
    """Additive m128 decode stages for GLM 5.3 native/trellis cores."""
    if wide_rows <= decode_rows:
        return []
    from functools import partial
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot

    r = int(wide_rows)
    out = []
    for stage in ("rank_pack", "query_rope", "index_post", "absorb", "values"):
        modes = (None, "decode") if stage in ("absorb", "values") else (None,)
        for weights in modes:
            params = dict(stage=stage, max_rows=r, fp8_only=weights)
            suffix = "_bf16" if weights is None and stage in ("absorb", "values") else ""
            out.append((f"{stage}{suffix}_m{r}", "attention_stage", params,
                        partial(compile_glm_attention_stage_aot, g, **params)))
    if g.heads == 32:
        for stage in ("query_rope", "absorb"):
            modes = ("decode", None) if stage == "absorb" else (None,)
            for weights in modes:
                params = dict(stage=stage, max_rows=r, query_row=2 * g.heads * g.latent_dim)
                if stage == "absorb":
                    params["fp8_only"] = weights
                suffix = "_bf16" if stage == "absorb" and weights is None else ""
                out.append((f"{stage}{suffix}_context_m{r}", "attention_stage", params,
                            partial(compile_glm_attention_stage_aot, g, **params)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    return out + mla_kv_variants([item for item in out if item[2].get("stage") == "rank_pack"], non_bms, rope=True)


def glmf_stage_programs(g, decode_rows: int, prefill_rows: int, kv_caches=("fp8",)):
    """Native trellis projection boundaries using the original Flash primitives.
    ``kv_caches``: the NoPE record writer (``rank_norm``) again per K2 record, last."""
    from functools import partial
    from b12x.integration.cuteafd.glmf_split import (
        compile_glmf_kda_core_aot, compile_glmf_stage_aot,
        compile_glmf_projected_kda_aot, compile_glmf_fp8_stage_aot,
        compile_glmf_projected_index_c_aot, compile_glmf_projected_index_keys_aot,
        compile_glmf_fp8_linear_aot)
    out = []
    # Wide decode still selects the narrow stage for batches of at most 64 rows.
    decode_caps = {decode_rows} | ({64} if decode_rows == 128 else set())
    for rows in sorted(decode_caps | {prefill_rows}):
        params = dict(max_rows=rows, decode=rows in decode_caps)
        out.append((f"kda_core_m{rows}", "kda_core", params,
                    partial(compile_glmf_kda_core_aot, g, **params)))
        for stage in ("rank_norm", "absorb", "values"):
            params = dict(stage=stage, max_rows=rows)
            out.append((f"{stage}_m{rows}", "attention_stage", params,
                        partial(compile_glmf_stage_aot, g, **params)))
        for inter in sorted({g.dense_inter, g.moe_inter}):
            params = dict(stage="swiglu", max_rows=rows, inter=inter)
            out.append((f"swiglu_i{inter}_m{rows}", "swiglu_split", params,
                        partial(compile_glmf_stage_aot, g, **params)))
    # Append native-weight seams without moving or changing the existing entries.
    for rows in sorted(decode_caps | {prefill_rows}):
        params = dict(max_rows=rows, decode=rows in decode_caps)
        out.append((f"kda_projected_m{rows}", "kda_core", params,
                    partial(compile_glmf_projected_kda_aot, g, **params)))
        for stage in ("absorb", "values"):
            params = dict(stage=stage, max_rows=rows,
                          mode="decode" if rows in decode_caps else "prefill")
            out.append((f"{stage}_fp8_m{rows}", "attention_stage", params,
                        partial(compile_glmf_fp8_stage_aot, g, **params)))
    for rows in sorted(decode_caps | {prefill_rows}):
        params = dict(max_rows=rows, verify_rows=rows if rows in decode_caps else 64)
        out.append((f"index_projected_c_m{rows}", "index_producer", params,
                    partial(compile_glmf_projected_index_c_aot, g, **params)))
    for rows in sorted(decode_caps | {prefill_rows}):
        params = dict(max_rows=rows)
        out.append((f"index_projected_keys_m{rows}", "index_producer", params,
                    partial(compile_glmf_projected_index_keys_aot, g, **params)))
    # Append standalone seams; never reorder the existing fused exports.
    for rows in sorted(decode_caps | {prefill_rows}):
        shapes = {(g.hidden, g.dense_inter), (g.dense_inter, g.hidden),
                  (g.hidden, g.moe_inter), (g.moe_inter, g.hidden),
                  (g.q_lora_rank, g.heads*g.qk_nope_dim), (g.heads*g.v_head_dim, g.hidden),
                  (g.hidden, g.kda_width), (g.kda_width, g.hidden),
                  (g.hidden, g.q_lora_rank), (g.hidden, g.kv_lora_rank)}
        for k, n in sorted(shapes):
            if rows == 128 and rows in decode_caps:
                from live_programs import _shared
                params = dict(input_features=k, output_features=n, max_rows=rows, decode=True,
                              decode_gemv_rows=128)
                out.append((f"fp8_linear_k{k}_n{n}_m{rows}", "attention_projection", params,
                            partial(_shared.compile_glmf_fp8_linear_m128,
                                    input_features=k, output_features=n)))
            else:
                params = dict(input_features=k, output_features=n, max_rows=rows, decode=rows in decode_caps)
                out.append((f"fp8_linear_k{k}_n{n}_m{rows}", "attention_projection", params,
                            partial(compile_glmf_fp8_linear_aot, **params)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide m128 BMS programs.
    rank_norm_items = [item for item in out if item[2].get("stage") == "rank_norm"]
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    bms = [kv for kv in kv_caches if kv in MLA_BMS_KV_CACHES]
    return (out
            + mla_kv_variants(rank_norm_items, non_bms, rope=False)
            + mla_kv_variants([item for item in rank_norm_items if item[2].get("max_rows") != 128], bms, rope=False))


def glmf_stage_worklist(name, geometry, whole_geometry, decode_rows, prefill_rows, whole_requested,
                        kv_caches=("fp8",)):
    """The rank-normalization writer has no head-dependent operands.

    Retain one capacity-specific writer (and its K2 record copies) under the whole
    geometry's name, even for a TP2-only export; the other stages still have
    rank-local geometry.
    """
    entries = glmf_stage_programs(geometry, decode_rows, prefill_rows, kv_caches)
    if name == "glmf_stage":
        work = [(name, *item) for item in entries]
    else:
        work = [(name, *item) for item in entries if not item[0].startswith("rank_norm_")]
        if whole_requested:
            return work
        work += [("glmf_stage", *item) for item in glmf_stage_programs(
            whole_geometry, decode_rows, prefill_rows, kv_caches) if item[0].startswith("rank_norm_")]
    return work


def glm_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """GLM 5.x programs, same (stem suffix, op, params, thunk) shape as ``programs``."""
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import glm_sparse_mla as mla

    # Index and latent caches: one row per token, 64 rows per page.
    index_pages = -(-max_context // PAGE_ROWS)
    out = [
        ("norm", "norm", {}, lambda: ffn.compile_glm_norm_aot(g)),
        ("norm_head_split", "norm", {"head_split": True}, lambda: ffn.compile_glm_norm_aot(g, head_split=True)),
        ("router_scores", "router_scores", {}, lambda: ffn.compile_glm_router_scores_aot(g)),
        ("expert_input_quant", "expert_input_quant", {}, lambda: ffn.compile_glm_expert_input_quant_aot(g)),
    ]
    # The checkpoint's FP8 weights (E4M3 + FP32 128x128 scales; kv_b per head with per-row
    # x 64-K scales) are the only copies: decode programs run the GEMV up to 16 rows and
    # W8A16 GEMMs above, prefill programs W8A8 (``fp8_rows`` nonzero) or W8A16.
    for rows in (decode_rows, prefill_rows):
        w8 = "decode" if rows == decode_rows else "prefill"
        out += [
            (f"producer_m{rows}", "producer", {"max_rows": rows, "fp8_only": w8},
             lambda r=rows, m=w8: attn.compile_glm_producer_aot(g, max_rows=r, fp8_only=m)),
            (f"index_producer_m{rows}", "index_producer", {"max_rows": rows, "fp8_only": w8},
             lambda r=rows, m=w8: attn.compile_glm_index_producer_aot(g, max_rows=r, fp8_only=m)),
            (f"o_m{rows}", "o", {"max_rows": rows, "fp8_only": w8},
             lambda r=rows, m=w8: attn.compile_glm_o_aot(g, max_rows=r, fp8_only=m)),
        ]
        for inter in (g.moe_inter, g.dense_inter):
            out.append((f"ffn_i{inter}_m{rows}", "ffn", {"max_rows": rows, "inter": inter, "fp8_only": w8},
                        lambda r=rows, i=inter, m=w8: ffn.compile_glm_ffn_aot(g, inter=i, max_rows=r, fp8_only=m)))
    # A checkpoint's BF16 attention, indexer and shared experts (nvidia/GLM-5.3-NVFP4) as-is: the
    # BF16 programs (skinny GEMV for few decode rows, BF16 tensor-core GEMMs above).
    for rows in (decode_rows, prefill_rows):
        out += [
            (f"producer_bf16_m{rows}", "producer", {"max_rows": rows, "weights": "bf16"},
             lambda r=rows: attn.compile_glm_producer_aot(g, max_rows=r)),
            (f"index_producer_bf16_m{rows}", "index_producer", {"max_rows": rows, "weights": "bf16"},
             lambda r=rows: attn.compile_glm_index_producer_aot(g, max_rows=r)),
            (f"o_bf16_m{rows}", "o", {"max_rows": rows, "weights": "bf16"},
             lambda r=rows: attn.compile_glm_o_aot(g, max_rows=r)),
        ]
        for inter in dict.fromkeys((g.moe_inter, g.dense_inter)):
            out.append((f"ffn_i{inter}_bf16_m{rows}", "ffn",
                        {"max_rows": rows, "inter": inter, "weights": "bf16"},
                        lambda r=rows, i=inter: ffn.compile_glm_ffn_aot(g, inter=i, max_rows=r)))
    # ModelOpt declares static W8A8 for these dense MLPs at every row count.
    for rows in (decode_rows, prefill_rows):
        out.append((f"ffn_i{g.dense_inter}_pt_m{rows}", "ffn",
                    {"max_rows": rows, "inter": g.dense_inter, "fp8_only": "prefill", "tensor_scales": True},
                    lambda r=rows: ffn.compile_glm_ffn_aot(g, inter=g.dense_inter, max_rows=r, fp8_only="prefill",
                                                        tensor_scales=True)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        out.append((f"index_topk_{mode}_m{rows}", "index_topk",
                    {"mode": mode, "max_rows": rows, "max_pages": index_pages},
                    lambda mode=mode, rows=rows: _guarded_dsa_topk_compile(
                        idx.compile_glm_index_topk_aot, g, stem=f"index_topk_{mode}_m{rows}",
                        max_rows=rows, max_pages=index_pages, mode=mode)))
        out.append((f"sparse_mla_{mode}_m{rows}", "sparse_mla", {"route": mode, "max_rows": rows},
                    lambda mode=mode, rows=rows, sm_count=None: mla.compile_glm_sparse_mla_aot(
                        g, route=mode, max_rows=rows, sm_count=sm_count)))
    # Per K2 record (``kv_caches``), last: both producers write the record, sparse MLA reads it.
    compilers = {"producer": attn.compile_glm_producer_aot, "sparse_mla": mla.compile_glm_sparse_mla_aot}
    return out + mla_kv_variants([
        (stem, op, params, functools.partial(compilers[op], g, **{k: v for k, v in params.items() if k != "weights"}))
        for stem, op, params, _ in out if op in compilers], kv_caches, rope=True) + mla_bms_seal_programs(
        "glm", kv_caches, rope=True)


def glm_head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """One GPU's share of a two-GPU GLM 5.x head split (``g`` the half geometry: half the
    heads, half the dense and shared-expert intermediates): the MLA producer (the replicated
    latent record, its heads' queries), sparse MLA, W_UV + o_proj (a partial over its heads)
    and the dense / shared-expert MLPs (partials over their intermediate slices); the indexer,
    norms, router and expert input stay the whole model's programs."""
    keep = ("producer_m", "producer_bf16_m", "producer_kv", "producer_bf16_kv", "o_m", "o_bf16_m", "ffn_i", "sparse_mla_")
    return [item for item in glm_programs(g, decode_rows, prefill_rows, max_context, kv_caches)
            if item[0].startswith(keep)]


def glm_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """GLM 5.3 m128 decode/verify programs preserving m64's numerical route across 1..=128."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import glm_sparse_mla as mla
    from live_programs import _shared

    r = int(wide_rows)
    if r != _shared.WIDE_DECODE_ROWS:
        raise ValueError(f"GLM wide decode expects {_shared.WIDE_DECODE_ROWS} rows, got {r}")
    index_pages = -(-max_context // PAGE_ROWS)
    out = [
        (f"router_scores_m{r}", "router_scores", {"max_rows": r, "skinny_max_rows": r},
         lambda: _shared.compile_router_scores_m128(g, name="glm_router_scores")),
        (f"producer_m{r}", "producer", {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r},
         lambda: _shared.compile_glm_w8_m128("producer", g)),
        (f"index_producer_m{r}", "index_producer", {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r},
         lambda: _shared.compile_glm_w8_m128("index_producer", g)),
        (f"o_m{r}", "o", {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r},
         lambda: _shared.compile_glm_w8_m128("o", g)),
    ]
    for inter in (g.moe_inter, g.dense_inter):
        out.append((f"ffn_i{inter}_m{r}", "ffn",
                    {"max_rows": r, "inter": inter, "fp8_only": "decode", "decode_gemv_rows": r},
                    lambda i=inter: _shared.compile_glm_ffn_w8_m128(g, inter=i)))
    out += [
        (f"producer_bf16_m{r}", "producer", {"max_rows": r, "weights": "bf16"},
         lambda: attn.compile_glm_producer_aot(g, max_rows=r)),
        (f"index_producer_bf16_m{r}", "index_producer", {"max_rows": r, "weights": "bf16"},
         lambda: attn.compile_glm_index_producer_aot(g, max_rows=r)),
        (f"o_bf16_m{r}", "o", {"max_rows": r, "weights": "bf16"},
         lambda: attn.compile_glm_o_aot(g, max_rows=r)),
    ]
    for inter in dict.fromkeys((g.moe_inter, g.dense_inter)):
        out.append((f"ffn_i{inter}_bf16_m{r}", "ffn", {"max_rows": r, "inter": inter, "weights": "bf16"},
                    lambda i=inter: ffn.compile_glm_ffn_aot(g, inter=i, max_rows=r)))
    out += [
        (f"ffn_i{g.dense_inter}_pt_m{r}", "ffn",
         {"max_rows": r, "inter": g.dense_inter, "fp8_only": "prefill", "tensor_scales": True},
         lambda: ffn.compile_glm_ffn_aot(g, inter=g.dense_inter, max_rows=r, fp8_only="prefill",
                                         tensor_scales=True)),
        (f"index_topk_decode_m{r}", "index_topk", {"mode": "decode", "max_rows": r, "max_pages": index_pages},
         lambda: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot, g, stem=f"index_topk_decode_m{r}",
             max_rows=r, max_pages=index_pages, mode="decode")),
        (f"sparse_mla_decode_m{r}", "sparse_mla",
         {"route": "decode", "max_rows": r, "plan_capacity_rows": 64},
         lambda sm_count=None: mla.compile_glm_sparse_mla_aot(
             g, route="decode", max_rows=r, plan_capacity_rows=64, sm_count=sm_count)),
    ]
    kv_entries = []
    for stem, op, params, _ in out:
        if op == "producer":
            if params.get("fp8_only") == "decode":
                kv_entries.append((stem, op, params, functools.partial(_shared.compile_glm_w8_m128, "producer", g)))
            else:
                kv_entries.append((stem, op, params, functools.partial(attn.compile_glm_producer_aot, g, max_rows=r)))
        elif op == "sparse_mla":
            kv_entries.append((stem, op, params, functools.partial(
                mla.compile_glm_sparse_mla_aot, g, route="decode", max_rows=r, plan_capacity_rows=64)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    return out + mla_kv_variants(kv_entries, [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES], rope=True)


def glm_head_split_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """One GPU's share of a two-GPU GLM 5.3 m128 head-split decode table."""
    keep = ("producer_m", "producer_bf16_m", "producer_kv", "producer_bf16_kv", "o_m", "o_bf16_m", "ffn_i", "sparse_mla_")
    return [item for item in glm_wide_decode_programs(g, decode_rows, wide_rows, max_context, kv_caches)
            if item[0].startswith(keep)]


def mimo_programs(g, decode_rows: int, prefill_rows: int, max_context: int, *, p3c_k3_kv=False, family="mimo"):
    """MiMo V2 programs, same (stem suffix, op, params, thunk) shape as ``programs``.
    Full-attention producers and attention retain BF16 and int8 ``_kvint8``.
    SWA additionally exports E4M3 ``_kvfp8`` with direct compact reads. QKV and
    the dense FFN take only the checkpoint's E4M3 weights (per-row x 128-K FP32
    scales): decode rows up to ``fp8_rows`` on the GEMVs, W8A16 above; prefill W8A8
    (``fp8_rows`` nonzero) or W8A16. ``o_w8`` takes one E4M3 output weight for
    every row count, with no BF16 operand; its prefill activation precision is
    selected by ``fp8_rows``. ``o`` retains the older ABI for BF16 consumers.
    ``head_fp8`` takes the E4M3 head for up to 16 rows per launch. Thunks are
    ``functools.partial`` objects, so ``live_programs.mimo`` twins an entry by
    adding ``live_rows=True`` to the exact call. ``family`` is the program prefix
    (``mimop``, ``mimop2``, ...) the BMS seals are compiled under."""
    from b12x.integration.cuteafd import mimo_attention as attn
    from b12x.integration.cuteafd import mimo_ffn as ffn
    partial = functools.partial

    out = [
        ("norm", "norm", {}, partial(ffn.compile_mimo_norm_aot, g)),
        ("norm_head_split", "norm", {"head_split": True}, partial(ffn.compile_mimo_norm_aot, g, head_split=True)),
        ("router_scores", "router_scores", {}, partial(ffn.compile_mimo_router_scores_aot, g)),
        ("expert_input_quant", "expert_input_quant", {}, partial(ffn.compile_mimo_expert_input_quant_aot, g)),
        ("head_fp8", "head_fp8", {}, partial(attn.compile_mimo_head_fp8_aot, g)),
    ]
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        f8 = mode == "decode"
        out += [
            (f"o_m{rows}", "o", {"max_rows": rows, "fp8": f8},
             partial(attn.compile_mimo_o_aot, g, max_rows=rows, fp8=f8)),
            (f"o_w8_m{rows}", "o", {"max_rows": rows, "fp8_only": mode},
             partial(attn.compile_mimo_o_aot, g, max_rows=rows, fp8_only=mode)),
            (f"ffn_m{rows}", "ffn", {"max_rows": rows, "inter": g.dense_inter, "fp8_only": mode},
             partial(ffn.compile_mimo_ffn_aot, g, max_rows=rows, fp8_only=mode)),
        ]
        # Compact SWA reads codes directly and commits the record bytes unchanged.
        for kind in ("full", "swa"):
            out.append((f"{kind}_qkv_projection_m{rows}", "qkv_projection",
                        {"kind": kind, "max_rows": rows, "fp8_only": mode},
                        partial(attn.compile_mimo_qkv_projection_aot, g, kind=kind, max_rows=rows, fp8_only=mode)))
            formats = (("bf16", ""), ("int8", "_kvint8"))
            if kind == "swa":
                formats += (("fp8", "_kvfp8"),)
            for kv, tag in formats:
                out += [
                    (f"{kind}_attention{tag}_{mode}_m{rows}", "attention",
                     {"kind": kind, "route": mode, "max_rows": rows, "kv": kv},
                     partial(attn.compile_mimo_attention_aot, g, kind=kind, route=mode, max_rows=rows, kv=kv)),
                ]
    for kind in ("full", "swa"):
        formats = (("bf16", ""), ("int8", "_kvint8"))
        if kind == "swa":
            formats += (("fp8", "_kvfp8"),)
        for kv, tag in formats:
            out.append((f"{kind}_qkv_post{tag}", "qkv_post",
                        {"kind": kind, "max_rows": prefill_rows, "kv": kv},
                        partial(attn.compile_mimo_qkv_post_aot, g, kind=kind, max_rows=prefill_rows, kv=kv)))
    if p3c_k3_kv:
        out += mimo_k3_kv_programs(g, decode_rows, prefill_rows) + mimo_bms_kv_programs(g, decode_rows, prefill_rows, family)
    return out


# Opt-in BMS page values of MiMo's full attention (`GQA_KV_CACHE=i4m`, `i8:i4m`).
MIMO_BMS_KV_FORMATS = ("i4m", "i8:i4m")
# Private opt-in V-only rotated BMS page value of MiMo's full attention (#493 Wave 2: `i8:i4mr`
# only; `i4mr` is permanently unsupported on MiMo because `k_dim=192` is not divisible by 128).
MIMO_RHT128_KV_FORMATS = ("i8:i4mr",)


def _supports_mimo_rht128(a) -> bool:
    """Return True when the SparkInfer pin exposes S2 MiMo V-only RHT_128 `i8:i4mr` compilers.

    Pre-S2 pins and stub fixtures without the S2 RHT classes return False; a partial pin
    exposing only a subset or missing `live_rows` fails loudly.
    """
    ns = vars(a)
    markers = ("_QkvPostBmsRhtV", "_FullAttentionDecodeRhtV", "_FullAttentionPrefillRhtV")
    present = [m in ns for m in markers]
    if not any(present):
        return False
    if not all(present):
        raise AttributeError("MiMo RHT_128 pin has incomplete V-only i8:i4mr compiler support")
    for fn_name in ("compile_mimo_qkv_post_aot", "compile_mimo_attention_aot"):
        fn = ns.get(fn_name)
        if not callable(fn) or "live_rows" not in inspect.signature(fn).parameters:
            raise AttributeError(f"mimo_attention.{fn_name} lacks S2 live_rows=False ABI")
    return True


def mimo_bms_kv_programs(g, decode_rows, prefill_rows, family):
    """Opt-in BMS full-attention pages (RFC #402, #493 Wave 2): per unrotated value (`i4m`,
    `i8:i4m`), the record writer and both readers under the value's tag, then the staging seal
    and the launch-row seal of the geometry ``family`` (``{family}_bms_seal{tag}``,
    ``{family}_bms_seal_from{tag}``), exactly the names the daemon binds (``mimo_v2/bms.rs``
    ``program_names``). On S2 RHT-capable pins, also exports V-only rotated `i8:i4mr` exact-row
    writer and decode/prefill readers (+3 programs per family, +18 total across all 6 MiMo
    geometries, reusing the base `i8:i4m` sealer cubins with zero duplicate sealers and zero
    `*_live` twins; `i4mr` stays permanently unexported). Sliding rings never take BMS. A pin
    without the MiMo BMS kernels exports none of them; on a pin that has them a missing seal is
    an export error."""
    from b12x.integration.cuteafd import mimo_attention as a
    if not hasattr(a, "mimo_bms_seal_programs"):
        return []
    seals = a.mimo_bms_seal_programs(g, prefix=family)
    out = []
    for kv in MIMO_BMS_KV_FORMATS:
        tag = "_kv_" + kv.replace(":", "_")
        out.append((f"full_qkv_post{tag}", "qkv_post", {"kind": "full", "max_rows": prefill_rows, "kv": kv},
                    functools.partial(a.compile_mimo_qkv_post_aot, g, kind="full", max_rows=prefill_rows, kv=kv)))
        for route, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
            out.append((f"full_attention{tag}_{route}_m{rows}", "attention",
                        {"kind": "full", "route": route, "max_rows": rows, "kv": kv},
                        functools.partial(a.compile_mimo_attention_aot, g, kind="full", route=route,
                                          max_rows=rows, kv=kv)))
        for stem in ("bms_seal", "bms_seal_from"):
            out.append((stem + tag, stem, {"kind": "full", "kv": kv}, seals[f"{family}_{stem}{tag}"]))
    if _supports_mimo_rht128(a):
        bms_decode_rows = min(decode_rows, 64)
        for kv in MIMO_RHT128_KV_FORMATS:
            tag = "_kv_" + kv.replace(":", "_")
            out.append((f"full_qkv_post{tag}", "qkv_post", {"kind": "full", "max_rows": prefill_rows, "kv": kv},
                        functools.partial(a.compile_mimo_qkv_post_aot, g, kind="full", max_rows=prefill_rows,
                                          kv=kv, live_rows=False)))
            for route, rows in (("decode", bms_decode_rows), ("prefill", prefill_rows)):
                out.append((f"full_attention{tag}_{route}_m{rows}", "attention",
                            {"kind": "full", "route": route, "max_rows": rows, "kv": kv},
                            functools.partial(a.compile_mimo_attention_aot, g, kind="full", route=route,
                                              max_rows=rows, kv=kv, live_rows=False)))
    return out


def mimo_k3_kv_programs(g, decode_rows, prefill_rows):
    """K3 cache variants and full FP8; legacy signed int8 and FP8 SWA stay unchanged."""
    from b12x.integration.cuteafd import mimo_attention as a
    formats = {
        "full": (("fp8", "_kvfp8"), ("i8", "_kv_i8"), ("i8:i4", "_kv_i8_i4"), ("i4", "_kv_i4")),
        "swa": (("i8", "_kv_i8"),),
    }
    out = []
    for kind, choices in formats.items():
        for kv, tag in choices:
            out.append((f"{kind}_qkv_post{tag}", "qkv_post",
                        {"kind": kind, "max_rows": prefill_rows, "kv": kv},
                        functools.partial(a.compile_mimo_qkv_post_aot, g, kind=kind, max_rows=prefill_rows, kv=kv)))
            for route, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
                out.append((f"{kind}_attention{tag}_{route}_m{rows}", "attention",
                            {"kind": kind, "route": route, "max_rows": rows, "kv": kv},
                            functools.partial(a.compile_mimo_attention_aot, g, kind=kind, route=route,
                                              max_rows=rows, kv=kv)))
    return out


def mimo_head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int, *, p3c_k3_kv=False,
                             family="mimo2"):
    """One GPU's share of a two-GPU head split (``g`` the half geometry: half the query and
    KV heads, half the dense intermediate): the qkv producers, attention, o_proj (a partial
    over its heads), dense FFN (a partial over its intermediate) and the BMS seals of its
    pages; norms, router, expert input and the LM head stay the whole model's programs."""
    keep = ("o_m", "o_w8_m", "ffn_m", "full_qkv_", "swa_qkv_", "full_attention_", "swa_attention_", "bms_seal")
    return [item for item in mimo_programs(g, decode_rows, prefill_rows, max_context, p3c_k3_kv=p3c_k3_kv, family=family)
            if item[0].startswith(keep)]


def compile_glmf_head_block_fp8(g, vocab=154880):
    """Block-128 FP8 head: skinny GEMV through 16 rows, exact-BF16 W8A16 above."""
    global cute, cuda, Int32
    import torch
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from cutlass import Int32
    from b12x.integration.cuteafd._fp8_weights import MmaFp8Gemv, TmaFp8Gemm, fp8_gemv_tuning, fp8_gemv_shipped_warps
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    warps, groups = fp8_gemv_tuning(vocab, g.hidden,
        warps=fp8_gemv_shipped_warps(vocab, g.hidden, warps=4))

    class Head:
        def __init__(self):
            self.gemv = MmaFp8Gemv(vocab, g.hidden, max_rows=16, warps=warps,
                groups=groups, out_dtype=cutlass.Float32)
            self.gemm = TmaFp8Gemm(vocab, g.hidden, scales="block", out_dtype=cutlass.Float32)

        @cute.jit
        def __call__(self, x: cute.Pointer, w_fp8: cute.Pointer, scale: cute.Pointer,
                     logits: cute.Pointer, rows: Int32, stream: cuda.CUstream):
            if rows <= Int32(16):
                self.gemv(x, w_fp8, scale, logits, rows, stream)
            else:
                self.gemm(x, w_fp8, scale, logits, rows, stream)

    launch = Head()
    return compile_program(launch, name="glmf_head_block_fp8", operands=(
        Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
        Operand("w_fp8", torch.uint8, f"[{vocab},{g.hidden}]"),
        Operand("scale", torch.float32, f"[{vocab//128},{g.hidden//128}]", align=4),
        Operand("logits", torch.float32, f"[rows,{vocab}]", "out")),
        scalars=(Scalar("rows"),), key=(vocab, launch.gemv.key(), launch.gemm.key()),
        geometry=dict(hidden=g.hidden, vocab=vocab, max_rows=4096, scale_block=128, gemv_rows=16))


def glmf_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """GLM 5.3 Flash programs, same (stem suffix, op, params, thunk) shape as ``programs``.
    mHC is the DeepSeek V4 program set at this model's width and epsilons. ``kv_caches``:
    the MLA record writers and readers again per K2 record, last."""
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import glm_sparse_mla as mla
    from b12x.integration.cuteafd import glmf

    mg = glmf.mhc_geometry(g)
    # Pool index cache: 64 pools (256 tokens) per page.
    pool_pages = -(-max_context // (g.index_kpool * PAGE_ROWS))
    out = [
        ("mhc_pre", "mhc_pre", {}, lambda: mhc.compile_dsv4_mhc_pre_aot(mg)),
        ("mhc_post", "mhc_post", {}, lambda: mhc.compile_dsv4_mhc_post_aot(mg)),
        ("head", "head", {}, lambda: glmf.compile_glmf_head_aot(g)),
        ("head_fp8", "head_fp8", {}, lambda: glmf.compile_glmf_head_fp8_aot(g)),
        ("head_block_fp8", "head_fp8", {}, lambda: compile_glmf_head_block_fp8(g)),
        ("add", "add", {}, lambda: glmf.compile_glmf_add_aot(g)),
        ("router_scores", "router_scores", {}, lambda: glmf.compile_glmf_router_scores_aot(g)),
        ("expert_input_quant", "expert_input_quant", {}, lambda: glmf.compile_glmf_expert_input_quant_aot(g)),
        ("index_expand", "index_expand", {}, lambda: glmf.compile_glmf_index_expand_aot(g)),
        ("kda_commit", "kda_commit", {}, lambda: glmf.compile_glmf_kda_commit_aot(g)),
        # The compact index cache (--index-cache compact): the commit that also rebuilds the
        # sequences' index tails, and below the producers without per-token keys.
        ("kda_commit_c", "kda_commit", {"index_cache": "compact"}, lambda: glmf.compile_glmf_kda_commit_c_aot(g)),
    ]
    # MLA, dense and shared-expert projections take only E4M3 weights with 128x128 scales
    # (the official FP8 release's): decode rows up to ``fp8_rows`` on the GEMV, W8A16
    # above; prefill W8A8 when ``fp8_rows`` is nonzero, else W8A16. KDA projections (BF16
    # in the release) run ``kda_m*`` over BF16 (the FP8 operands of those programs are the
    # retired dual-copy ABI), or ``kda_w8_m*`` over E4M3 only (per-row x 128-K scales,
    # K-block major, quantized at load): decode rows up to ``fp8_rows`` on the GEMV, W8A16
    # above; prefill W8A8 on ``fp8_rows`` bits (1 in-projection, 2 o_proj), else W8A16.
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        f8 = True if mode == "decode" else "prefill"
        kda_decode = {"seq_ctas": 8, "decode_tiles": True} if mode == "decode" else {}
        # Prefill mHC mixes run on TF32 tensor cores (split FP32 fn) from 384 rows.
        route = None if mode == "decode" else "tf32"
        mhc_groups = ({"wide_partials_per_cta": 25, "wide_min_rows": 64}
                      if mode == "decode" and mhc.mhc_post_pre_route(rows) == "decode" else {})
        out += [
            (f"index_producer_m{rows}", "index_producer", {"max_rows": rows},
             lambda r=rows: glmf.compile_glmf_index_producer_aot(g, max_rows=r)),
            (f"index_producer_c_m{rows}", "index_producer", {"max_rows": rows, "index_cache": "compact"},
             lambda r=rows: glmf.compile_glmf_index_producer_c_aot(g, max_rows=r)),
            (f"index_topk_{mode}_m{rows}", "index_topk", {"mode": mode, "max_rows": rows, "max_pages": pool_pages},
             lambda m=mode, r=rows: _guarded_dsa_topk_compile(
                 glmf.compile_glmf_index_topk_aot, g, stem=f"index_topk_{m}_m{r}",
                 max_rows=r, max_pages=pool_pages, mode=m)),
            (f"mhc_post_pre_m{rows}", "mhc_post_pre", {"max_rows": rows, "route": route, **mhc_groups},
             lambda r=rows, rt=route, groups=mhc_groups: mhc.compile_dsv4_mhc_post_pre_aot(
                 mg, max_rows=r, route=rt, **groups)),
            (f"kda_m{rows}", "kda", {"max_rows": rows, "fp8": f8, **kda_decode},
             lambda r=rows, f=f8, kd=kda_decode: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8=f, **kd)),
            (f"kda_w8_m{rows}", "kda", {"max_rows": rows, "fp8_only": mode},
             lambda r=rows, m=mode: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only=m)),
            (f"mla_producer_m{rows}", "mla_producer", {"max_rows": rows, "fp8_only": mode},
             lambda r=rows, m=mode: glmf.compile_glmf_mla_producer_aot(g, max_rows=r, fp8_only=m)),
            (f"o_m{rows}", "o", {"max_rows": rows, "fp8_only": mode},
             lambda r=rows, m=mode: glmf.compile_glmf_o_aot(g, max_rows=r, fp8_only=m)),
            (f"sparse_mla_{mode}_m{rows}", "sparse_mla", {"route": mode, "max_rows": rows},
             lambda m=mode, r=rows, sm_count=None: mla.compile_glm_sparse_mla_aot(g, route=m, max_rows=r,
                                      name="glmf_sparse_mla", fp32_partials=m == "decode",
                                      sm_count=sm_count)),
        ]
        for inter in (g.moe_inter, g.dense_inter):
            out.append((f"ffn_i{inter}_m{rows}", "ffn", {"max_rows": rows, "inter": inter, "fp8_only": mode},
                        lambda r=rows, i=inter, m=mode: glmf.compile_glmf_ffn_aot(g, inter=i, max_rows=r,
                                                                                  fp8_only=m)))
    # BF16 KDA recurrent state (serve --kda-state bf16): the BF16-projection KDA programs and the
    # replay commit over a BF16 state, computed in FP32 and rounded after every decode, verify and
    # commit row and where each chunked-prefill window stores it (``s16t``: after every 16-row
    # tile). Decode shares the FP32-state programs' scheduling; prefill keeps its original route.
    for rows, f8, tag, rounding in ((decode_rows, True, "s16", "window"), (prefill_rows, "prefill", "s16", "window"),
                                    (prefill_rows, "prefill", "s16t", "tile")):
        kda_decode = {"seq_ctas": 8, "decode_tiles": True} if f8 is True else {}
        out.append((f"kda_{tag}_m{rows}", "kda",
                    {"max_rows": rows, "fp8": f8, "state_dtype": "bfloat16", "state_rounding": rounding, **kda_decode},
                    lambda r=rows, f=f8, sr=rounding, kd=kda_decode: glmf.compile_glmf_kda_aot(
                        g, max_rows=r, fp8=f, state_dtype="bfloat16", state_rounding=sr, **kd)))
    for rows, mode, tag, rounding in ((decode_rows, "decode", "s16", "window"),
                                      (prefill_rows, "prefill", "s16", "window"),
                                      (prefill_rows, "prefill", "s16t", "tile")):
        params = {"max_rows": rows, "fp8_only": mode, "state_dtype": "bfloat16",
                  "state_rounding": rounding}
        out.append((f"kda_w8_{tag}_m{rows}", "kda", params,
                    lambda kw=params: glmf.compile_glmf_kda_aot(g, **kw)))
    out.append(("kda_commit_s16", "kda_commit", {"state_dtype": "bfloat16"},
                lambda: glmf.compile_glmf_kda_commit_aot(g, state_dtype="bfloat16")))
    # Both: the compact index cache's commit (state and index tails in one launch) over a BF16 state.
    out.append(("kda_commit_c_s16", "kda_commit", {"index_cache": "compact", "state_dtype": "bfloat16"},
                lambda: glmf.compile_glmf_kda_commit_c_aot(g, state_dtype="bfloat16")))
    return out + glmf_kv_variants(g, out, kv_caches) + mla_bms_seal_programs("glmf", kv_caches, rope=False)


def glmf_kv_variants(g, entries, kv_caches):
    """GLM 5.3 Flash's MLA producers (record writers) and sparse MLA (readers) of ``entries``
    per K2 NoPE record of ``kv_caches``."""
    from b12x.integration.cuteafd import glm_sparse_mla as mla
    from b12x.integration.cuteafd import glmf

    def compiler(op, params):
        if op == "mla_producer":
            if params.get("max_rows") == 128 and params.get("fp8_only") == "decode":
                from live_programs import _shared
                return functools.partial(_shared.compile_glmf_mla_producer_w8_m128, g)
            return functools.partial(glmf.compile_glmf_mla_producer_aot, g, **params)
        route = params["route"]
        return functools.partial(mla.compile_glm_sparse_mla_aot, g, route=route, max_rows=params["max_rows"],
                                 name="glmf_sparse_mla", fp32_partials=route == "decode",
                                 **({"plan_capacity_rows": params["plan_capacity_rows"]}
                                    if "plan_capacity_rows" in params else {}))
    return mla_kv_variants([(stem, op, params, compiler(op, params)) for stem, op, params, _ in entries
                            if op in ("mla_producer", "sparse_mla")], kv_caches, rope=False)


def glmf_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """GLM 5.3 Flash decode and verify steps of ``decode_rows`` < rows <= ``wide_rows`` (serve
    ``--decode-rows``): every decode program a step launches again at ``wide_rows`` rows, as new
    stems ``*_m{wide_rows}``, and the replay commits over records of that many rows
    (``kda_commit*_m{wide_rows}``). The KDA programs keep the decode structures at that capacity
    (the token-sequential recurrence, which records every verify row) and the mHC mix its decode
    route. None when ``wide_rows`` does not exceed ``decode_rows``. Steps of up to ``decode_rows``
    rows keep the ``glmf_programs`` above, whose stems and objects this list leaves alone (the
    exporter compiles it after every other program). ``kv_caches`` as ``glmf_programs``."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import glm_sparse_mla as mla
    from b12x.integration.cuteafd import glmf
    from live_programs import _shared

    mg = glmf.mhc_geometry(g)
    pool_pages = -(-max_context // (g.index_kpool * PAGE_ROWS))
    r = int(wide_rows)
    w8_128 = r == _shared.WIDE_DECODE_ROWS
    w8_meta = {"decode_gemv_rows": r} if w8_128 else {}
    out = [
        (f"index_producer_m{r}", "index_producer", {"max_rows": r},
         lambda: glmf.compile_glmf_index_producer_aot(g, max_rows=r)),
        (f"index_producer_c_m{r}", "index_producer", {"max_rows": r, "index_cache": "compact", "replay_rows": r},
         lambda: glmf.compile_glmf_index_producer_c_aot(g, max_rows=r, verify_rows=r)),
        (f"index_topk_decode_m{r}", "index_topk", {"mode": "decode", "max_rows": r, "max_pages": pool_pages},
         lambda: _guarded_dsa_topk_compile(
             glmf.compile_glmf_index_topk_aot, g, stem=f"index_topk_decode_m{r}",
             max_rows=r, max_pages=pool_pages, mode="decode")),
        (f"mhc_post_pre_m{r}", "mhc_post_pre", {"max_rows": r, "route": "decode",
                                              "wide_partials_per_cta": 25, "wide_min_rows": 64},
         lambda: mhc.compile_dsv4_mhc_post_pre_aot(mg, max_rows=r, route="decode",
                                                wide_partials_per_cta=25, wide_min_rows=64)),
        (f"kda_m{r}", "kda", {"max_rows": r, "fp8": True, "seq_ctas": 8, "decode_tiles": True},
         lambda: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8=True, seq_ctas=8, decode_tiles=True)),
        (f"kda_w8_m{r}", "kda", {"max_rows": r, "fp8_only": "decode", **w8_meta},
         (lambda: _shared.compile_glmf_kda_w8_m128(g)) if w8_128
         else (lambda: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode"))),
        (f"kda_s16_m{r}", "kda", {"max_rows": r, "fp8": True, "state_dtype": "bfloat16", "state_rounding": "window",
                                 "seq_ctas": 8, "decode_tiles": True},
         lambda: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8=True, state_dtype="bfloat16", state_rounding="window",
                                         seq_ctas=8, decode_tiles=True)),
        (f"kda_w8_s16_m{r}", "kda", {"max_rows": r, "fp8_only": "decode", "state_dtype": "bfloat16",
                                     "state_rounding": "window", **w8_meta},
         (lambda: _shared.compile_glmf_kda_w8_m128(g, state_dtype="bfloat16", state_rounding="window")) if w8_128
         else (lambda: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode", state_dtype="bfloat16",
                                                 state_rounding="window"))),
        (f"mla_producer_m{r}", "mla_producer", {"max_rows": r, "fp8_only": "decode", **w8_meta},
         (lambda: _shared.compile_glmf_mla_producer_w8_m128(g)) if w8_128
         else (lambda: glmf.compile_glmf_mla_producer_aot(g, max_rows=r, fp8_only="decode"))),
        (f"o_m{r}", "o", {"max_rows": r, "fp8_only": "decode", **w8_meta},
         (lambda: _shared.compile_glmf_o_w8_m128(g)) if w8_128
         else (lambda: glmf.compile_glmf_o_aot(g, max_rows=r, fp8_only="decode"))),
        # Wide execution preserves the m64 numerical domain and selected recipe.
        (f"sparse_mla_decode_m{r}", "sparse_mla", {"route": "decode", "max_rows": r, "plan_capacity_rows": 64},
         lambda sm_count=None: mla.compile_glm_sparse_mla_aot(g, route="decode", max_rows=r, name="glmf_sparse_mla",
                                                fp32_partials=True, plan_capacity_rows=64, sm_count=sm_count)),
    ]
    for inter in (g.moe_inter, g.dense_inter):
        out.append((f"ffn_i{inter}_m{r}", "ffn", {"max_rows": r, "inter": inter, "fp8_only": "decode", **w8_meta},
                    (lambda i=inter: _shared.compile_glmf_ffn_w8_m128(g, inter=i)) if w8_128
                    else (lambda i=inter: glmf.compile_glmf_ffn_aot(g, inter=i, max_rows=r, fp8_only="decode"))))
    # The commits read the speculative step's records: r rows per layer (glmf_kda_commit's 64).
    for stem, params, state in (("kda_commit", {}, "float32"), ("kda_commit_s16", {"state_dtype": "bfloat16"}, "bfloat16")):
        out.append((f"{stem}_m{r}", "kda_commit", {**params, "replay_rows": r},
                    lambda s=state: glmf.compile_glmf_kda_commit_aot(g, state_dtype=s, replay_rows=r)))
    for stem, params, state in (("kda_commit_c", {}, "float32"),
                                ("kda_commit_c_s16", {"state_dtype": "bfloat16"}, "bfloat16")):
        out.append((f"{stem}_m{r}", "kda_commit", {"index_cache": "compact", **params, "replay_rows": r},
                    lambda s=state: glmf.compile_glmf_kda_commit_c_aot(g, state_dtype=s, replay_rows=r)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    return out + glmf_kv_variants(g, out, [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES])


def glmf2_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """One GPU's share of a two-GPU GLM 5.3 Flash m128 head-split decode table (``glmf2_*_m128``)."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import glmf
    from live_programs import _shared

    keep = ("kda_m", "kda_w8_m", "kda_commit", "mla_producer_m", "mla_producer_kv", "o_m", "sparse_mla_", "ffn_i")
    r = int(wide_rows)
    w8_128 = r == _shared.WIDE_DECODE_ROWS
    w8_meta = {"decode_gemv_rows": r} if w8_128 else {}
    programs = [
        item for item in glmf_wide_decode_programs(g, decode_rows, wide_rows, max_context, kv_caches)
        if item[0].startswith(keep) and not item[0].startswith("kda_commit_c") and "_s16" not in item[0]
    ]
    programs.append((f"kda_w8_norm_m{r}", "kda",
                     {"max_rows": r, "fp8_only": "decode", "output_kind": "norm", **w8_meta},
                     (lambda: _shared.compile_glmf_kda_w8_m128(g, output_kind="norm")) if w8_128
                     else (lambda: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode", output_kind="norm"))))
    programs.append((f"kda_output_rows_m{r}", "kda_output_rows",
                     {"max_rows": r, "fp8_only": "decode", **w8_meta},
                     (lambda: _shared.compile_glmf_kda_output_rows_m128(g)) if w8_128
                     else (lambda: glmf.compile_glmf_kda_output_rows_aot(g, max_rows=r, fp8_only="decode"))))
    programs.append((f"kda_w8_f32_m{r}", "kda",
                     {"max_rows": r, "fp8_only": "decode", "output_dtype": "float32", **w8_meta},
                     (lambda: _shared.compile_glmf_kda_w8_m128(g, output_dtype="float32")) if w8_128
                     else (lambda: glmf.compile_glmf_kda_aot(
                         g, max_rows=r, fp8_only="decode", output_dtype="float32"))))
    return programs


def glmf_head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """One GPU's share of a two-GPU GLM 5.3 Flash head split (``g`` the half geometry: half the
    MLA and KDA heads, half the dense and shared-expert intermediates): KDA (its heads'
    in-projection rows, conv, recurrence and state, a partial o_proj) and its verify-by-replay
    commit, the MLA producer (the replicated latent record, its heads' queries), sparse MLA,
    W_UV + o_proj (a partial over its heads) and the dense / shared-expert MLPs (partials over
    their intermediate slices); mHC, the DSA indexer, router, expert input and head stay the
    whole model's programs."""
    keep = ("kda_m", "kda_w8_m", "kda_commit", "mla_producer_m", "mla_producer_kv", "o_m", "sparse_mla_", "ffn_i")
    from b12x.integration.cuteafd import glmf

    # The head split keeps the per-token index keys and an FP32 KDA state (no compact index cache
    # or BF16-state ``_s16`` programs on two GPUs yet).
    programs = [item for item in glmf_programs(g, decode_rows, prefill_rows, max_context, kv_caches)
                if item[0].startswith(keep) and not item[0].startswith("kda_commit_c") and "_s16" not in item[0]]
    programs.append(("add_fp32", "add_fp32", {}, lambda: glmf.compile_glmf_add_fp32_aot(g)))
    programs.append(("join_heads", "join", {"half_width": g.kda_width},
                     lambda: glmf.compile_glmf_join_aot(g.kda_width)))
    programs.append(("join_rows", "join_rows", {"width": g.hidden},
                     lambda: glmf.compile_glmf_join_rows_aot(g.hidden)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        programs.append((f"kda_w8_norm_m{rows}", "kda", {"max_rows": rows, "fp8_only": mode, "output_kind": "norm"},
                         lambda r=rows, m=mode: glmf.compile_glmf_kda_aot(
                             g, max_rows=r, fp8_only=m, output_kind="norm")))
        programs.append((f"kda_output_rows_m{rows}", "kda_output_rows", {"max_rows": rows, "fp8_only": mode},
                         lambda r=rows, m=mode: glmf.compile_glmf_kda_output_rows_aot(
                             g, max_rows=r, fp8_only=m)))
        for suffix, dtype in (("f32", "float32"),):
            programs.append((f"kda_w8_{suffix}_m{rows}", "kda", {"max_rows": rows, "fp8_only": mode, "output_dtype": dtype},
                             lambda r=rows, m=mode, d=dtype: glmf.compile_glmf_kda_aot(
                                 g, max_rows=r, fp8_only=m, output_dtype=d)))
    for suffix, dtype in (("", "bfloat16"), ("_f32", "float32")):
        programs.append((f"kda_w8{suffix}_expanded_m{prefill_rows}", "kda",
                         {"max_rows": prefill_rows, "fp8_only": "prefill", "output_dtype": dtype, "prefill_expanded": True},
                         lambda d=dtype: glmf.compile_glmf_kda_aot(
                             g, max_rows=prefill_rows, fp8_only="prefill", output_dtype=d, prefill_expanded=True)))
    programs.extend([
        (f"kda_w8_norm_expanded_m{prefill_rows}", "kda", {"max_rows": prefill_rows, "output_kind": "norm", "prefill_expanded": True},
         lambda: glmf.compile_glmf_kda_aot(g, max_rows=prefill_rows, fp8_only="prefill", output_kind="norm", prefill_expanded=True)),
        (f"kda_output_rows_expanded_m{prefill_rows}", "kda_output_rows", {"max_rows": prefill_rows, "prefill_expanded": True},
         lambda: glmf.compile_glmf_kda_output_rows_aot(g, max_rows=prefill_rows, fp8_only="prefill", prefill_expanded=True)),
    ])
    # Channel is an explicit conversion contract, not inferred from K-major layout.
    for stem, op, params, _ in tuple(programs):
        if not params.get("prefill_expanded") or params.get("output_dtype") == "float32":
            continue
        channel = dict(params, scale_granularity="channel")
        compiler = glmf.compile_glmf_kda_output_rows_aot if op == "kda_output_rows" else glmf.compile_glmf_kda_aot
        programs.append((stem.replace("_expanded_", "_expanded_channel_"), op, channel,
                         lambda c=compiler, kw=channel: c(g, fp8_only="prefill", **kw)
                         if "fp8_only" not in kw else c(g, **kw)))
    return programs


def ml4_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """Mistral Large 4: the shared GLM primitives at its geometry (RoPE layers on
    the 656-byte GLM 5.3 contract, NoPE layers on the 528-byte GLM 5.3 Flash
    one) plus the per-head query scale, the indexer's LayerNorm and the NoPE
    index epilogue. The dense core is the shared K6 trellis (dense_trellis_k6
    with the ml4 shapes); the FFN activation is the format-neutral SwiGLU."""
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import mistral_large4 as ml4
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot

    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    rope_g = ml4.rope_attention(g)
    index_pages = -(-max_context // PAGE_ROWS)
    kw = g.index_head_dim + g.index_heads
    out = [
        ("norm", "norm", {}, lambda: ffn.compile_glm_norm_aot(rope_g)),
        # The indexer's [wk | weights_proj] over h, BF16 as shipped (modules_to_not_convert).
        ("index_kw", "bf16_projection", {"width": g.hidden, "outputs": kw},
         lambda: compile_bf16_projection_aot(width=g.hidden, outputs=kw)),
        ("router_scores", "router_scores", {}, lambda: ffn.compile_glm_router_scores_aot(rope_g)),
        ("expert_input_quant", "expert_input_quant", {}, lambda: ffn.compile_glm_expert_input_quant_aot(rope_g)),
    ]
    # Whole and two-GPU (intermediate-split) widths of the dense layer and shared expert.
    for inter in sorted({g.dense_inter, g.moe_inter, g.dense_inter // 2, g.moe_inter // 2}):
        out.append((f"swiglu_i{inter}", "swiglu_split", {"inter": inter},
                    lambda i=inter: compile_swiglu_split_aot(inter=i)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        for rope in (True, False):
            tag = "" if rope else "_nope"
            out += [
                (f"query_scale{tag}_m{rows}", "query_scale", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r)),
                (f"rank_pack{tag}_m{rows}", "rank_pack", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_rank_pack_aot(g, rope=rope, max_rows=r)),
                (f"absorb{tag}_m{rows}", "absorb", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r)),
                (f"index_post{tag}_m{rows}", "index_post", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_index_post_aot(g, rope=rope, max_rows=r)),
                (f"sparse_mla{tag}_{mode}_m{rows}", "sparse_mla", {"rope": rope, "route": mode, "max_rows": rows},
                 # Decode exports one card plan per SM count (the exporter passes sm_count).
                 functools.partial(ml4.compile_sparse_mla_aot, g, rope=rope, route=mode, max_rows=rows)),
            ]
        out += [
            (f"values_m{rows}", "values", {"max_rows": rows},
             lambda r=rows: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r)),
            (f"index_query_scale_m{rows}", "query_scale", {"rope": False, "heads": g.index_heads, "max_rows": rows},
             lambda r=rows: ml4.compile_query_scale_aot(g, rope=False, max_rows=r, heads=g.index_heads,
                                                        head_dim=g.index_head_dim)),
            # The indexer query over a checkpoint keeping its FP8 block-128 wq_b as shipped.
            (f"index_q_m{rows}", "index_q", {"mode": mode, "max_rows": rows, "fp8_weights": "only"},
             lambda mode=mode, r=rows: ml4.compile_index_q_fp8_aot(g, mode=mode, max_rows=r)),
            (f"index_layer_norm_m{rows}", "layer_norm", {"width": g.hidden, "max_rows": rows},
             lambda r=rows: ml4.compile_layer_norm_aot(width=g.hidden, max_rows=r, eps=g.index_norm_eps)),
            (f"index_topk_{mode}_m{rows}", "index_topk", {"mode": mode, "max_rows": rows, "max_pages": index_pages},
             lambda mode=mode, rows=rows: _guarded_dsa_topk_compile(
                 idx.compile_glm_index_topk_aot, rope_g, stem=f"index_topk_{mode}_m{rows}",
                 max_rows=rows, max_pages=index_pages, mode=mode)),
        ]
    # The bundled mtp_dspark drafter on the shared MLA block-draft path (64-row chunks),
    # whole (64 heads, ml4_draft_*) and two-GPU head-split (32 heads/rank, ml4_draft2_*).
    for prefix, draft in (("draft", ml4.ML4_DRAFT), ("draft2", ml4.ML4_DRAFT_TP2)):
        if prefix == "draft":
            # Restore chunking must not change the context FC's reduction order.
            out.append(("draft_context_fc", "bf16_projection", {"width": 5 * g.hidden, "outputs": g.hidden, "max_rows": 2048},
                        lambda: compile_bf16_projection_aot(width=5 * g.hidden, outputs=g.hidden)))
        out += [
            (f"{prefix}_producer_m64", "mla_draft_producer", {"max_rows": 64, "kv_cache": draft.kv_cache},
             lambda d=draft: ml4.compile_draft_producer_aot(d, max_rows=64)),
            (f"{prefix}_attention_m64", "mla_draft_attention",
             {"max_rows": 64, "window_size": draft.window_size, "max_context": max_context, "kv_cache": draft.kv_cache},
             lambda d=draft: ml4.compile_draft_attention_aot(d, max_rows=64, max_context=max_context)),
            (f"{prefix}_output_m64", "mla_draft_output", {"max_rows": 64},
             lambda d=draft: ml4.compile_draft_output_aot(d, max_rows=64)),
        ]
    # Per K2 record (``kv_caches``), last: the rank pack writes each record contract and
    # sparse MLA reads it; the drafter's windowed rings take only bf16 / i8 (their geometry
    # carries the record, so it is built at compile time).
    variants = []
    for rope in (True, False):
        variants += mla_kv_variants([
            (stem, op, params, thunk if op == "sparse_mla" else functools.partial(ml4.compile_rank_pack_aot, g, **params))
            for stem, op, params, thunk in out if op in ("rank_pack", "sparse_mla") and params["rope"] == rope],
            kv_caches, rope)
    listed = {stem: (op, params) for stem, op, params, _ in out}
    windowed = [kv for kv in kv_caches if kv in WINDOWED_DRAFT_KV_CACHES]
    for prefix, draft in (("draft", ml4.ML4_DRAFT), ("draft2", ml4.ML4_DRAFT_TP2)):
        variants += mla_kv_variants([
            (stem, *listed[stem], functools.partial(compile_ml4_draft, compile_, draft, max_rows=64, **kw))
            for stem, compile_, kw in ((f"{prefix}_producer_m64", ml4.compile_draft_producer_aot, {}),
                                       (f"{prefix}_attention_m64", ml4.compile_draft_attention_aot,
                                        {"max_context": max_context}))], windowed, rope=True)
    return out + variants + mla_bms_seal_programs("ml4", kv_caches, rope=True, nope=True)


def compile_ml4_draft(compile_, draft, *, kv_cache: str, **kwargs):
    """An ML4 drafter program (``draft``'s heads) over a K2 record: its geometry carries the record."""
    from b12x.integration.cuteafd.mistral_large4 import Ml4DraftGeometry
    return compile_(Ml4DraftGeometry(heads=draft.heads, kv_cache=kv_cache), **kwargs)


def ml4_head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """One GPU's share of Mistral Large 4's two-GPU head split (``ml42``, ``g`` = ML4_TP2: 32
    heads): its heads' query scale, absorb and W_UV, and sparse MLA over a whole history
    (context prefill's staging), on RoPE (656-byte) and NoPE (528-byte) layers. The
    ``_context`` producer stages write a share's heads into the combined two-GPU query
    (token rows 2 x 32 x latent apart). The latent record, indexer, norms, router and
    SwiGLU stay ``ml4_*`` (one per model); the K6 TP2 shapes are dense_trellis_k6's."""
    from b12x.integration.cuteafd import mistral_large4 as ml4

    out = []
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        for rope in (True, False):
            tag = "" if rope else "_nope"
            combined = 2 * g.heads * (g.kv_lora_rank + (g.qk_rope_dim if rope else 0))
            out += [
                (f"query_scale{tag}_m{rows}", "query_scale", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r)),
                (f"absorb{tag}_m{rows}", "absorb", {"rope": rope, "max_rows": rows},
                 lambda r=rows, rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r)),
                (f"absorb{tag}_context_m{rows}", "absorb", {"rope": rope, "max_rows": rows, "query_row": combined},
                 lambda r=rows, rope=rope, c=combined: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope,
                                                                            max_rows=r, query_row=c)),
                (f"sparse_mla{tag}_{mode}_m{rows}", "sparse_mla", {"rope": rope, "route": mode, "max_rows": rows},
                 functools.partial(ml4.compile_sparse_mla_aot, g, rope=rope, route=mode, max_rows=rows)),
            ]
            if rope:
                # NoPE layers write no RoPE tail: their query scale has no output to place.
                out.append((f"query_scale_context_m{rows}", "query_scale",
                            {"rope": True, "max_rows": rows, "query_row": combined},
                            lambda r=rows, c=combined: ml4.compile_query_scale_aot(g, rope=True, max_rows=r,
                                                                                    query_row=c)))
        out.append((f"values_m{rows}", "values", {"max_rows": rows},
                    lambda r=rows: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r)))
    # Per K2 record (``kv_caches``), last: sparse MLA reads each record contract.
    variants = []
    for rope in (True, False):
        variants += mla_kv_variants([item for item in out if item[1] == "sparse_mla" and item[2]["rope"] == rope],
                                    kv_caches, rope)
    return out + variants


def ml4_context_split_programs(g, decode_rows: int, max_context: int, kv_caches=("fp8",)):
    """Mistral Large 4's token-split extras (``ml4_*``, the 64-head model): GLM's scored
    top-k, candidate merge and 32-head LSE combine at its index geometry, and per record
    contract the 64-head-query partials at 128^-0.5 and the staging gathers (656-byte RoPE
    ``sparse_mla_partial``/``kv``, 528-byte NoPE ``sparse_mla_nope_partial``/``kv_nope``);
    the partials and record gathers again per K2 record of ``kv_caches``, last."""
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import mistral_large4 as ml4

    rope_g, nope_g = ml4.rope_attention(g), ml4.nope_attention(g)
    pages = -(-max_context // PAGE_ROWS)
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{decode_rows}", "scored_index_topk",
         {"max_rows": decode_rows, "max_pages": pages, "mode": "decode"},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot, rope_g,
             stem=f"scored_index_topk_decode_m{decode_rows}", scored_logical=True,
             max_rows=decode_rows, max_pages=pages)),
        ("dsa_candidate_merge", "dsa_candidate_merge", {"topk": g.index_topk},
         lambda: split.compile_dsa_candidate_merge_aot(topk=g.index_topk)),
        ("lse_combine2", "lse_combine2", {"heads": half, "has_sink": False},
         lambda: split.compile_lse_combine2_aot(heads=half, has_sink=False)),
    ]
    caps = sorted({cap for cap in (1, 8) if cap < decode_rows} | {decode_rows})
    for tag, attention in (("", rope_g), ("_nope", nope_g)):
        plans = {(sms, cap): split.sparse_mla_partial_split_plan(
            attention, max_rows=cap, head_count=half, sm_count=sms) for sms in (170, 188) for cap in caps}
        for begin in (0, half):
            for splits in sorted(set(plans.values())):
                served = sorted(key for key, s in plans.items() if s == splits)
                sms_served = sorted({sm for sm, _ in served})
                out.append((f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{decode_rows}", "sparse_mla_partial",
                            {"max_rows": decode_rows, "head_begin": begin, "head_count": half,
                             "num_splits": splits, "device_sm_counts": sms_served, "rope": not tag,
                             "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served}},
                            functools.partial(split.compile_sparse_mla_partial_aot, attention, max_rows=decode_rows,
                                head_begin=begin, head_count=half, num_splits=splits)))
    for kind, attention in (("index", None), ("kv", rope_g), ("kv_nope", nope_g)):
        row_bytes, page_bytes = (128, 8448) if attention is None else (attention.record_bytes, attention.kv_page_bytes)
        out.append((f"paged_staging_gather_{kind}", "paged_staging_gather",
                    {"row_bytes": row_bytes, "page_rows": PAGE_ROWS, "page_bytes": page_bytes},
                    lambda rb=row_bytes, pb=page_bytes: split.compile_paged_staging_gather_aot(
                        row_bytes=rb, page_rows=PAGE_ROWS, page_bytes=pb)))
    variants = []
    for tag, rope in (("", True), ("_nope", False)):
        variants += mla_kv_variants([item for item in out if item[1] == "sparse_mla_partial" and item[2]["rope"] == rope],
                                    kv_caches, rope)
        variants += mla_gather_kv_variants(f"paged_staging_gather_kv{tag}", kv_caches, rope)
    return out + variants


def ml4_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """Mistral Large 4 m128 decode/verify programs preserving m64's numerical route across 1..=128."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import mistral_large4 as ml4
    from live_programs import _shared

    r = int(wide_rows)
    if r != _shared.WIDE_DECODE_ROWS:
        raise ValueError(f"Mistral Large 4 wide decode expects {_shared.WIDE_DECODE_ROWS} rows, got {r}")
    rope_g = ml4.rope_attention(g)
    index_pages = -(-max_context // PAGE_ROWS)
    out = [
        (f"router_scores_m{r}", "router_scores", {"max_rows": r, "skinny_max_rows": r},
         lambda: _shared.compile_router_scores_m128(rope_g, name="glm_router_scores")),
    ]
    for rope in (True, False):
        tag = "" if rope else "_nope"
        out += [
            (f"query_scale{tag}_m{r}", "query_scale", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r)),
            (f"rank_pack{tag}_m{r}", "rank_pack", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_rank_pack_aot(g, rope=rope, max_rows=r)),
            (f"absorb{tag}_m{r}", "absorb", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r)),
            (f"index_post{tag}_m{r}", "index_post", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_index_post_aot(g, rope=rope, max_rows=r)),
            (f"sparse_mla{tag}_decode_m{r}", "sparse_mla",
             {"rope": rope, "route": "decode", "max_rows": r, "plan_capacity_rows": 64},
             functools.partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode",
                               max_rows=r, plan_capacity_rows=64)),
        ]
    out += [
        (f"values_m{r}", "values", {"max_rows": r},
         lambda: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r)),
        (f"index_query_scale_m{r}", "query_scale", {"rope": False, "heads": g.index_heads, "max_rows": r},
         lambda: ml4.compile_query_scale_aot(g, rope=False, max_rows=r, heads=g.index_heads,
                                             head_dim=g.index_head_dim)),
        (f"index_q_m{r}", "index_q",
         {"mode": "decode", "max_rows": r, "fp8_weights": "only", "decode_gemv_rows": r},
         lambda: _shared.compile_ml4_index_q_w8_m128(g)),
        (f"index_layer_norm_m{r}", "layer_norm", {"width": g.hidden, "max_rows": r},
         lambda: ml4.compile_layer_norm_aot(width=g.hidden, max_rows=r, eps=g.index_norm_eps)),
        (f"index_topk_decode_m{r}", "index_topk", {"mode": "decode", "max_rows": r, "max_pages": index_pages},
         lambda: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot, rope_g, stem=f"index_topk_decode_m{r}",
             max_rows=r, max_pages=index_pages, mode="decode")),
    ]
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    variants = []
    for rope in (True, False):
        variants += mla_kv_variants([
            (stem, op, params, thunk if op == "sparse_mla" else functools.partial(ml4.compile_rank_pack_aot, g, **params))
            for stem, op, params, thunk in out if op in ("rank_pack", "sparse_mla") and params["rope"] == rope],
            non_bms, rope)
    return out + variants


def ml4_head_split_wide_decode_programs(g, decode_rows: int, wide_rows: int, kv_caches=("fp8",)):
    """One GPU's share of Mistral Large 4's two-GPU m128 head-split decode table (``ml42_*_m128``)."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import mistral_large4 as ml4

    r = int(wide_rows)
    out = []
    for rope in (True, False):
        tag = "" if rope else "_nope"
        combined = 2 * g.heads * (g.kv_lora_rank + (g.qk_rope_dim if rope else 0))
        out += [
            (f"query_scale{tag}_m{r}", "query_scale", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r)),
            (f"absorb{tag}_m{r}", "absorb", {"rope": rope, "max_rows": r},
             lambda rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r)),
            (f"absorb{tag}_context_m{r}", "absorb", {"rope": rope, "max_rows": r, "query_row": combined},
             lambda rope=rope, c=combined: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope,
                                                                max_rows=r, query_row=c)),
            (f"sparse_mla{tag}_decode_m{r}", "sparse_mla",
             {"rope": rope, "route": "decode", "max_rows": r, "plan_capacity_rows": 64},
             functools.partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode",
                               max_rows=r, plan_capacity_rows=64)),
        ]
        if rope:
            out.append((f"query_scale_context_m{r}", "query_scale",
                        {"rope": True, "max_rows": r, "query_row": combined},
                        lambda c=combined: ml4.compile_query_scale_aot(g, rope=True, max_rows=r, query_row=c)))
    out.append((f"values_m{r}", "values", {"max_rows": r},
                lambda: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    variants = []
    for rope in (True, False):
        variants += mla_kv_variants([item for item in out if item[1] == "sparse_mla" and item[2]["rope"] == rope],
                                    non_bms, rope)
    return out + variants


def ml4_context_split_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches=("fp8",)):
    """Mistral Large 4 m128 context-split decode extras (preserving m64 partial split plans)."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import mistral_large4 as ml4
    from live_programs import _shared

    r = int(wide_rows)
    rope_g, nope_g = ml4.rope_attention(g), ml4.nope_attention(g)
    pages = -(-max_context // PAGE_ROWS)
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode"},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot, rope_g,
             stem=f"scored_index_topk_decode_m{r}", scored_logical=True,
             max_rows=r, max_pages=pages)),
    ]
    for tag, attention in (("", rope_g), ("_nope", nope_g)):
        plans = _shared.context_split_partial_plans(attention, r, half)
        for begin in (0, half):
            for splits in sorted(set(plans.values())):
                served = sorted(key for key, s in plans.items() if s == splits)
                sms_served = sorted({sm for sm, _ in served})
                out.append((f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{r}", "sparse_mla_partial",
                            {"max_rows": r, "head_begin": begin, "head_count": half,
                             "num_splits": splits, "device_sm_counts": sms_served, "rope": not tag,
                             "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served}},
                            functools.partial(split.compile_sparse_mla_partial_aot, attention, max_rows=r,
                                              head_begin=begin, head_count=half, num_splits=splits)))
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    variants = []
    for rope in (True, False):
        variants += mla_kv_variants([item for item in out if item[1] == "sparse_mla_partial" and item[2]["rope"] == rope],
                                    non_bms, rope)
    return out + variants


def mla_gather_kv_variants(stem: str, kv_caches, rope: bool):
    """The MLA record staging gather ``stem`` per K2 record of ``kv_caches``: K4's
    whole-page byte copy at that record's width (the index gather is format-independent)."""
    from b12x.integration.cuteafd import context_split as split
    return mla_kv_variants([(stem, "paged_staging_gather", {"page_rows": PAGE_ROWS},
                             lambda kv_cache, rope_dim=64 if rope else 0: split.compile_mla_paged_staging_gather_aot(
                                 kv_cache=kv_cache, rope_dim=rope_dim, page_rows=PAGE_ROWS))], kv_caches, rope)


def mla_int_records(kv_caches):
    """The K2 integer records of ``kv_caches`` as (canonical K2 ``kv_cache``, Rust
    ``MlaKvLayout::program_tag``), for families whose BF16 and FP8 records already ship (Kimi
    K3 / K3.1, Hy4, Hy4-flash): their integer stems take ``_{tag}`` (Kimi, the
    ``program_suffix``) or ``{tag}`` (Hy4) where the FP8 stem has ``fp8``."""
    return [MLA_KV_FORMATS[kv][0][::-1] for kv in kv_caches if kv not in ("fp8", "bf16")]


def kimi_hy4_kv_kernels() -> bool:
    """Whether the importable SparkInfer's Kimi and Hy4 MLA geometries take the K2 integer
    records and carries K4's MLA record staging gather (their context partials and gathers)."""
    from b12x.integration.cuteafd import context_split as split, hy4_mla, kimi_mla
    try:
        kimi_mla.KimiMlaGeometry(kv_cache="i8:bf16")
        hy4_mla.Hy4MlaGeometry(kv_cache="i8:bf16")
    except ValueError:
        return False
    return hasattr(split, "compile_mla_paged_staging_gather_aot")


def check_kimi_hy4_kv_caches(kv_caches, geometries) -> None:
    """``--mla-kv-caches`` integer records for Kimi / Hy4 geometries fail closed without the K2
    kernels (BF16 and FP8 already ship for these families and add nothing)."""
    records = mla_int_records(kv_caches)
    if records and any(name.startswith(("kimi", "hy4")) for name in geometries) and not kimi_hy4_kv_kernels():
        raise SystemExit(f"--mla-kv-caches {','.join(kv for kv in kv_caches if kv not in ('fp8', 'bf16'))} for "
                         "Kimi / Hy4 needs the K2 kernels (#2942 Pin Bump #2): the importable SparkInfer's Kimi "
                         "and Hy4 MLA geometries take no integer kv_cache or it lacks K4's MLA staging gather")


def kimi_context_kv_variants(decode_rows: int, max_context: int, kv_caches, *, gather: bool = True):
    """``kimi_context_programs``' h48 owned-page partials (and, with ``gather``, K4's record
    staging gather) per K2 integer record of ``kv_caches``; the combine is format-independent.
    Geometries are built at compile time (the listing needs no K2 kernels)."""
    from b12x.integration.cuteafd import context_split, kimi_mla
    routes = [kimi_mla.kimi_context_heads_per_tile(rows=rows) for rows in range(1, decode_rows + 1)]
    if not routes or any(tile != 8 for tile in routes):
        raise ValueError("Kimi Context tile policy must be constant t8")

    def partial(kv_cache, begin, tile):
        program = kimi_mla.compile_kimi_mla_partial_aot(
            kimi_mla.KimiMlaGeometry(kv_cache=kv_cache), max_rows=decode_rows, max_context=max_context,
            head_begin=begin, head_count=48, num_splits=16, device_splits=True, heads_per_tile=tile, per_row_splits=True)
        return dataclasses.replace(program, geometry={**program.geometry, "context_heads_per_tile": routes})

    out = []
    for kernel, tag in mla_int_records(kv_caches):
        for begin in (0, 48):
            for tile in (8, 16):
                out.append((f"mla_partial_{tag}_h{begin}_t{tile}_m{decode_rows}", "mla_partial",
                            {"max_rows": decode_rows, "max_context": max_context, "head_begin": begin,
                             "head_count": 48, "num_splits": 16, "device_splits": True, "per_row_splits": True,
                             "heads_per_tile": tile, "kv_cache": kernel},
                            lambda k=kernel, b=begin, t=tile: partial(k, b, t)))
        if gather:
            out.append(kimi_gather_kv_variant(kernel, tag))
    return out


def kimi_gather_kv_variant(kv_cache: str, tag: str):
    """Kimi's record staging gather over one K2 integer record (K4's whole-page byte copy)."""
    from b12x.integration.cuteafd import context_split
    return (f"paged_staging_gather_{tag}", "paged_staging_gather", {"page_rows": PAGE_ROWS, "kv_cache": kv_cache},
            lambda: context_split.compile_mla_paged_staging_gather_aot(kv_cache=kv_cache, rope_dim=64,
                                                                       page_rows=PAGE_ROWS))


def kimi_draft_kv_variants(max_rows: int, max_context: int, kv_caches, *, causal: bool):
    """The MLA DFlash2 drafters' ring programs (producers, attention and, noncausal, the context
    partials) per K2 record of ``kv_caches`` a windowed ring stores (``i8``; every drafter has
    windowed layers, so no ``i4``)."""
    caches = tuple(kernel for kernel, _ in mla_int_records(kv for kv in kv_caches if kv in WINDOWED_DRAFT_KV_CACHES))
    if not caches:
        return []
    lists = ((causal_mla_draft_programs(max_rows, max_context, caches)
              + mla_draft_fp8_weight_programs(max_rows, causal=True, caches=caches)) if causal else
             (mla_draft_programs(max_rows, max_context, caches) + mla_draft_fp8_weight_programs(max_rows, caches=caches)))
    # The output stages and the combine read no record.
    return [item for item in lists if "kv_cache" in item[2]]


def kimi_kv_variants(decode_rows: int, prefill_rows: int, max_context: int, kv_caches):
    """Kimi K3's record readers, context partials and gather, and MLA DFlash2 ring programs per
    K2 integer record of ``kv_caches``, after every existing program: stems take Rust
    ``MlaKvLayout::program_suffix`` (``_i8``, ``_i8_i8``, ``_i4``, ``_i4_i8``) where BF16's has
    none and FP8's ``_fp8``; the geometry carries the canonical K2 ``kv_cache``. The extend
    reader is K2's native integer prefill (``kimi_mla_prefill_int``)."""
    from b12x.integration.cuteafd import kimi_mla
    wide = [128] if decode_rows < 128 else []
    out = []
    for kernel, tag in mla_int_records(kv_caches):
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            for mode, rows in ([("decode", decode_rows), ("verify", decode_rows), ("extend", prefill_rows)]
                               + [(mode, w) for w in wide for mode in ("decode", "verify")]):
                out.append((f"dense_mla_{mode}{suffix}_{tag}_m{rows}", "dense_mla",
                            {"mode": mode, "max_rows": rows, "heads": heads, "kv_cache": kernel},
                            lambda m=mode, r=rows, h=heads, k=kernel: kimi_mla.compile_kimi_dense_mla_aot(
                                kimi_mla.KimiMlaGeometry(heads=h, kv_cache=k), max_rows=r,
                                max_context=max_context, mode=m)))
    for rows in [decode_rows] + wide:
        out += kimi_context_kv_variants(rows, max_context, kv_caches, gather=rows == decode_rows)
    from export_b12x_kimi_split_aot import stock_integer_rank_norm_programs
    return (out + kimi_draft_kv_variants(decode_rows, max_context, kv_caches, causal=False)
            + stock_integer_rank_norm_programs(False, mla_int_records(kv_caches)))


def kimi_k31_kv_variants(decode_rows: int, prefill_rows: int, max_context: int, kv_caches):
    """Kimi K3.1's selected-token readers (``kimi_dsa`` sparse MLA and its h48 context partials),
    record staging gather and causal MLA DFlash2 ring programs per K2 integer record of
    ``kv_caches``, after every existing program (stem suffixes as ``kimi_kv_variants``)."""
    from b12x.integration.cuteafd import kimi_dsa, kimi_mla
    chunk = kimi_dsa.KimiDsaGeometry().sparse_mla_row_chunk_size
    geometry = lambda heads, kv_cache: kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=kv_cache, norm_eps=1e-5)
    out = []
    for kernel, tag in mla_int_records(kv_caches):
        for rows in sorted({decode_rows, prefill_rows}) + ([128] if decode_rows < 128 else []):
            for heads in (48, 96):
                suffix = "" if heads == 48 else "_h96"
                params = {"max_rows": rows, "heads": heads, "kv_cache": kernel}
                out.append((f"sparse_mla{suffix}_{tag}_m{rows}", "sparse_mla", params,
                            lambda r=rows, h=heads, k=kernel: kimi_dsa.compile_kimi_sparse_mla_aot(
                                geometry(h, k), max_rows=r, row_chunk_size=chunk)))
                if heads == 96:
                    for begin in (0, 48):
                        out.append((f"sparse_mla_partial_{tag}_h{begin}_m{rows}", "sparse_mla_partial",
                                    {**params, "head_begin": begin, "head_count": 48},
                                    lambda r=rows, k=kernel, b=begin: kimi_dsa.compile_kimi_sparse_mla_partial_aot(
                                        geometry(96, k), max_rows=r, head_begin=b, row_chunk_size=chunk)))
        out.append(kimi_gather_kv_variant(kernel, tag))
    from export_b12x_kimi_split_aot import stock_integer_rank_norm_programs
    return (out + kimi_draft_kv_variants(64, max_context, kv_caches, causal=True)
            + stock_integer_rank_norm_programs(True, mla_int_records(kv_caches)))


def kimi_kda_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """Kimi KDA plus NoPE MLA at 48 heads/rank and 96 heads/context rank. ``kv_caches``: the
    record readers, context programs and MLA DFlash2 rings again per K2 integer record, last."""
    from b12x.integration.cuteafd import glmf, kimi_mla

    out = [("kda_commit", "kda_commit", {}, lambda: glmf.compile_glmf_kda_commit_aot(g))]
    for rows in sorted({decode_rows, prefill_rows}):
        decode = rows == decode_rows
        params = {"max_rows": rows, "output_kind": "norm", "decode": decode,
                  "bf16_wide": not decode}
        out.append((f"kda_m{rows}", "kda", params,
                    lambda kw=params: glmf.compile_glmf_kda_aot(g, **kw)))
    for heads in (48, 96):
        suffix = "" if heads == 48 else "_h96"
        for cache in ("bf16", "fp8"):
            mla = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=cache)
            cache_suffix = "" if cache == "bf16" else "_fp8"
            for rows in sorted({decode_rows, prefill_rows}):
                if cache == "bf16":
                    out.append((f"mla_output{suffix}_m{rows}", "mla_output", {"max_rows": rows, "heads": heads},
                                lambda r=rows, g=mla: kimi_mla.compile_kimi_mla_output_aot(g, max_rows=r)))
            for mode, rows in (("decode", decode_rows), ("verify", decode_rows), ("extend", prefill_rows)):
                out.append((f"dense_mla_{mode}{suffix}{cache_suffix}_m{rows}", "dense_mla",
                            {"mode": mode, "max_rows": rows, "heads": heads, "kv_cache": cache},
                            lambda m=mode, r=rows, g=mla: kimi_mla.compile_kimi_dense_mla_aot(
                                g, max_rows=r, max_context=max_context, mode=m)))
    out.extend(kimi_context_programs(decode_rows, max_context))
    out.extend(kimi_shared_programs())
    out.extend(mla_draft_programs(decode_rows, max_context))
    out.extend(mla_draft_fp8_weight_programs(64))
    # Additive 128-row decode/verify stems appended after existing m64/m4096 exports.
    if decode_rows < 128:
        wide = 128
        out.append((f"kda_commit_m{wide}", "kda_commit", {"replay_rows": wide},
                    lambda r=wide: glmf.compile_glmf_kda_commit_aot(g, replay_rows=r)))
        kda_params = {"max_rows": wide, "output_kind": "norm", "decode": True, "bf16_wide": False}
        out.append((f"kda_m{wide}", "kda", kda_params,
                    lambda kw=kda_params: glmf.compile_glmf_kda_aot(g, **kw)))
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            for cache in ("bf16", "fp8"):
                mla = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=cache)
                cache_suffix = "" if cache == "bf16" else "_fp8"
                if cache == "bf16":
                    out.append((f"mla_output{suffix}_m{wide}", "mla_output", {"max_rows": wide, "heads": heads},
                                lambda r=wide, g=mla: kimi_mla.compile_kimi_mla_output_aot(g, max_rows=r)))
                for mode in ("decode", "verify"):
                    out.append((f"dense_mla_{mode}{suffix}{cache_suffix}_m{wide}", "dense_mla",
                                {"mode": mode, "max_rows": wide, "heads": heads, "kv_cache": cache},
                                lambda m=mode, r=wide, g=mla: kimi_mla.compile_kimi_dense_mla_aot(
                                    g, max_rows=r, max_context=max_context, mode=m)))
        out.extend(item for item in kimi_context_programs(wide, max_context)
                   if item[1] == "mla_partial")
    from export_b12x_kimi_split_aot import stock_producer_programs
    out.extend(stock_producer_programs(False, decode_rows, prefill_rows))
    return out + kimi_kv_variants(decode_rows, prefill_rows, max_context, kv_caches)


def kimi_k31_programs(g, decode_rows: int, prefill_rows: int, max_context: int, kv_caches=("fp8",)):
    """K3.1 uses shared KDA/MLA, native index math and global DSA selection. ``kv_caches``: the
    selected-token readers, record gather and causal drafter rings per K2 integer record, last.

    Keep this inventory separate from K3's dense attention exports: K3's rank
    normalization remains 1e-6, while K3.1 requires 1e-5 in every core view.
    Causal K3.1 drafter exports are separate from the noncausal K3 program set.
    """
    from b12x.integration.cuteafd import context_split, glmf, kimi_dsa, kimi_mla

    index = kimi_dsa.KimiDsaGeometry()
    pages = (max_context + PAGE_ROWS - 1) // PAGE_ROWS

    def selector(compile_topk, params, *, stem):
        program = _guarded_dsa_topk_compile(
            compile_topk, index, stem=stem,
            scored_logical=stem.startswith("scored_index_topk"), **params)
        # The shared scored selector omits capacities from its geometry. Carry
        # them in the installed contract so FFI cannot accept a truncated table.
        return dataclasses.replace(program, geometry={**program.geometry, **params})

    out = [("kda_commit", "kda_commit", {}, lambda: glmf.compile_glmf_kda_commit_aot(g)),
           ("lse_combine2", "lse_combine2", {"heads": 48, "has_sink": False},
            lambda: context_split.compile_lse_combine2_aot(heads=48, has_sink=False)),
           ("dsa_candidate_merge", "dsa_candidate_merge", {"topk": 2048},
            lambda: context_split.compile_dsa_candidate_merge_aot(topk=2048))]
    for rows in sorted({decode_rows, prefill_rows}):
        decode = rows == decode_rows
        params = {"max_rows": rows, "output_kind": "norm", "decode": decode, "bf16_wide": not decode}
        out.append((f"kda_m{rows}", "kda", params,
                    lambda kw=params: glmf.compile_glmf_kda_aot(g, **kw)))
        out.append((f"index_producer_m{rows}", "index_producer", {"max_rows": rows},
                    lambda r=rows: kimi_dsa.compile_kimi_index_producer_aot(index, max_rows=r)))
        mode = "decode" if decode else "prefill"
        for stem, compile_topk in (("index_topk", kimi_dsa.compile_kimi_index_topk_aot),
                                   ("scored_index_topk", kimi_dsa.compile_kimi_context_index_topk_aot)):
            params = {"max_rows": rows, "max_pages": pages, "mode": mode}
            out.append((f"{stem}_{mode}_m{rows}", stem, params,
                        lambda fn=compile_topk, kw=params, label=f"{stem}_{mode}_m{rows}": selector(fn, kw, stem=label)))
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            for cache in ("bf16", "fp8"):
                mla = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=cache, norm_eps=1e-5)
                cache_suffix = "" if cache == "bf16" else "_fp8"
                params = {"max_rows": rows, "heads": heads, "kv_cache": cache}
                out.append((f"sparse_mla{suffix}{cache_suffix}_m{rows}", "sparse_mla", params,
                            lambda r=rows, g=mla: kimi_dsa.compile_kimi_sparse_mla_aot(
                                g, max_rows=r, row_chunk_size=index.sparse_mla_row_chunk_size)))
                if cache == "bf16":
                    out.append((f"mla_output{suffix}_m{rows}", "mla_output", params,
                                lambda r=rows, g=mla: kimi_mla.compile_kimi_mla_output_aot(g, max_rows=r)))
                if heads == 96:
                    for begin in (0, 48):
                        out.append((f"sparse_mla_partial{cache_suffix}_h{begin}_m{rows}", "sparse_mla_partial",
                                    {**params, "head_begin": begin, "head_count": 48},
                                    lambda r=rows, g=mla, b=begin: kimi_dsa.compile_kimi_sparse_mla_partial_aot(
                                        g, max_rows=r, head_begin=b, row_chunk_size=index.sparse_mla_row_chunk_size)))
    for cache in ("bf16", "fp8"):
        record_bytes = 1152 if cache == "bf16" else 656
        suffix = "" if cache == "bf16" else "_fp8"
        out.append((f"paged_staging_gather{suffix}", "paged_staging_gather",
                    {"row_bytes": record_bytes, "page_rows": PAGE_ROWS},
                    lambda rb=record_bytes: context_split.compile_paged_staging_gather_aot(
                        row_bytes=rb, page_rows=PAGE_ROWS)))
    out.extend(causal_mla_draft_programs(64, max_context))
    out.extend(mla_draft_fp8_weight_programs(64, causal=True))
    # Additive 128-row decode/verify stems appended after existing m64/m4096 exports.
    if decode_rows < 128:
        wide = 128
        out.append((f"kda_commit_m{wide}", "kda_commit", {"replay_rows": wide},
                    lambda r=wide: glmf.compile_glmf_kda_commit_aot(g, replay_rows=r)))
        kda_params = {"max_rows": wide, "output_kind": "norm", "decode": True, "bf16_wide": False}
        out.append((f"kda_m{wide}", "kda", kda_params,
                    lambda kw=kda_params: glmf.compile_glmf_kda_aot(g, **kw)))
        out.append((f"index_producer_m{wide}", "index_producer", {"max_rows": wide},
                    lambda r=wide: kimi_dsa.compile_kimi_index_producer_aot(index, max_rows=r)))
        for stem, compile_topk in (("index_topk", kimi_dsa.compile_kimi_index_topk_aot),
                                   ("scored_index_topk", kimi_dsa.compile_kimi_context_index_topk_aot)):
            params = {"max_rows": wide, "max_pages": pages, "mode": "decode"}
            out.append((f"{stem}_decode_m{wide}", stem, params,
                        lambda fn=compile_topk, kw=params, label=f"{stem}_decode_m{wide}": selector(fn, kw, stem=label)))
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            for cache in ("bf16", "fp8"):
                mla = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=cache, norm_eps=1e-5)
                cache_suffix = "" if cache == "bf16" else "_fp8"
                params = {"max_rows": wide, "heads": heads, "kv_cache": cache}
                out.append((f"sparse_mla{suffix}{cache_suffix}_m{wide}", "sparse_mla", params,
                            lambda r=wide, g=mla: kimi_dsa.compile_kimi_sparse_mla_aot(
                                g, max_rows=r, row_chunk_size=index.sparse_mla_row_chunk_size)))
                if cache == "bf16":
                    out.append((f"mla_output{suffix}_m{wide}", "mla_output", params,
                                lambda r=wide, g=mla: kimi_mla.compile_kimi_mla_output_aot(g, max_rows=r)))
                if heads == 96:
                    for begin in (0, 48):
                        out.append((f"sparse_mla_partial{cache_suffix}_h{begin}_m{wide}", "sparse_mla_partial",
                                    {**params, "head_begin": begin, "head_count": 48},
                                    lambda r=wide, g=mla, b=begin: kimi_dsa.compile_kimi_sparse_mla_partial_aot(
                                        g, max_rows=r, head_begin=b, row_chunk_size=index.sparse_mla_row_chunk_size)))
    from export_b12x_kimi_split_aot import stock_producer_programs
    out.extend(stock_producer_programs(True, decode_rows, prefill_rows))
    return out + kimi_k31_kv_variants(decode_rows, prefill_rows, max_context, kv_caches)


def kimi_shared_programs():
    """K3/K3.1 residual, FFN, latent and routing programs retain one namespace."""
    return kimi_w8_programs() + kimi_latent_programs() + kimi_route_programs()


def kimi_context_programs(decode_rows: int, max_context: int):
    """Kimi h96-query owned-page partials, h48 combine and format-native gathers."""
    from b12x.integration.cuteafd import context_split, kimi_mla
    tiles = (8, 16)
    routes = [kimi_mla.kimi_context_heads_per_tile(rows=rows) for rows in range(1, decode_rows + 1)]
    if not routes or any(tile != 8 for tile in routes):
        raise ValueError("Kimi Context tile policy must be constant t8")

    def partial(g, begin, tile):
        program = kimi_mla.compile_kimi_mla_partial_aot(
            g, max_rows=decode_rows, max_context=max_context, head_begin=begin,
            head_count=48, num_splits=16, device_splits=True, heads_per_tile=tile, per_row_splits=True)
        return dataclasses.replace(program, geometry={**program.geometry,
            "context_heads_per_tile": routes})

    out = [("lse_combine2", "lse_combine2", {"heads": 48, "has_sink": False},
            lambda: context_split.compile_lse_combine2_aot(heads=48, has_sink=False))]
    for cache in ("bf16", "fp8"):
        g = kimi_mla.KimiMlaGeometry(kv_cache=cache)
        suffix = "" if cache == "bf16" else "_fp8"
        for begin in (0, 48):
            for tile in tiles:
                out.append((f"mla_partial{suffix}_h{begin}_t{tile}_m{decode_rows}", "mla_partial",
                            {"max_rows": decode_rows, "max_context": max_context, "head_begin": begin,
                             "head_count": 48, "num_splits": 16, "device_splits": True, "per_row_splits": True,
                             "heads_per_tile": tile, "kv_cache": cache},
                            lambda g=g, begin=begin, tile=tile: partial(g, begin, tile)))
        out.append((f"paged_staging_gather{suffix}", "paged_staging_gather",
                    {"row_bytes": g.record_bytes, "page_rows": PAGE_ROWS},
                    lambda g=g: context_split.compile_paged_staging_gather_aot(
                        row_bytes=g.record_bytes, page_rows=PAGE_ROWS)))
    return out


def mla_draft_programs(max_rows: int, max_context: int, caches=("bf16", "fp8")):
    """Shared rotary MLA drafter; checkpoint scales are runtime ABI inputs."""
    from b12x.integration.cuteafd import context_split, kimi_mla

    def build(op, window=None, cache="bf16"):
        g = kimi_mla.MlaDraftGeometry(window_size=window, kv_cache=cache)
        fn = getattr(kimi_mla, f"compile_mla_draft_{op}_aot")
        kwargs = {"max_rows": max_rows}
        if op in ("attention", "partial"):
            kwargs["max_context"] = max_context
        return fn(g, **kwargs)

    out = [(f"mla_draft_output_m{max_rows}", "mla_draft_output", {"max_rows": max_rows},
            lambda: build("output"))]
    for cache in caches:
        # Rust MlaKvLayout::program_suffix: BF16 the base, _fp8, _i8, _i8_i8, _i4, _i4_i8.
        cache_suffix = "" if cache == "bf16" else "_fp8" if cache == "fp8" else "_" + cache.replace(":bf16", "").replace(":", "_")
        out.append((f"mla_draft_producer{cache_suffix}_m{max_rows}", "mla_draft_producer",
                    {"max_rows": max_rows, "kv_cache": cache}, lambda c=cache: build("producer", cache=c)))
        for window in (None, 4096):
            suffix = "full" if window is None else f"w{window}"
            out.append((f"mla_draft_attention_{suffix}{cache_suffix}_m{max_rows}", "mla_draft_attention",
                        {"max_rows": max_rows, "window_size": window, "max_context": max_context, "kv_cache": cache},
                        lambda w=window, c=cache: build("attention", w, c)))
            out.append((f"mla_draft_partial_{suffix}{cache_suffix}_m{max_rows}", "mla_draft_partial",
                        {"max_rows": max_rows, "window_size": window, "max_context": max_context, "kv_cache": cache},
                        lambda w=window, c=cache: build("partial", w, c)))
    out.append(("mla_draft_lse_combine2", "lse_combine2", {"heads": 64, "has_sink": False},
                lambda: context_split.compile_lse_combine2_aot(heads=64, has_sink=False)))
    return out


def causal_mla_draft_programs(max_rows: int, max_context: int, caches=("bf16", "fp8")):
    """Checkpoint-native h96 row-causal drafter; no changes to h64 exports."""
    from b12x.integration.cuteafd import kimi_mla

    def build(op, cache="bf16"):
        geometry = kimi_mla.CausalMlaDraftGeometry(kv_cache=cache)
        kwargs = {"max_rows": max_rows}
        if op == "attention":
            kwargs["max_context"] = max_context
        return getattr(kimi_mla, f"compile_mla_draft_{op}_aot")(geometry, **kwargs)

    out = [(f"mla_draft_output_causal_h96_m{max_rows}", "mla_draft_output",
            {"max_rows": max_rows, "heads": 96}, lambda: build("output"))]
    for cache in caches:
        suffix = "" if cache == "bf16" else "_fp8" if cache == "fp8" else "_" + cache.replace(":bf16", "").replace(":", "_")
        out.append((f"mla_draft_producer_causal_h96{suffix}_m{max_rows}", "mla_draft_producer",
                    {"max_rows": max_rows, "heads": 96, "kv_cache": cache},
                    lambda c=cache: build("producer", c)))
        out.append((f"mla_draft_attention_causal_w1024{suffix}_m{max_rows}", "mla_draft_attention",
                    {"max_rows": max_rows, "max_context": max_context, "heads": 96,
                     "window_size": 1024, "is_causal": True, "kv_cache": cache},
                    lambda c=cache: build("attention", c)))
    return out


def mla_draft_fp8_weight_programs(max_rows: int, causal: bool = False, caches=("bf16", "fp8")):
    """Additive #385 body-weight wrappers; attention and existing BF16 exports stay unchanged."""
    from b12x.integration.cuteafd import kimi_mla

    def build(op, cache="bf16"):
        geometry = (kimi_mla.CausalMlaDraftGeometry if causal else kimi_mla.MlaDraftGeometry)(kv_cache=cache)
        return getattr(kimi_mla, f"compile_mla_draft_{op}_fp8_weights_aot")(geometry, max_rows=max_rows)

    tag = "_causal_h96" if causal else ""
    out = [(f"mla_draft_output_fp8_weights{tag}_m{max_rows}", "mla_draft_output_fp8_weights",
            {"max_rows": max_rows, "heads": 96 if causal else 64}, lambda: build("output"))]
    for cache in caches:
        suffix = "" if cache == "bf16" else "_fp8" if cache == "fp8" else "_" + cache.replace(":bf16", "").replace(":", "_")
        out.append((f"mla_draft_producer_fp8_weights{tag}{suffix}_m{max_rows}", "mla_draft_producer_fp8_weights",
                    {"max_rows": max_rows, "heads": 96 if causal else 64, "kv_cache": cache},
                    lambda c=cache: build("producer", c)))
    return out


def kimi_route_programs():
    """Reuse the shared BF16 router and FP8-K32 wire kernels at Kimi widths."""
    from types import SimpleNamespace
    from b12x.integration.cuteafd import glmf

    router = SimpleNamespace(hidden=7168, routed_experts=896, top_k=16)
    latent = SimpleNamespace(hidden=3584)
    return [
        ("router_scores", "router_scores", {},
         lambda: glmf.compile_glmf_router_scores_aot(router)),
        ("expert_input_quant", "expert_input_quant", {},
         lambda: glmf.compile_glmf_expert_input_quant_aot(latent)),
    ]


def kimi_latent_programs():
    """Checkpoint-native latent projections and two-boundary BF16 RMSNorm."""
    def norm(width):
        from b12x.integration.cuteafd import kimi_residual
        return kimi_residual.compile_kimi_rmsnorm_aot(hidden=width)

    def projection(width, outputs):
        from b12x.integration.cuteafd import pointwise
        return pointwise.compile_bf16_projection_aot(width=width, outputs=outputs, wide=True)

    return [(f"rmsnorm_h{width}", "rmsnorm", {"hidden": width},
             lambda w=width: norm(w)) for width in (3584, 7168)] + [
        ("latent_down", "bf16_projection", {"width": 7168, "outputs": 3584, "wide": True},
         lambda: projection(7168, 3584)),
        ("latent_up", "bf16_projection", {"width": 3584, "outputs": 7168, "wide": True},
         lambda: projection(3584, 7168)),
    ]


def kimi_w8_programs():
    """Static residual sites, but runtime rows/arena stride for exact row invariance."""
    def build_residual(params):
        from b12x.integration.cuteafd import kimi_residual
        return kimi_residual.compile_kimi_attn_res_rmsnorm_aot(**params)

    def build_stream(params):
        from b12x.integration.cuteafd import kimi_residual
        return kimi_residual.compile_kimi_attn_res_stream_aot(**params)

    def build_situ(width):
        from b12x.integration.cuteafd import kimi_residual
        return kimi_residual.compile_kimi_situ_aot(intermediate=width)

    def build_projection(params):
        from b12x.integration.cuteafd import pointwise
        return pointwise.compile_bf16_projection_aot(**params)

    out = []
    sites = [(1, "keep", True, False)]
    sites.extend((c, mode, append, True) for c in range(2, 10)
                 for mode, append in (("add", False), ("replace", False), ("keep", False)))
    sites.extend((c, "add", True, True) for c in range(2, 9))
    for candidates, mode, append, mix in sites:
        params = dict(hidden=7168, candidates=candidates, prefix_mode=mode,
                      append=append, has_mix=mix)
        name = f"attn_res_c{candidates}_{mode}" + ("_append" if append else "")
        out.append((name, "attn_res_rmsnorm", params,
                    lambda kw=params: build_residual(kw)))
    for candidates in range(2, 10):
        params = dict(hidden=7168, candidates=candidates)
        out.append((f"attn_res_stream_c{candidates}", "attn_res_stream", params,
                    lambda kw=params: build_stream(kw)))
    for width in (3072, 6144, 16896, 33792):
        out.append((f"situ_i{width}", "situ", {"intermediate": width},
                    lambda w=width: build_situ(w)))
        for op, params in (("gate_up", {"width": 7168, "outputs": 2 * width}),
                           ("down", {"width": width, "outputs": 7168})):
            # The wide route's floors were measured on these Kimi BF16 shapes only.
            if (params["outputs"], params["width"]) in ((6144, 7168), (7168, 3072), (7168, 6144)):
                params = {**params, "wide": True}
            out.append((f"ffn_{op}_i{width}", "bf16_projection", params,
                        lambda kw=params: build_projection(kw)))
        # Speed-first default; compensation is for informational F32 comparisons.
        params = {"width": 7168, "outputs": 2 * width, "compensated": True}
        out.append((f"ffn_gate_up_i{width}_comp", "bf16_projection", params,
                    lambda kw=params: build_projection(kw)))
    return out


def qwen4_programs(g, decode_rows: int, prefill_rows: int, max_context: int):
    """Qwen 3.8 Flash Next programs, same (stem suffix, op, params, thunk) shape as ``programs``.
    Hyper-connection, head, MoE-front and PLE programs serve any row count (their
    scratch is sized from ``rows``); GDN and attention have decode/prefill capacities."""
    from b12x.integration.cuteafd import qwen4, qwen4_gdn

    out = [
        ("hc_pre", "hc_pre", {}, lambda: qwen4.compile_qwen4_hc_pre_aot(g)),
        ("hc_post_pre", "hc_post_pre", {}, lambda: qwen4.compile_qwen4_hc_post_pre_aot(g)),
        ("hc_post", "hc_post", {}, lambda: qwen4.compile_qwen4_hc_post_aot(g)),
        ("head", "head", {}, lambda: qwen4.compile_qwen4_head_aot(g)),
        ("router_scores", "router_scores", {}, lambda: qwen4.compile_qwen4_router_scores_aot(g)),
        ("shared", "shared", {}, lambda: qwen4.compile_qwen4_shared_aot(g)),
        ("add", "add", {}, lambda: qwen4.compile_qwen4_add_aot(g)),
        ("expert_input_quant", "expert_input_quant", {}, lambda: qwen4.compile_qwen4_expert_input_quant_aot(g)),
        ("ple_bf16", "ple", {"fp8": False}, lambda: qwen4.compile_qwen4_ple_aot(g, fp8=False)),
        ("ple_fp8", "ple", {"fp8": True}, lambda: qwen4.compile_qwen4_ple_aot(g, fp8=True)),
        ("ple_bf16_decode", "ple", {"fp8": False, "fixed_decode": True},
         lambda: qwen4.compile_qwen4_ple_aot(g, fp8=False, fixed_decode=True)),
        ("ple_fp8_decode", "ple", {"fp8": True, "fixed_decode": True},
         lambda: qwen4.compile_qwen4_ple_aot(g, fp8=True, fixed_decode=True)),
        # Speculation: MTP input feedback and the verify-by-replay commits.
        ("mtp_feedback", "mtp_feedback", {}, lambda: qwen4.compile_qwen4_mtp_feedback_aot(g)),
        ("head_fp8", "head_fp8", {}, lambda: qwen4.compile_qwen4_head_fp8_aot(g)),
        ("ple_commit", "ple_commit", {}, lambda: qwen4.compile_qwen4_ple_commit_aot(g)),
        ("gdn_commit", "gdn_commit", {}, lambda: qwen4_gdn.compile_qwen4_gdn_commit_aot(g)),
    ]
    from b12x.integration.cuteafd import qwen4_attention as attn

    out.append(("index_expand", "index_expand", {}, lambda: attn.compile_qwen4_index_expand_aot(g)))
    for mode, rows in (("decode", decode_rows), ("prefill", prefill_rows)):
        out += [
            (f"gdn_m{rows}", "gdn", {"max_rows": rows}, lambda r=rows: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=r)),
            (f"attn_projection_m{rows}", "attn_projection", {"max_rows": rows},
             lambda r=rows: attn.compile_qwen4_attn_projection_aot(g, max_rows=r)),
            (f"index_topk_m{rows}", "index_topk", {"max_rows": rows, "max_context": max_context},
             lambda r=rows: attn.compile_qwen4_index_topk_aot(g, max_rows=r, max_context=max_context)),
            (f"sparse_gqa_m{rows}", "sparse_gqa", {"max_rows": rows, "route": mode},
             lambda r=rows, m=mode: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=r, route=m)),
            (f"attn_o_m{rows}", "attn_o", {"max_rows": rows}, lambda r=rows: attn.compile_qwen4_attn_o_aot(g, max_rows=r)),
        ]
    # Decode programs over E4M3 copies of the large projections (<= 16 live rows).
    rows = decode_rows
    out += [
        (f"gdn_fp8_m{rows}", "gdn", {"max_rows": rows, "fp8": True},
         lambda: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=rows, fp8=True)),
        (f"attn_projection_fp8_m{rows}", "attn_projection", {"max_rows": rows, "fp8": True},
         lambda: attn.compile_qwen4_attn_projection_aot(g, max_rows=rows, fp8=True)),
        (f"attn_o_fp8_m{rows}", "attn_o", {"max_rows": rows, "fp8": True},
         lambda: attn.compile_qwen4_attn_o_aot(g, max_rows=rows, fp8=True)),
    ]
    # Single-copy FP8 projections (serve-qwen4 --fp8-decode): the GDN in/out and attention
    # in/o weights as E4M3 + FP32 128x128 block scales only. Decode: 16-row GEMV, W8A16 above;
    # prefill: ``fp8_rows`` 0 W8A16, nonzero W8A8 (the GDN in-projection stays W8A16).
    # (``cap``, not ``rows``: the lambdas above read ``rows`` when they run.)
    for mode, cap in (("decode", decode_rows), ("prefill", prefill_rows)):
        out += [
            (f"gdn_w8_m{cap}", "gdn", {"max_rows": cap, "fp8_only": mode},
             lambda r=cap, m=mode: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=r, fp8_only=m)),
            (f"attn_projection_w8_m{cap}", "attn_projection", {"max_rows": cap, "fp8_only": mode},
             lambda r=cap, m=mode: attn.compile_qwen4_attn_projection_aot(g, max_rows=r, fp8_only=m)),
            (f"attn_o_w8_m{cap}", "attn_o", {"max_rows": cap, "fp8_only": mode},
             lambda r=cap, m=mode: attn.compile_qwen4_attn_o_aot(g, max_rows=r, fp8_only=m)),
        ]
    # Projection-weight and KV formats are independent. The post writer and
    # pooled index update accept dynamic live rows, so export once per format.
    # The raw index keys live in per-sequence tails, which index_commit advances
    # after a speculative step.
    from b12x.integration.cuteafd import qwen4_index_tail as index_tail
    for fmt, tag in (("bf16", ""), ("fp8", "_kv_fp8")):
        out.append((f"attn_post_c{tag}", "attn_post_c", {"max_rows": prefill_rows, "kv_format": fmt},
                    lambda c=fmt, r=prefill_rows: index_tail.compile_qwen4_attn_post_c_aot(g, max_rows=r, kv_format=c)))
    out.append(("index_commit", "index_commit", {}, lambda: index_tail.compile_qwen4_index_commit_aot(g)))
    for mode, cap in (("decode", decode_rows), ("prefill", prefill_rows)):
        out += [
            (f"sparse_gqa_kv_fp8_m{cap}", "sparse_gqa", {"max_rows": cap, "kv_format": "fp8", "route": mode},
             lambda r=cap, m=mode: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=r, kv_format="fp8", route=m)),
        ]
    # Wide decode/verify (DECODE_ROWS=128) additive exports: preserve every m64/m4096 export byte-identically.
    wide = 128
    if wide != decode_rows and wide != prefill_rows:
        out += [
            (f"ple_commit_m{wide}", "ple_commit", {"replay_rows": wide},
             lambda r=wide: qwen4.compile_qwen4_ple_commit_aot(g, replay_rows=r)),
            (f"gdn_commit_m{wide}", "gdn_commit", {"replay_rows": wide},
             lambda r=wide: qwen4_gdn.compile_qwen4_gdn_commit_aot(g, replay_rows=r)),
            (f"index_commit_m{wide}", "index_commit", {"replay_rows": wide},
             lambda r=wide: index_tail.compile_qwen4_index_commit_aot(g, replay_rows=r)),
            (f"gdn_m{wide}", "gdn", {"max_rows": wide, "decode": True},
             lambda r=wide: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=r, decode=True)),
            (f"attn_projection_m{wide}", "attn_projection", {"max_rows": wide},
             lambda r=wide: attn.compile_qwen4_attn_projection_aot(g, max_rows=r)),
            (f"index_topk_m{wide}", "index_topk", {"max_rows": wide, "max_context": max_context},
             lambda r=wide: attn.compile_qwen4_index_topk_aot(g, max_rows=r, max_context=max_context)),
            (f"sparse_gqa_m{wide}", "sparse_gqa", {"max_rows": wide, "route": "decode"},
             lambda r=wide: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=r, route="decode")),
            (f"attn_o_m{wide}", "attn_o", {"max_rows": wide},
             lambda r=wide: attn.compile_qwen4_attn_o_aot(g, max_rows=r)),
            (f"gdn_fp8_m{wide}", "gdn", {"max_rows": wide, "fp8": True},
             lambda r=wide: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=r, fp8=True)),
            (f"attn_projection_fp8_m{wide}", "attn_projection", {"max_rows": wide, "fp8": True},
             lambda r=wide: attn.compile_qwen4_attn_projection_aot(g, max_rows=r, fp8=True)),
            (f"attn_o_fp8_m{wide}", "attn_o", {"max_rows": wide, "fp8": True},
             lambda r=wide: attn.compile_qwen4_attn_o_aot(g, max_rows=r, fp8=True)),
            (f"gdn_w8_m{wide}", "gdn", {"max_rows": wide, "fp8_only": "decode"},
             lambda r=wide: qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=r, fp8_only="decode")),
            (f"attn_projection_w8_m{wide}", "attn_projection", {"max_rows": wide, "fp8_only": "decode"},
             lambda r=wide: attn.compile_qwen4_attn_projection_aot(g, max_rows=r, fp8_only="decode")),
            (f"attn_o_w8_m{wide}", "attn_o", {"max_rows": wide, "fp8_only": "decode"},
             lambda r=wide: attn.compile_qwen4_attn_o_aot(g, max_rows=r, fp8_only="decode")),
            (f"sparse_gqa_kv_fp8_m{wide}", "sparse_gqa", {"max_rows": wide, "kv_format": "fp8", "route": "decode"},
             lambda r=wide: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=r, kv_format="fp8", route="decode")),
        ]
    return out


def qwen4_head_split_programs(g, decode_rows: int, prefill_rows: int, max_context: int):
    """One GPU's share of a two-GPU Flash Next head split (``g`` the half geometry: half the attention
    and GDN heads, half the shared-expert intermediate): GDN (a partial over its value heads) and its
    verify-by-replay commit, the attention in-projection, the compact-index KV writer (its K/V records
    hold the GPU's one KV head; the indexer, its pooled keys and tails stay whole), sparse GQA and
    o_proj (a partial over its heads), and the shared expert (a partial over its intermediate). The
    partials are FP32. Hyper-connections, the indexer, the index tails' commit, router, expert input,
    PLE, head and MTP feedback stay the whole model's programs. BF16 projections, BF16 and FP8 KV, up
    to ``decode_rows`` rows in a decode step."""
    from b12x.integration.cuteafd import qwen4, qwen4_attention, qwen4_gdn

    keep = {"gdn_commit", "attn_post_c", "attn_post_c_kv_fp8",
            *(f"{op}_m{rows}" for rows in (decode_rows, prefill_rows)
              for op in ("attn_projection", "sparse_gqa", "sparse_gqa_kv_fp8"))}
    programs = [item for item in qwen4_programs(g, decode_rows, prefill_rows, max_context) if item[0] in keep]
    partials = [("shared", "shared", {}, qwen4.compile_qwen4_shared_aot)]
    for rows in (decode_rows, prefill_rows):
        partials += [(f"gdn_m{rows}", "gdn", {"max_rows": rows}, qwen4_gdn.compile_qwen4_gdn_aot),
                     (f"attn_o_m{rows}", "attn_o", {"max_rows": rows}, qwen4_attention.compile_qwen4_attn_o_aot)]
    for suffix, op, params, compile_fn in partials:
        params["output_dtype"] = "float32"
        programs.append((suffix, op, params, functools.partial(compile_fn, g, **params)))
    return programs


def qwen_dense_fp8_programs(g, rows, *, decode=None):
    from b12x.integration.cuteafd import qwen_dense_fp8 as native

    # Native inference treats rows > 64 as prefill unless explicitly overridden.
    kwargs = {"max_rows": rows}
    if decode is not None:
        kwargs["decode"] = decode
    for op, compile_fn in (
        ("gdn", native.compile_qwen_dense_gdn_fp8_aot),
        ("attn_projection", native.compile_qwen_dense_projection_fp8_aot),
        ("attn_o", native.compile_qwen_dense_attn_o_fp8_aot),
        ("ffn", native.compile_qwen_dense_ffn_fp8_aot),
    ):
        yield (f"{op}_fp8_m{rows}", op, {**kwargs, "fp8_weights": "only"},
               functools.partial(compile_fn, g, **kwargs))


def append_qwen_dense_wide_decode(work, geometries):
    """M128 readers reuse each M64 reduction recipe and record format."""
    from b12x.integration.cuteafd import QWEN35_9B, QWEN38_27B, qwen_dense
    from export_b12x_p3d_k3 import INTEGER_FORMATS

    import torch

    compile_gqa = qwen_dense.compile_qwen_dense_full_gqa_aot
    for family, g in (("qwen35", QWEN35_9B), ("qwen38", QWEN38_27B)):
        if family not in geometries:
            continue
        # Official BF16 checkpoints. Projection, post, add and norm
        # already have row-dynamic M4096 programs shared by both widths.
        norm = torch.float32 if family == "qwen35" else torch.bfloat16
        work.extend([
            (family, "gdn_commit_m128", "gdn_commit", {"max_rows": 128, "replay_rows": 128},
             lambda g=g: qwen_dense.compile_qwen_dense_gdn_commit_aot(g, replay_rows=128)),
            (family, "gdn_m128", "gdn", {"max_rows": 128, "decode": True, "norm_dtype": str(norm)},
             lambda g=g, norm=norm: qwen_dense.compile_qwen_dense_gdn_aot(
                 g, max_rows=128, decode=True, norm_dtype=norm)),
            (family, "attn_o_m128", "attn_o", {"max_rows": 128},
             lambda g=g: qwen_dense.compile_qwen_dense_attn_o_aot(g, max_rows=128)),
            (family, "ffn_m128", "ffn", {"max_rows": 128},
             lambda g=g: qwen_dense.compile_qwen_dense_ffn_aot(g, max_rows=128)),
        ])
        for fmt in ("bf16", "fp8", *INTEGER_FORMATS):
            stem = "full_gqa" + ("" if fmt == "bf16" else "_kv_" + fmt.replace(":", "_"))
            narrow, = (params for prefix, suffix, _, params, _ in work
                       if prefix == family and suffix == f"{stem}_m64")
            for live in (False, True):
                params = dict(narrow, max_rows=128, decode=True, live_rows=live)
                suffix = f"{stem}_m128" + ("_live" if live else "")
                work.append((family, suffix, "full_gqa", params, functools.partial(compile_gqa, g, **params)))
    if "qwen38" in geometries:
        work.extend(("qwen38", *item) for item in qwen_dense_fp8_programs(QWEN38_27B, 128, decode=True))


def qwen_dense_programs(g, decode_rows: int, prefill_rows: int, max_context: int, *, norm_dtype):
    """Ordinary residual, native checkpoint projections and unrestricted full attention."""
    from b12x.integration.cuteafd import qwen_dense as dense

    out = [
        ("norm", "norm", {}, lambda: dense.compile_qwen_dense_norm_aot(g)),
        ("add", "add", {}, lambda: dense.compile_qwen_dense_add_aot(g)),
        ("gdn_commit", "gdn_commit", {}, lambda: dense.compile_qwen_dense_gdn_commit_aot(g)),
        (f"attn_projection_m{prefill_rows}", "attn_projection", {"max_rows": prefill_rows},
         lambda: dense.compile_qwen_dense_projection_aot(g, max_rows=prefill_rows)),
    ]
    for fmt, tag in (("bf16", ""), ("fp8", "_kv_fp8")):
        out.append((f"attn_post{tag}", "attn_post", {"max_rows": prefill_rows, "kv_format": fmt},
                    lambda c=fmt: dense.compile_qwen_dense_post_aot(g, max_rows=prefill_rows, kv_format=c)))
    for rows in dict.fromkeys((decode_rows, prefill_rows)):
        out += [
            (f"gdn_m{rows}", "gdn", {"max_rows": rows, "norm_dtype": str(norm_dtype)},
             lambda r=rows: dense.compile_qwen_dense_gdn_aot(g, max_rows=r, norm_dtype=norm_dtype)),
            (f"full_gqa_m{rows}", "full_gqa", {"max_rows": rows, "max_splits": 1},
             lambda r=rows: dense.compile_qwen_dense_full_gqa_aot(g, max_rows=r, max_splits=1)),
            (f"attn_o_m{rows}", "attn_o", {"max_rows": rows},
             lambda r=rows: dense.compile_qwen_dense_attn_o_aot(g, max_rows=r)),
            (f"ffn_m{rows}", "ffn", {"max_rows": rows},
             lambda r=rows: dense.compile_qwen_dense_ffn_aot(g, max_rows=r)),
        ]
        out += [
            (f"full_gqa_kv_fp8_m{rows}", "full_gqa", {"max_rows": rows, "max_splits": 1, "kv_format": "fp8"},
             lambda r=rows: dense.compile_qwen_dense_full_gqa_aot(g, max_rows=r, max_splits=1, kv_format="fp8")),
        ]
        if g.name == "qwen38_27b":
            out.extend(qwen_dense_fp8_programs(g, rows))
    return out


def context_split_programs(g, decode_rows: int, max_context: int):
    """Opt-in K1 primitives only; never change a serving table by default."""
    from b12x.integration.cuteafd import context_split as split

    v4 = hasattr(g, "o_groups")
    pooled = v4 or hasattr(g, "index_kpool")
    k = g.index_topk // getattr(g, "index_kpool", 1)
    pages = -(-max_context // (4 if pooled else 1) // PAGE_ROWS)
    out = [
        (f"scored_index_topk_decode_m{decode_rows}", "scored_index_topk",
         {"max_rows": decode_rows, "max_pages": pages, "mode": "decode"},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot, g,
             stem=f"scored_index_topk_decode_m{decode_rows}", scored_logical=True,
             max_rows=decode_rows, max_pages=pages)),
        ("dsa_candidate_merge", "dsa_candidate_merge", {"topk": k},
         lambda: split.compile_dsa_candidate_merge_aot(topk=k)),
        ("lse_combine2", "lse_combine2", {"heads": g.heads // 2, "has_sink": v4},
         lambda: split.compile_lse_combine2_aot(heads=g.heads // 2, has_sink=v4)),
    ]
    # Both SM120 products share the same table; select its explicit split
    # variant once at load, not whichever GPU happened to run the exporter.
    # Split plans per (SM count, row cap): the full decode rows, plus the small buckets a C1
    # verify step runs (one sequence of 1-8 rows), which plan more splits so a few rows still
    # fill the SMs. One variant per distinct split count; each records every (SM count, row cap)
    # it serves, and the engine picks per captured graph's rows (static per graph shape). Both
    # SM120 products share the table; never chosen by the exporting GPU.
    caps = sorted({cap for cap in (1, 8) if cap < decode_rows} | {decode_rows})
    plans = {(sms, cap): split.sparse_mla_partial_split_plan(
        g, max_rows=cap, head_count=g.heads // 2, sm_count=sms) for sms in (170, 188) for cap in caps}
    for begin in (0, g.heads // 2):
        for splits in sorted(set(plans.values())):
            served = sorted(key for key, s in plans.items() if s == splits)
            sms_served = sorted({sm for sm, _ in served})
            out.append((f"sparse_mla_partial_h{begin}_s{splits}_m{decode_rows}", "sparse_mla_partial",
                        {"max_rows": decode_rows, "head_begin": begin, "head_count": g.heads // 2,
                         "num_splits": splits, "device_sm_counts": sms_served,
                         "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served}},
                        functools.partial(split.compile_sparse_mla_partial_aot, g, max_rows=decode_rows,
                            head_begin=begin, head_count=g.heads // 2, num_splits=splits)))
    layouts = [("index", 128, 64, 8448)]
    layouts += ([("swa", 584, 256, 149760), ("c4", 584, 64, 37440)] if v4 else
                [("kv", g.record_bytes, g.page_rows, g.kv_page_bytes)])
    for kind, row_bytes, page_rows, page_bytes in layouts:
        out.append((f"paged_staging_gather_{kind}", "paged_staging_gather",
                    {"row_bytes": row_bytes, "page_rows": page_rows, "page_bytes": page_bytes},
                    lambda rb=row_bytes, pr=page_rows, pb=page_bytes:
                        split.compile_paged_staging_gather_aot(row_bytes=rb, page_rows=pr, page_bytes=pb)))
    if hasattr(g, "index_kpool") and not v4:
        # GLM Flash: one GPU's selection over its own allocation units (dense rows, its picks of
        # the merged top-k pools, the open tail pool on its owner).
        from b12x.integration.cuteafd import glmf
        out.append(("index_expand_owned", "index_expand", {"owned": True},
                    lambda: glmf.compile_glmf_index_expand_owned_aot(g)))
    return out


def context_split_kv_variants(g, decode_rows: int, max_context: int, kv_caches):
    """GLM 5.x / GLM 5.3 Flash (NoPE) ``context_split_programs``' partials and record gather
    per K2 record of ``kv_caches`` (the index gather and merges are format-independent)."""
    rope = not hasattr(g, "index_kpool")
    return (mla_kv_variants([item for item in context_split_programs(g, decode_rows, max_context)
                             if item[1] == "sparse_mla_partial"], kv_caches, rope)
            + mla_gather_kv_variants("paged_staging_gather_kv", kv_caches, rope))


def context_split_wide_decode_programs(g, decode_rows: int, wide_rows: int, max_context: int):
    """Capacity-scoped m128 context-split decode programs preserving m64 split plans."""
    if wide_rows <= decode_rows:
        return []
    from b12x.integration.cuteafd import context_split as split
    from live_programs import _shared

    r = int(wide_rows)
    v4 = hasattr(g, "o_groups")
    pooled = v4 or hasattr(g, "index_kpool")
    pages = -(-max_context // (4 if pooled else 1) // PAGE_ROWS)
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode"},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot, g,
             stem=f"scored_index_topk_decode_m{r}", scored_logical=True,
             max_rows=r, max_pages=pages)),
    ]
    plans = _shared.context_split_partial_plans(g, r, half)
    for begin in (0, half):
        for splits in sorted(set(plans.values())):
            served = sorted(key for key, s in plans.items() if s == splits)
            sms_served = sorted({sm for sm, _ in served})
            out.append((f"sparse_mla_partial_h{begin}_s{splits}_m{r}", "sparse_mla_partial",
                        {"max_rows": r, "head_begin": begin, "head_count": half,
                         "num_splits": splits, "device_sm_counts": sms_served,
                         "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served}},
                        functools.partial(split.compile_sparse_mla_partial_aot, g, max_rows=r,
                                          head_begin=begin, head_count=half, num_splits=splits)))
    return out


def context_split_wide_kv_variants(g, decode_rows: int, wide_rows: int, max_context: int, kv_caches):
    """GLM 5.3 / GLM 5.3 Flash (NoPE) m128 context-split partial KV variants."""
    if wide_rows <= decode_rows:
        return []
    rope = not hasattr(g, "index_kpool")
    # BMS pages verify at most 64 rows a step (one open page per request): no wide BMS programs.
    non_bms = [kv for kv in kv_caches if kv not in MLA_BMS_KV_CACHES]
    return mla_kv_variants([item for item in context_split_wide_decode_programs(g, decode_rows, wide_rows, max_context)
                            if item[1] == "sparse_mla_partial"], non_bms, rope)


def dense_family_scopes(families):
    requested = set((families if families is not None else "kimik3").split(","))
    order = (
        "kimik3", "glm", "glm54", "glmf", "step5", "muse", "ml4", "inkling2",
        "hy4f", "hy4", "ernie55f", "ergo", "qwen4moe", "v41", "nemochonk", "glimmer", "ling33", "v41_fitq",
    )
    if not requested or requested - set(order):
        raise ValueError(f"--dense-trellis-families takes {', '.join(order[:-1])} and/or {order[-1]}")
    return tuple(name for name in order if name in requested)


NEMOCHONK_GEOMETRIES = ("nemochonk_nano", "nemochonk_nano2", "nemochonk_flash", "nemochonk_flash2")
GLIMMER_GEOMETRIES = ("glimmer", "glimmer2")

VALID_GEOMETRIES = frozenset((
    "flash", "flash2", "pro", "pro2", "glm", "glm2", "mimo", "mimo2", "mimop",
    "mimop2", "mimof", "mimof2", "glmf", "glmf2", "qwen4", "qwen42", "qwen35", "qwen38",
    "step5", "step52", "muse", "muse2", *GLIMMER_GEOMETRIES, "ml4", "expert_partial", "expert_reply", *ERGO_AOT_FAMILIES,
    "native_experts", "minimax", "inkling2", "inkling2_mini",
    "qwen4moe", "qwen4moe2", "qwen4moe_fp8",
    "hy4f", "hy4f2", "hy4", "hy42", "glm_stage", "glm2_stage", "glm54", "glm54_tp2", "glmf_stage",
    "glmf2_stage", "dense_trellis_k6", "kimi_split", "kimik3", "kimik31", "native_attention", "nvfp4_w4a16", "ernie55f", "lfm3",
    "ling3", "ling32", "ling33", "fitq2_fq6_vision", *NEMOCHONK_GEOMETRIES,
))


def minimax_programs():
    from b12x.integration.cuteafd.dense_mxfp8 import (
        compile_dense_mxfp8_quant_aot, compile_dense_mxfp8_aot)

    # Unique full-layer projections from the vendor's MXFP8 checkpoint headers.
    shapes = ((6144, 8192), (6144, 512), (6144, 128), (8192, 6144),
              (6144, 12288), (12288, 6144), (6144, 3072), (3072, 6144))
    result = []
    # Append rank-local slices without changing any whole-owner entry.
    partial_shapes = ((6144, 4096), (6144, 256), (6144, 6144),
                      (6144, 1536), (4096, 6144), (1536, 6144))
    for k, n in shapes + partial_shapes:
        params = dict(input_features=k, output_features=n, encoding="mxfp8",
                      sharded_side=1, input_dtype="bf16", rotation_count=1,
                      max_rows=4096, decode="auto")
        result.append((f"mxfp8_k{k}_n{n}_s1_a8", "dense_mxfp8", params,
                       functools.partial(compile_dense_mxfp8_aot, **params)))
    for k in sorted({k for k, _ in shapes}) + sorted({k for k, _ in partial_shapes} - {k for k, _ in shapes}):
        params = dict(input_features=k, input_dtype="bf16", rotation_count=1,
                      max_rows=4096)
        result.append((f"quant_k{k}_bf16_a8", "dense_mxfp8_quant", params,
                       functools.partial(compile_dense_mxfp8_quant_aot, **params)))
    return result


QWEN4MOE_ROUTED_CAPACITIES = (64, 128, 2048, 2752, 4096)


# The MC compact-core seams `qwen4moe_core.program_inventory(include_compact=True)` adds.
QWEN4MOE_COMPACT_CORE_NAMES = (
    "qwen4moe_attn_gate", "qwen4moe_attn_pack", "qwen4moe_gdn_projected_m128", "qwen4moe_gdn_projected_m4096",
    "qwen4moe_gdn_projected_m64", "qwen4moe_shared_act", "qwen4moe_shared_gate",
)


# The 14 exact SM120 two-GPU head-split BF16 stems (`qwen4moe_core.head_split_program_inventory`).
QWEN4MOE_HEAD_SPLIT_NAMES = (
    "qwen4moe2_attn_o_m4096", "qwen4moe2_attn_o_m64",
    "qwen4moe2_attn_post_c", "qwen4moe2_attn_post_c_kv_fp8",
    "qwen4moe2_attn_projection_m4096", "qwen4moe2_attn_projection_m64",
    "qwen4moe2_gdn_commit", "qwen4moe2_gdn_m4096", "qwen4moe2_gdn_m64",
    "qwen4moe2_shared",
    "qwen4moe2_sparse_gqa_kv_fp8_m4096", "qwen4moe2_sparse_gqa_kv_fp8_m64",
    "qwen4moe2_sparse_gqa_m4096", "qwen4moe2_sparse_gqa_m64",
)


def qwen4moe_work(geometries, capability):
    """Existing native Qwen4 MoE factories, with distinct static compile labels.

    A routed public name is derived only after the actual object is compiled,
    from its complete rank receipt; distinct static labels namespace generated
    host symbols and remain stable across cache hits and parallel export.
    """
    items = []
    if "qwen4moe" in geometries:
        if capability != 120:
            raise ValueError("Qwen4 MoE core exports require SM120")
        from b12x.integration.cuteafd import qwen4moe_core
        compile_qwen4moe_core = qwen4moe_core.compile_qwen4moe_core
        # Pre-BMS pins expose neither `BMS_KV_SUFFIXES` nor `gqa_bms_seal` on `qwen4moe_core`
        # and omit BMS entries cleanly; a BMS-capable pin must accept `include_bms=True` and
        # return every BMS core program (any missing parameter, error, or dropped entry fails).
        # On S1 RHT-capable pins (`RHT_BMS_KV_SUFFIXES` exposed), request `include_rht128=True`
        # and retain ONLY the PR 1 wired `i4mr` programs (+3; `i8:i4mr` stays unexported/fail-closed;
        # base `i4m` sealers are reused without duplicating sealer cubins).
        # Pins whose inventory accepts `include_compact` also export the MC compact-core
        # (K8/K6 trellis view) projection seams; every older pin's inventory is unchanged.
        compact = ({"include_compact": True}
                   if "include_compact" in inspect.signature(qwen4moe_core.program_inventory).parameters else {})
        has_rht128 = hasattr(qwen4moe_core, "RHT_BMS_KV_SUFFIXES")
        if has_rht128 or hasattr(qwen4moe_core, "BMS_KV_SUFFIXES") or hasattr(qwen4moe_core, "gqa_bms_seal"):
            if has_rht128:
                inventory = qwen4moe_core.program_inventory(include_bms=True, include_rht128=True, index_tail=True, **compact)
            else:
                inventory = qwen4moe_core.program_inventory(include_bms=True, index_tail=True, **compact)
            bms_suffixes = getattr(qwen4moe_core, "BMS_KV_SUFFIXES", {})
            expected_bms = [
                f"qwen4moe_{stem}"
                for tag in bms_suffixes.values()
                for stem in (
                    f"attn_post_c{tag}",
                    f"sparse_gqa{tag}_m64",
                    f"sparse_gqa{tag}_m4096",
                    f"bms_seal{tag}",
                    f"bms_seal_from{tag}",
                )
            ]
            missing_bms = [name for name in expected_bms if name not in inventory]
            if not expected_bms or missing_bms:
                raise ValueError(
                    "qwen4moe BMS-capable pin returned incomplete BMS core inventory"
                    + (f": missing {missing_bms}" if missing_bms else ": empty BMS_KV_SUFFIXES")
                )
            if has_rht128:
                rht_suffixes = getattr(qwen4moe_core, "RHT_BMS_KV_SUFFIXES", {})
                if "i4mr" not in rht_suffixes:
                    raise ValueError("qwen4moe RHT_128 pin missing 'i4mr' in RHT_BMS_KV_SUFFIXES")
                i4mr_tag = rht_suffixes["i4mr"]
                expected_rht = [
                    f"qwen4moe_attn_post_c{i4mr_tag}",
                    f"qwen4moe_sparse_gqa{i4mr_tag}_m64",
                    f"qwen4moe_sparse_gqa{i4mr_tag}_m4096",
                ]
                missing_rht = [name for name in expected_rht if name not in inventory]
                if missing_rht:
                    raise ValueError(
                        f"qwen4moe RHT_128 pin returned incomplete i4mr core inventory: missing {missing_rht}"
                    )
                # Exclude unpromoted rotated layouts (e.g. i8:i4mr) until wired & qualified.
                excluded_rht_tags = tuple(
                    tag for fmt, tag in rht_suffixes.items() if fmt != "i4mr"
                )
                inventory = {
                    name: spec
                    for name, spec in inventory.items()
                    if not any(tag in name for tag in excluded_rht_tags)
                }
        else:
            inventory = qwen4moe_core.program_inventory(index_tail=True, **compact)
        if compact:
            missing_compact = [name for name in QWEN4MOE_COMPACT_CORE_NAMES if name not in inventory]
            if missing_compact:
                raise ValueError(f"qwen4moe compact-core pin returned incomplete inventory: missing {missing_compact}")
        for name, (capacity, _) in inventory.items():
            suffix = name.removeprefix("qwen4moe_")
            items.append(("qwen4moe", suffix, suffix, {"max_rows": capacity},
                          functools.partial(compile_qwen4moe_core, name)))
    if "qwen4moe2" in geometries:
        if capability != 120:
            raise ValueError("Qwen4 MoE head-split exports require SM120")
        from b12x.integration.cuteafd import qwen4moe_core
        if not hasattr(qwen4moe_core, "head_split_program_inventory"):
            raise ValueError("qwen4moe2 requires a SparkInfer pin providing qwen4moe_core.head_split_program_inventory")
        head_split = qwen4moe_core.head_split_program_inventory(include_live=False)
        missing_hs = [name for name in QWEN4MOE_HEAD_SPLIT_NAMES if name not in head_split]
        extra_hs = sorted(set(head_split) - set(QWEN4MOE_HEAD_SPLIT_NAMES))
        if missing_hs or extra_hs:
            raise ValueError(
                f"qwen4moe2 head-split inventory mismatch: missing={missing_hs}, extra={extra_hs}"
            )
        compile_qwen4moe_core = qwen4moe_core.compile_qwen4moe_core
        for name, (capacity, _) in head_split.items():
            suffix = name.removeprefix("qwen4moe2_")
            items.append(("qwen4moe2", suffix, suffix, {"max_rows": capacity},
                          functools.partial(compile_qwen4moe_core, name)))
    if "qwen4moe_fp8" in geometries:
        from b12x.integration.cuteafd._qwen4moe_topology import program_inventory
        from b12x.integration.cuteafd.qwen4moe_w8a8 import compile_qwen4moe_w8a8_aot
        for spec in program_inventory(capacities=QWEN4MOE_ROUTED_CAPACITIES):
            params = {key: spec[key] for key in ("max_rows", "units_per_expert", "owned_units")}
            rows, units, owned = params.values()
            suffix = f"fp8_r{rows}_u{units}_n{owned}"
            items.append(("qwen4moe", suffix, "routed_w8a8", params,
                          functools.partial(compile_qwen4moe_w8a8_aot, **params)))
    return items


@functools.lru_cache(maxsize=1)
def _qwen4moe_rank_bindings():
    from b12x.integration.cuteafd._qwen4moe_topology import topology_bindings
    return topology_bindings()


def _require_rank_bindings(label, geometry):
    units, owned = geometry["units_per_expert"], geometry["owned_units"]
    bindings = _qwen4moe_rank_bindings().get((units, owned))
    if not bindings:
        raise ValueError(f"{label}: no rank topology bindings")
    return bindings


def _qwen4moe_receipt_name(digest):
    return "qwen4moe_fp8_" + base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")


def qwen4moe_routed_receipt(output, label, capability, geometry, abi, scratch, checked, expected_object_sha):
    """Seal the actual AOT object, ABI, rank maps and physical target, not the prior standalone receipt."""
    object_file = f"{label}.o"
    blob = (output / object_file).read_bytes()
    machine = {120: 62, 121: 183}[capability]
    if (blob[:6] != b"\x7fELF\x02\x01" or len(blob) < 64
            or struct.unpack_from("<HH", blob, 16) != (1, machine)):
        raise ValueError(f"{label}: not a host-correct ELF64 relocatable")
    # CUDA device images are little-endian ELF64 e_machine=190, as checked by
    # the native standalone rank exporter. Bind the observed target flags.
    flags = []
    offset = 0
    while (offset := blob.find(b"\x7fELF", offset)) != -1:
        if (blob[offset + 4:offset + 7] == b"\x02\x01\x01"
                and len(blob) - offset >= 64
                and struct.unpack_from("<H", blob, offset + 18)[0] == 190):
            flags.append(struct.unpack_from("<I", blob, offset + 48)[0])
        offset += 4
    if not flags or any((flag >> 8) & 0xFF != capability for flag in flags):
        raise ValueError(f"{label}: invalid embedded CUDA target flags {flags}")
    object_sha = hashlib.sha256(blob).hexdigest()
    if object_sha != expected_object_sha:
        raise ValueError(f"{label}: AOT object changed during export")
    bindings = _require_rank_bindings(label, geometry)
    receipt = {
        "schema": "qwen4moe.union-rank-program.v1",
        "label": label,
        "arch": capability,
        "rank_bindings": bindings,
        "geometry": geometry,
        "abi": abi,
        "scratch_bytes": scratch,
        "header": checked,
        "header_sha256": hashlib.sha256((output / f"{label}.h").read_bytes()).hexdigest(),
        "object_sha256": object_sha,
        "cuda_elf_flags": flags,
    }
    raw = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    name = _qwen4moe_receipt_name(digest)
    receipt_file = f"{label}.rank-receipt.json"
    (output / receipt_file).write_bytes(raw)
    return name, {"arch": capability, "rank_geometry": geometry,
                  "receipt_sha256": digest, "object_sha256": object_sha}, {
                      "object_file": object_file, "rank_receipt_file": receipt_file}


def validate_program_name(stem: str) -> str:
    encoded = stem.encode("utf-8")
    if not encoded or len(encoded) >= NATIVE_PROGRAM_NAME_MAX:
        raise ValueError(
            f"{stem}: native program name is {len(encoded)} UTF-8 bytes; "
            f"must be 1..{NATIVE_PROGRAM_NAME_MAX - 1} bytes to fit "
            f"cuteafd_dsv4_program_info_t.name[{NATIVE_PROGRAM_NAME_MAX}]"
        )
    return stem


def program_stem(family: str, suffix: str, op: str) -> str:
    stem = (suffix if family == "kimi_split" else
            f"exlr8_dense_{suffix}" if family == "minimax" and op in ("dense_mxfp8", "dense_mxfp8_quant")
            else f"{family}_{suffix}")
    return validate_program_name(stem)


def program_identity(family: str, suffix: str, op: str, params: dict, label: str,
                     plan_sms, capacity: int, device: list[int], diagnostic: bool, recipe) -> dict:
    """Per-program cache identity: only what determines the compiled object.

    Build kind selects which programs are exported, never how any single program
    compiles, so WIP and release share one cache entry per program.
    """
    return {
        "exporter": "export_b12x_dsv4_aot.py",
        "family": family,
        "suffix": suffix,
        "op": op,
        "params": params,
        "label": label,
        "plan_sms": plan_sms,
        "capacity": capacity,
        "device": device,
        "diagnostic": diagnostic,
        "recipe": recipe,
    }


def require_p3c_k3_kv():
    """Reject older pins before publishing or compiling any candidate entries."""
    try:
        from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, SWA_INT_FORMATS
        from b12x.integration.cuteafd.pointwise import compile_pack_int_kv_plane_aot
        supported = (GQA_INT_FORMATS == ("i8", "i8:i4", "i4")
                     and SWA_INT_FORMATS == ("i8",)
                     and callable(compile_pack_int_kv_plane_aot))
    except (ImportError, AttributeError):
        supported = False
    if not supported:
        raise SystemExit("--p3c-k3-kv needs the K3 kernels in the verified sparkinfer pin")


def validated_geometries(args, props):
    """Check private export scope before loading the compiler dependencies."""
    geometries = list(dict.fromkeys(name.strip() for name in args.geometry.split(",") if name.strip()))
    if "ling33" in geometries:
        if args.context_split_only or (props.major, props.minor) != (12, 0):
            raise ValueError("Ling-3.3 requires the SM120 coordinator without context-split ONLY")
        # m64 and m128 are reserved decode stems in both fork inventories.
        if args.decode_rows > 128 or args.prefill_rows in (64, 128):
            raise ValueError("Ling-3.3 supports up to 128 decode rows and reserves m64/m128 for decode")
    if getattr(args, "wip_nano_reply", False):
        if (os.environ.get("CUTEAFD_BUILD_KIND") != "development"
                or (props.major, props.minor) != (12, 1)
                or "expert_reply" not in geometries or args.only is not None):
            raise ValueError("--wip-nano-reply requires the development SM121 expert reply table")
    if getattr(args, "ergo_bms_only", False):
        if (geometries != ["ergo_attention"] or (props.major, props.minor) != (12, 0)
                or args.only is not None or args.live_rows or args.context_split != "off"):
            raise ValueError("--ergo-bms-only requires unfiltered SM120 ergo_attention without live rows")
    # CMake checks the WIP environment and records the opt-in in the export argv.
    if getattr(args, "wip_ergo_bms", False):
        if (os.environ.get("CUTEAFD_BUILD_KIND") != "development"
                or (props.major, props.minor) != (12, 0)
                or set(geometries) != {*ERGO_AOT_FAMILIES, "dense_trellis_k6", "expert_reply"}
                or args.dense_trellis_families != "ergo" or args.context_split != "off"
                or args.only is not None or args.ergo_bms_only or args.allow_nondeterministic_dsa_topk
                or globals().get("_placement_mode") or globals().get("_catalog_only")
                or globals().get("_selected_object_labels") is not None or globals().get("_program_records") is not None):
            raise ValueError("--wip-ergo-bms requires the complete SM120 Ergo WIP coordinator")
    return geometries


def build_worklist(args, props):
    """Build the deterministic manifest header and program worklist for args/props."""
    geometries = validated_geometries(args, props)
    if getattr(args, "p3c_k3_kv", False):
        require_p3c_k3_kv()
    from export_b12x_p3d_k3 import FAMILIES as p3d_families, require_p3d_k3
    p3d_geometries = [family for family in geometries if family in p3d_families]
    require_p3d_k3(p3d_geometries)
    import torch
    from b12x.integration.cuteafd import (
        FLASH, GLM53, GLM53_FLASH, MIMO_V2_FLASH, MIMO_V26_FLASH, MIMO_V26_PRO, PRO, QWEN35_9B, QWEN38_27B, QWEN38_FLASH_NEXT,
    )

    try:
        dense_families = dense_family_scopes(args.dense_trellis_families)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    v41_only_codes = ()
    fitq_dense_codes = args.fitq_dense_codes.split(",") if args.fitq_dense_codes else ()
    if fitq_dense_codes:
        from export_b12x_dense_trellis_k6_aot import fitq_extra_families
        try:
            fitq_extra_families(dense_families, fitq_dense_codes)
        except ValueError as error:
            raise SystemExit(f"--fitq-dense-codes: {error}") from error
        if "dense_trellis_k6" not in geometries:
            raise SystemExit("--fitq-dense-codes needs the geometry dense_trellis_k6")
    kimi_kda = None
    if any(name in geometries for name in ("kimik3", "kimik31")):
        from b12x.integration.cuteafd import KDAGeometry
        kimi_kda = KDAGeometry(hidden=7168, kda_heads=96).head_split(2)
    selected = set(args.only.split(",")) if args.only else None
    kv_caches = geometry_kv_caches(args.mla_kv_caches, geometries, args.context_split != "off")
    for name, caches in kv_caches.items():
        check_kimi_hy4_kv_caches(caches, [name])
    # Only a K3/K3.1 stock packed writer needs the #2b ABI. Context-only,
    # Kimi split and Hy4-only exports remain independent, as do --only lists
    # that cannot emit a packed integer writer.
    if not args.context_split_only and any(name in ("kimik3", "kimik31") for name in geometries):
        packed_caches = dict.fromkeys(kv for name in ("kimik3", "kimik31") for kv in kv_caches.get(name, ()))
        packed_records = [(cache, tag) for cache, tag in mla_int_records(packed_caches)
                          if selected is None or f"mla_packed_rank_norm_{tag}_m4096" in selected]
        if packed_records:
            from export_b12x_kimi_split_aot import check_stock_integer_rank_norm_abi
            try:
                check_stock_integer_rank_norm_abi(packed_records)
            except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
                raise SystemExit(str(exc)) from exc
    manifest = {
        "schema": 1,
        "families": {},
        "family_capacities": {},
        "capacities": {"decode_rows": args.decode_rows, "prefill_rows": args.prefill_rows,
                       "max_context": args.max_context},
        "sparkinfer_revision": _pinned_sparkinfer.REVISION,
        "capability": [props.major, props.minor],
        "programs": [],
    }
    if getattr(args, "ergo_bms_only", False):
        from export_b12x_ergo_aot import private_bms_work
        manifest["diagnostic_schema"] = manifest.pop("schema")
        manifest["non_shipping_diagnostic"] = True
        return manifest, private_bms_work()
    work = []
    nemo = [name for name in geometries if name in NEMOCHONK_GEOMETRIES]
    for name in geometries:
        if name in NEMOCHONK_GEOMETRIES:
            if (props.major, props.minor) != (12, 0):
                raise ValueError("NemoChonk serving programs require SM120")
            import export_b12x_nemochonk_aot as nc
            manifest["families"][name] = nc.manifest_family_metadata(
                geometry=name.removeprefix("nemochonk_"), kv_formats=nc.SERVING_KV_FORMATS,
                core_views=("original",), decode_rows=nc.SUPPORTED_DECODE_ROWS,
                prefill_rows=nc.PREFILL_ROWS, max_context=nc.DEFAULT_MAX_CONTEXT)
            manifest["family_capacities"][name] = {"max_context": nc.DEFAULT_MAX_CONTEXT}
            # Build a single union because TP1 and TP2 share program names.
            if name == nemo[0]:
                work += nc.serving_programs(tuple(n.removeprefix("nemochonk_") for n in nemo))
            continue
        if name == "lfm3":
            if (props.major, props.minor) != (12, 0):
                raise ValueError("LFM3 requires the SM120 RTX coordinator")
            import lfm3_programs
            capacities = lfm3_programs.manifest_capacities(args.decode_rows, args.prefill_rows)
            manifest["families"][name] = capacities
            work += [(name, *item) for item in lfm3_programs.programs(**capacities)]
            continue
        if name == "ernie55f":
            continue  # append target standalone ops after existing families
        if name in ("qwen4moe", "qwen4moe2", "qwen4moe_fp8"):
            continue  # append the opt-in MoE family after existing programs
        if name == "fitq2_fq6_vision":
            manifest["families"][name] = {"abi_version": 1}
            work.extend((name, *item) for item in v41_fitq_vision_programs())
            continue
        if name == "ling33":
            from live_programs import ling33
            for namespace, tp in (("ling33", 1), ("ling332", 2)):
                manifest["families"][namespace] = {"tp": tp, "mla_heads": 64}
                manifest["family_capacities"][namespace] = {"max_context": min(args.max_context, 1 << 20)}
            work.extend(ling33.programs(live=False, prefill_rows=args.prefill_rows))
            continue
        if name in ("ling3", "ling32"):
            continue  # append the opt-in Ling-3.2-flash family after existing programs
        if name == "native_experts":
            from spark_packages import native_spark_artifacts
            from b12x.moe._shared.kernels.v4_stream_pipeline import compile_v4_stream_segments_aot
            shapes = {"v41": (5120, 384), "dsv4f": (4096, 256), "dsv4p": (7168, 384)}
            families = tuple(filter(None, args.native_expert_families.split(",")))
            if not families or set(families) - shapes.keys():
                raise ValueError("invalid native segment expert families")
            manifest["families"][name] = {"max_rows": 8192, "row_addresses": True}
            for family in families:
                hidden, experts = shapes[family]
                widths = sorted({a.logical for artifacts in native_spark_artifacts(family).values() for a in artifacts})
                for width in widths:
                    work.append((name, f"{family}_w{width}_segments", "native_experts", {"max_rows": 8192},
                        lambda h=hidden, e=experts, w=width, f=family: compile_v4_stream_segments_aot(
                            hidden=h, intermediate=w, experts=e, topk=6, scale_codes=f == "v41")))
                    # Compressed (FP8/NVFP4) merged replies: the pipeline alone, then
                    # each member's expert_reply_native producer (release-only, as they are).
                    if os.environ.get("CUTEAFD_BUILD_KIND", "development") == "release":
                        from native_reply import compile_native_segments_core_aot
                        work.append((name, f"{family}_w{width}_segments_core", "native_experts", {"max_rows": 8192},
                            lambda h=hidden, e=experts, w=width, f=family: compile_native_segments_core_aot(
                                hidden=h, intermediate=w, experts=e, topk=6, scale_codes=f == "v41")))
            continue
        if name == "native_attention":
            manifest["families"][name] = {"scale_block": 128, "decode_rows": 64}
            work += [(name, *item) for item in native_attention_programs()]
            work += [(name, *item) for item in native_attention_prefill_programs()]
            work += [(name, *item) for item in native_attention_wide_decode_programs()]
            continue
        if name in ("glmf_stage", "glmf2_stage"):
            g = GLM53_FLASH
            if name == "glmf2_stage":
                g = dataclasses.replace(g, name="glmf_tp2", heads=g.heads // 2,
                    kda_heads=g.kda_heads // 2, dense_inter=g.dense_inter // 2,
                    moe_inter=g.moe_inter // 2)
            manifest["families"][name] = dataclasses.asdict(g)
            if name == "glmf2_stage" and "glmf_stage" not in geometries:
                manifest["families"]["glmf_stage"] = dataclasses.asdict(GLM53_FLASH)
            work += glmf_stage_worklist(name, g, GLM53_FLASH,
                max(args.decode_rows, args.glmf_wide_decode_rows), args.prefill_rows,
                "glmf_stage" in geometries, kv_caches[name])
            continue
        if name in ("glm54", "glm54_tp2"):
            import glm54_programs
            if args.context_split_only:
                raise SystemExit("GLM 5.4 programs cannot be exported with context-split ONLY")
            extent = geometry_context(name, args.max_context)
            manifest["families"][name] = dataclasses.asdict(glm54_programs.geometries(name)[""])
            manifest["family_capacities"][name] = {"max_context": extent}
            records = [("", "fp8")] + [(f"_kv{MLA_KV_FORMATS[kv][0][0]}", MLA_KV_FORMATS[kv][0][1])
                                       for kv in kv_caches[name] if kv != "fp8"]
            work += [(name, *item) for item in glm54_programs.programs(
                name, args.decode_rows, args.prefill_rows, extent, records, context_split=args.context_split == "on")]
            if name == "glm54":
                work += [(name, *item) for item in mla_bms_seal_programs(name, kv_caches[name], rope=True)]
            continue
        if name in ("glm_stage", "glm2_stage"):
            g = glm_stage_geometry(GLM53, name == "glm2_stage")
            manifest["families"][name] = dataclasses.asdict(g)
            work += [(name, *item) for item in glm_stage_programs(g, args.decode_rows, args.prefill_rows, kv_caches[name])]
            continue
        if name == "kimi_split":
            from export_b12x_kimi_split_aot import programs as kimi_split_programs
            manifest["families"][name] = {"abi_version": 1}
            work += [(name, suffix, "kimi_split", {"max_rows": capacity}, thunk)
                     for suffix, thunk, capacity in kimi_split_programs(mla_int_records(kv_caches[name]))]
            continue
        if name == "expert_reply":
            from b12x.moe._shared.kernels.w4a16.expert_reply import (compile_expert_reply_aot,
                compile_expert_reply_reduce_aot)
            manifest["families"][name] = {"fp8_block": 32, "nvfp4_block": 16}
            for suffix, quantize, stage in (("quantize", True, False), ("dequantize", False, False), ("stage", False, True)):
                work.append((name, suffix, "expert_reply", {"max_rows": args.prefill_rows},
                             lambda q=quantize, s=stage: compile_expert_reply_aot(quantize=q, stage=s)))
            if os.environ.get("CUTEAFD_BUILD_KIND", "development") == "release":
                work += [(name, *item) for item in exl3_reply_programs(args.prefill_rows)]
                from native_reply import compile_native_reply_aot
                for width in (2048, 2560, 3072, 3584, 4096, 4608, 5120, 6144, 7168, 8192):
                    for format in (1, 2):
                        work.append((name, f"native_h{width}_{format}", "expert_reply",
                                     {"max_rows": args.prefill_rows},
                                     lambda w=width, f=format: compile_native_reply_aot(w, f)))
            nano_reply = getattr(args, "wip_nano_reply", False)
            if nano_reply or os.environ.get("CUTEAFD_BUILD_KIND") == "release":
                from b12x.integration.cuteafd.expert_reply import compile_fp8_reply_aot
                from b12x.integration.cuteafd.fp8_moe import GEOMETRIES as FP8_GEOMETRIES
                targets = [FP8_GEOMETRIES["nemochonk_nano"]] if nano_reply else FP8_GEOMETRIES.values()
                for width, topk in sorted({(g.hidden, g.top_k) for g in targets}):
                    for format in (1, 2):
                        for segmented in (False, True):
                            suffix = f"fp8_h{width}_k{topk}_{format}" + ("_segmented" if segmented else "")
                            work.append((name, suffix, "expert_reply", {"max_rows": args.prefill_rows},
                                lambda w=width, k=topk, f=format, s=segmented:
                                    compile_fp8_reply_aot(hidden=w, top_k=k, format=f, row_addresses=s)))
            work.append((name, "reduce", "expert_reply", {"max_rows": args.prefill_rows},
                         compile_expert_reply_reduce_aot))
            continue
        if name in ERGO_AOT_FAMILIES:
            from export_b12x_ergo_aot import programs as ergo_programs
            manifest["families"][name] = ({"hidden": 8192, "head_dim": 128, "kv_heads": 8, "query_heads": 64}
                                          if name == "ergo_attention" else
                                          {"hidden": 8192, "experts": 256, "top_k": 8, "intermediate": 4096})
            work += [(name, *item) for item in ergo_programs(
                name, props.major * 10 + props.minor, args.prefill_rows)]
            continue
        if name == "expert_partial":
            from export_b12x_expert_partial_aot import programs as partial_programs
            manifest["families"][name] = {"width": args.expert_partial_width,
                                          "topk": args.expert_partial_topk}
            work += [(name, *item) for item in partial_programs(
                args.expert_partial_width, args.expert_partial_topk, args.prefill_rows)]
            continue
        if name in ("muse", "muse2"):
            from export_b12x_muse_aot import programs as muse_programs
            heads = 128 if name == "muse" else 64
            manifest["families"][name] = {"heads": heads, "kv_heads": heads // 8, "head_dim": 64,
                                           "hidden": 8192, "window": 2048}
            work += [(name, *item) for item in muse_programs(heads, args.prefill_rows, p3c_k3_kv=getattr(args, "p3c_k3_kv", False))]
            continue
        if name in GLIMMER_GEOMETRIES:
            if (props.major, props.minor) != (12, 0):
                raise SystemExit("Muse-Glimmer attention exports require the SM120 RTX coordinator")
            from export_b12x_muse_glimmer_aot import (
                family_metadata as glimmer_family_metadata,
                programs as glimmer_programs,
                validate_export_capacities as validate_glimmer_capacities,
            )
            try:
                validate_glimmer_capacities(decode_rows=args.decode_rows, prefill_rows=args.prefill_rows)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            tp = 1 if name == "glimmer" else 2
            manifest["families"][name] = glimmer_family_metadata(tp)
            work += [(name, *item) for item in glimmer_programs(tp, args.prefill_rows)]
            continue
        if name == "ml4":
            from b12x.integration.cuteafd.mistral_large4 import ML4, ML4_TP2
            extent = geometry_context(name, args.max_context)
            manifest["families"][name] = dataclasses.asdict(ML4)
            manifest["family_capacities"][name] = {"max_context": extent}
            work += [(name, *item) for item in ml4_programs(ML4, args.decode_rows, args.prefill_rows, extent, kv_caches[name])]
            # One GPU of the two-GPU head split (heads and context placement), after the
            # whole model's programs.
            manifest["families"]["ml42"] = dataclasses.asdict(ML4_TP2)
            manifest["family_capacities"]["ml42"] = {"max_context": geometry_context("ml42", args.max_context)}
            work += [("ml42", *item) for item in ml4_head_split_programs(ML4_TP2, args.decode_rows,
                                                                         args.prefill_rows, extent, kv_caches[name])]
            continue
        if name == "dense_trellis_k6":
            from export_b12x_dense_trellis_k6_aot import (
                mul1_program_names, programs as dense_programs, row_policies, static_row_policies,
                v41_program_names, v41_programs)
            arch = props.major * 10 + props.minor
            v41_names = v41_program_names(dense_families, arch)
            mul1_names = mul1_program_names(dense_families, arch)
            manifest["families"][name] = {
                "abi_version": 1,
                "architectures": dense_families,
                "row_policies": row_policies(dense_families),
                **({"static_row_policies": static_row_policies(dense_families)} if "ergo" in dense_families else {}),
                **({"v41_programs": v41_names} if v41_names else {}),
                **({"mul1_programs": mul1_names} if mul1_names else {}),
                "measured_not_exported": ["tiled_mcg"],
            }
            work += [(name, *item) for item in dense_programs(families=dense_families, input_dtype="bf16", arch=arch)]
            work += [(name, *item) for item in v41_programs(dense_families, arch)]
            if fitq_dense_codes or "v41_fitq" in dense_families:
                from export_b12x_dense_trellis_k6_aot import add_fitq_extra_codes, V41_FITQ_CODES
                if fitq_dense_codes:
                    add_fitq_extra_codes(work, manifest["families"][name], dense_families, fitq_dense_codes)
                # Only V4.1 needs its implicit widths. Explicit union codes already cover shared shapes.
                if "v41_fitq" in dense_families:
                    v41_only_codes = tuple(code for code in V41_FITQ_CODES if code not in fitq_dense_codes)
                    if v41_only_codes:
                        add_fitq_extra_codes(work, manifest["families"][name], ("v41_fitq",), v41_only_codes)
            continue
        if name in ("minimax", "inkling2", "inkling2_mini"):
            continue  # appended after existing programs to preserve their indices
        if name == "nvfp4_w4a16":
            continue  # appended after existing programs to preserve their indices
        if name in ("hy4f", "hy4f2", "hy4", "hy42"):
            continue  # appended after inkling2 to preserve existing indices
        if name in ("step5", "step52"):
            from export_b12x_step5_aot import programs as step5_programs
            heads = 64 if name == "step5" else 32
            extent = geometry_context(name, args.max_context)
            manifest["families"][name] = {"heads": heads, "groups": heads // 16, "head_dim": 192}
            manifest["family_capacities"][name] = {"max_context": extent}
            work += [(name, *item) for item in step5_programs(heads, args.prefill_rows, extent, p3c_k3_kv=getattr(args, "p3c_k3_kv", False))]
            continue
        if name == "qwen42":
            # One GPU of Flash Next's two-GPU head split; needs a pin with the half geometry.
            from b12x.integration.cuteafd._common import qwen4_tp2_half
            half, extent = qwen4_tp2_half(), geometry_context(name, args.max_context)
            manifest["families"][name] = dict(vars(half))
            manifest["family_capacities"][name] = {"max_context": extent}
            work += [(name, *item) for item in qwen4_head_split_programs(half, args.decode_rows, args.prefill_rows, extent)]
            continue
        # mimop2: V2.6 Pro split over two GPUs by heads (64 query / 4 KV heads each, the
        # dense MLP by intermediate).
        mimo2 = dataclasses.replace(MIMO_V2_FLASH, name="mimo_v2_flash_tp2", heads=MIMO_V2_FLASH.heads // 2,
                                    full_kv_heads=MIMO_V2_FLASH.full_kv_heads // 2,
                                    swa_kv_heads=MIMO_V2_FLASH.swa_kv_heads // 2,
                                    dense_inter=MIMO_V2_FLASH.dense_inter // 2)
        mimop2 = dataclasses.replace(MIMO_V26_PRO, name="mimo_v2_pro_tp2", heads=MIMO_V26_PRO.heads // 2,
                                     full_kv_heads=MIMO_V26_PRO.full_kv_heads // 2,
                                     swa_kv_heads=MIMO_V26_PRO.swa_kv_heads // 2,
                                     dense_inter=MIMO_V26_PRO.dense_inter // 2)
        mimof2 = dataclasses.replace(MIMO_V26_FLASH, name="mimo_v26_flash_tp2", heads=MIMO_V26_FLASH.heads // 2,
                                     full_kv_heads=MIMO_V26_FLASH.full_kv_heads // 2,
                                     swa_kv_heads=MIMO_V26_FLASH.swa_kv_heads // 2,
                                     dense_inter=MIMO_V26_FLASH.dense_inter // 2)
        # glm2: GLM 5.x split over two GPUs by heads (32 each; dense and shared MLPs by
        # intermediate).
        glm2 = dataclasses.replace(GLM53, name="glm53_tp2", heads=GLM53.heads // 2, dense_inter=GLM53.dense_inter // 2,
                                   moe_inter=GLM53.moe_inter // 2)
        # glmf2: GLM 5.3 Flash split over two GPUs by heads (32 MLA and 32 KDA heads each; dense
        # and shared MLPs by intermediate).
        glmf2 = dataclasses.replace(GLM53_FLASH, name="glm53_flash_tp2", heads=GLM53_FLASH.heads // 2,
                                    kda_heads=GLM53_FLASH.kda_heads // 2, dense_inter=GLM53_FLASH.dense_inter // 2,
                                    moe_inter=GLM53_FLASH.moe_inter // 2)
        # flash2 / pro2: DeepSeek V4 split over two GPUs by heads (and wo groups; the shared
        # expert by intermediate).
        dsv4_half = {n: dataclasses.replace(base, name=f"{base.name}_tp2", heads=base.heads // 2,
                                            o_groups=base.o_groups // 2, moe_inter=base.moe_inter // 2)
                     for n, base in (("flash2", FLASH), ("pro2", PRO))}
        g = {"flash": FLASH, "flash2": dsv4_half["flash2"], "pro": PRO, "pro2": dsv4_half["pro2"], "glm": GLM53,
             "glm2": glm2, "mimo": MIMO_V2_FLASH, "mimop": MIMO_V26_PRO,
             "mimo2": mimo2, "mimop2": mimop2, "mimof": MIMO_V26_FLASH, "mimof2": mimof2, "glmf": GLM53_FLASH, "glmf2": glmf2, "qwen4": QWEN38_FLASH_NEXT,
             "qwen35": QWEN35_9B, "qwen38": QWEN38_27B,
             "kimik3": kimi_kda, "kimik31": kimi_kda}[name]
        family = {"flash": "dsv4f", "flash2": "dsv4f2", "pro": "dsv4p", "pro2": "dsv4p2", "glm": "glm", "glm2": "glm2", "mimo": "mimo", "mimop": "mimop",
                  "mimo2": "mimo2", "mimop2": "mimop2", "mimof": "mimof", "mimof2": "mimof2", "glmf": "glmf", "glmf2": "glmf2", "qwen4": "qwen4",
                  "qwen35": "qwen35", "qwen38": "qwen38", "kimik3": "kimik3", "kimik31": "kimik31"}[name]
        manifest["families"][family] = {k: v for k, v in vars(g).items()}
        extent = geometry_context(name, args.max_context)
        manifest["family_capacities"][family] = {"max_context": extent}
        make = {"flash2": head_split_programs, "pro2": head_split_programs, "glm": glm_programs,
                "glm2": glm_head_split_programs, "mimo": mimo_programs, "mimop": mimo_programs,
                "mimo2": mimo_head_split_programs, "mimop2": mimo_head_split_programs,
                "mimof": mimo_programs, "mimof2": mimo_head_split_programs,
                "glmf": glmf_programs, "glmf2": glmf_head_split_programs,
                "qwen4": qwen4_programs, "kimik3": kimi_kda_programs, "kimik31": kimi_k31_programs}.get(name, programs)
        if name in ("glm", "glm2", "glmf", "glmf2"):
            make = functools.partial(make, kv_caches=kv_caches[name])  # the GLM-family lists take the K2 records
        if name in ("kimik3", "kimik31"):
            make = functools.partial(make, kv_caches=kv_caches[name])  # and Kimi's (integer records only)
        if name in ("qwen35", "qwen38"):
            # These exports target the named official checkpoints' native norm storage.
            norm_dtype = torch.float32 if name == "qwen35" else torch.bfloat16
            family_work = qwen_dense_programs(g, args.decode_rows, args.prefill_rows, extent,
                                              norm_dtype=norm_dtype)
        elif args.context_split_only:
            family_work = (kimi_context_programs(args.decode_rows, extent) if name == "kimik3" else
                           context_split_programs(g, args.decode_rows, extent))
        elif name in ("mimo", "mimo2", "mimop", "mimop2", "mimof", "mimof2"):
            family_work = make(g, args.decode_rows, args.prefill_rows, extent, p3c_k3_kv=getattr(args, "p3c_k3_kv", False),
                               family=family)
        else:
            family_work = make(g, args.decode_rows, args.prefill_rows, extent)
        if args.context_split_only and name in ("glm", "glmf"):
            family_work += context_split_kv_variants(g, args.decode_rows, extent, kv_caches[name])
        if args.context_split_only and name == "kimik3":
            family_work += kimi_context_kv_variants(args.decode_rows, extent, kv_caches[name])
        work += [(family, *item) for item in family_work]
    if "kimik31" in geometries and not args.context_split_only and "kimik3" not in geometries:
        # Runtime intentionally shares these unchanged K3 kernels. A K3.1-only
        # package must publish them too, without exporting duplicate K3 modules.
        manifest["families"]["kimik3"] = {k: v for k, v in vars(kimi_kda).items()}
        from export_b12x_kimi_split_aot import stock_projection_programs
        work += [("kimik3", *item) for item in kimi_shared_programs() +
                 stock_projection_programs(args.decode_rows, args.prefill_rows)]
    if "glmf" in geometries and not args.context_split_only:
        # Last, so every program above compiles exactly as before.
        work += [("glmf", *item) for item in glmf_wide_decode_programs(GLM53_FLASH, args.decode_rows,
                                                                       args.glmf_wide_decode_rows, geometry_context("glmf", args.max_context),
                                                                       kv_caches["glmf"])]
    if not args.context_split_only:
        from live_programs import _shared as _live_shared
        mla_wide_rows = _live_shared.WIDE_DECODE_ROWS
        if "glmf2" in geometries:
            glmf2_wide = dataclasses.replace(GLM53_FLASH, name="glm53_flash_tp2", heads=GLM53_FLASH.heads // 2,
                                             kda_heads=GLM53_FLASH.kda_heads // 2,
                                             dense_inter=GLM53_FLASH.dense_inter // 2,
                                             moe_inter=GLM53_FLASH.moe_inter // 2)
            work += [("glmf2", *item) for item in glmf2_wide_decode_programs(
                glmf2_wide, args.decode_rows, args.glmf_wide_decode_rows,
                geometry_context("glmf2", args.max_context), kv_caches["glmf2"])]
        if "glm" in geometries:
            work += [("glm", *item) for item in glm_wide_decode_programs(
                GLM53, args.decode_rows, mla_wide_rows, geometry_context("glm", args.max_context), kv_caches["glm"])]
        if "glm2" in geometries:
            glm2_wide = dataclasses.replace(GLM53, name="glm53_tp2", heads=GLM53.heads // 2,
                                            dense_inter=GLM53.dense_inter // 2, moe_inter=GLM53.moe_inter // 2)
            work += [("glm2", *item) for item in glm_head_split_wide_decode_programs(
                glm2_wide, args.decode_rows, mla_wide_rows, geometry_context("glm2", args.max_context),
                kv_caches["glm2"])]
        for stage_name in ("glm_stage", "glm2_stage"):
            if stage_name in geometries:
                work += [(stage_name, *item) for item in glm_stage_wide_decode_programs(
                    glm_stage_geometry(GLM53, stage_name == "glm2_stage"),
                    args.decode_rows, mla_wide_rows, kv_caches[stage_name])]
        if "ml4" in geometries:
            from b12x.integration.cuteafd.mistral_large4 import ML4, ML4_TP2
            extent = geometry_context("ml4", args.max_context)
            work += [("ml4", *item) for item in ml4_wide_decode_programs(
                ML4, args.decode_rows, mla_wide_rows, extent, kv_caches["ml4"])]
            work += [("ml42", *item) for item in ml4_head_split_wide_decode_programs(
                ML4_TP2, args.decode_rows, mla_wide_rows, kv_caches["ml4"])]
        for dsv4_name, dsv4_fam, dsv4_base, is_split in (
            ("flash", "dsv4f", FLASH, False),
            ("flash2", "dsv4f2", FLASH, True),
            ("pro", "dsv4p", PRO, False),
            ("pro2", "dsv4p2", PRO, True),
        ):
            if dsv4_name not in geometries:
                continue
            dsv4_g = (dataclasses.replace(dsv4_base, name=f"{dsv4_base.name}_tp2",
                                          heads=dsv4_base.heads // 2, o_groups=dsv4_base.o_groups // 2,
                                          moe_inter=dsv4_base.moe_inter // 2) if is_split else dsv4_base)
            fn = dsv4_head_split_wide_decode_programs if is_split else dsv4_wide_decode_programs
            work += [(dsv4_fam, *item) for item in fn(
                dsv4_g, args.decode_rows, mla_wide_rows, geometry_context(dsv4_name, args.max_context))]
    if args.context_split == "on":
        # After every other program, so each existing object and table index is unchanged.
        from live_programs import _shared as _live_shared
        mla_wide_rows = _live_shared.WIDE_DECODE_ROWS
        bases = {"flash": FLASH, "pro": PRO, "glm": GLM53, "glmf": GLM53_FLASH}
        families = {"flash": "dsv4f", "pro": "dsv4p", "glm": "glm", "glmf": "glmf"}
        for name in (n for n in geometries if n in bases):
            work += [(families[name], *item) for item in context_split_programs(
                bases[name], args.decode_rows, geometry_context(name, args.max_context))]
            if name in ("glm", "glmf"):
                work += [(families[name], *item) for item in context_split_kv_variants(
                    bases[name], args.decode_rows, geometry_context(name, args.max_context), kv_caches[name])]
        if "ml4" in geometries:
            # Mistral Large 4's token-split extras: both record contracts' partials and gathers.
            from b12x.integration.cuteafd.mistral_large4 import ML4
            work += [("ml4", *item) for item in ml4_context_split_programs(
                ML4, args.decode_rows, geometry_context("ml4", args.max_context), kv_caches["ml4"])]
        if "glmf2" in geometries:
            # GLM Flash context keeps the compact index cache on two GPUs: each GPU's share commits
            # its KDA heads and rebuilds the (replicated) index tails in one launch.
            from b12x.integration.cuteafd import glmf
            glmf2 = dataclasses.replace(GLM53_FLASH, name="glm53_flash_tp2", heads=GLM53_FLASH.heads // 2,
                                        kda_heads=GLM53_FLASH.kda_heads // 2, dense_inter=GLM53_FLASH.dense_inter // 2,
                                        moe_inter=GLM53_FLASH.moe_inter // 2)
            work.append(("glmf2", "kda_commit_c", "kda_commit", {"index_cache": "compact"},
                         lambda: glmf.compile_glmf_kda_commit_c_aot(glmf2)))
        # Append m128 context-split decode programs after all m64 context-split entries.
        for name in (n for n in geometries if n in bases):
            wide_cap = args.glmf_wide_decode_rows if name == "glmf" else mla_wide_rows
            work += [(families[name], *item) for item in context_split_wide_decode_programs(
                bases[name], args.decode_rows, wide_cap, geometry_context(name, args.max_context))]
            if name in ("glm", "glmf"):
                work += [(families[name], *item) for item in context_split_wide_kv_variants(
                    bases[name], args.decode_rows, wide_cap, geometry_context(name, args.max_context), kv_caches[name])]
        if "ml4" in geometries:
            from b12x.integration.cuteafd.mistral_large4 import ML4
            work += [("ml4", *item) for item in ml4_context_split_wide_decode_programs(
                ML4, args.decode_rows, mla_wide_rows, geometry_context("ml4", args.max_context), kv_caches["ml4"])]
        if "glmf2" in geometries and args.glmf_wide_decode_rows > args.decode_rows:
            from b12x.integration.cuteafd import glmf
            glmf2 = dataclasses.replace(GLM53_FLASH, name="glm53_flash_tp2", heads=GLM53_FLASH.heads // 2,
                                        kda_heads=GLM53_FLASH.kda_heads // 2, dense_inter=GLM53_FLASH.dense_inter // 2,
                                        moe_inter=GLM53_FLASH.moe_inter // 2)
            r = int(args.glmf_wide_decode_rows)
            work.append(("glmf2", f"kda_commit_c_m{r}", "kda_commit",
                         {"index_cache": "compact", "replay_rows": r},
                         lambda g2=glmf2, rr=r: glmf.compile_glmf_kda_commit_c_aot(g2, replay_rows=rr)))
    # Append shared drafter exports after all existing objects: table indices stay stable.
    if any(name in geometries for name in ("glm", "glm2", "glm54", "glm54_tp2", "glmf", "glmf2", "mimo", "mimo2", "mimop", "mimop2", "mimof", "mimof2", "qwen4", "qwen42", "qwen35", "qwen38", "kimik3", "kimik31", "ml4", "muse", "muse2", "step5", "step52")):
        work += shared_draft_bf16_work()
        work += [("draft_bf16", f"k{k}_n{n}_f32", "bf16_projection", {"max_rows": 4096},
                  lambda k=k, n=n: compile_draft_bf16_projection(k, n, "f32"))
                 for n, k in sorted(native_attention_bf16_f32_shapes())]
        if "glm54" in geometries or "glm54_tp2" in geometries:
            # Of GLM 5.4's own BF16 matrices, add those the shared list lacks and raise any
            # draft-only row ceiling (2048) on shared entries that GLM 5.4 runs in prefill.
            import glm54_programs
            existing = {suffix: i for i, (family, suffix, *_) in enumerate(work) if family == "draft_bf16"}
            wanted = {(f"k{k}_n{n}" + ("_f32" if output == "f32" else ""), k, n, output)
                      for name in glm54_programs.FAMILIES if name in geometries
                      for k, n, output in glm54_programs.bf16_shapes(name)}
            for suffix, k, n, output in sorted(wanted):
                if suffix in existing:
                    i = existing[suffix]
                    family, s, op, params, factory = work[i]
                    if params["max_rows"] < args.prefill_rows:
                        work[i] = (family, s, op, {**params, "max_rows": args.prefill_rows}, factory)
                else:
                    work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": args.prefill_rows},
                                 lambda k=k, n=n, output=output: compile_draft_bf16_projection(k, n, output)))
    elif "minimax" in geometries:
        # Native decoder projections use MXFP8; only context fusion is BF16.
        work.append(("draft_bf16", "k30720_n6144", "bf16_projection", {"max_rows": 2048},
                     lambda: compile_draft_bf16_projection(30720, 6144)))
    if "lfm3" in geometries:
        # The LFM3 drafter's BF16 matrices that this export has no program for yet: all eight when LFM3 is exported
        # without a family of the shared list, three beside one.
        import lfm3_programs
        existing = {suffix for family, suffix, *_ in work if family == "draft_bf16"}
        work += [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
                  lambda k=k, n=n: compile_draft_bf16_projection(k, n))
                 for k, n in sorted(lfm3_programs.draft_bf16_shapes()) if f"k{k}_n{n}" not in existing]
    if "native_attention" not in geometries and any(name in geometries for name in
            ("glm", "glm2", "kimik3", "kimik31", "step5", "step52", "muse", "muse2", "ml4")):
        work += [("native_attention", *item) for item in native_attention_programs()]
        work += [("native_attention", *item) for item in native_attention_prefill_programs()]
        if any(name in geometries for name in ("glm", "glm2", "kimik3", "kimik31", "muse", "muse2", "ml4")):
            work += [("native_attention", *item) for item in native_attention_wide_decode_programs()]
    if "minimax" in geometries:
        manifest["families"]["minimax"] = {"abi_version": 1}
        work += [("minimax", *item) for item in minimax_programs()]
        manifest["family_capacities"]["minimax"] = {"max_context": geometry_context("minimax", args.max_context)}
        work += [("minimax", *item) for item in minimax_sparse_programs(
            args.decode_rows, args.prefill_rows, args.max_context)]
        work += [("minimax", *item) for item in minimax_producer_programs(args.prefill_rows)]
        work += [("minimax", *item) for item in minimax_forward_programs(args.prefill_rows)]
        work += [("minimax", *item) for item in minimax_wire_programs(args.prefill_rows)]
    if "inkling2" in geometries:
        from b12x.integration.cuteafd import INKLING2_SMALL
        manifest["families"]["inkling2"] = dataclasses.asdict(INKLING2_SMALL)
        work += [("inkling2", *item) for item in inkling2_attention_programs(args.decode_rows, args.prefill_rows)]
        for parts in (1, 2):
            work += [("inkling2", *item) for item in inkling2_producer_programs(args.prefill_rows, parts)]
        work += [("inkling2", *item) for item in inkling2_load_programs()]
        existing_fp8 = {suffix for family, suffix, *_ in work if family == "native_attention"}
        work += [("native_attention", *item) for item in inkling_native_fp8_programs() if item[0] not in existing_fp8]
        work += [("inkling_draft", *item) for item in inkling_draft_programs()]
        for suffix, op, params, compile_ in inkling_fir_programs():
            family = "fir" if suffix.startswith("fir_history_commit") else "inkling2"
            name = suffix.removeprefix("fir_") if family == "fir" else suffix
            work.append((family, name, op, params, compile_))
        for k, n in sorted(inkling_draft_projection_shapes(1) | inkling_draft_projection_shapes(2) | {(4608, 100608), (4608, 100416)}):
            work.append(("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
                         lambda k=k, n=n: compile_draft_bf16_projection(k, n)))
        for k, n in ((9728, 768), (256, 201024)):
            work.append(("draft_bf16", f"k{k}_n{n}_f32", "bf16_projection", {"max_rows": 4096},
                         lambda k=k, n=n: compile_draft_bf16_projection(k, n, "f32")))
        work.append(("inkling2", "expert_input_quant", "expert_input_quant", {"max_rows": 4096},
                     functools.partial(inkling2_input_quant_program)))
        # Share DraftProjections unchanged. The D16 relative bias projection
        # uses zero-padded K64 inputs/weight columns (the same BF16 values).
        existing = {suffix for family, suffix, *_ in work if family == "draft_bf16"}
        for k, n in sorted(inkling2_projection_shapes() | inkling2_projection_shapes(2)):
            suffix = f"k{k}_n{n}_f32"
            if suffix not in existing:
                work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": 4096},
                             lambda k=k, n=n: compile_draft_bf16_projection(k, n, "f32")))
    if "inkling2_mini" in geometries:
        from b12x.integration.cuteafd import INKLING2_MINI
        from b12x.integration.cuteafd.inkling2_glue import compile_padded_transpose_aot
        manifest["families"]["inkling2_mini"] = dataclasses.asdict(INKLING2_MINI)
        work += [("inkling2_mini", *item) for item in inkling2_mini_attention_programs(args.decode_rows, args.prefill_rows)]
        work += [("inkling2_mini", *item) for item in inkling2_mini_producer_programs(args.prefill_rows)]
        existing_all = {(family, suffix) for family, suffix, *_ in work}
        if ("inkling2", "padded_transpose_bf16_r16_c1024_p64") not in existing_all:
            work.append(("inkling2", "padded_transpose_bf16_r16_c1024_p64", "padded_transpose",
                         {"dtype": "bfloat16", "rows": 16, "cols": 1024, "padded_cols": 64},
                         functools.partial(compile_padded_transpose_aot, dtype=torch.bfloat16, rows=16, cols=1024, padded_cols=64)))
            existing_all.add(("inkling2", "padded_transpose_bf16_r16_c1024_p64"))
        for suffix, op, params, compile_ in inkling2_mini_fir_programs():
            family = "fir" if suffix.startswith("fir_history_commit") else "inkling2"
            name = suffix.removeprefix("fir_") if family == "fir" else suffix
            if (family, name) not in existing_all:
                work.append((family, name, op, params, compile_))
                existing_all.add((family, name))
        for suffix, op, params, compile_ in inkling2_mini_draft_programs():
            if ("inkling_draft", suffix) not in existing_all:
                work.append(("inkling_draft", suffix, op, params, compile_))
                existing_all.add(("inkling_draft", suffix))
        work.append(("inkling2_mini", "expert_input_quant", "expert_input_quant", {"max_rows": 4096},
                     functools.partial(inkling2_mini_input_quant_program)))
        bf16_shapes, f32_shapes = inkling2_mini_projection_shapes()
        for k, n in sorted(bf16_shapes):
            suffix = f"k{k}_n{n}"
            if ("draft_bf16", suffix) not in existing_all:
                work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": 4096},
                             lambda k=k, n=n: compile_draft_bf16_projection(k, n, "bf16")))
                existing_all.add(("draft_bf16", suffix))
        for k, n in sorted(f32_shapes):
            suffix = f"k{k}_n{n}_f32"
            if ("draft_bf16", suffix) not in existing_all:
                work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": 4096},
                             lambda k=k, n=n: compile_draft_bf16_projection(k, n, "f32")))
                existing_all.add(("draft_bf16", suffix))
    if "hy4f2" in geometries and "hy4f" not in geometries:
        from export_b12x_hy4_aot import programs as hy4_programs
        draft_shared = {"rms_norm_3072", "q_a", "kv_a", "q_b_dsa", "linear_gate_dsa", "o_proj_dsa",
                        "mla_q_absorb_dsa", "mla_sink_gate_uv_dsa", "mla_rank_norm_pack_bf16", "mla_rank_norm_pack_fp8"}
        draft_shared |= {f"mla_rank_norm_pack_{tag}" for _, tag in mla_int_records(kv_caches["hy4f2"])}
        work += [("hy4f", *item) for item in hy4_programs(1, args.decode_rows, args.prefill_rows, args.max_context,
                                                          mla_int_records(kv_caches["hy4f2"]))
                 if item[0].startswith("draft_") or item[0] in draft_shared]
    for hy4_name in ("hy4f", "hy4f2"):
        if hy4_name in geometries:
            from export_b12x_hy4_aot import (
                WIDE_DECODE_ROWS as HY4_WIDE_DECODE_ROWS,
                programs as hy4_programs,
                wide_decode_programs as hy4_wide_decode_programs,
            )
            tp = 1 if hy4_name == "hy4f" else 2
            extent = min(int(args.max_context), 262144)
            manifest["families"][hy4_name] = {
                "tp": tp, "hidden": 3072, "dsa_heads": 32 // tp, "swa_heads": 64 // tp,
                "indexer_heads": 16, "q_lora_rank": 1024, "kv_lora_rank": 512,
                "qk_nope_dim": 192, "qk_rope_dim": 64, "v_head_dim": 256,
            }
            manifest["family_capacities"][hy4_name] = {"max_context": extent}
            records = mla_int_records(kv_caches[hy4_name])
            work += [(hy4_name, *item) for item in hy4_programs(tp, args.decode_rows, args.prefill_rows, extent, records)]
            work += [(hy4_name, *item) for item in hy4_wide_decode_programs(
                "hy4f", tp, args.decode_rows, HY4_WIDE_DECODE_ROWS, extent, records)]
    if "hy4f" in geometries or "hy4f2" in geometries:
        # Hy4.1-flash's logit correction on GPU 0: one factor per draft step, then rank -> vocabulary in F32 like the
        # logits it is added to. Its other steps run Hy4-flash's programs.
        from b12x.integration.cuteafd.pointwise import compile_gated_residual_bf16_aot
        work += [("hy4f", "draft_slot_scale", "draft_slot_scale", {"max_rows": 64},
                  functools.partial(compile_gated_residual_bf16_aot, width=128)),
                 ("draft_bf16", "k128_n120832_f32", "bf16_projection", {"max_rows": 64},
                  functools.partial(compile_draft_bf16_projection, 128, 120832, "f32"))]
        from export_b12x_dense_trellis_k6_aot import HY4F_SHAPES
        existing_fp8 = {suffix for family, suffix, *_ in work if family == "native_attention"}
        for name, k, n, side in HY4F_SHAPES:
            if name.startswith(("hy4f_kv_b", "hy4f_draft_")):
                continue  # absorbed kv_b_proj and native drafter stay BF16 in fp8-compact
            is_head = n in (120832, 60416)
            precision = "f32" if (is_head or side == 2) else "bf16"
            for rows in ((64,) if is_head else (64, 4096)):
                suffix = f"n{n}_k{k}_m{rows}" + ("_f32" if precision == "f32" else "")
                if suffix not in existing_fp8:
                    existing_fp8.add(suffix)
                    work.append(("native_attention", suffix, "attention_projection", dict(max_rows=rows),
                                 functools.partial(compile_native_attention_projection, n, k, rows, precision)))
        for name, k, n, side in HY4F_SHAPES:
            if name.startswith(("hy4f_kv_b", "hy4f_draft_")) or n in (120832, 60416):
                continue
            precision = "f32" if side == 2 else "bf16"
            suffix = f"n{n}_k{k}_m128" + ("_f32" if precision == "f32" else "")
            if suffix not in existing_fp8:
                existing_fp8.add(suffix)
                work.append(("native_attention", suffix, "attention_projection", dict(max_rows=128, decode_rows=128),
                             functools.partial(compile_native_attention_projection, n, k, 128, precision)))
    if "hy42" in geometries and "hy4" not in geometries:
        from export_b12x_hy4_aot import hy4_programs as hy4_full_programs
        draft_shared = {"rms_norm_6144", "q_a", "kv_a", "q_b_dsa", "linear_gate_dsa", "o_proj_dsa",
                        "mla_q_absorb_dsa", "mla_sink_gate_uv_dsa", "mla_rank_norm_pack_bf16", "mla_rank_norm_pack_fp8"}
        draft_shared |= {f"mla_rank_norm_pack_{tag}" for _, tag in mla_int_records(kv_caches["hy42"])}
        work += [("hy4", *item) for item in hy4_full_programs(1, args.decode_rows, args.prefill_rows, min(int(args.max_context), 1048576),
                                                              mla_int_records(kv_caches["hy42"]))
                 if item[0].startswith("draft_") or item[0] in draft_shared]
    for hy4_name in ("hy4", "hy42"):
        if hy4_name in geometries:
            from export_b12x_hy4_aot import (
                WIDE_DECODE_ROWS as HY4_WIDE_DECODE_ROWS,
                hy4_programs as hy4_full_programs,
                wide_decode_programs as hy4_wide_decode_programs,
            )
            tp = 1 if hy4_name == "hy4" else 2
            extent = min(int(args.max_context), 1048576)
            manifest["families"][hy4_name] = {
                "tp": tp, "hidden": 6144, "dsa_heads": 64 // tp,
                "indexer_heads": 32, "q_lora_rank": 2048, "kv_lora_rank": 512,
                "qk_nope_dim": 192, "qk_rope_dim": 64, "v_head_dim": 256,
            }
            manifest["family_capacities"][hy4_name] = {"max_context": extent}
            records = mla_int_records(kv_caches[hy4_name])
            work += [(hy4_name, *item) for item in hy4_full_programs(tp, args.decode_rows, args.prefill_rows, extent, records)]
            work += [(hy4_name, *item) for item in hy4_wide_decode_programs(
                "hy4", tp, args.decode_rows, HY4_WIDE_DECODE_ROWS, extent, records)]
    if "hy4" in geometries or "hy42" in geometries:
        from export_b12x_dense_trellis_k6_aot import HY4_SHAPES
        existing_fp8 = {suffix for family, suffix, *_ in work if family == "native_attention"}
        for name, k, n, side in HY4_SHAPES:
            if name.startswith("hy4_kv_b"):
                continue  # absorbed kv_b_proj stays BF16 in fp8-compact
            is_head = n in (120832, 60416)
            precision = "f32" if (is_head or side == 2) else "bf16"
            for rows in ((64,) if is_head else (64, 4096)):
                suffix = f"n{n}_k{k}_m{rows}" + ("_f32" if precision == "f32" else "")
                if suffix not in existing_fp8:
                    existing_fp8.add(suffix)
                    work.append(("native_attention", suffix, "attention_projection", dict(max_rows=rows),
                                 functools.partial(compile_native_attention_projection, n, k, rows, precision)))
        for name, k, n, side in HY4_SHAPES:
            if name.startswith("hy4_kv_b") or n in (120832, 60416):
                continue
            precision = "f32" if side == 2 else "bf16"
            suffix = f"n{n}_k{k}_m128" + ("_f32" if precision == "f32" else "")
            if suffix not in existing_fp8:
                existing_fp8.add(suffix)
                work.append(("native_attention", suffix, "attention_projection", dict(max_rows=128, decode_rows=128),
                             functools.partial(compile_native_attention_projection, n, k, 128, precision)))
    # Append precision alternates without changing the shipped FP8 recipes or indices.
    for family, suffix, op, params, original in tuple(work):
        if selected is not None and f"{suffix}_bf16" not in selected:
            continue
        if params.get("kv_cache", "fp8") != "fp8":
            continue  # K2 BF16 / integer records have one (BF16) reader
        if (op == "sparse_mla_partial" and family in ("glm", "glmf", "dsv4f", "dsv4p", "ml4")) or (
                op == "sparse_mla" and family in ("ml4", "ml42")):
            compile_ = functools.partial(original, precision="bf16")
        elif op != "sparse_mla" or family not in ("glm", "glm2", "glmf", "glmf2", "dsv4f", "dsv4f2", "dsv4p", "dsv4p2"):
            continue
        elif family in ("glm", "glm2", "glmf", "glmf2") and params["route"] == "prefill":
            continue  # Native Q2P2 serves both precision tiers.
        elif family.startswith("dsv4"):
            g = {"dsv4f": FLASH, "dsv4p": PRO,
                 "dsv4f2": dsv4_half["flash2"], "dsv4p2": dsv4_half["pro2"]}[family]
            if params.get("plan_capacity_rows") == 64:
                from live_programs import _shared as _live_shared
                compile_ = functools.partial(_live_shared.compile_dsv4_sparse_mla_decode_m128, g,
                    indexed_width=params["indexed_width"],
                    indexed_page_rows=params["indexed_page_rows"], precision="bf16")
            else:
                from b12x.integration.cuteafd import dsv4_sparse_mla as v4_mla
                compile_ = functools.partial(v4_mla.compile_dsv4_sparse_mla_aot, g, route=params["route"],
                    max_rows=params["max_rows"], indexed_width=params["indexed_width"],
                    indexed_page_rows=params["indexed_page_rows"], precision="bf16")
        else:
            from b12x.integration.cuteafd import glm_sparse_mla as glm_mla
            g = {"glm": GLM53, "glm2": glm2, "glmf": GLM53_FLASH, "glmf2": glmf2}[family]
            flash = family.startswith("glmf")
            compile_ = functools.partial(glm_mla.compile_glm_sparse_mla_aot, g, route=params["route"],
                max_rows=params["max_rows"], name="glmf_sparse_mla" if flash else "glm_sparse_mla",
                fp32_partials=flash and params["route"] == "decode",
                plan_capacity_rows=params.get("plan_capacity_rows"), precision="bf16")
        work.append((family, f"{suffix}_bf16", op, {**params, "attention_precision": "bf16"}, compile_))
    if p3d_geometries:
        from export_b12x_p3d_k3 import programs as p3d_programs
        work += p3d_programs(p3d_geometries, args.decode_rows, args.prefill_rows)
    if "ernie55f" in geometries:
        from export_b12x_ernie55_aot import (
            WIDE_DECODE_ROWS as ERNIE55_WIDE_DECODE_ROWS,
            mla_programs,
            mla_wide_decode_programs,
            programs as ernie55_programs,
            wide_decode_programs as ernie55_wide_decode_programs,
        )
        extent = min(int(args.max_context), 1048576)
        rows = max(args.decode_rows, args.prefill_rows)
        if not 0 < rows <= 4096 or not 0 < extent <= 1048576:
            raise SystemExit("ERNIE target export requires rows <= 4096 and positive context")
        manifest["families"]["ernie55f"] = {
            "hidden": 4096, "local_heads": [64, 32], "hca_dim": 512,
            "mla_value_dim": 256, "target_only": True,
        }
        manifest["family_capacities"]["ernie55f"] = {"max_context": extent}
        work += [("ernie55f", *item) for item in ernie55_programs(
            rows, extent)]
        work.extend(mla_programs(rows, extent))
        work += [("ernie55f", *item) for item in ernie55_wide_decode_programs(
            ERNIE55_WIDE_DECODE_ROWS, extent)]
        work.extend(mla_wide_decode_programs(ERNIE55_WIDE_DECODE_ROWS, extent))
        if props.minor == 0:  # coordinator projections are SM120
            append_ernie55_native_projections(work)
    if "ergo_attention" in geometries and props.minor == 0:
        from export_b12x_ergo_aot import append_core_projections
        append_core_projections(work, compile_draft_bf16_projection, args.prefill_rows)
        from export_b12x_ergo_aot import append_fp8_core_projections
        append_fp8_core_projections(work, compile_native_attention_projection)
    if {"qwen4moe", "qwen4moe2", "qwen4moe_fp8"} & set(geometries):
        if not (0 < args.decode_rows <= 128 and 0 < args.prefill_rows <= 4096
                and 0 < args.max_context <= 1048576):
            raise SystemExit("Qwen4 MoE export exceeds the native 128/4096-row and 1M-context capacities")
        work.extend(qwen4moe_work(geometries, props.major * 10 + props.minor))
        if {"qwen4moe", "qwen4moe_fp8"} & set(geometries):
            manifest["families"]["qwen4moe"] = {"hidden": 2048, "routed_experts": 256, "top_k": 8}
            if "qwen4moe" in geometries:
                # The coordinator's external DFlash2 drafter body: shared DraftProjections, appended.
                existing = {suffix for family, suffix, *_ in work if family == "draft_bf16"}
                for k, n in sorted(qwen4moe_draft_bf16_shapes()):
                    if f"k{k}_n{n}" not in existing:
                        work.append(("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 2048},
                                     lambda k=k, n=n: compile_draft_bf16_projection(k, n)))
                # fp8-compact (#613): the native block-FP8 projections of the converted keep-list, appended.
                work += qwen4moe_native_fp8_work(args.decode_rows,
                    {suffix for family, suffix, *_ in work if family == "native_attention"})
            manifest["family_capacities"]["qwen4moe"] = {"max_context": min(args.max_context, 1048576)}
        if "qwen4moe2" in geometries:
            manifest["families"]["qwen4moe2"] = {"hidden": 2048, "heads": 8, "kv_heads": 1, "head_split": True}
            manifest["family_capacities"]["qwen4moe2"] = {"max_context": min(args.max_context, 1048576)}
    ling_geoms = [name for name in ("ling3", "ling32") if name in geometries]
    if ling_geoms:
        if (props.major, props.minor) != (12, 0):
            raise SystemExit("Ling-3.2-flash attention exports require the SM120 RTX coordinator")
        from export_b12x_ling3_aot import (
            MAX_SUPPORTED_CONTEXT as LING3_MAX_CONTEXT,
            append_ling3_native_fp8_projections,
            manifest_family_metadata as ling3_family_metadata,
            normalize_kv_formats as ling3_kv_formats,
            programs as ling3_programs,
            require_ling3_kernels,
            validate_export_capacities as validate_ling3_capacities,
        )
        try:
            require_ling3_kernels()
            extent = min(int(args.max_context), LING3_MAX_CONTEXT)
            validate_ling3_capacities(
                decode_rows=args.decode_rows,
                prefill_rows=args.prefill_rows,
                max_context=extent,
            )
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        ling_tps = tuple(1 if name == "ling3" else 2 for name in ling_geoms)
        for index, (name, tp) in enumerate(zip(ling_geoms, ling_tps)):
            ling_kv = ling3_kv_formats(kv_caches[name], include_bms=True)
            manifest["families"][name] = ling3_family_metadata(
                tp=tp, max_context=extent, kv_formats=ling_kv
            )
            manifest["family_capacities"][name] = {"max_context": extent}
            work.extend(
                ling3_programs(
                    tp=tp,
                    kv_formats=ling_kv,
                    include_bms=True,
                    include_bf16_state=True,
                    include_live=False,
                    include_shared_mla=(index == 0),
                    include_bf16_projections=True,
                    max_context=extent,
                    prefill_rows=args.prefill_rows,
                )
            )
        append_ling3_native_fp8_projections(
            work,
            tps=ling_tps,
            compile_fp8=compile_native_attention_projection,
            prefill_rows=args.prefill_rows,
        )
    if not args.context_split_only and props.minor == 0 and "dense_trellis_k6" in geometries and "nemochonk" in dense_families:
        # fp8-compact (#993): append NemoChonk block-128 FP8 projections (both m64 and m128 decode
        # stages + m4096 prefill, independent of DSV4 decode_rows) after existing families without
        # duplicating any suffix already exported by another family.
        work += nemochonk_native_fp8_work(
            {suffix for family, suffix, *_ in work if family == "native_attention"},
        )
    if "ling33" in geometries:
        from live_programs import ling33
        ling33.append_projections(work, compile_draft_bf16_projection, compile_native_attention_projection)
    live_namespaces: tuple[str, ...] = ()
    if not args.context_split_only:
        try:
            live_namespaces = live_programs.parse_live_rows_namespaces(getattr(args, "live_rows", ""))
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if live_namespaces:
            live_ctx = live_programs.LiveExportContext(
                geometries=tuple(geometries),
                decode_rows=args.decode_rows,
                prefill_rows=args.prefill_rows,
                max_context=args.max_context,
                context_split=args.context_split,
                kv_caches=live_kv_caches(kv_caches),
                dense_families=dense_families,
                glmf_wide_decode_rows=args.glmf_wide_decode_rows,
                geometry_context=geometry_context,
                page_rows=PAGE_ROWS,
                args=args,
                props=props,
            )
            live_programs.append_live_programs(work, live_namespaces, live_ctx)
    if getattr(args, "fitq_a8_decode", False):
        if props.minor != 0 or "dense_trellis_k6" not in manifest["families"]:
            raise SystemExit("--fitq-a8-decode requires an SM120 dense_trellis_k6 export")
        from export_b12x_dense_trellis_k6_aot import (
            FITQ_A8_DECODE_LIVE_CONSUMERS,
            add_fitq_a8_decode,
        )
        raw_a8_families = getattr(args, "fitq_a8_decode_families", None)
        a8_families = tuple(name.strip() for name in raw_a8_families.split(",") if name.strip()) if raw_a8_families else None
        add_fitq_a8_decode(
            work,
            manifest["families"]["dense_trellis_k6"],
            dense_families,
            a8_families=a8_families,
            v41_only_codes=v41_only_codes,
            live_families=tuple(f for f in live_namespaces if f in FITQ_A8_DECODE_LIVE_CONSUMERS),
        )
    if "dense_trellis_k6" in manifest["families"]:
        from export_b12x_dense_trellis_k6_aot import bind_fitq_abi
        bind_fitq_abi(work, manifest["families"]["dense_trellis_k6"])
    if not args.context_split_only and {"kimik3", "kimik31"} & set(geometries):
        # The whole candidate role is audited together (including K3/K3.1 and
        # shared split writers); keep existing objects/table indices unchanged.
        # Runtime rollout still refuses both BMS formats.
        from kimi_bms_programs import canonical_work
        manifest["families"]["kimi_bms_candidate"] = {
            "abi_version": 1, "decode_rows": 64, "prefill_rows": 4096,
            "max_context": 1048576,
            "source_tree_sha256": _pinned_sparkinfer.LOCK_DATA["source_tree_sha256"],
        }
        work.extend(canonical_work())
    if not args.context_split_only and props.minor == 0 and "dense_trellis_k6" in geometries and "glimmer" in dense_families:
        work.extend(glimmer_bf16_work())
    if not args.context_split_only and props.minor == 0:
        append_glm_draft_projections(work, geometries)
    if "ergo_attention" in geometries and props.minor == 0:
        # The coordinator-resident Ergo dSpark drafter takes the shared drafter projections
        # it lacks, then its own shapes, after every existing object: no index moves.
        existing = {(family, suffix) for family, suffix, *_ in work}
        work += [item for item in shared_draft_bf16_work(ergo=True) if item[:2] not in existing]
        if getattr(args, "wip_ergo_bms", False):
            # Append after live twin discovery. The private programs are exact-row only.
            from export_b12x_ergo_aot import private_bms_work
            work.extend(private_bms_work())
    if (
        not args.context_split_only
        and props.minor == 0
        and "nvfp4_w4a16" in geometries
        and _supports_nvfp4_w4a16_linear()
    ):
        existing = {(family, suffix) for family, suffix, *_ in work}
        work += [item for item in nvfp4_w4a16_linear_work(include_live=True) if item[:2] not in existing]
        if "glimmer" in dense_families:
            existing = {(family, suffix) for family, suffix, *_ in work}
            work += [item for item in glimmer_draft_bf16_work() if item[:2] not in existing]
    # Append the decode bank after live discovery to preserve existing table indices.
    # Custom row diagnostics retain their original row roles and stem names.
    if ({"qwen35", "qwen38"}.intersection(geometries)
            and (args.decode_rows, args.prefill_rows) == (64, 4096)):
        append_qwen_dense_wide_decode(work, geometries)
    if getattr(args, "fitq2_non128", False) and not args.context_split_only and props.minor == 0:
        existing = {(family, suffix) for family, suffix, *_ in work}
        added = [item for item in fitq2_non128_work(dense_families, geometries, prefill_rows=args.prefill_rows)
                 if item[:2] not in existing]
        if added:
            manifest["families"]["fitq2_non128"] = {
                "abi_version": 1,
                "programs": [program_stem(f, s, o) for f, s, o, *_ in added],
            }
            work.extend(added)
    # Append after live discovery to preserve index stability and avoid a duplicate live twin.
    if not args.context_split_only and props.minor == 0:
        existing = {(family, suffix) for family, suffix, *_ in work}
        work.extend(fq6_rot64_work(dense_families, geometries, args.prefill_rows, existing))
    return manifest, work


_WORKER_STATE: dict = {}


def init_program_worker(args, target_capability: int, output_dir: str, enable_program_cache: bool) -> None:
    """Initialize one spawned CPU worker with the deterministic worklist and its own ProgramCache."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.setsid()
    from b12x._lib.aot_target import describe_target
    import torch

    describe_target(target_capability)
    props = torch.cuda.get_device_properties(0)
    _, work = build_worklist(args, props)
    output = Path(output_dir)
    program_cache = (_export_cache.ProgramCache(output)
                     if enable_program_cache and _export_cache else None)
    if program_cache is not None:
        program_cache.start()
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        work=work,
        output=output,
        program_cache=program_cache,
        diagnostic=args.only is not None,
        allow_nondeterministic_dsa_topk=bool(getattr(args, "allow_nondeterministic_dsa_topk", False)),
    )


def _bind_fitq_abi_geometry(program, family: str, params: Mapping[str, object]):
    """Bind dense FITQ ABI onto program.geometry before export_to_c captures comparison-plans."""
    if family == "dense_trellis_k6" and "fitq_abi" in params:
        geometry = dict(program.geometry, fitq_abi=params["fitq_abi"])
        if dataclasses.is_dataclass(program):
            return dataclasses.replace(program, geometry=geometry)
        program.geometry = geometry
    return program


def compile_program_task(payload: tuple) -> dict:
    """Compile one independent program inside a bounded export slot."""
    work_index, stem, sms, label, capacity, identity, cacheable = payload
    from _export_jobs import export_slot
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    import torch

    family, _suffix, op, params, thunk = _WORKER_STATE["work"][work_index]
    output = _WORKER_STATE["output"]
    program_cache = _WORKER_STATE["program_cache"]
    diagnostic = _WORKER_STATE["diagnostic"]
    allow_nondet = _WORKER_STATE["allow_nondeterministic_dsa_topk"]

    with export_slot():
        _validate_dsa_topk_env_if_needed(
            stem, op=op, family=family, params=params,
            allow_nondeterministic=allow_nondet,
        )
        is_dsa_topk = allow_nondet or is_dsa_index_topk_program(
            op=op, stem=stem, family=family, params=params,
        )
        nondet_ctx = _dsa_topk_nondet_scope(allow_nondet) if is_dsa_topk else contextlib.nullcontext()
        with (program_cache.scope(recipe=thunk) if program_cache is not None else contextlib.nullcontext()) as scope:
            with nondet_ctx, exportable_compilation():
                program = thunk() if sms is None else thunk(sm_count=sms)
            # Include scratch callbacks in the measured dependency set.
            plan_scratch = program.scratch_bytes(capacity)
            # The serving-table and deterministic top-k gates precede writing any object;
            # they also run on cache hits, so exclude their validation frames from execution tracking.
            with (program_cache.pause_execution_tracking() if program_cache is not None else contextlib.nullcontext()):
                raw_geometry = getattr(program, "geometry", None)
                if isinstance(raw_geometry, Mapping):
                    validate_table_residency(stem, raw_geometry, diagnostic=diagnostic)
                _validate_dsa_topk_program_if_needed(
                    stem, raw_geometry, op=op, family=family, params=params,
                    allow_nondeterministic=allow_nondet,
                )
            program = _bind_fitq_abi_geometry(program, family, params)
            program.export_to_c(str(output), label, "cuteafd_" + label)
            checked = validate_exported_header(program, output / f"{label}.h", "cuteafd_" + label)
        geometry = json.loads(json.dumps(dict(program.geometry)))
        program_abi = json.loads(json.dumps(program.abi))
        abi_for_check = {**program_abi, "scalars": [tuple(item) for item in program_abi["scalars"]]}
        validate_table_residency(stem, geometry, diagnostic=diagnostic)
        _validate_dsa_topk_program_if_needed(
            stem, geometry, op=op, family=family, params=params,
            allow_nondeterministic=allow_nondet,
        )
        kinds, _ = native_scalar_abi(stem, geometry, abi_for_check["scalars"])
        if checked["argument_count"] != len(abi_for_check["pointers"]) + len(kinds) + 1:
            raise ValueError(f"{label}: header argument count disagrees with the ABI")
        cache_outcome = None
        if cacheable and program_cache is not None:
            metadata = {"geometry": geometry, "scratch": plan_scratch, "checked": checked, "abi": abi_for_check}
            before_misses, before_uncacheable = program_cache.misses, program_cache.uncacheable
            program_cache.store_program(identity, scope, [f"{label}.o", f"{label}.h"], metadata)
            if program_cache.misses > before_misses:
                cache_outcome = "miss"
            elif program_cache.uncacheable > before_uncacheable:
                cache_outcome = "uncacheable"
        object_sha256 = hashlib.sha256((output / f"{label}.o").read_bytes()).hexdigest()
        del program
        gc.collect()
        if torch.cuda.is_initialized():
            raise RuntimeError("offline dsv4 AOT export worker initialized CUDA")
    return {
        "geometry": geometry,
        "scratch": plan_scratch,
        "abi": program_abi,
        "checked": checked,
        "object_sha256": object_sha256,
        "cache_outcome": cache_outcome,
    }


def _compile_program_tasks(payloads: list[tuple], jobs: int, args, target_capability: int,
                           output: Path, enable_program_cache: bool) -> list[dict]:
    """Observe worker failures immediately; return compiled results in exact input order."""
    context = multiprocessing.get_context("spawn")
    workers = max(1, min(jobs, len(payloads)))
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=init_program_worker,
        initargs=(args, target_capability, str(output), enable_program_cache),
    )
    owned: set[int] = set()
    try:
        futures = {}
        for index, payload in enumerate(payloads):
            futures[pool.submit(compile_program_task, payload)] = index
            owned.update(process.pid for process in (pool._processes or {}).values())
        results: list[dict | None] = [None] * len(payloads)
        for future in as_completed(futures):
            results[futures[future]] = future.result()
        return results
    except BaseException:
        # Join and terminate every worker process group so ptxas/mlir never outlive a failure.
        processes = list((pool._processes or {}).values())
        groups = sorted(owned | {process.pid for process in processes})
        for session in groups:
            try:
                os.killpg(session, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in processes:
            process.terminate()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true",
                        help="write dsv4_programs.metadata.json without compiling or exporting objects")
    parser.add_argument("--compile-dense-program", nargs=2, metavar=("METADATA", "NAME"),
                        help="compile one full dense_trellis_k6 name against frozen --metadata-only JSON "
                             "using the same worklist options, into a new output directory")
    parser.add_argument("--compare-programs", type=Path, metavar="PROGRAMS.json",
                        help="require exact planning metadata parity with a compiled manifest")
    parser.add_argument("--geometry", default="flash",
                        help="comma-separated geometries in one table: flash, pro (DeepSeek V4; flash2 / pro2: one GPU of "
                             "its two-GPU head split), glm (GLM 5.x), "
                             "glm2 (GLM 5.x, one GPU of a two-GPU head split), mimo (MiMo V2 Flash), mimop (MiMo V2.6 Pro), "
                             "mimop2 (V2.6 Pro, one GPU of a two-GPU head split), mimof/mimof2 (V2.6 Flash MOPD), "
                             "glmf (GLM 5.3 Flash), glmf2 (GLM 5.3 Flash, one GPU of a two-GPU head split), "
                             "qwen4 (Qwen 3.8 Flash Next), qwen42 (Flash Next, one GPU of a two-GPU head split), qwen35 (Qwen 3.5 9B), qwen38 (Qwen 3.8 27B), "
                             "kimik3 (Kimi K3 KDA, 48 heads per TP2 rank), "
                             "step5/step52 (Step-5 full/two-GPU head split), minimax (vendor MXFP8 A8), "
                             "inkling2 (Inkling 2 Small biased-sink GQA attention), "
                             "glm_stage/glm2_stage (full/TP2 GLM primitive boundaries), "
                             "glmf_stage/glmf2_stage (full/TP2 GLM Flash primitive boundaries), "
                             "glm54 (GLM 5.4), glm54_tp2 (GLM 5.4, one GPU of a two-GPU split), "
                             "dense_trellis_k6 (native K6 core projections), "
                             "native_attention (block-128 FP8 projection stages), "
                             "nvfp4_w4a16 (ModelOpt W4A16_NVFP4 dense linear), "
                             "glimmer/glimmer2 (Muse-Glimmer full/TP2 D128 attention), "
                             "ling33 (Ling-3.3 TP1/TP2 KDA, whole MLA and dSpark), fitq2_fq6_vision, "
                             "nemochonk_nano, nemochonk_nano2, nemochonk_flash, nemochonk_flash2 (64/128 decode), ernie55f (target-only ERNIE 5.5 Flash programs), qwen4moe/qwen4moe2 (Qwen4 MoE full/two-GPU head split)")
    parser.add_argument("--fitq-a8-decode", action="store_true",
                        help="add the INT8 decode cores of the FITQ dense projections (SM120)")
    parser.add_argument("--fitq-a8-decode-families",
                        help="comma-separated dense families for --fitq-a8-decode (default: all eligible dense families)")
    parser.add_argument("--fitq-dense-codes",
                        help="comma-separated FITQ codes besides fq6 and plain8 for hy4f, glmf, glm54, ling33, qwen4moe, nemochonk and glimmer: "
                             "fq0p5,fq0p75,fq1,fq1p25,fq1p5,fq1p75,fq2,fq2p5,fq3,fq3p5,fq4,fq4p5,fq5,fq5p5 (default: none)")
    parser.add_argument("--fitq2-non128", action="store_true",
                        help="append opt-in native #1405 FITQ 2.0 plain8 rot_out=64 (Ling-3.3, GLM-5.4) and V4.1 fq6 vision AOT programs")
    parser.add_argument("--dense-trellis-families",
                        help="architecture tables for dense_trellis_k6: kimik3,glm,glm54,glmf,step5,muse,ml4,inkling2,hy4f,hy4,ernie55f,ergo,qwen4moe,v41,nemochonk,glimmer,ling33,v41_fitq "
                             "(default: kimik3; no checkpoint reads)")
    parser.add_argument("--native-expert-families", default="v41,dsv4f,dsv4p",
                        help="native_experts segment packages: v41,dsv4f,dsv4p")
    parser.add_argument("--expert-partial-width", type=int, default=4096)
    parser.add_argument("--expert-partial-topk", type=int, default=8)
    parser.add_argument("--decode-rows", type=int, default=64)
    parser.add_argument("--glmf-wide-decode-rows", type=int, default=128,
                        help="with glmf: also the decode and verify programs at this many rows (serve "
                             "--decode-rows 128), new stems after every other program; 0 exports none")
    parser.add_argument("--live-rows", default="",
                        help="comma-separated coordinator namespaces (e.g. glmf, or 'all'; empty/off disables) "
                             "to append zero-waste *_live decode programs reading *live_rows_ptr on device (#300)")
    parser.add_argument("--prefill-rows", type=int, default=4096)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--only", help="comma-separated stem suffixes (diagnostics)")
    parser.add_argument("--ergo-bms-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--wip-nano-reply", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--wip-ergo-bms", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--p3c-k3-kv", action="store_true",
                        help="append candidate K3 MiMo/Step-5/Muse KV exports after pin assembly")
    parser.add_argument("--context-split-only", action="store_true",
                        help="export K1 primitives for flash/pro/glm/glmf/kimik3, no engine wiring")
    parser.add_argument("--context-split", choices=("off", "on", "only"), default="off",
                        help="token-split attention primitives for flash/pro/glm/glmf/kimik3: on appends them after "
                             "every other program (existing stems unchanged); only exports nothing else")
    parser.add_argument("--mla-kv-caches", default="families",
                        help="families (the default: each geometry's own MLA_KV_FAMILY_CACHES), or comma-separated "
                             "MLA records for glm/glm2/glmf/glmf2/ml4 and the glm/glmf stages and "
                             "token-split programs: fp8 (the existing programs, always), bf16, i8, i8:i8, i4, i4:i8 "
                             "(i8:bf16 / i4:bf16 alias i8 / i4; GLM 5.3 Flash records are NoPE: no :i8). Each other "
                             "record adds its writers, readers and record gathers as *_kv{tag}[_m{rows}] stems "
                             "after the FP8 ones (needs the K2 kernels). kimik3/kimik31/kimi_split/hy4f/hy4f2/hy4/"
                             "hy42 take the integer records (BF16 and FP8 ship already) as *_{tag} / *{tag} stems "
                             "after every existing program; their MLA DFlash2 rings take i8 only")
    parser.add_argument("--capability", type=int, choices=(120, 121),
                        help="target CUDA compute capability (default: 120)")
    parser.add_argument(
        ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG,
        action="store_true",
        help="allow non-deterministic arrival-order DSA index_topk / paged_fused exports for non-shipping --only diagnostic A/B runs (#564)",
    )
    args = parser.parse_args(argv)
    if args.compile_dense_program and (args.metadata_only or args.only is not None or args.ergo_bms_only
                                       or args.allow_nondeterministic_dsa_topk):
        parser.error("--compile-dense-program requires a standalone non-diagnostic compile")
    if args.compare_programs and not args.metadata_only:
        parser.error("--compare-programs requires --metadata-only")
    if args.metadata_only and (args.ergo_bms_only or args.allow_nondeterministic_dsa_topk):
        parser.error("--metadata-only cannot produce non-shipping diagnostic manifests")
    if args.context_split_only:
        args.context_split = "only"
    args.context_split_only = args.context_split == "only"
    return args


@contextlib.contextmanager
def metadata_compilation():
    """Single-process Stage A. Keep the pinned AotProgram constructor and skip its backend."""
    from unittest.mock import patch
    from b12x.integration.cuteafd import _common
    from b12x._lib import compiler
    from b12x._lib.quant import mxfp8_rows

    class ForbiddenCompile:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("code generation during metadata export")

        __getitem__ = __call__  # cute.compile[options] must also fail closed

    # Keep both pinned descriptor paths. The MXFP8 memoizer would otherwise
    # return a previously compiled kernel or persist a metadata-only result.
    forbidden = ForbiddenCompile()
    with (
        patch.object(_common, "compile_cute", lambda *args, **kwargs: None),
        patch.object(mxfp8_rows, "b12x_compile", lambda *args, **kwargs: None),
        patch.object(mxfp8_rows._get_compiled_mxfp8_rows_quant, "_values", {}),
        patch.object(_common.cute, "compile", forbidden),
        patch.object(compiler, "compile", forbidden),
        patch.object(compiler, "_call_cute_compile", forbidden),
        patch.object(_common.AotProgram, "export_to_c", forbidden),
    ):
        yield


def _check_metadata(path, actual, expected):
    """Report the first strict JSON difference without dumping whole program records."""
    if type(actual) is type(expected):
        if isinstance(actual, dict):
            for key in sorted(actual.keys() | expected.keys()):
                _check_metadata(f"{path}.{key}", actual.get(key, _MISSING), expected.get(key, _MISSING))
            return
        if isinstance(actual, list):
            _check_metadata(f"{path}.length", len(actual), len(expected))
            for i, (a, b) in enumerate(zip(actual, expected)):
                _check_metadata(f"{path}[{i}]", a, b)
            return
        if actual == expected and (not isinstance(actual, float) or repr(actual) == repr(expected)):
            return

    def describe(value):
        return "<missing>" if value is _MISSING else repr(value)[:160]
    raise ValueError(f"PROGRAMS metadata mismatch at {path}: predicted {describe(actual)}, expected {describe(expected)}")


_MISSING = object()


def _artifact_field(record, path, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or (
            key.endswith("_sha256") and not re.fullmatch("[0-9a-fA-F]{64}", value)):
        raise ValueError(f"invalid {path}.{key}: {value!r}")
    return value


def verify_program_metadata(predicted, compiled):
    """Compare the complete ordered union, dropping only validated post-codegen fields."""
    # Recipe tuples and integer mapping keys have their wire representation on disk.
    def wire(value):
        return json.loads(json.dumps(value, allow_nan=False))

    _check_metadata("manifest", wire({k: v for k, v in predicted.items() if k != "programs"}),
                    {k: v for k, v in compiled.items() if k != "programs"})
    _check_metadata("program count", len(predicted["programs"]), len(compiled["programs"]))
    for index, (plan, record) in enumerate(zip(predicted["programs"], compiled["programs"])):
        label = _artifact_field(plan, f"programs[{index}]", "name")
        path = f"programs[{index}] {label}"
        expected = dict(record)
        _artifact_field(record, path, "name")
        if "card_plans" in record:
            expected["card_plans"] = [dict(card) for card in record["card_plans"]]
        for i, card in enumerate(expected.get("card_plans", [expected])):
            location = path
            if "card_plans" in record:
                location += f".card_plans[{i}]"
                _artifact_field(card, location, "label")
            for key in ("entry", "object_sha256"):
                _artifact_field(card, location, key)
                del card[key]
        if record.get("family") == "qwen4moe" and record.get("op") == "routed_w8a8":
            # The public name hashes the sealed receipt. Match the original
            # stable worklist label from both filenames before comparing ABI.
            geometry = record.get("geometry", {})
            digest = _artifact_field(geometry, path + ".geometry", "receipt_sha256")
            _artifact_field(geometry, path + ".geometry", "object_sha256")
            _check_metadata(path + ".object_file", label + ".o", record.get("object_file"))
            _check_metadata(path + ".rank_receipt_file", label + ".rank-receipt.json", record.get("rank_receipt_file"))
            _check_metadata(path + ".name", _qwen4moe_receipt_name(digest), record["name"])
            _check_metadata(path + ".geometry.object_sha256", record["object_sha256"], geometry["object_sha256"])
            expected["name"] = label
            del expected["object_file"], expected["rank_receipt_file"]
            expected["geometry"] = dict(geometry)
            del expected["geometry"]["object_sha256"], expected["geometry"]["receipt_sha256"]
        _check_metadata(path, wire(plan), expected)


def _dense_variant(predicted, name, manifest, work):
    """Resolve only after all families have assigned row policies and counter owners."""
    records = [p for p in predicted["programs"] if p["name"] == name]
    candidates = [item for item in work if item[0] == "dense_trellis_k6" and program_stem(*item[:3]) == name]
    if len(records) != 1 or len(candidates) != 1:
        raise ValueError(f"{name}: expected one dense prediction and recipe, got {len(records)} and {len(candidates)}")
    family, _, op, params, _ = candidates[0]
    header = {**predicted, "programs": []}
    _check_metadata("manifest", header, json.loads(json.dumps(manifest, allow_nan=False)))
    for key, value in (("family", family), ("op", op), ("params", params)):
        _check_metadata(f"{name}.{key}", records[0][key], json.loads(json.dumps(value, allow_nan=False)))
    return {**predicted, "programs": records}, candidates


def _dense_recording_recipe(thunk):
    # The cached entry includes dsv4_programs.h. Track the table emitters and
    # their transitive bindings even though they run after the codegen scope.
    return (thunk, program_minimum_sms, native_scalar_abi, native_module, native_table_entry, native_table_header)


def main(*, argv=None, predicted=None, recording=None) -> None:
    setup_started = time.monotonic()
    args = parse_args(argv)
    if recording is not None and not args.compile_dense_program:
        raise ValueError("dependency recording requires --compile-dense-program")
    if recording is not None and _export_cache is None:
        raise RuntimeError("dense dependency recording requires the export recorder")
    if predicted is not None and not args.compile_dense_program:
        raise ValueError("a frozen prediction requires --compile-dense-program")
    if args.metadata_only or args.compile_dense_program:
        if (globals().get("_placement_mode") or globals().get("_catalog_only")
                or any(globals().get(key) is not None for key in
                       ("_selected_object_labels", "_program_records", "_record_construction"))):
            raise SystemExit("metadata prediction and dense compilation require a standalone exporter")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.ergo_bms_only:
        if (globals().get("_placement_mode") or globals().get("_catalog_only")
                or globals().get("_selected_object_labels") is not None or globals().get("_program_records") is not None):
            raise SystemExit("--ergo-bms-only is a standalone diagnostic export")
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise SystemExit("--ergo-bms-only requires an empty diagnostic output directory")

    geometries = [name.strip() for name in args.geometry.split(",") if name.strip()]
    if not geometries or any(name not in VALID_GEOMETRIES for name in geometries):
        raise SystemExit("--geometry takes flash, flash2, pro, pro2, glm, glm2, mimo, mimo2, mimop, mimop2, mimof, mimof2, "
                         "glmf, glmf2, qwen4, qwen42, qwen35, qwen38, step5, step52, muse, muse2, glimmer, glimmer2, ml4, expert_partial, ergo_attention, ergo_exl3, ergo_mxfp4, ergo_tp, minimax, inkling2, inkling2_mini, hy4f, hy4f2, hy4, hy42, glm_stage, glm2_stage, glm54, glm54_tp2, glmf_stage, glmf2_stage, dense_trellis_k6, kimi_split, kimik3, kimik31, native_attention, nvfp4_w4a16, ernie55f, lfm3, ling3, ling32, ling33, fitq2_fq6_vision, nemochonk_nano, nemochonk_nano2, nemochonk_flash, nemochonk_flash2, qwen4moe, qwen4moe2 and/or qwen4moe_fp8")
    if args.context_split_only and any(name not in ("flash", "pro", "glm", "glmf", "kimik3") for name in geometries):
        raise SystemExit("--context-split-only takes flash, pro, glm, glmf and/or kimik3")
    if args.allow_nondeterministic_dsa_topk:
        _validate_nondeterministic_dsa_topk_output_dir(args.output_dir, only=args.only)
    try:
        live_programs.parse_live_rows_namespaces(args.live_rows)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    from b12x._lib.aot_target import describe_target

    target_capability = args.capability if args.capability is not None else 120
    describe_target(target_capability)
    if args.compile_dense_program:
        destination = args.output_dir
        if destination.exists():
            raise SystemExit("--compile-dense-program requires a new output directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
            args.output_dir = Path(stage)
            receipt = export_programs(args, setup_started, target_capability, geometries,
                                      predicted=predicted, recording=recording)
            if recording is not None:
                encoded = json.dumps(receipt, sort_keys=True, allow_nan=False)
            args.output_dir.rename(destination)
            if recording is not None:
                with (destination.parent / "inputs.json").open("x") as handle:
                    handle.write(encoded)
        return
    with metadata_compilation() if args.metadata_only else contextlib.nullcontext():
        export_programs(args, setup_started, target_capability, geometries)


def export_programs(args, setup_started, target_capability, geometries, *, predicted=None, recording=None):
    import torch
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) not in ((12, 0), (12, 1)) or (props.minor != 0 and not args.context_split_only and any(g not in ("expert_partial", "expert_reply", "native_experts", "ernie55f", "ergo_mxfp4", "ergo_exl3", "ergo_attention", "qwen4moe_fp8", "fitq2_fq6_vision") for g in geometries)):
        raise SystemExit("coordinator programs export on SM120 (K1 and standalone ERNIE primitives also on SM121)")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selected = set(args.only.split(",")) if args.only else None
    manifest, work = build_worklist(args, props)
    if args.compile_dense_program:
        source, name = args.compile_dense_program
        # The lazy compiler snapshots admission metadata before waiting for a slot.
        if predicted is None:
            predicted = json.loads(Path(source).read_bytes())
        prediction, work = _dense_variant(predicted, name, manifest, work)
    # Native builds and standalone comparisons need the ordered C dispatch
    # table. Placement and standalone Ergo qualification consume only the JSON.
    emit_table = not args.metadata_only and not args.ergo_bms_only and not globals().get("_placement_mode", False)
    entries, includes = [], []
    print(f"program worklist setup: {time.monotonic() - setup_started:.6f} seconds", flush=True)
    if globals().get("_catalog_only"):
        catalog = []
        for family, suffix, op, params, _ in work:
            if selected is not None and suffix not in selected:
                continue
            stem = program_stem(family, suffix, op)
            sms = (170, 188) if props.minor == 0 and op == "sparse_mla" and params.get("route") == "decode" else (None,)
            catalog.append({"name": stem, "labels": [stem if n is None else f"{stem}_sm{n}" for n in sms]})
        (output / "program-catalog.json").write_text(json.dumps({"manifest": manifest, "programs": catalog}, indent=2) + "\n")
        return
    # Per-program reuse (python/tools/lib/_export_cache.py): only under the export
    # cache's recorder. Programs compile independently of which others the
    # geometry list requests; their recipes read every argument except these.
    program_cache = (_export_cache.ProgramCache(output)
                     if not args.metadata_only and not args.compile_dense_program and _export_cache
                     and not globals().get("_disable_program_cache") else None)
    if recording is not None:
        program_cache = recording
    if program_cache is not None:
        program_cache.start()
    object_selection = globals().get("_selected_object_labels")
    records = globals().get("_program_records")
    record_construction = globals().get("_record_construction")
    device = [props.major, props.minor, props.multi_processor_count]
    diagnostic = selected is not None
    allow_nondet = bool(getattr(args, "allow_nondeterministic_dsa_topk", False))

    # Expand the ordered worklist and satisfy cache hits in the parent before
    # deciding whether to spawn parallel workers for misses.
    program_specs = []
    misses = []
    cached_count = 0
    for work_index, (family, suffix, op, params, thunk) in enumerate(work):
        if selected is not None and suffix not in selected:
            continue
        stem = program_stem(family, suffix, op)
        if object_selection is not None and not any(label == stem or label.startswith(stem + "_sm")
                                                    for label in object_selection):
            continue
        # Card-specific split/merge plans retain their numerics and matching
        # scratch layouts. Native load selects once, before graph capture.
        plan_sms = (170, 188) if props.minor == 0 and op == "sparse_mla" and params.get("route") == "decode" else (None,)
        capacity = int(params.get("max_rows", args.prefill_rows))
        _validate_dsa_topk_env_if_needed(
            stem, op=op, family=family, params=params,
            allow_nondeterministic=allow_nondet,
        )
        plan_specs = []
        for sms in plan_sms:
            label = stem if sms is None else f"{stem}_sm{sms}"
            if object_selection is not None and label not in object_selection:
                continue
            # What this program compiles: its recipe's captured values (code is a
            # recorded read), never which other programs the scope requested.
            try:
                recipe = _export_cache.recipe_identity(thunk) if program_cache is not None else None
            except _export_cache.Unidentifiable as error:
                recipe = None
                program_cache.unidentified.append(f"{label}: {error}")
            identity = program_identity(family, suffix, op, params, label, sms, capacity, device, diagnostic, recipe)
            cacheable = (recording is None and program_cache is not None and object_selection is None
                         and recipe is not None and not allow_nondet)

            def _validate_cached_metadata(metadata: dict) -> bool:
                cached_geometry = metadata.get("geometry") if isinstance(metadata, Mapping) else None
                if isinstance(cached_geometry, Mapping):
                    validate_table_residency(stem, cached_geometry, diagnostic=diagnostic)
                _validate_dsa_topk_program_if_needed(
                    stem,
                    cached_geometry if isinstance(cached_geometry, Mapping) else None,
                    op=op, family=family, params=params,
                    allow_nondeterministic=allow_nondet,
                )
                if records is not None and records.active and "ir_record" not in metadata:
                    return False  # stored without an IR record: a records worker compiles it
                return True

            reused = (
                program_cache.lookup(identity, validate_metadata=_validate_cached_metadata)
                if cacheable
                else None
            )
            plan_spec = {
                "work_index": work_index, "stem": stem, "sms": sms, "label": label,
                "capacity": capacity, "thunk": thunk, "identity": identity,
                "cacheable": cacheable, "reused": reused, "compiled": None,
            }
            if reused is not None:
                cached_count += 1
            else:
                misses.append(plan_spec)
            plan_specs.append(plan_spec)
        program_specs.append((family, suffix, op, params, stem, plan_sms, capacity, plan_specs))

    in_process_hooks = record_construction is not None or records is not None or object_selection is not None
    from _export_jobs import export_jobs
    miss_labels = [spec["label"] for spec in misses]
    unique_labels = len(miss_labels) == len(set(miss_labels))
    jobs = (min(export_jobs(), len(misses))
            if __name__ == "__main__" and not args.metadata_only and not in_process_hooks and unique_labels and len(misses) > 1
            else 1)

    if jobs > 1:
        print(f"dsv4 programs: {len(misses)} exports to compile, {jobs} workers ({cached_count} cached)", flush=True)
        payloads = [
            (spec["work_index"], spec["stem"], spec["sms"], spec["label"],
             spec["capacity"], spec["identity"], spec["cacheable"])
            for spec in misses
        ]
        compiled_results = _compile_program_tasks(
            payloads, jobs, args, target_capability, output, program_cache is not None,
        )
        for spec, compiled in zip(misses, compiled_results):
            spec["compiled"] = compiled
            if program_cache is not None:
                if program_cache.recorder is not None:
                    for filename in (f"{spec['label']}.o", f"{spec['label']}.h"):
                        program_cache.recorder.guarded(program_cache.recorder.note_write, output / filename)
                if compiled["cache_outcome"] == "miss":
                    program_cache.misses += 1
                elif compiled["cache_outcome"] == "uncacheable":
                    program_cache.uncacheable += 1

    if recording is not None:
        if len(program_specs) != 1 or len(program_specs[0][-1]) != 1:
            raise RuntimeError("expected a single dense program and plan")
        plan = program_specs[0][-1][0]
        if plan["reused"] is not None or plan["compiled"] is not None or plan["sms"] is not None:
            raise RuntimeError("expected one uncached in-process dense compilation")

    # Assemble manifests, headers and C tables in exact deterministic worklist order.
    for family, suffix, op, params, stem, plan_sms, capacity, plan_specs in program_specs:
        plans, scratch, modules = [], {}, []
        abi = None
        minimum_sms = 0
        for spec in plan_specs:
            sms = spec["sms"]
            label = spec["label"]
            reused = spec["reused"]
            compiled = spec["compiled"]
            scope = None
            if reused is not None:
                geometry, plan_scratch, program_abi, checked = (
                    reused["geometry"], reused["scratch"], reused["abi"], reused["checked"])
                if family == "dense_trellis_k6" and "fitq_abi" in params:
                    geometry = dict(geometry, fitq_abi=params["fitq_abi"])
                if records is not None:
                    records.restore_plan(label, geometry, program_abi)
                    if records.active:
                        records.restore(output, label, reused["ir_record"])
                object_sha256 = hashlib.sha256((output / f"{label}.o").read_bytes()).hexdigest()
            elif compiled is not None:
                geometry, plan_scratch, program_abi, checked, object_sha256 = (
                    compiled["geometry"], compiled["scratch"], compiled["abi"],
                    compiled["checked"], compiled["object_sha256"],
                )
            else:
                thunk = spec["thunk"]
                is_dsa_topk = allow_nondet or is_dsa_index_topk_program(
                    op=op, stem=stem, family=family, params=params,
                )
                nondet_ctx = _dsa_topk_nondet_scope(allow_nondet) if is_dsa_topk else contextlib.nullcontext()
                dependencies = _dense_recording_recipe(thunk) if recording is not None else thunk
                with (program_cache.scope(recipe=dependencies) if program_cache is not None
                      else contextlib.nullcontext()) as scope:
                    if record_construction is not None:
                        program, plan_scratch = record_construction(
                            functools.partial(
                                _construct_program_with_scratch,
                                nondet_ctx, exportable_compilation, thunk, sms, capacity,
                            )
                        )
                    else:
                        with nondet_ctx, exportable_compilation():
                            program = thunk() if sms is None else thunk(sm_count=sms)
                        plan_scratch = program.scratch_bytes(capacity)
                    # The serving-table and deterministic top-k gates precede writing any object.
                    with (program_cache.pause_execution_tracking() if program_cache is not None else contextlib.nullcontext()):
                        raw_geometry = getattr(program, "geometry", None)
                        if isinstance(raw_geometry, Mapping):
                            validate_table_residency(stem, raw_geometry, diagnostic=diagnostic)
                        _validate_dsa_topk_program_if_needed(
                            stem, raw_geometry, op=op, family=family, params=params,
                            allow_nondeterministic=allow_nondet,
                        )
                    program = _bind_fitq_abi_geometry(program, family, params)
                    if args.metadata_only:
                        if program.compiled is not None:
                            raise RuntimeError(f"{label}: metadata recipe returned compiled code")
                    else:
                        program.export_to_c(str(output), label, "cuteafd_" + label)
                        checked = validate_exported_header(program, output / f"{label}.h", "cuteafd_" + label)
                # The JSON form, as a reused program carries it, so plans compare alike.
                geometry, program_abi = json.loads(json.dumps(dict(program.geometry))), json.loads(json.dumps(program.abi))
                if not args.metadata_only:
                    object_sha256 = hashlib.sha256((output / f"{label}.o").read_bytes()).hexdigest()
                    if recording is not None:
                        recorded_inputs = (spec["identity"], scope, object_sha256)
            program_abi = {**program_abi, "scalars": [tuple(item) for item in program_abi["scalars"]]}
            validate_table_residency(stem, geometry, diagnostic=diagnostic)
            _validate_dsa_topk_program_if_needed(
                stem, geometry, op=op, family=family, params=params,
                allow_nondeterministic=allow_nondet,
            )
            if family == "dense_trellis_k6" and "fitq_abi" in params:
                geometry = dict(geometry, fitq_abi=params["fitq_abi"])
            if family == "dense_trellis_k6" and op == "trellis_input":
                want_k_order = "fitq2" if params.get("fitq2_order") else None
                got_k_order = geometry.get("k_order")
                if got_k_order != want_k_order:
                    raise ValueError(
                        f"{stem}: compiled k_order {got_k_order!r} differs from requested {want_k_order!r}"
                    )
            minimum_sms = max(minimum_sms, program_minimum_sms(stem, geometry))
            if abi is not None and program_abi != abi:
                raise ValueError(f"{stem}: card plans disagree on their ABI")
            abi = program_abi
            kinds, public_scalars = native_scalar_abi(stem, geometry, abi["scalars"])
            if not args.metadata_only and checked["argument_count"] != len(abi["pointers"]) + len(kinds) + 1:
                raise ValueError(f"{label}: header argument count disagrees with the ABI")
            if reused is None and compiled is None and spec["cacheable"]:
                metadata = {"geometry": geometry, "scratch": plan_scratch, "checked": checked, "abi": abi}
                ir_record = records.record(output, label) if records is not None and records.active else None
                if ir_record is not None:
                    metadata["ir_record"] = ir_record
                program_cache.store_program(spec["identity"], scope, [f"{label}.o", f"{label}.h"], metadata)
            for key, size in plan_scratch.items():
                scratch[key] = max(scratch.get(key, 0), size)
            artifact = {} if args.metadata_only else {"entry": checked["symbol"], "object_sha256": object_sha256}
            plans.append({"sm_count": sms, "label": label, "geometry": dict(geometry),
                          "scratch_bytes_at_capacity": plan_scratch, **artifact})
            if emit_table:
                includes.append(label)
                modules.append(native_module(label, checked["symbol"]))
        public_name, public_geometry, receipt_files = stem, plans[-1]["geometry"], {}
        if family == "qwen4moe" and op == "routed_w8a8":
            if len(plans) != 1:
                raise ValueError(f"{stem}: routed Qwen4 MoE must have one static rank object")
            if args.metadata_only:
                _require_rank_bindings(stem, public_geometry)
                public_geometry = {"arch": target_capability, "rank_geometry": public_geometry}
            else:
                public_name, public_geometry, receipt_files = qwen4moe_routed_receipt(
                    output, plans[0]["label"], target_capability, public_geometry,
                    abi, scratch, checked, plans[0]["object_sha256"])
        manifest["programs"].append({
            "name": public_name, "family": family, "op": op, "params": params,
            "geometry": public_geometry, **receipt_files,
            "pointers": [dict(zip(("name", "dtype", "shape", "role"), p)) for p in abi["pointers"]],
            "scalars": [dict(zip(("name", "type"), s)) for s in public_scalars],
            "scratch_bytes_at_capacity": scratch, "capacity_rows": capacity,
            **({"card_plans": plans} if len(plans) > 1 else artifact),
        })
        if emit_table:
            entries.append(native_table_entry(public_name, modules, len(abi["pointers"]), kinds, minimum_sms))
        if not args.metadata_only:
            print(f"exported {stem}: {len(abi['pointers'])} pointers, scalars '{kinds}', plans {plan_sms}", flush=True)
    if program_cache is not None and recording is None:
        program_cache.report()
    if not manifest["programs"]:
        raise SystemExit("no programs selected")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline dsv4 AOT export initialized CUDA")
    if args.compile_dense_program:
        verify_program_metadata(prediction, json.loads(json.dumps(manifest, allow_nan=False)))
    if args.metadata_only:
        if args.compare_programs:
            verify_program_metadata(manifest, json.loads(args.compare_programs.read_bytes()))
        (output / "dsv4_programs.metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"predicted {len(manifest['programs'])} programs")
    elif args.ergo_bms_only:
        (output / "dsv4_programs.ergo-bms-diagnostic.json").write_text(json.dumps(manifest, indent=2) + "\n")
    elif allow_nondet:
        diagnostic_manifest = {
            **manifest,
            "diagnostic_schema": manifest.get("schema", 1),
            "non_shipping_diagnostic": True,
            "allow_nondeterministic_dsa_topk": True,
        }
        diagnostic_manifest.pop("schema", None)
        (output / "dsv4_programs.nondeterministic-diagnostic.json").write_text(
            json.dumps(diagnostic_manifest, indent=2) + "\n"
        )
    else:
        if emit_table:
            (output / "dsv4_programs.h").write_text(native_table_header(includes, props.minor, entries))
        (output / "dsv4_programs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if recording is not None:
        return recording.input_receipt(*recorded_inputs)


if __name__ == "__main__":
    main()
