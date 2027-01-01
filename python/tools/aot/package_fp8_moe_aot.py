#!/usr/bin/env python3
"""Build or verify an exact FP8 routed-expert package (``fp8-<geometry>``).

The checkpoint's E4M3 experts with FP32 128x128 block scales (or MXFP4
experts, ``mimop``: packed E2M1 + UE8M0 per 32; or NVIDIA ModelOpt NVFP4
experts, ``<family>_nvfp4`` into ``fp8-<family>-nvfp4``: packed E2M1 + E4M3
per 16 + FP32 per-expert weight and activation calibration, W4A4 from original
BF16 inputs at every row count) run as
``b12x.integration.cuteafd.fp8_moe`` programs (route ``auto``: grouped GEMV
up to 1024 live rows (MXFP4 on GB10: 640) and the expert-stationary streaming
GEMMs above on GB10 (spark packages, wire input; MXFP4 gate/up by
block-scaled E4M3 x E2M1 MMAs); GEMV up to 2048 rows and the grouped TMA GEMM
above for SM120 / BF16 input). A package holds one directory
per layout, each with ``libcuteafd_fp8moe.so`` carrying one program per
capacity, and a verified ``manifest.json``:

  fp8-mimo/
    manifest.json
    tp1/libcuteafd_fp8moe.so     full intermediate (RTX local / MTP layers)
    tp2/libcuteafd_fp8moe.so     half (Spark TP2)
    tp4/libcuteafd_fp8moe.so     quarter (Spark TP4: every rank runs the same slice width)
    tp6/libcuteafd_fp8moe.so     sixth in whole 128-blocks (2048: 3/2 blocks, stored 384 zero-padded)

Library ABI (``native/shared/include/cuteafd_fp8_moe.h``)::

    int32_t cuteafd_fp8moe_info(uint32_t* words, uint32_t count);
        words: [0] bytes [version=7, storage, activation, projection]. Storage:
        1 FP8 block128, 2 MXFP4, 4 NVFP4 W4A4, 5 BF16 (no scales).
        Activation: 1 pre-SiLU clamp/BF16 intermediate, 2 post-SiLU clamp/FP32
        product, 3 SwiGLU-OAI, 4 SiTU, 5 ungated ReLU squared, 6 unclamped
        FP32-once product (native FP8, exact +0.0 limit), 7 ungated tanh-clamped
        squared ReLU (MXFP4 W4A8, positive finite clamp scale in word[8],
        neutral alpha=1/beta=0, null-safe w1/s1).
        Projection: 1 BF16 gate/up and down. All bytes are mandatory.
        [1] hidden, [2] slice, [3] experts, [4] top-k,
        [5] intermediate, [6] tp, [7] input dtype (7 = FP8 K32 wire rows, 1 = BF16 rows,
        8 = pre-quantized NVFP4 rows: E2M1 [H/2], E4M3 [H/16], F32 amax, 12 zero bytes),
        [8] SwiGLU limit (FP32 bits, 0 = none), [9] capacities n, [10..18) capacities
        [18] alpha (FP32 bits), [19] beta (FP32 bits); neutral 1/0 for SiLU.
    int32_t cuteafd_fp8moe_scratch_bytes(uint32_t capacity, uint64_t* bytes);
    int32_t cuteafd_fp8moe_decode_recipe(uint32_t capacity, const char** recipe);
        // what decides the bits of a decode capacity (JSON), as its kernels state it
    int32_t cuteafd_fp8moe_create(void** context);           // loads every program on the current device
    int32_t cuteafd_fp8moe_launch(void* context, uint32_t capacity, void* const* pointers,
                                  int32_t rows, void* stream);  // pointers: the fp8_moe ABI (11)
    void    cuteafd_fp8moe_destroy(void* context);
    int32_t cuteafd_fp8moe_set_options(void* context, uint32_t options);
        // the large-row form of FP8 programs: 0 the package default ("auto"),
        // 1 W8A16 (the former programs), 2 W8A8 (BF16 rows quantized to wire rows)

FP8 packages run wire-input large row counts W8A8 (b12x fp8_moe: block-scaled
E4M3 x E4M3 gate/up over the wire rows) and BF16 rows W8A16 by default. Each
capacity whose program differs in another form also carries that form's
program (compile_fp8_moe_aot(prefill="w8a16" | "w8a8")), launched while the
matching option is set.

  package_fp8_moe_aot.py build --role spark --geometry mimo --output DIR --build-dir DIR \\
      --cxx c++ --cuda-include I --cuda-libdir L --runtime libcute_dsl_runtime.so
  package_fp8_moe_aot.py verify --package DIR
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("B12X_COMPILE_DISK_CACHE", "0")
os.environ.setdefault("B12X_COMPILE_MEMORY_CACHE", "0")

SCHEMA = "cuteafd.fp8moe-package.v1"
ROLE_LAYOUTS = {"coordinator": ("tp1", "tp2")}
ABI_VERSION = 7
STORAGE = {"fp8": 1, "mxfp4": 2, "mxfp4a8": 2, "nvfp4a4": 4, "bf16": 5, "mxfp8": 6, "nvfp4dyn": 7}
REPLY_LAYOUT_STORAGES = (1, 2, 4, 5, 6)
ACTIVATION = {"silu_bf16_product": 1, "silu_post_clamp_fp32_product": 2, "swigluoai": 3, "situ": 4,
              "silu_fp32_once": 6, "clamped_relu2": 7}
PROJECTION = {"bf16": 1}
ROLE_COMPUTE = {"spark": (12, 1), "coordinator": (12, 0)}
# Spark ranks take the FP8 K32 wire rows of the expert protocol; coordinator
# experts take the BF16 activations directly (no input quantization at all).
ROLE_INPUT = {"spark": "wire", "coordinator": "bf16"}


def input_kind(role: str, weights: str, requested: str | None = None) -> str:
    """NVFP4 quantizes the original BF16 row once with each expert's scale.
    MXFP8 experts are W8A8: every role takes the FP8 K32 wire rows."""
    if weights == "mxfp8":
        if requested not in (None, "wire"):
            raise ValueError("MXFP8 W8A8 requires FP8 K32 wire input")
        return "wire"
    if requested == "nvfp4" and weights != "nvfp4":
        raise ValueError("exact NVFP4 input requires NVFP4 W4A4 weights")
    if weights == "nvfp4" and requested == "nvfp4":
        # Exact pre-quantized W4A4 rows (the coordinator ran the same quantizer).
        return "nvfp4"
    if weights in ("nvfp4", "bf16"):
        if requested not in (None, "bf16"):
            raise ValueError(f"{weights.upper()} requires BF16 input; FP8 K32 wire loses checkpoint numerics")
        return "bf16"
    return requested or ROLE_INPUT[role]

LIBRARY = "libcuteafd_fp8moe.so"
POINTERS = 11
MAX_CAPACITIES = 8
INFO_WORDS = 10 + MAX_CAPACITIES + 2
# Large-row program forms, in cuteafd_fp8moe_set_options order.
FORMS = ("auto", "w8a16", "w8a8")
DECODE_ROWS = 128  # capacities up to this one decode: a row keeps its bits in all of them
SEGMENT_MAX_ROWS = 2 * 4096  # two merged units (cuteafd_core::spark_executions::SEGMENT_MAX_ROWS)


def segmented_forms(g, wire: bool, fused: bool) -> tuple[str, ...]:
    """Large-row forms of a Spark package's row-addressed (merged-wave) program:
    every form of an FP8/MXFP4 wire stream; one program for MXFP8 W8A8 wire
    streams and for calibrated NVFP4 W4A4 over BF16 rows, whose arithmetic has
    no forms (the bridge answers every form with it). Fused gate/up only: the
    engine's segment scratch formula is the fused region list."""
    if getattr(g, "kind", None) == "mxfp4a8" or (
        g.weights == "mxfp4" and getattr(g, "activations", None) == "a8"
    ):
        return ("auto",) if wire else ()
    if g.weights in ("fp8", "mxfp4"):
        return FORMS if wire else ()
    if g.weights == "mxfp8":
        return ("auto",) if wire else ()
    a4 = g.weights == "nvfp4" and getattr(g, "activations", None) == "a4" and getattr(g, "activation", None) != "situ"
    return ("auto",) if a4 and not wire and fused else ()


def core_variants(role: str, weights: str, build_kind: str = "development") -> tuple[bool, ...]:
    """Only release packages include optional compressed-reply producers."""
    return (False, True) if build_kind == "release" and role == "spark" and weights != "nvfp4" else (False,)


def package_core_variants(args, base, layouts, wire):
    kind = os.environ.get("CUTEAFD_BUILD_KIND", "development") if (
        args.role == "spark" and base.weights != "nvfp4") else "development"
    if getattr(args, "wip_nano_reply", False):
        if (kind != "development" or args.role != "spark" or args.geometry != "nemochonk_nano"
                or base.weights != "mxfp4" or not wire or layouts != ["tp1"]):
            raise ValueError("--wip-nano-reply requires a development Nano MXFP4 TP1 wire worker")
        return (False, True)
    return core_variants(args.role, base.weights, kind)


def segment_replies(weights: str) -> bool:
    """Whether a row-addressed program also gets a compressed-reply producer.
    SparkInfer's reply layout refuses row-addressed MXFP8, so MXFP8 merged waves
    carry BF16 replies only (the Spark worker runs compressed replies singly)."""
    return weights != "mxfp8"


def segment_scratch_bytes(g, rows: int, form: str, wire: bool, input_kind: str | None = None) -> int:
    """Segment scratch at ``rows`` of the SEGMENT_MAX_ROWS program. MXFP8 has
    one stream route whose region list (with its route-weight plane) is the
    ordinary stream's at the compiled tile-table bound; SparkInfer's segment
    helper predates MXFP8 row addresses."""
    from b12x.integration.cuteafd.fp8_moe import fp8_moe_scratch_bytes, fp8_moe_segment_scratch_bytes
    kind = {"input_kind": input_kind} if input_kind else {}
    if g.weights == "mxfp8":
        return fp8_moe_scratch_bytes(g, "stream", rows, wire, form, max_rows=SEGMENT_MAX_ROWS, **kind)
    return fp8_moe_segment_scratch_bytes(g, rows, SEGMENT_MAX_ROWS, form, wire=wire, **kind)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_kernels(path: Path) -> set[str]:
    """The kernel classes whose code an exported object holds (``<module><class>`` without dots)."""
    names = set(re.findall(rb"\.nv\.info\.(\w+)", path.read_bytes()))
    kernels = {match[1].decode() for name in names
               if (match := re.fullmatch(rb"kernel_cutlass_\w*?_(b12x\w+?)_object_at_\w+", name))}
    other = sorted(name.decode() for name in names if b"_b12x" not in name or b"_object_at_" not in name)
    if other:
        raise ValueError(f"{path}: device code of no known SparkInfer kernel class: {other}. Refused on purpose, "
                         "because its part of the decode recipe would go unnoticed; teach object_kernels the name")
    if not kernels:
        raise ValueError(f"{path}: no SparkInfer kernel found")
    return kernels


def decode_recipe(stated: list[dict], launched: set[str]) -> dict:
    """One recipe per stage from the statements of the kernels the program really contains.

    ``stated`` is what each kernel object of the compiled route says about itself
    (SparkInfer ``_decode_recipe``). A route may hold kernels it never launches; those
    do not count. A kernel in the object without a statement, or two kernels that state
    one stage differently (their choice depends on the rows of the wave), is an error."""
    silent = sorted(launched - {kernel["kernel"] for kernel in stated if kernel["recipe"]})
    if silent:
        raise ValueError(f"no decode recipe from {silent}; state it in the kernel class")
    recipe = {}
    for kernel in stated:
        if kernel["kernel"] not in launched:
            continue
        for stage, statement in kernel["recipe"].items():
            if recipe.setdefault(stage, statement) != statement:
                raise ValueError(f"{kernel['kernel']} computes {stage} as {statement}, "
                                 f"another kernel of the same program as {recipe[stage]}")
    missing = {stage for kernel in stated for stage in kernel["recipe"] or ()} - set(recipe)
    if missing - {"combine"}:
        raise ValueError(f"no launched kernel computes {sorted(missing)}")
    return recipe


def program_decode_recipe(stem: str, program, path: Path) -> dict:
    """The recipe of one exported decode ``program`` whose object is ``path``."""
    stated = program.geometry.get("decode_recipes")
    if not stated:
        raise ValueError(f"{stem}: this SparkInfer source states no decode recipes")
    try:
        return decode_recipe(stated, object_kernels(path))
    except ValueError as error:
        raise ValueError(f"{stem}: {error}") from error


def decode_recipes(programs: list[dict]) -> list[dict]:
    """``[{"capacity", "recipe"}]`` of the decode capacities; every form and the
    core-only variant (the same program without the combine) must agree."""
    recipes = {}
    decode = [p for p in programs if p["capacity"] <= DECODE_ROWS and not p.get("segmented", False)]
    for p in sorted(decode, key=lambda p: (p["capacity"], p.get("core_only", False))):
        recipe = p.get("decode_recipe")
        if not recipe or ("combine" in recipe) == bool(p.get("core_only", False)):
            raise ValueError(f"{p['stem']}: no complete decode recipe")
        full = recipes.setdefault(p["capacity"], recipe)
        if recipe != {stage: v for stage, v in full.items() if stage in recipe} or set(full) - set(recipe) - {"combine"}:
            raise ValueError(f"{p['stem']}: decode recipe differs from the capacity's other programs")
    return [{"capacity": capacity, "recipe": recipe} for capacity, recipe in recipes.items()]


def decode_reach(capacities: list[int]) -> list[int]:
    """The capacities a wave of 1..DECODE_ROWS rows can run in. A launch takes the first that
    fits, so that is every one below DECODE_ROWS and the first from there on, however wide."""
    wide = [c for c in capacities if c >= DECODE_ROWS]
    return sorted(c for c in capacities if c < DECODE_ROWS) + sorted(wide)[:1]


def check_decode_coverage(name: str, reach: list[int], missing: list[int]) -> None:
    if not reach:
        raise ValueError(f"{name}: no capacity")
    if missing and missing[0] > DECODE_ROWS:
        raise ValueError(f"{name}: waves of {reach[-2] + 1} to {DECODE_ROWS} rows would run in m{missing[0]}, "
                         f"which has no decode recipe; export m{DECODE_ROWS} too")
    if missing:
        raise ValueError(f"{name}: decode capacities {missing} have no decode recipe; export the package again")
    if len(reach) > 1 and reach[0] != 1:
        raise ValueError(f"{name}: decode capacities {reach} have no m1 to compare with; export m1 too")


def check_decode_recipes(name: str, capacities: list[int], recipes: list[dict] | None) -> None:
    """A row's bits must not depend on the rows beside it: one recipe, m1's, for every capacity
    a decode wave can run in. The engine applies the same rule at load (``check_decode_recipes``
    in cuteafd-ffi). Where all decode waves run in one wide capacity there is nothing to compare."""
    reach = decode_reach(capacities)
    if not reach:
        raise ValueError(f"{name}: no capacity")
    if len(reach) == 1 and reach[0] > DECODE_ROWS:
        return
    stated = {}
    for entry in recipes if isinstance(recipes, list) else [] if recipes is None else [recipes]:
        if not (isinstance(entry, dict) and type(entry.get("capacity")) is int and entry["capacity"] not in stated
                and isinstance(entry.get("recipe"), dict) and entry["recipe"]):
            raise ValueError(f"{name}: malformed decode recipe entry {entry!r:.200}; export the package again")
        stated[entry["capacity"]] = entry["recipe"]
    missing = [c for c in reach if c not in stated]
    check_decode_coverage(name, reach, missing)
    canonical = stated[reach[0]]
    for capacity in reach[1:]:
        recipe = stated[capacity]
        stages = [stage for stage in sorted(set(recipe) | set(canonical)) if recipe.get(stage) != canonical.get(stage)]
        if stages:
            raise ValueError(f"{name}: m{capacity} computes {stages} differently from m1: "
                             f"{[recipe.get(s) for s in stages]} against {[canonical.get(s) for s in stages]}")


def capacity_scratch(programs: list[dict]) -> list[dict]:
    """Match the static ABI reservation across every retained prefill form."""
    scratch = {}
    for program in programs:
        if program.get("segmented", False):
            continue
        capacity = program["capacity"]
        scratch[capacity] = max(scratch.get(capacity, 0), program["scratch"])
    return [{"capacity": capacity, "scratch_bytes": scratch[capacity]}
            for capacity in sorted(scratch)]


def bridge_tables(programs: list[dict], info: list[int]) -> tuple[str, str, str]:
    """Validate and format the static tables before any object-dependent data."""
    layout_rows = []
    # The bridge's reply layout derives the down output's offset for these storages only:
    # the dynamic-amax (7) and divisor-convention (8) NVFP4 routes lay their scratch out
    # differently and their combine may be unweighted (#2187), so no compressed reply.
    if any(p.get("core_only", False) for p in programs) and (info[0] >> 8) & 0xff not in REPLY_LAYOUT_STORAGES:
        raise ValueError("compressed replies are not supported for this expert storage")
    for p in programs:
        if not p.get("core_only", False):
            continue
        previous = 0
        for layout in p["reply_layouts"]:
            end, route, metadata = layout["end_rows"], layout["route"], layout["metadata_bytes"]
            if (not previous < end <= p["capacity"] or route not in (1, 2, 3)
                    or metadata <= 0 or metadata % 1024 or layout["a4_split"] not in (0, 1)
                    or (p.get("segmented", False) and route != 3)):
                raise ValueError("invalid installed reply scratch layout")
            layout_rows.append(f'  {{{p["capacity"]}u, {FORMS.index(p["form"])}u, {int(p.get("segmented", False))}u, '
                f'{end}u, {route}u, {metadata}ull, '
                f'{p["act_row_bytes"]}u, {layout["a4_split"]}u}}')
            previous = end
        if previous != p["capacity"]:
            raise ValueError("installed reply scratch layouts do not cover capacity")
    layout_table = ",\n".join(layout_rows) or "  {}"
    route_rows = []
    grouping_rows = []
    for p in programs:
        if p.get("segmented", False) or p.get("core_only", False):
            continue
        previous = 0
        for segment in p["arithmetic_routes"]:
            end, route = segment["end_rows"], segment["route_id"]
            if not previous < end <= p["capacity"] or route not in (0, 1, 2, 3):
                raise ValueError("invalid installed arithmetic route segment")
            route_rows.append(f'  {{{p["capacity"]}u, {FORMS.index(p["form"])}u, {end}u, {route}u}}')
            previous = end
        if previous != p["capacity"]:
            raise ValueError("installed arithmetic routes do not cover capacity")
        grouping = p["weight_read_grouping"]
        contract = {"exact_grouping": 1, "conservative_route_upper_bound": 2}[grouping["contract"]]
        previous = 0
        for segment in grouping["segments"]:
            end, group = segment["end_rows"], segment["group_rows"]
            if not previous < end <= p["capacity"] or group < 1:
                raise ValueError("invalid installed weight-read grouping segment")
            if contract == 2 and group != 1:
                raise ValueError("conservative route bound must charge each routed occurrence")
            grouping_rows.append(f'  {{{p["capacity"]}u, {FORMS.index(p["form"])}u, {end}u, {group}u, {contract}u}}')
            previous = end
        if previous != p["capacity"]:
            raise ValueError("installed weight-read grouping does not cover capacity")
    return layout_table, ",\n".join(route_rows), ",\n".join(grouping_rows)


def bridge_source(programs: list[dict], info: list[int]) -> str:
    includes = "\n".join(f'#include "{p["stem"]}.h"' for p in programs)
    rows = ",\n".join(
        f'  {{{p["capacity"]}u, {p["scratch"]}ull, {FORMS.index(p["form"])}u, {int(p.get("segmented", False))}u, {p.get("minimum_rows", 0)}u, {p.get("act_row_bytes", 0)}u, {int(p.get("core_only", False))}u, _mlir_cuteafd_{p["stem"]}_cuda_init, '
        f'_mlir_cuteafd_{p["stem"]}_cuda_load_to_device, {p["entry"]}}}' for p in programs)
    layout_table, route_table, grouping_table = bridge_tables(programs, info)
    recipe_table = ",\n".join(
        f'  {{{entry["capacity"]}u, {json.dumps(json.dumps(entry["recipe"], sort_keys=True, separators=(",", ":")))}}}'
        for entry in decode_recipes(programs)) or "  {0u, nullptr}"
    words = ", ".join(f"{w}u" for w in info)
    return f"""// Generated by package_fp8_moe_aot.py: exact FP8 routed-expert programs.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <mutex>
{includes}

namespace {{
using ModuleFn = void (*)(void**);
using LaunchFn = void (*)(void**, int32_t);
struct Program {{
  uint32_t capacity;
  uint64_t scratch;
  uint32_t form;  // 0 the default program, 1 its W8A16 form, 2 its W8A8 form
  uint32_t segmented, minimum_rows, act_row_bytes, core_only;
  ModuleFn initialize;
  ModuleFn load;
  LaunchFn launch;
}};
const Program kPrograms[] = {{
{rows}
}};
constexpr uint32_t kCount = sizeof(kPrograms) / sizeof(kPrograms[0]);
const uint32_t kInfo[{INFO_WORDS}] = {{{words}}};
struct WeightReadGroup {{ uint32_t capacity, form, end_rows, group_rows, contract; }};
const WeightReadGroup kWeightReadGroups[] = {{
{grouping_table}
}};
struct ArithmeticRoute {{ uint32_t capacity, form, end_rows, route_id; }};
const ArithmeticRoute kArithmeticRoutes[] = {{
{route_table}
}};
struct DecodeRecipe {{ uint32_t capacity; const char* recipe; }};
const DecodeRecipe kDecodeRecipes[] = {{
{recipe_table}
}};
struct ReplyLayout {{ uint32_t capacity, form, segmented, end_rows, route;
  uint64_t metadata_bytes; uint32_t act_row_bytes, a4_split; }};
const ReplyLayout kReplyLayouts[] = {{
{layout_table}
}};
struct Context {{
  uint32_t form;
}};
// AOT launchers keep package-global kernel handles. Reuse the same libraries
// across ranks so per-device loading never replaces another rank's handles.
std::mutex library_mutex;
cudaLibrary_t libraries[kCount] = {{}};
uint32_t library_references = 0;
void unload_libraries() {{
  for (uint32_t i = 0; i < kCount; ++i) {{
    if (libraries[i]) cudaLibraryUnload(libraries[i]);
    libraries[i] = nullptr;
  }}
}};
// The capacity's program in the requested form; the default program when the
// capacity has no such form (the forms are the same program there).
const Program* find(uint32_t capacity, uint32_t form, bool segmented = false, bool core_only = false) {{
  const Program* fallback = nullptr;
  for (uint32_t i = 0; i < kCount; ++i) {{
    if (kPrograms[i].capacity != capacity || bool(kPrograms[i].segmented) != segmented
        || bool(kPrograms[i].core_only) != core_only) continue;
    if (kPrograms[i].form == form) return &kPrograms[i];
    if (!kPrograms[i].form) fallback = &kPrograms[i];
  }}
  return fallback;
}}
}}  // namespace

extern "C" int32_t cuteafd_fp8moe_info(uint32_t* words, uint32_t count) {{
  if (!words || count < {INFO_WORDS}) return cudaErrorInvalidValue;
  std::memcpy(words, kInfo, sizeof(kInfo));
  return cudaSuccess;
}}

// Static query: zero rows names the selected program's final segment.
extern "C" int32_t cuteafd_fp8moe_weight_read_group(uint32_t capacity, uint32_t form, uint32_t rows,
                                                    uint32_t* group_rows, uint32_t* contract) {{
  if (form > 2u || rows > capacity || !group_rows || !contract) return cudaErrorInvalidValue;
  const Program* program = find(capacity, form);
  if (!program) return cudaErrorInvalidValue;
  const uint32_t required = rows ? rows : capacity;
  for (const auto& group : kWeightReadGroups) {{
    if (group.capacity == capacity && group.form == program->form && required <= group.end_rows) {{
      *group_rows = group.group_rows;
      *contract = group.contract;
      return cudaSuccess;
    }}
  }}
  return cudaErrorInvalidValue;
}}

// Static arithmetic identity, selected with exactly the launch form fallback.
extern "C" int32_t cuteafd_fp8moe_arithmetic_route(uint32_t capacity, uint32_t form, uint32_t rows,
                                                   uint32_t* route_id, uint32_t* end_rows) {{
  if (form > 2u || !rows || rows > capacity || !route_id || !end_rows) return cudaErrorInvalidValue;
  const Program* program = find(capacity, form);
  if (!program) return cudaErrorInvalidValue;
  for (const auto& route : kArithmeticRoutes) {{
    if (route.capacity == capacity && route.form == program->form && rows <= route.end_rows) {{
      *route_id = route.route_id;
      *end_rows = route.end_rows;
      return cudaSuccess;
    }}
  }}
  return cudaErrorInvalidValue;
}}

// What decides the bits of a decode capacity, stated by the kernels it launches.
extern "C" int32_t cuteafd_fp8moe_decode_recipe(uint32_t capacity, const char** recipe) {{
  if (!capacity || !recipe) return cudaErrorInvalidValue;
  for (const auto& entry : kDecodeRecipes) {{
    if (entry.capacity == capacity) {{
      *recipe = entry.recipe;
      return cudaSuccess;
    }}
  }}
  return cudaErrorInvalidValue;
}}

// Scratch of the capacity's largest form (callers size scratch before choosing).
// Row-addressed programs are sized by the segment query, even at a shared capacity.
extern "C" int32_t cuteafd_fp8moe_scratch_bytes(uint32_t capacity, uint64_t* bytes) {{
  if (!find(capacity, 0u) || !bytes) return cudaErrorInvalidValue;
  *bytes = 0;
  for (uint32_t i = 0; i < kCount; ++i)
    if (kPrograms[i].capacity == capacity && !kPrograms[i].segmented && kPrograms[i].scratch > *bytes)
      *bytes = kPrograms[i].scratch;
  return cudaSuccess;
}}

// The segment bound is a code extent, not an allocation extent. Ordinary
// capacities and scratch queries never include these programs.
extern "C" int32_t cuteafd_fp8moe_segment_info(uint32_t form, uint32_t* maximum,
                                                uint32_t* minimum, uint32_t* act_row_bytes) {{
  if (form > 2u || !maximum || !minimum || !act_row_bytes) return cudaErrorInvalidValue;
  const Program* program = find({SEGMENT_MAX_ROWS}u, form, true);
  *maximum = program ? program->capacity : 0u;
  *minimum = program ? program->minimum_rows : 0u;
  *act_row_bytes = program ? program->act_row_bytes : 0u;
  return cudaSuccess;
}}
extern "C" int32_t cuteafd_fp8moe_segment_scratch_bytes(uint32_t rows, uint64_t* bytes) {{
  if (!bytes || !rows || rows > {SEGMENT_MAX_ROWS}u) return cudaErrorInvalidValue;
  auto align = [](uint64_t n) {{ return (n + 1023u) / 1024u * 1024u; }};
  const uint64_t pairs = uint64_t(rows) * kInfo[4];
  const uint64_t groups = pairs < kInfo[3] ? pairs : kInfo[3];
  const uint64_t tiles = (pairs + 127u) / 128u + groups;
  *bytes = 0;
  for (const auto& p : kPrograms) {{
    if (!p.segmented) continue;
    const uint64_t bound = uint64_t(p.capacity) * kInfo[4];
    const uint64_t max_tiles = (bound + 127u) / 128u + (bound < kInfo[3] ? bound : kInfo[3]);
    const uint64_t padded = tiles * 128u;
    // Calibrated NVFP4 W4A4 (storage 4/8, fused): packed input and act rows with
    // their E4M3 scales; other streams: one activation row per routed pair.
    // MXFP8 (storage 6) adds its F32 route-weight plane after the down output.
    const uint32_t storage = (kInfo[0] >> 8) & 0xffu;
    const uint64_t middle = (storage == 4u || storage == 8u)
        ? align(padded * kInfo[1] / 2u) + align(padded * kInfo[1] / 16u)
          + align(padded * kInfo[2] / 2u) + align(padded * kInfo[2] / 16u)
        : align(padded * p.act_row_bytes);
    const uint64_t gamma = storage == 6u ? align(4u * pairs) : 0u;
    const uint64_t size = align(4u * (4u + 3u * kInfo[3] + max_tiles))
        + 2u * align(4u * pairs) + middle + align(pairs * kInfo[1] * 2u) + gamma;
    if (size > *bytes) *bytes = size;
  }}
  return *bytes ? cudaSuccess : cudaErrorInvalidValue;
}}

// Offsets name the existing core scratch; no token output or new allocation.
extern "C" int32_t cuteafd_fp8moe_reply_layout(uint32_t capacity, uint32_t form, uint32_t rows,
                                               uint32_t segmented, uint64_t* words, uint32_t count) {{
  if (form > 2u || segmented > 1u || !rows || rows > capacity || !words || count < 4u)
    return cudaErrorInvalidValue;
  const Program* program = find(capacity, form, bool(segmented), true);
  if (!program) return cudaErrorInvalidValue;
  auto align = [](uint64_t n) {{ return (n + 1023u) / 1024u * 1024u; }};
  const uint64_t pairs = uint64_t(rows) * kInfo[4];
  const uint64_t groups = pairs < kInfo[3] ? pairs : kInfo[3];
  for (const auto& l : kReplyLayouts) {{
    if (l.capacity != capacity || l.form != program->form || l.segmented != segmented || rows > l.end_rows) continue;
    const uint64_t grouped = l.route == 1u ? pairs : 64u * ((pairs + 63u) / 64u + groups);
    const uint64_t tiles = (pairs + 127u) / 128u + groups;
    const uint64_t metadata = l.route == 1u ? 4u * (4u + 3u * kInfo[3] + 1u) : l.metadata_bytes;
    const uint64_t pair_pos = align(metadata) + align(4u * (l.route == 3u ? pairs : grouped));
    uint64_t y = pair_pos + align(4u * pairs);
    if (l.route == 3u) {{
      const uint64_t padded = tiles * 128u;
      if (((kInfo[0] >> 8) & 0xffu) == 4u) {{
        y += align(padded * kInfo[1] / 2u) + align(padded * kInfo[1] / 16u)
            + 2u * align(l.a4_split ? pairs * kInfo[2] * 2u : 0u)
            + align(padded * kInfo[2] / 2u) + align(padded * kInfo[2] / 16u);
      }} else y += align(padded * l.act_row_bytes);
    }}
    words[0] = 1u; words[1] = pair_pos; words[2] = y;
    words[3] = (l.route == 3u ? pairs : grouped) * kInfo[1] * 2u;
    return cudaSuccess;
  }}
  return cudaErrorInvalidValue;
}}

extern "C" int32_t cuteafd_fp8moe_set_options(void* context, uint32_t options) {{
  auto* ctx = static_cast<Context*>(context);
  if (!ctx || options > 2u) return cudaErrorInvalidValue;
  ctx->form = options;
  return cudaSuccess;
}}

extern "C" void cuteafd_fp8moe_destroy(void* context) {{
  auto* ctx = static_cast<Context*>(context);
  if (!ctx) return;
  std::lock_guard<std::mutex> guard(library_mutex);
  if (--library_references == 0) unload_libraries();
  delete ctx;
}}

extern "C" int32_t cuteafd_fp8moe_create(void** context) {{
  if (!context) return cudaErrorInvalidValue;
  int device = -1;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  std::lock_guard<std::mutex> guard(library_mutex);
  for (uint32_t i = 0; i < kCount; ++i) {{
    cudaLibrary_t* library = &libraries[i];
    if (!library_references) {{
      void* init_args[] = {{&library, &status}};
      kPrograms[i].initialize(init_args);
      if (status != cudaSuccess) {{ unload_libraries(); return status; }}
    }}
    // The AOT loader sets dynamic-SMEM opt-in for this device on the shared
    // kernels, including programs needing more than the default 48 KiB.
    int32_t device_id = device;
    void* load_args[] = {{&library, &device_id, &status}};
    kPrograms[i].load(load_args);
    if (status != cudaSuccess) {{
      if (!library_references) unload_libraries();
      return status;
    }}
  }}
  auto* ctx = new Context{{}};
  ++library_references;
  *context = ctx;
  return cudaSuccess;
}}

static int32_t launch(void* context, uint32_t capacity, void* const* pointers, int32_t rows,
                      void* stream, bool segmented, bool core_only = false) {{
  if (!context) return cudaErrorInvalidValue;
  const Program* program = find(capacity, static_cast<Context*>(context)->form, segmented, core_only);
  if (!program || !pointers || rows < 1 || uint32_t(rows) > capacity) return cudaErrorInvalidValue;
  void* values[{POINTERS}];
  void* arguments[{POINTERS} + 3];
  const uint32_t storage = (kInfo[0] >> 8) & 0xffu;
  const uint32_t activation = (kInfo[0] >> 16) & 0xffu;
  for (uint32_t i = 0; i < {POINTERS}; ++i) {{
    const bool unused_scale = storage == 5u && (i == 4u || i == 6u || i == 8u);
    const bool unused_gate = (activation == 5u || activation == 7u) && (i == 3u || i == 4u);
    if (!pointers[i] && !unused_scale && !unused_gate) return cudaErrorInvalidValue;
    values[i] = pointers[i];
    arguments[i] = &values[i];
  }}
  int32_t count = rows;
  int32_t result = 0;
  arguments[{POINTERS}] = &count;
  arguments[{POINTERS} + 1] = &stream;
  arguments[{POINTERS} + 2] = &result;
  program->launch(arguments, {POINTERS} + 3);
  return result;
}}
extern "C" int32_t cuteafd_fp8moe_launch(void* context, uint32_t capacity, void* const* pointers,
                                         int32_t rows, void* stream) {{
  return launch(context, capacity, pointers, rows, stream, false);
}}
extern "C" int32_t cuteafd_fp8moe_launch_core(void* context, uint32_t capacity, void* const* pointers,
                                              int32_t rows, void* stream) {{
  return launch(context, capacity, pointers, rows, stream, false, true);
}}
extern "C" int32_t cuteafd_fp8moe_launch_segments_core(void* context, void* const* pointers,
                                                       int32_t rows, void* stream) {{
  return launch(context, {SEGMENT_MAX_ROWS}u, pointers, rows, stream, true, true);
}}
extern "C" int32_t cuteafd_fp8moe_launch_segments(void* context, void* const* pointers,
                                                  int32_t rows, void* stream) {{
  return launch(context, {SEGMENT_MAX_ROWS}u, pointers, rows, stream, true);
}}
"""


def exact_widths(intermediate: int, tp: int, unit: int = 128) -> list[int]:
    """Stored widths of TP ranks owning whole 128-row blocks exactly (TP6 of
    2048: 384, 384, 384, 384, 256, 256), as the worker's exact layouts expect."""
    if unit not in (16, 32, 64, 128):
        return []
    blocks = intermediate // unit
    if not 1 <= tp <= 8 or intermediate % unit or blocks < tp:
        return []
    return [(blocks // tp + (rank < blocks % tp)) * unit for rank in range(tp)]


def spark_layouts(intermediate: int, *, exact: bool = True, unit: int = 128) -> list[str]:
    """Every geometric TP1..8 layout, with unequal whole-H128 rank extents."""
    layouts = []
    for tp in range(1, 9):
        widths = exact_widths(intermediate, tp, unit)
        if not widths:
            continue
        layout = f"tp{tp}"
        layouts.append(layout)
        if exact and len(set(widths)) > 1:
            layouts.extend(f"{layout}-w{width}" for width in sorted(set(widths), reverse=True))
    return layouts


def with_width(g, width: int):
    """``g`` compiled for a stored slice of ``width`` rows (an exact layout):
    the programs read only ``g.slice``, so the subclass overrides it."""
    from dataclasses import dataclass, fields

    @dataclass(frozen=True)
    class ExactSlice(type(g)):
        width: int = 0

        @property
        def slice(self) -> int:  # noqa: D401 - overrides the padded width
            return self.width

    values = {f.name: getattr(g, f.name) for f in fields(g)}
    return ExactSlice(**values, width=int(width))


def layout_geometry(base, layout: str):
    """``tp<n>`` (padded) or ``tp<n>-w<width>`` (exact) -> (tp, geometry)."""
    tp_part, _, width = layout.partition("-w")
    tp = int(tp_part.removeprefix("tp"))
    if tp not in range(1, 9):
        raise SystemExit(f"{layout}: Spark TP must be in 1..8")
    if not exact_widths(base.intermediate, tp, 16 if base.weights == "nvfp4" else 32 if base.weights == "mxfp4" else 128):
        raise SystemExit(f"{layout}: intermediate {base.intermediate} needs a nonempty whole-H128 slice per rank")
    from spark_packages import geometry_native_layout, layout_ownership_unit
    policy = geometry_native_layout(getattr(base, 'name', ''))
    g = base.with_tp(tp)
    if width:
        widths = exact_widths(base.intermediate, tp)
        if policy and tp in policy['exact_worlds']:
            widths += exact_widths(base.intermediate, tp, layout_ownership_unit(policy, base.intermediate, tp))
        if base.weights == "mxfp4":
            widths += exact_widths(base.intermediate, tp, 32)
        if int(width) not in widths:
            raise SystemExit(f"{layout}: no rank of TP{tp} owns {width} rows of {base.intermediate} exactly")
        stored = int(width)
        if base.weights == "mxfp4":
            from mxfp4_layouts import generic_stored_width
            stored = generic_stored_width(base.hidden, stored)
        g = with_width(g, stored)
    return tp, g


def activation_params(activation, weights, alpha, beta, limit) -> tuple[float, float]:
    import math

    if not math.isfinite(limit) or limit < 0:
        raise ValueError("SwiGLU limit must be finite and nonnegative")
    if activation == "silu_fp32_once" and (weights != "fp8" or limit != 0.0 or math.copysign(1.0, limit) != 1.0):
        raise ValueError("FP32-once requires native FP8 and explicit +0.0 limit")
    # SiTU is the Inkling contract: MXFP8 W8A8 always, NVFP4 only as its dynamic-amax W4A4.
    if (activation == "situ" and weights not in ("mxfp8", "nvfp4")) or (weights == "mxfp8" and activation != "situ"):
        raise ValueError("SiTU is the Inkling expert activation: MXFP8 W8A8 or dynamic-amax NVFP4 W4A4")
    if activation == "clamped_relu2":
        if weights != "mxfp4" or not math.isfinite(limit) or limit <= 0:
            raise ValueError("clamped_relu2 requires MXFP4 weights and a positive finite clamp scale")
    if activation == "swigluoai":
        if (weights != "nvfp4" or alpha is None or beta is None
                or not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(beta) or limit <= 0):
            raise ValueError("SwiGLU-OAI requires native NVFP4, positive finite alpha/limit and finite beta")
        return float(alpha), float(beta)
    if alpha not in (None, 1.0) or beta not in (None, 0.0):
        raise ValueError("SiLU, SiTU and clamped_relu2 require neutral alpha=1 and beta=0")
    return 1.0, 0.0


def static_scale_metadata(g) -> dict:
    """Only calibrated static NVFP4 carries multiplier/divisor globals."""
    return ({"scale_convention": getattr(g, "scale_convention", "multiplier")}
            if g.weights == "nvfp4" and not getattr(g, "dynamic_nvfp4", False) else {})


def info_words(g, capacities: list[int], wire: bool, nvfp4_input: bool = False) -> list[int]:
    if nvfp4_input and (wire or g.kind not in ("nvfp4a4", "nvfp4dyn")):
        raise ValueError("pre-quantized NVFP4 input requires NVFP4 W4A4 weights")
    limit = struct.unpack("<I", struct.pack("<f", float(g.swiglu_limit)))[0]
    import math

    if not math.isfinite(g.swiglu_limit) or g.swiglu_limit < 0:
        raise ValueError("SwiGLU limit must be finite and nonnegative")
    if g.kind not in STORAGE or g.activation not in ACTIVATION or g.projection not in PROJECTION:
        raise ValueError("unknown expert storage/activation/projection contract")
    if g.activation == "silu_fp32_once" and (g.kind != "fp8" or limit != 0):
        raise ValueError("FP32-once ABI7 requires native FP8 storage and raw +0.0 limit")
    if g.kind == "mxfp4" and g.activation != "silu_bf16_product":
        raise ValueError("MXFP4 A16 supports only the pre-SiLU activation contract")
    if g.kind == "mxfp4a8" and g.activation != "clamped_relu2":
        raise ValueError("MXFP4 W4A8 supports only the clamped_relu2 activation contract")
    if g.activation == "clamped_relu2" and g.kind != "mxfp4a8":
        raise ValueError("clamped_relu2 requires MXFP4 W4A8 (kind='mxfp4a8')")
    if wire and g.weights in ("nvfp4", "bf16"):
        raise ValueError("NVFP4/BF16 packages require BF16 input")
    if not capacities or any(c <= 0 or c > 0x7fffffff for c in capacities) or capacities != sorted(set(capacities)):
        raise ValueError("capacities must be positive, strictly increasing int32 values")
    alpha, beta = activation_params(g.activation, g.weights, getattr(g, "swiglu_alpha", None),
                                    getattr(g, "swiglu_beta", None), g.swiglu_limit)
    convention = getattr(g, "scale_convention", "multiplier")
    if convention not in ("multiplier", "divisor") or (convention == "divisor" and g.kind != "nvfp4a4"):
        raise ValueError("invalid NVFP4 checkpoint scale convention")
    storage = 8 if convention == "divisor" else STORAGE[g.kind]
    contract = ABI_VERSION | storage << 8 | ACTIVATION[g.activation] << 16 | PROJECTION[g.projection] << 24
    words = [contract, g.hidden, g.slice, g.experts, g.top_k, g.intermediate, g.tp,
             8 if nvfp4_input else 7 if wire else 1, limit,
             len(capacities), *capacities]
    if len(words) > 10 + MAX_CAPACITIES:
        raise ValueError(f"at most {MAX_CAPACITIES} capacities per package")
    params = [struct.unpack("<I", struct.pack("<f", value))[0] for value in (alpha, beta)]
    return words + [0] * (10 + MAX_CAPACITIES - len(words)) + params


def variant_link_command(args, raw: Path, object_root: Path, target: Path, stems):
    """Existing FP8 bridge/object linker recipe, including exact class decode."""
    return [args.cxx, "-shared", "-fPIC", "-std=c++17", f"-I{args.cuda_include}", f"-I{object_root}",
            str(raw / "fp8moe_bridge.cc"), *[str(object_root / f"{stem}.o") for stem in stems],
            f"-L{args.cuda_libdir}", "-lcudart", f"-L{args.runtime.parent}", "-lcute_dsl_runtime",
            "-Wl,-z,defs", "-o", str(target)]


@contextlib.contextmanager
def _geometry_only():
    """Stop the pinned FP8 recipe at its compile_program boundary in the offline process."""
    from b12x._lib import compiler
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import fp8_moe, _common
    from cutlass import cute

    def describe(launch, *, name, operands, scalars, key, geometry=None, scratch=None, doc="",
                 version=1, validate_scalars=None):
        return _common.AotProgram(name=name, compiled=None, operands=tuple(operands),
                                  scalars=tuple(scalars), geometry=dict(geometry or {}),
                                  scratch=dict(scratch or {}), doc=doc, validate_scalars=validate_scalars)

    def forbid_codegen(*args, **kwargs):
        raise RuntimeError("unexpected FP8 code generation in metadata-only mode")

    # Like describe_target, this runs in a single-target exporter subprocess.
    with kernel_resolution_guard("FP8 metadata-only"), contextlib.ExitStack() as restore:
        for module, name, replacement in (
            (fp8_moe, "compile_program", describe), (_common, "compile_cute", forbid_codegen),
            (compiler, "compile", forbid_codegen), (cute, "compile", forbid_codegen),
        ):
            restore.callback(setattr, module, name, getattr(module, name))
            setattr(module, name, replacement)
        yield


def _compile_fp8_moe_program(raw: Path | None, stem: str, g, capacity: int, form: str,
                             segmented: bool, core_only: bool, wire: bool, fork_kind: str | None) -> dict:
    """Use the same recipe for prediction (raw=None) and object export."""
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.fp8_moe import (
        auto_large_rows, compile_fp8_moe_aot, fp8_moe_reply_layout,
        fp8_moe_scratch_bytes, nvfp4_a4_fused,
    )
    with exportable_compilation(), (_geometry_only() if raw is None else contextlib.nullcontext()):
        program = compile_fp8_moe_aot(g, route="stream" if segmented else "auto",
                                      max_rows=capacity, wire=wire, prefill=form, row_addresses=segmented, core_only=core_only,
                                      **({"input_kind": fork_kind} if fork_kind else {}))
    if raw is None and program.compiled is not None:
        raise RuntimeError(f"{stem}: metadata-only recipe compiled a program")
    entry = {"stem": stem, "capacity": capacity, "form": form,
             "scratch": (segment_scratch_bytes(g, capacity, form, wire, fork_kind) if segmented
                         else fp8_moe_scratch_bytes(g, "auto", capacity, wire, form,
                                                   **({"input_kind": fork_kind} if fork_kind else {}))),
             "segmented": segmented, "core_only": core_only,
             "minimum_rows": auto_large_rows(wire, g.kind, form) + 1 if segmented else 0,
             "act_row_bytes": ((g.slice + g.slice // 32 + 15) // 16 * 16
                               if program.geometry["mxfp4_down_a8"] or g.weights == "mxfp8"
                               else 2 * g.slice),
             "weight_read_grouping": program.geometry["weight_read_grouping"],
             "arithmetic_routes": program.geometry["arithmetic_routes"]}
    if core_only:
        reply_layouts = []
        ends = ([capacity] if segmented else
                [v["end_rows"] for v in program.geometry["arithmetic_routes"]])
        for end in ends:
            reply_layout = fp8_moe_reply_layout(g, route="stream" if segmented else "auto",
                rows=end, max_rows=capacity, wire=wire, prefill=form, row_addresses=segmented,
                **({"input_kind": fork_kind} if fork_kind else {}))
            # pair_row is the first region following the metadata reservation.
            pair_rows = (end * g.top_k if reply_layout["route"] in ("decode", "stream") else
                         64 * ((end * g.top_k + 63) // 64 + min(g.experts, end * g.top_k)))
            metadata = reply_layout["pair_pos_offset"] - (4 * pair_rows + 1023) // 1024 * 1024
            reply_layouts.append(dict(end_rows=end, route={"decode": 1, "prefill": 2, "stream": 3}[reply_layout["route"]],
                metadata_bytes=metadata, a4_split=int(not nvfp4_a4_fused())))
        entry["reply_layouts"] = reply_layouts
    if raw is None:
        return entry
    program.export_to_c(str(raw), stem, "cuteafd_" + stem)
    checked = validate_exported_header(program, raw / f"{stem}.h", "cuteafd_" + stem)
    if checked["argument_count"] != POINTERS + 2:
        raise ValueError(f"{stem}: unexpected ABI arity {checked['argument_count']}")
    entry["entry"] = checked["symbol"]
    if capacity <= DECODE_ROWS and not segmented:
        entry["decode_recipe"] = program_decode_recipe(stem, program, raw / f"{stem}.o")
    return entry


def package_layouts(base, args: argparse.Namespace) -> list[str]:
    """The layout directories of one `build` command."""
    unit = 16 if base.weights == "nvfp4" else 32 if base.weights == "mxfp4" else 128
    if getattr(args, "all_spark_counts", False) and (args.role != "spark" or args.layouts):
        raise SystemExit("--all-spark-counts requires Spark role without --layouts")
    if args.layouts:
        layouts = args.layouts.split(",")
    elif args.role == "spark":
        from spark_packages import geometry_worlds
        worlds = range(1, 9) if getattr(args, "all_spark_counts", False) else geometry_worlds(args.geometry)
        layouts = [f"tp{world}" for world in worlds if exact_widths(base.intermediate, world, unit)]
    else:
        layouts = list(ROLE_LAYOUTS[args.role])
    if args.role == "spark" and base.weights == "nvfp4":
        from spark_packages import geometry_worlds
        allowed = geometry_worlds(args.geometry)
        if any(int(layout.partition("-w")[0][2:]) not in allowed for layout in layouts):
            raise SystemExit(f"NVFP4 is deprecated; worlds {allowed}")
    if args.geometry.startswith(("glmfdense", "inkling2_mini")) and not args.layouts:
        layouts = ["tp1"]  # Coordinator TP1-only expert package (no RTX TP2 backend).
    if args.exact_slices:
        # Exact layouts beside each padded TP layout whose ranks would store padding.
        for layout in list(layouts):
            tp = int(layout.partition("-w")[0].removeprefix("tp"))
            widths = sorted(set(exact_widths(base.intermediate, tp)), reverse=True)
            if tp > 1 and widths and base.with_tp(tp).slice * tp > base.intermediate:
                layouts += [f"tp{tp}-w{w}" for w in widths if f"tp{tp}-w{w}" not in layouts]
    # Fine-unit MXFP4 programs coexist with the qualified H128 layouts while
    # balanced placement is gated. One width is selected for each rank/layer.
    if args.exact_slices and base.weights == "mxfp4" and args.role == "spark":
        for tp in range(1, 9):
            if f"tp{tp}" in layouts and base.intermediate // 128 % tp:
                layouts += [f"tp{tp}-w{width}" for width in sorted(set(exact_widths(base.intermediate, tp, 32)), reverse=True)
                            if f"tp{tp}-w{width}" not in layouts]
    from spark_packages import geometry_native_layout, layout_ownership_unit
    policy = geometry_native_layout(args.geometry)
    if args.exact_slices and args.role == 'spark' and policy:
        for tp in policy['exact_worlds']:
            if f'tp{tp}' in layouts:
                layouts += [f'tp{tp}-w{width}' for width in sorted(set(
                    exact_widths(base.intermediate, tp, layout_ownership_unit(policy, base.intermediate, tp))), reverse=True)
                    if f'tp{tp}-w{width}' not in layouts]
    return layouts


def package_metadata(manifest: dict, programs: dict[str, list[dict]]) -> dict:
    """Keep bridge inputs absent from the shipped manifest as well as its plan fields."""
    plan = {k: v for k, v in manifest.items() if k not in ("files", "runtime", "layouts", "metadata_sha256")}
    plan["layouts"] = {
        name: {k: v for k, v in layout.items() if k != "decode_recipe"}
        for name, layout in manifest["layouts"].items()
    }
    return {"manifest": plan, "programs": {
        name: [{k: v for k, v in p.items() if k not in ("entry", "decode_recipe")} for p in entries]
        for name, entries in programs.items()
    }}


def check_metadata(predicted: dict, actual: dict) -> None:
    import difflib

    def canonical(value):
        return json.dumps(value, indent=2, sort_keys=True, allow_nan=False).splitlines()

    before, after = canonical(predicted), canonical(actual)
    if before != after:
        diff = difflib.unified_diff(before, after, "predicted", "compiled", lineterm="")
        raise ValueError("FP8 MoE metadata mismatch\n" + "\n".join(diff))


def metadata_digest(metadata: dict) -> str:
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_prediction(path: Path) -> dict:
    predicted = json.loads(path.read_bytes())
    if not isinstance(predicted, dict):
        raise ValueError("FP8 MoE metadata mismatch: expected Stage A object")
    return predicted


def compiler_geometry(g):
    """Padded and exact layouts compile the stored width, irrespective of TP."""
    from dataclasses import asdict

    geometry = asdict(g)
    geometry.pop("tp")
    geometry.pop("width", None)  # ExactSlice only
    geometry["slice"] = g.slice
    return geometry


def restore_program(reuse: Path, raw: Path, identity: dict) -> dict | None:
    """Rust snapshots only source-checked entries into this private directory."""
    stem = identity["stem"]
    directory = reuse / stem
    if not directory.exists():
        return None
    saved = json.loads((directory / "manifest.json").read_bytes())
    # Re-evaluate the full compiler recipe even on a partial package hit.
    compiled = saved["identity"].copy()
    del compiled["static_environment"]
    if metadata_digest(compiled) != metadata_digest(identity):
        return None
    for suffix in (".o", ".h"):
        name = stem + suffix
        shutil.copyfile(directory / name, raw / name)
        if digest(raw / name) != saved["files"][name]["sha256"]:
            raise ValueError(f"{stem}: changed reuse input {name}")
    return saved["program"]


def record_program(recording, directory, identity, scope, files, entry, raw):
    directory.mkdir(parents=True)
    members = {}
    for name in files:
        dest = directory / name
        shutil.copyfile(raw / name, dest)
        members[name] = {"bytes": dest.stat().st_size, "sha256": digest(dest)}
    receipt = recording.input_receipt(identity, scope, members[files[0]]["sha256"])
    receipt.update(files=members, program=entry)
    (directory / "manifest.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))


def build(args: argparse.Namespace, *, predicted: dict | None = None, recording=None) -> None:
    if recording is not None and (not args.verify_metadata or args.metadata_only):
        raise ValueError("FP8 dependency recording requires Stage B")
    if not args.metadata_only:
        for option in ("build_dir", "cuda_include", "cuda_libdir", "runtime"):
            if getattr(args, option) is None:
                raise SystemExit(f"--{option.replace('_', '-')} required for object export")
    if args.verify_metadata and predicted is None:
        predicted = load_prediction(args.verify_metadata)
    # The pinned bootstrap otherwise installs a writable compiler backend cache.
    cache_root = os.environ.get("CUTEAFD_EXPORT_CACHE")
    if args.metadata_only:
        os.environ["CUTEAFD_EXPORT_CACHE"] = "off"
    try:
        import _pinned_sparkinfer
    finally:
        if args.metadata_only:
            if cache_root is None:
                del os.environ["CUTEAFD_EXPORT_CACHE"]
            else:
                os.environ["CUTEAFD_EXPORT_CACHE"] = cache_root
    from b12x._lib.aot_target import describe_target

    describe_target(ROLE_COMPUTE[args.role])
    import torch
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, prefill_forms, nvfp4_a4_fused

    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) != ROLE_COMPUTE[args.role]:
        raise SystemExit(f"{args.role} packages need compute {ROLE_COMPUTE[args.role]}")
    base = GEOMETRIES[args.geometry]
    from spark_packages import LING33_FP8_GEOMETRIES, LING33_FP8_CAPACITIES
    default_caps = LING33_FP8_CAPACITIES if args.geometry in LING33_FP8_GEOMETRIES else "1,16,80,128,256,1024,4096"
    capacities = sorted({int(v) for v in (args.capacities or default_caps).split(",")})
    layouts = package_layouts(base, args)
    kind = input_kind(args.role, base.weights, args.input)
    wire, nvfp4_input = kind == "wire", kind == "nvfp4"
    variants = package_core_variants(args, base, layouts, wire)
    # Exact NVFP4 wire input (fp8_moe ``input_kind``); None keeps the legacy wire bool.
    fork_kind = "nvfp4" if nvfp4_input else None
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; remove it or choose another --output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": SCHEMA, "role": args.role, "geometry": args.geometry,
                "sparkinfer_revision": _pinned_sparkinfer.REVISION, "compute": [props.major, props.minor],
                "sms": props.multi_processor_count, "layouts": {}, "files": {}}
    if args.verify_metadata:
        header = predicted.get("manifest") if isinstance(predicted, dict) else None
        if not isinstance(header, dict) or not isinstance(header.get("layouts"), dict):
            raise ValueError("FP8 MoE metadata mismatch: expected manifest and layouts objects")
        keys = ("schema", "role", "geometry", "sparkinfer_revision", "compute", "sms")
        check_metadata({**{k: header.get(k) for k in keys}, "layouts": sorted(header["layouts"])},
                       {**{k: manifest[k] for k in keys}, "layouts": sorted(layouts)})
    layout_programs = {}
    identities = {}
    pending_cache_stores = []
    _ec = None if args.metadata_only else _sys.modules.get("_export_cache")
    if recording is not None:
        recording.start()
        program_cache = recording
    else:
        program_cache = _ec.standalone_program_cache(args.build_dir) if _ec else None
    try:
      with tempfile.TemporaryDirectory(prefix=".fp8moe-package-", dir=args.output.parent) as temporary:
        stage = Path(temporary)
        compiled_widths = {}
        for layout in layouts:
            tp, g = layout_geometry(base, layout)
            # TP is inspection metadata; kernels, routes and scratch use slice.
            # Preserve a distinct bridge (and its TP info word) per destination.
            compile_key = (g.slice, g.kind, wire, *(("nvfp4",) if nvfp4_input else ()), tuple(capacities), g.hidden, g.experts, g.top_k,
                           g.activation, g.projection, g.swiglu_limit, getattr(g, "scale_convention", "multiplier"),
                           *activation_params(g.activation, g.weights, getattr(g, "swiglu_alpha", None),
                                              getattr(g, "swiglu_beta", None), g.swiglu_limit), ABI_VERSION,
                           _pinned_sparkinfer.REVISION, props.major, props.minor, props.multi_processor_count,
                           variants)
            identity = hashlib.sha256(json.dumps(compile_key).encode()).hexdigest()[:20]
            reused = compiled_widths.get(compile_key)
            raw = None if args.metadata_only else args.build_dir / args.geometry / f"width{g.slice}-{identity}"
            if raw is not None and not reused:
                if raw.exists():
                    shutil.rmtree(raw)
                raw.mkdir(parents=True)
            programs = []
            # Each capacity's default program, plus its other large-row forms where they differ.
            forms = [(c, "auto") for c in capacities]
            forms += [(c, form) for c in capacities for form in prefill_forms(g, c, wire)]
            exports = [(c, form, False) for c, form in forms]
            if args.role == "spark":
                exports += [(SEGMENT_MAX_ROWS, form, True) for form in segmented_forms(g, wire, nvfp4_a4_fused())]
            exports = [(c, f, s, core) for c, f, s in exports
                       for core in variants]
            exports = [(c, f, s, core) for c, f, s, core in exports if not (s and core) or segment_replies(g.weights)]
            act_params = list(activation_params(g.activation, g.weights, getattr(g, "swiglu_alpha", None),
                                                getattr(g, "swiglu_beta", None), g.swiglu_limit))
            for capacity, form, segmented, core_only in ([] if reused else exports):
                stem = (f"fp8moe_{args.geometry}_w{g.slice}_m{capacity}"
                        f"{'' if form == 'auto' else '_' + form}{'_segments' if segmented else ''}{'_core' if core_only else ''}")
                prog_identity = {
                    "exporter": "fp8_moe", "stem": stem, "geometry": args.geometry,
                    "slice": g.slice, "hidden": g.hidden, "experts": g.experts, "top_k": g.top_k,
                    "kind": g.kind, "weights": g.weights, "activation": g.activation,
                    "projection": g.projection, "swiglu_limit": g.swiglu_limit,
                    "scale_convention": getattr(g, "scale_convention", "multiplier"),
                    "activation_params": act_params,
                    "wire": wire, "input_kind": fork_kind,
                    "capacity": capacity, "form": form, "segmented": segmented, "core_only": core_only,
                    "abi_version": ABI_VERSION,
                    "device": [props.major, props.minor, props.multi_processor_count],
                }
                recipe = (g, _compile_fp8_moe_program)
                if args.metadata_only or args.verify_metadata:
                    # The executed compiler definition is tracked by the source
                    # recorder. Carry the same static arguments in both stages
                    # so Rust can reject a foreign recipe before selecting it.
                    identities[stem] = dict(prog_identity, recipe=compiler_geometry(g))
                if recording is not None:
                    prog_identity = identities[stem]
                    with _ec.paused():
                        cached = restore_program(args.output.parent.parent / "reuse", raw, prog_identity)
                    if cached is not None:
                        print(f"[aot] reused {stem}", flush=True)
                else:
                    cached = program_cache.lookup(prog_identity, output_dir=raw) if program_cache is not None else None
                if cached is not None:
                    programs.append(cached)
                    print(f"exported {stem} (scratch {programs[-1]['scratch']} B)", flush=True)
                    continue
                with (program_cache.scope(recipe=recipe) if program_cache is not None else contextlib.nullcontext()) as scope:
                    entry = _compile_fp8_moe_program(raw, stem, g, capacity, form, segmented, core_only, wire, fork_kind)
                entry = json.loads(json.dumps(entry))
                if program_cache is not None:
                    files = [f"{stem}.o", f"{stem}.h"]
                    if args.verify_metadata:
                        # The closed scope owns its checks. Only the optional trace
                        # reads mutable per-program state from the execution tracker.
                        trace = getattr(getattr(program_cache, "executed", None), "last_files", None)
                        pending_cache_stores.append((prog_identity, scope, files, entry, raw, trace))
                    else:
                        program_cache.store_program(prog_identity, scope, files, entry, output_dir=raw)
                programs.append(entry)
                if not args.metadata_only:
                    print(f"exported {stem} (scratch {programs[-1]['scratch']} B)", flush=True)
            if reused:
                programs, object_root = reused
            else:
                object_root = raw
                compiled_widths[compile_key] = (programs, raw)
            layout_programs[layout] = programs
            info = info_words(g, capacities, wire, nvfp4_input)
            if args.metadata_only:
                bridge_tables(programs, info)
            else:
                (raw / "fp8moe_bridge.cc").write_text(bridge_source(programs, info))
                target = stage / layout / LIBRARY
                target.parent.mkdir(parents=True)
                subprocess.run(variant_link_command(args, raw, object_root, target,
                                [p["stem"] for p in programs]), check=True)
            manifest["layouts"][layout] = {
                "tp": tp, "hidden": g.hidden, "slice": g.slice, "experts": g.experts, "top_k": g.top_k,
                "intermediate": g.intermediate, "swiglu_limit": g.swiglu_limit, "input": kind,
                "weights": g.weights, "activation": g.activation, "projection": g.projection, "abi_version": ABI_VERSION,
                **static_scale_metadata(g),
                **dict(zip(("swiglu_alpha", "swiglu_beta"), activation_params(g.activation, g.weights,
                    getattr(g, "swiglu_alpha", None), getattr(g, "swiglu_beta", None), g.swiglu_limit))),
                "arithmetic_routes": [{"capacity": p["capacity"], "form": p["form"],
                                        "segments": p["arithmetic_routes"]} for p in programs if not p.get("core_only", False)],
                "weight_read_grouping": [{"capacity": p["capacity"], "form": p["form"],
                                          **p["weight_read_grouping"]} for p in programs if not p["segmented"] and not p.get("core_only", False)],
                "segments": [{k: p[k] for k in ("capacity", "form", "minimum_rows", "act_row_bytes")}
                             for p in programs if p["segmented"] and not p.get("core_only", False)],
                "reply_producers": [p["stem"] for p in programs if p.get("core_only", False)],
                "capacities": capacity_scratch(programs),
                **({} if args.metadata_only else {"decode_recipe": decode_recipes(programs)}),
                "prefill_forms": {form: [p["capacity"] for p in programs if p["form"] == form and not p["segmented"] and not p.get("core_only", False)]
                                  for form in FORMS[1:]}}
        if args.metadata_only:
            if torch.cuda.is_initialized():
                raise RuntimeError("offline FP8 MoE prediction initialized CUDA")
            verify_layouts(manifest, stage, metadata_only=True)
            metadata = dict(package_metadata(manifest, layout_programs), identities=identities)
            (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
            publish(stage, args.output)
            return
        manifest["files"] = {str(p.relative_to(stage)): {"bytes": p.stat().st_size, "sha256": digest(p)}
                             for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest["runtime"] = {"library": "libcute_dsl_runtime.so", "sha256": digest(args.runtime)}
        if args.verify_metadata:
            actual = dict(package_metadata(manifest, layout_programs), identities=identities)
            check_metadata(predicted, actual)
            manifest["metadata_sha256"] = metadata_digest(actual)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify(stage, expected_metadata=predicted)
        if args.verify_metadata:
            for identity, scope, files, entry, raw, trace in pending_cache_stores:
                if recording is not None:
                    record_program(recording, args.output.parent / "objects" / identity["stem"],
                                   identity, scope, files, entry, raw)
                    continue
                if trace is not None and getattr(program_cache, "executed", None) is not None:
                    program_cache.executed.last_files = trace
                program_cache.store_program(identity, scope, files, entry, output_dir=raw)
        publish(stage, args.output)
    finally:
        if program_cache is not None and recording is None:
            program_cache.report()
            program_cache.close()
    print(json.dumps({"package": str(args.output), "role": args.role, "layouts": layouts,
                      "capacities": capacities}), flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline FP8 MoE packaging initialized CUDA")


def publish(stage: Path, output: Path) -> None:
    shutil.copytree(stage, output)
    for path in [output, *output.rglob("*")]:
        path.chmod(0o755 if path.is_dir() or path.suffix == ".so" else 0o644)


def verify_layouts(manifest: dict, package: Path, *, metadata_only: bool, revision: str | None = None,
                   role: str | None = None, input_kind: str | None = None, layout: str | None = None,
                   min_capacity: int | None = None) -> None:
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"{package}: not an FP8 expert package")
    if revision is not None and manifest.get("sparkinfer_revision") != revision:
        raise ValueError(f"{package}: SparkInfer revision {manifest.get('sparkinfer_revision')} differs from {revision}")
    expected_role = "spark" if role == "expert" else role
    if expected_role is not None and manifest.get("role") != expected_role:
        raise ValueError(f"{package}: role {manifest.get('role')} differs from {expected_role}")
    layouts = manifest["layouts"]
    if min_capacity is not None and min_capacity < 1:
        raise ValueError("minimum capacity must be positive")
    if layout is not None and layout not in layouts:
        raise ValueError(f"{package}: no {layout} layout (built: {sorted(layouts)})")
    for name in ([layout] if layout is not None else layouts):
        info = layouts[name]
        if info.get("abi_version") != ABI_VERSION or info.get("activation") not in ACTIVATION or info.get("projection") not in PROJECTION:
            raise ValueError(f"{package}/{name}: missing or unknown expert activation/projection ABI")
        if not all(key in info for key in ("swiglu_alpha", "swiglu_beta", "swiglu_limit")):
            raise ValueError(f"{package}/{name}: missing explicit activation parameters")
        activation_params(info["activation"], info.get("weights"), info["swiglu_alpha"],
                          info["swiglu_beta"], info["swiglu_limit"])
        if info.get("weights") == "mxfp4" and info["activation"] not in ("silu_bf16_product", "clamped_relu2"):
            raise ValueError(f"{package}/{name}: MXFP4 supports only silu_bf16_product or clamped_relu2")
        if info["activation"] == "clamped_relu2" and info.get("weights") != "mxfp4":
            raise ValueError(f"{package}/{name}: clamped_relu2 requires MXFP4 weights")
        if info.get("weights") == "mxfp4" and info.get("input") not in ("wire", "bf16"):
            raise ValueError(f"{package}/{name}: MXFP4 requires wire or bf16 input")
        if info.get("weights") == "mxfp8" and info.get("input") != "wire":
            raise ValueError(f"{package}/{name}: MXFP8 W8A8 requires FP8 K32 wire input")
        if info.get("weights") == "bf16" and info.get("input") != "bf16":
            raise ValueError(f"{package}/{name}: BF16 requires BF16 input")
        if info.get("weights") == "nvfp4" and info.get("input") not in ("bf16", "nvfp4"):
            raise ValueError(f"{package}/{name}: NVFP4 requires BF16 or exact pre-quantized NVFP4 input")
        if input_kind is not None and info.get("input") != input_kind:
            raise ValueError(f"{package}/{name}: input {info.get('input')} differs from {input_kind}")
        segments = info.get("segments", [])
        if any(s["capacity"] != SEGMENT_MAX_ROWS or s["form"] not in FORMS or s["minimum_rows"] < 1
               for s in segments):
            raise ValueError(f"{package}/{name}: invalid row-addressed segment programs")
        if info.get("weights") == "mxfp8" and segments:
            act = (info["slice"] + info["slice"] // 32 + 15) // 16 * 16
            if [(s["form"], s["act_row_bytes"]) for s in segments] != [("auto", act)]:
                raise ValueError(f"{package}/{name}: MXFP8 segments are one W8A8 stream program")
            if any(stem.endswith("_segments_core") for stem in info.get("reply_producers", [])):
                raise ValueError(f"{package}/{name}: MXFP8 segments have no compressed-reply producer")
        if info["activation"] == "clamped_relu2" and segments:
            act = (info["slice"] + info["slice"] // 32 + 15) // 16 * 16
            if [(s["form"], s["act_row_bytes"]) for s in segments] != [("auto", act)]:
                raise ValueError(f"{package}/{name}: MXFP4 clamped_relu2 segments are one W4A8 stream program")
        capacities = [c["capacity"] for c in info["capacities"]]
        if metadata_only:
            reach = decode_reach(capacities)
            check_decode_coverage(f"{package}/{name}", reach, [c for c in reach[1:] if c > DECODE_ROWS])
        else:
            check_decode_recipes(f"{package}/{name}", capacities, info.get("decode_recipe"))
        if min_capacity is not None and not any(c["capacity"] >= min_capacity for c in info["capacities"]):
            raise ValueError(f"{package}/{name}: no capacity for {min_capacity} rows")


def verify(package: Path, *, revision: str | None = None, role: str | None = None,
           input_kind: str | None = None, layout: str | None = None,
           min_capacity: int | None = None, expected_metadata: dict | None = None) -> dict:
    manifest = json.loads((package / "manifest.json").read_text())
    verify_layouts(manifest, package, metadata_only=False, revision=revision, role=role,
                   input_kind=input_kind, layout=layout, min_capacity=min_capacity)
    if expected_metadata is not None:
        # The digest covers bridge-only fields. Independently check the saved
        # plan so a stale digest cannot hide changes to the manifest itself.
        if manifest.get("metadata_sha256") != metadata_digest(expected_metadata):
            raise ValueError(f"{package}: FP8 MoE metadata mismatch: missing or incorrect metadata_sha256")
        check_metadata(expected_metadata["manifest"], package_metadata(manifest, {})["manifest"])
    files = {str(p.relative_to(package)) for p in package.rglob("*") if p.is_file()} - {"manifest.json"}
    if files != set(manifest["files"]):
        raise ValueError(f"{package}: file set differs from the manifest")
    for name, entry in manifest["files"].items():
        path = package / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"{package}/{name}: size or digest mismatch")
    for layout in manifest["layouts"]:
        if f"{layout}/{LIBRARY}" not in files:
            raise ValueError(f"{package}: layout {layout} has no library")
    return manifest


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("--wip-nano-reply", action="store_true", help=argparse.SUPPRESS)
    create.add_argument("--role", choices=sorted(ROLE_COMPUTE), required=True)
    from spark_packages import LING33_FP8_GEOMETRIES
    create.add_argument("--geometry", choices=(*LING33_FP8_GEOMETRIES, "mimo", "mimop", "mimof", "glm", "glmf", "qwen4", "glm_nvfp4", "glmf_nvfp4",
                                               "qwen4_nvfp4", "glm_nvfp4a4", "glmf_nvfp4a4", "qwen4_nvfp4a4",
                                               "glmfdense_nvfp4", "glmfdense_nvfp4a4", "step5", "step5_bf16", "step5_nvfp4", "minimax_nvfp4a4",
                                               "inkling2_mxfp8", "inkling2_nvfp4", "inkling2_mini_mxfp8", "inkling2_mini_nvfp4",
                                               "nemochonk_nano", "nemochonk_flash"),
                        required=True)
    create.add_argument("--layouts", help="comma list (default: tp4,tp2,tp6 where they split for spark, "
                        "tp1 for coordinator)")
    create.add_argument("--all-spark-counts", action="store_true",
                        help="build TP1..6 with at least one H128 block per rank, including unequal exact slices")
    create.add_argument("--capacities", help="comma-separated row capacities (default: native package recipe)")
    create.add_argument("--exact-slices", action="store_true",
                        help="also build tp<n>-w<width> layouts: ranks own whole 128-row blocks, each stored at its "
                        "own width (no zero padding; the worker prefers them when every width is present)")
    create.add_argument("--input", choices=("wire", "bf16", "nvfp4"),
                        help="expert input rows (NVFP4: bf16, or nvfp4 for the exact pre-quantized wire; "
                        "otherwise wire for spark, bf16 for coordinator)")
    mode = create.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true",
                      help="write only OUTPUT/metadata.json without compiling or linking")
    mode.add_argument("--verify-metadata", type=Path, metavar="METADATA_JSON",
                      help="require exact prediction parity before publishing the compiled package")
    create.add_argument("--build-dir", type=Path)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--cxx", default="c++")
    create.add_argument("--cuda-include", type=Path)
    create.add_argument("--cuda-libdir", type=Path)
    create.add_argument("--runtime", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("--package", type=Path, required=True)
    check.add_argument("--verify-metadata", type=Path, metavar="METADATA_JSON",
                       help="require the verified Stage B package for this Stage A prediction")
    check.add_argument("--sparkinfer-revision")
    check.add_argument("--role", choices=("coordinator", "spark", "expert"))
    check.add_argument("--input", choices=("wire", "bf16", "nvfp4"))
    check.add_argument("--layout")
    check.add_argument("--min-capacity", type=int)
    return parser


def main(*, predicted: dict | None = None, recording=None) -> None:
    args = command_line().parse_args()
    if args.command == "build":
        build(args, predicted=predicted, recording=recording)
    else:
        manifest = verify(args.package, revision=args.sparkinfer_revision, role=args.role,
                          input_kind=args.input, layout=args.layout, min_capacity=args.min_capacity,
                          expected_metadata=load_prediction(args.verify_metadata) if args.verify_metadata else None)
        print(json.dumps({"verified": True, "role": manifest["role"], "geometry": manifest["geometry"],
                          "layouts": sorted(manifest["layouts"])}))


if __name__ == "__main__":
    main()
