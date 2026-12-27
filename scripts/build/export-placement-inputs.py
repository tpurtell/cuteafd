#!/usr/bin/env python3
"""Publish CPU-compiled planner inputs for the live installed checkpoint inventory.

Run through CUTEAFD_PLACEMENT_EXPORT=1 scripts/build/cuteafd-dev.sh cpu
under an admitted build,export-mem durable job, with --output and --staging
on NVMe and an outer --max-run large enough for a full cold export (for
example --max-run 14400 with CUTEAFD_PLACEMENT_POLICY_WORKERS=2, or 18000
with 1; waiting wip.sh slots give up on export-mem after
CUTEAFD_WIP_EXPORT_WAIT_S, default 14400 s). Publication never switches
current, and refuses an output or staging
path that is or resolves through a store's current link: validate the candidate
with CUTEAFD_DEPLOYMENT_TEST_PROGRAMS=<output>/share/PROGRAMS.json, and let the
coordinator's scripts/dev/land-pr merge and promote it on every host.

For ERNIE E2 target-only qualification, use --ernie55f-target --staging with
separate, verified CUTEAFD_SPARKINFER_SOURCE_DIR and CUTEAFD_SPARKINFER_LOCK_FILE
overrides in the CPU compiler container. This stages manifests and a candidate
receipt only, never an installed planner publication.
"""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
FP8_CAPACITY_RECIPE = Path("native/cmake/shared/fp8_moe.cmake")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Honor explicit engine checkout selection (used by checkout_fingerprints).
# Otherwise use the real worktree path, not the dev-container bind alias.
# Ordinary publications stay pinned to that checkout even if a foreign fork
# override is present; the target-candidate mode validates overrides itself.
source_root = os.environ.get("CUTEAFD_SOURCE_ROOT")
if source_root:
    ROOT = Path(source_root).expanduser().resolve()
else:
    paths = load("placement_paths", ROOT / "scripts/lib/cuteafd_paths.py")
    ROOT = paths.linked_worktree_root(ROOT) or ROOT

# The comparison module derives capacity constants on import. Bind the same
# resolved engine checkout while loading it, then restore the caller's env.
os.environ["CUTEAFD_SOURCE_ROOT"] = str(ROOT)
try:
    compare = load("placement_compare", ROOT / "scripts/build/compare-sm-exports.py")
finally:
    if source_root is None:
        os.environ.pop("CUTEAFD_SOURCE_ROOT", None)
    else:
        os.environ["CUTEAFD_SOURCE_ROOT"] = source_root
kernel_records = load("placement_kernel_records", ROOT / "scripts/build/kernel-records.py")
pmul_package = load("placement_pmul_package", ROOT / "scripts/build/package-pmul-programs.py")


def fp8_capacities(root=ROOT):
    """Use the native package recipe, not EXL3's independent row policy."""
    declarations = re.findall(r'^\s*set\(CUTEAFD_FP8_MOE_CAPACITIES\s+"([0-9,]+)"\)',
                              (root / FP8_CAPACITY_RECIPE).read_text(), re.M)
    if len(declarations) != 1:
        raise ValueError("expected one literal CUTEAFD_FP8_MOE_CAPACITIES recipe")
    capacities = [int(value) for value in declarations[0].split(",")]
    if (not 1 <= len(capacities) <= 8 or capacities != sorted(set(capacities))
            or any(value <= 0 or value > 0x7fffffff for value in capacities)):
        raise ValueError("native FP8 recipe requires 1..8 increasing positive int32 capacities")
    return declarations[0]


# Installed names match build-{wip,release}-artifacts.sh. These are allocation
# inputs to the native planner, not optional release-only executable artifacts.
V41_MANIFESTS = {
    "v41-fp8": ("v41_fp8.json", "V41_FP8_AOT.json"),
    "v41-experts": ("v41_experts.json", "V41_EXPERT_AOT.json"),
    **{f"v41-{role}": ("v41_experts.json", f"V41_EXPERT_WORKSPACES/mxfp4_{role}.json")
       for role in ("rtx_backbone", "rtx_tp2", "dspark_tp2")},
}


def live_configs(root=ROOT):
    retired = {entry["config"] for entry in json.loads((root / "benchmarks/current-matrix.json").read_text())["retired"]}
    return sorted(str(path.relative_to(root)) for path in (root / "examples/configs").glob("*.config")
                  if str(path.relative_to(root)) not in retired)


SOURCES = Path("scripts/build/placement-sources.json")
JOBS = Path("scripts/build/placement-jobs.json")


def placement_sources(root=ROOT):
    return json.loads((root / SOURCES).read_text())


def hashed(root, paths):
    return {str(path): compare.sha((root / path).read_bytes()) for path in sorted(set(map(str, paths)))}


def compiled_hashes(kind, root=ROOT):
    """Tier 1: files whose bytes can change compiled programs, plus the derived job specs.

    placement-sources.json lists them exactly (publish refuses a recorded read
    outside the list); placement-jobs.json is what export_jobs() derives, so a
    config edit that selects no new job leaves this tier unchanged.
    Keep identical to plan::inputs::compiled_source_hashes."""
    return hashed(root, [*placement_sources(root)["compiled"][kind], SOURCES, JOBS])


def selection_hashes(kind, root=ROOT):
    """Tier 2: inputs that select what installed planner tests plan and admit
    (live example configs and their model revisions, measured Spark memory)
    without changing a compiled program. A change here needs a re-attested
    publication (--reattest-from), not a compile.
    Keep identical to plan::inputs::selection_source_hashes."""
    spec = placement_sources(root)["selection"][kind]
    files = hashed(root, spec["files"])
    if spec["live_configs"]:
        configs = live_configs(root)
        files.update(hashed(root, configs))
        files["installed_live_configs"] = compare.sha("\n".join(configs).encode())
    return files


def source_hashes(kind="all", root=ROOT):
    return {"engine_sources_sha256": compiled_hashes(kind, root),
            "selection_sources_sha256": selection_hashes(kind, root)}


def derived_jobs():
    """The checked-in placement-jobs.json must equal this (scripts/tests)."""
    return {"all": [list(job) for job in export_jobs()], "v4": [list(job) for job in compare.v4_export_jobs()],
            "ernie55f_target": [list(job) for job in export_jobs(ernie55f_target=True)]}


def export_jobs(ernie55f_target=False):
    if ernie55f_target:
        # E2 qualification only. Do not add these jobs to the installed
        # inventory until master serializes the target fork pin/publication.
        return [("programs", "export_b12x_dsv4_aot.py", [
            "--geometry", "ernie55f,dense_trellis_k6", "--max-context", "1048576",
            "--decode-rows", "64", "--prefill-rows", "4096",
            "--dense-trellis-families", "ernie55f"]),
            ("exl3/exl3-ernie55f-k45-mul1", "package_exl3_aot.py", [
                "--geometry", "ernie55f", "--bits", "4,5", "--capacities", compare.EXL3_CAPACITIES,
                "--role", "coordinator", "--codebook", "mul1"])]
    scope = load("placement_scope", ROOT / "scripts/build/release-scope.py")
    native_capacities = fp8_capacities(ROOT)
    experts = set()
    for config in live_configs():
        _, _, scopes = scope.entry_scopes(ROOT, {"config": config, "set": {}})
        experts.update(scope.tokens(scopes.get("CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES", "")))
    # The current release cells also include Qwen Next, whose old example path
    # has retired cards. Its live checkpoint still needs native workspace inputs.
    experts.add("qwen4:exl3-k45")
    # The v9 MUL1 examples retired, but release images still serve this package.
    experts.add("qwen4moe:exl3-k45-mul1")
    # The Mistral Large 4 examples retired (#1370), but release images still serve this package.
    experts.add("ml4:exl3-k45")
    experts.add("nemochonk_nano:mxfp4")
    experts.update(f"{geometry}:fp8" for geometry in compare.LING33_FP8_GEOMETRIES)
    # Inkling 2 has no live example config yet; its MXFP8 W8A8, native dynamic-amax
    # NVFP4 W4A4 and K4 MC EXL3 expert packages are registered here.
    experts.update(("inkling2:mxfp8", "inkling2:nvfp4a4", "inkling2:exl3-k45",
                    "inkling2_mini:mxfp8", "inkling2_mini:nvfp4a4", "hy4f:exl3-k45-mul1",
                    "hy4:exl3-k45-mul1"))
    # Published K4 checkpoints share t4/q4k6 tiers with FP16 row scales.
    experts.update(("glmf:exl3-k4q4k6-fitq", "qwen4moe:exl3-k4q4k6-fitq"))
    # GLM-5.4 runs its experts on slot packages: class M holds the 3-bit package, H the 4-bit one.
    registry = load("placement_fitq", ROOT / "python/tools/lib/_fitq_aot.py")
    slots = registry.fitq_slot_classes("glm")
    experts.update(f"glm:exl3-k{registry.FITQ_SLOT_TAGS[slots[name]]}-fitq" for name in ("M", "H"))
    # Ling-3.3's layers have two activation classes, a package each: class M holds the 2-bit checkpoint, H the 4-bit one.
    for geometry in registry.LING33_EXPERTS:
        slots = registry.fitq_slot_classes(geometry)
        experts.update(f"{geometry}:exl3-k{registry.FITQ_SLOT_TAGS[slots[name]]}-fitq" for name in ("M", "H"))
    # DeepSeek V4.1 EXL3 (Mia, #887): cooperative A16 K=2.5/3 backbone and coordinator-only
    # FP32 K=3/4 dSpark MTP (no Mia example config checked in yet).
    experts.update(("v41:exl3-k2p53-mul1", "v41_dspark:exl3-k34-mul1"))
    geometries = [*compare.GEOMETRIES, "kimik3", "kimik31", "muse", "muse2", "ml4", "hy4f", "hy4f2",
                  "hy4", "hy42",
                  "dense_trellis_k6", "kimi_split", "expert_partial", "expert_reply",
                  "glm_stage", "glm2_stage", "glmf_stage", "glmf2_stage", "exlr8", "exlr8_dense",
                  "minimax", "inkling2", "inkling2_mini", "native_experts", "ernie55f", "lfm3", "ling3", "ling32", "nemochonk_nano",
                  "nvfp4_w4a16", "ergo_attention", "ergo_mxfp4", "ergo_exl3", "ergo_tp", "glm54", "glm54_tp2",
                  "ling33"]
    p3c_args = ["--p3c-k3-kv"] if any(g == "all" or g.startswith(("mimo", "step5", "muse")) for g in geometries) else []
    jobs = [("programs", "export_b12x_dsv4_aot.py", [
        "--geometry", ",".join(geometries), "--max-context", "1048576",
        "--decode-rows", "64", "--prefill-rows", "4096", "--context-split", "on",
        *p3c_args,
        "--dense-trellis-families", "kimik3,glm,glm54,glmf,step5,muse,ml4,inkling2,hy4f,hy4,ernie55f,ergo,qwen4moe,v41,nemochonk,ling33",
        # Every dense family above whose core decodes in INT8 in a regular build. They share matrix shapes, so leaving
        # one out gives it only a part of its programs.
        "--fitq-a8-decode", "--fitq-a8-decode-families", "qwen4moe,glm54,glmf,hy4f,nemochonk,ling33",
        # The codes besides fq6 and plain8 that a release has.
        "--fitq-dense-codes", ",".join(scope.FITQ_DENSE_CODES),
        "--exlr8-family", "glm,glmf", "--exlr8-role", "coordinator"])]
    for expert in sorted(experts):
        family, kind = expert.split(":")
        if kind.startswith("exl3-k"):
            # exl3-k<bits>[-mul1|-fitq]: the routed-expert codebook package suffix.
            codebook = next((c for c in ("mul1", "fitq") if kind.endswith(f"-{c}")), None)
            bits = kind.removesuffix(f"-{codebook}").removeprefix("exl3-k")
            tiers = ["25", "3"] if bits == "2p53" else list(bits)
            suffix = f"-{codebook}" if codebook else ""
            codebook_args = ["--codebook", codebook] if codebook else []
            if codebook == "fitq":
                # A slot package (#1053) names every code of its class; its exporter always adds the INT8 prefill.
                pair = {tag: codes for codes, tag in (*registry.FITQ_NATIVE_TAGS.items(),
                        *((menu, registry.FITQ_SLOT_TAGS[menu]) for menu in registry.fitq_slot_classes(family).values()))}[bits]
                tiers = list(map(str, pair))
                slot_class = registry.fitq_slot_class(codebook, pair)
                if slot_class and registry.fitq_slot_a8_decode(family, slot_class):
                    codebook_args.append("--fitq-a8-decode")
                # Match the native Qwen4 MoE FITQ 2.0 coordinator's routed programs.
                if family == "qwen4moe" and pair in registry.FITQ_Q_BITS:
                    codebook_args.append("--fitq-q-a8")
                    if pair in registry.FITQ_A8_DECODE_PAIRS:
                        codebook_args.append("--fitq-a8-decode")
            jobs.append((f"exl3/exl3-{family}-k{bits}{suffix}", "package_exl3_aot.py", [
                "--geometry", family, "--bits", ",".join(tiers), "--capacities",
                compare.EXL3_CAPACITIES_KIMIK3 if family == "kimik3" else compare.EXL3_CAPACITIES,
                "--role", "coordinator", *codebook_args]))
        elif kind in ("fp8", "bf16") or expert == "nemochonk_nano:mxfp4":
            geometry = family + ("_bf16" if kind == "bf16" else "")
            suffix = "-bf16-weights" if kind == "bf16" else ""
            jobs.append((f"fp8/fp8-{family}{suffix}", "package_fp8_moe_aot.py", [
                "--geometry", geometry, "--capacities",
                compare.routed_capacities(geometry, native_capacities),
                "--layouts", "tp1" if family == "nemochonk_nano" else "tp1,tp2", "--role", "coordinator"]))
        elif family in ("inkling2", "inkling2_mini") and kind in ("mxfp8", "nvfp4a4"):
            jobs.append((f"fp8/fp8-{family}-{kind}", "package_fp8_moe_aot.py", [
                "--geometry", f"{family}_{kind.removesuffix('a4')}", "--capacities", native_capacities,
                "--layouts", "tp1" if family == "inkling2_mini" else "tp1,tp2", "--role", "coordinator"]))
    jobs.extend([
        ("v41-fp8", "export_b12x_v41_fp8_aot.py", ["--rows", compare.V41_PROJECTION_CAPACITIES]),
        ("v41-experts", "export_b12x_v41_experts_aot.py",
         ["--role", "coordinator", "--input-format", "bf16", "--rows", compare.V41_DRAFT_CAPACITIES]),
    ])
    for role in ("rtx_backbone", "rtx_tp2", "dspark_tp2"):
        jobs.append((f"v41-{role}", "export_b12x_slices_aot.py", [
            "--role", role, "--rows", compare.V41_DRAFT_CAPACITIES if role == "dspark_tp2" else compare.V41_CAPACITIES,
            "--width", "192", "--standard-names"]))
    return jobs


def worker_command(payload, staging):
    """compare-sm-exports.py --_worker, through the shared export cache when one is mounted.

    WIP builds and republishes then reuse each other's programs (export-cache.py):
    keys are what each program read and captured, not which tool asked for it.
    """
    output = Path(payload["output"])
    request = json.dumps({k: v for k, v in payload.items() if k != "output"},
                         sort_keys=True, separators=(",", ":")).encode()
    # A full geometry can select thousands of objects. Pass only the immutable
    # request path through execve, with its content hash in the export-cache key.
    request_path = output / (compare.sha(request) + ".worker-request")
    request_path.write_bytes(request)
    worker = [sys.executable, str(ROOT / "scripts/build/export-placement-inputs.py"), "--worker-request", str(request_path)]
    if os.environ.get("CUTEAFD_EXPORT_CACHE", "off") in ("", "off"):
        return worker
    return [sys.executable, str(ROOT / "scripts/build/export-cache.py"), "run", "--build-dir", str(staging), "--", *worker]


def default_workers():
    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    from _export_jobs import export_jobs as admitted_jobs, host_worker_cap
    return max(1, min(admitted_jobs(), host_worker_cap()))


NON_FULL_PLACEMENT_WORKER_RAM_BYTES = 30 * 1024 ** 3


def placement_memory_available():
    memory = load("placement_memory", ROOT / "python/tools/lib/allocatable_memory.py")
    # MemAvailable already counts reclaimable file cache; also bound by cgroups.
    return memory.host_allocatable_memory()


def admit_placement_workers(requested):
    """Retain #320 admission for the V4 publisher and ERNIE target-only staging.

    Do not run this in child-worker or metadata-only modes: the parent owns the
    pool's memory budget, and reattestation never compiles anything.
    """
    if requested is not None and requested < 1:
        raise ValueError("--workers must be positive")
    try:
        available = placement_memory_available()
    except (OSError, ValueError) as exc:
        raise ValueError(f"placement export requires valid MemAvailable/cgroup headroom: {exc}") from exc
    memory_cap = available // NON_FULL_PLACEMENT_WORKER_RAM_BYTES
    if memory_cap < 1:
        raise ValueError(f"placement export requires at least 30 GiB available memory for one worker; "
                         f"only {available / 1024**3:.2f} GiB available")

    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    from _export_jobs import export_jobs as admitted_jobs, host_worker_cap
    if requested is None:
        requested = default_workers()
    # Explicit CLI requests override the default CPU heuristic, not hard host,
    # package or placement memory bounds. Keep tighter existing operator limits.
    workers = min(requested, host_worker_cap(), memory_cap)
    if os.environ.get("CUTEAFD_EXPORT_JOBS"):
        workers = min(workers, admitted_jobs())
    print(f"Placement worker admission: requested={requested}, "
          f"available={available / 1024**3:.2f} GiB, memory_cap={memory_cap}, admitted={workers}", flush=True)
    return workers


# Placement CuTe workers measured 26–31 GB RSS (#1798); the generic
# 3072 MiB export slot heuristic is not sufficient for these publications.
GIB = 1024**3
PLACEMENT_WORKER_BYTES = 32 * GIB
PLACEMENT_HOST_RESERVE = 32 * GIB
PLACEMENT_OVERHEAD = 4 * GIB
# Sharded programs workers (<= PROGRAM_BATCH_MAX_GROUPS = 160 groups per
# subprocess) measured ~1.83 GiB RSS/worker live on Wave 154 #38957
# (3.66 GiB across 2 active workers inside the 68 GiB container) and
# 1.07–1.10 GiB maxrss in isolated 32-program SM170 probes (4.38 GiB cgroup
# peak across 8 workers). Budget 6 GiB/worker (>3x headroom), capped at 8
# workers, strictly inside the unchanged container cap and never overlapping
# expanded shard workers with heavy package jobs.
PROGRAM_SHARD_WORKER_BYTES = 6 * GIB
PROGRAM_SHARD_MAX_WORKERS = 8
ADMISSION_ENV = "PEERSWARM_PLACEMENT_ADMISSION"
PROGRAM_WORKERS_ENV = "CUTEAFD_PLACEMENT_PROGRAM_WORKERS"
_LAST_ADMITTED_BUDGET = None


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parse_positive_env_int(raw, name):
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"[1-9][0-9]*", raw, re.ASCII):
        raise ValueError(f"{name} must be a positive integer")
    return int(raw)


def placement_cpu_limit(membership=Path("/proc/self/cgroup"), root=Path("/sys/fs/cgroup")):
    """Return usable CPU count bounded by affinity and finite cgroup v2 cpu.max."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    cpus = max(1, cpus)
    try:
        members = [line.split(":", 2)[2] for line in membership.read_text().splitlines()
                   if line.startswith("0::")]
    except OSError:
        return cpus
    if len(members) != 1 or not members[0].startswith("/"):
        return cpus
    relative = Path(members[0].lstrip("/"))
    if ".." in relative.parts:
        return cpus
    member = root / relative
    for path in (member, *member.parents):
        if path != root and root not in path.parents:
            break
        try:
            raw = (path / "cpu.max").read_text().strip()
        except OSError:
            continue
        parts = raw.split()
        if (len(parts) == 2 and parts[0] != "max"
                and re.fullmatch(r"[1-9][0-9]*", parts[0], re.ASCII)
                and re.fullmatch(r"[1-9][0-9]*", parts[1], re.ASCII)):
            cpus = min(cpus, max(1, int(parts[0]) // int(parts[1])))
    return max(1, cpus)


def placement_host_plan(host_available, requested_cap, policy_workers, admitted_workers):
    """Pure host-grant arithmetic; the caller must apply the returned cap."""
    positive(host_available, "host available bytes")
    positive(requested_cap, "requested memory cap")
    positive(admitted_workers, "admitted worker count")
    if type(policy_workers) is not int or policy_workers not in (1, 2):
        raise ValueError("placement policy workers must be 1 or 2")
    host_budget = max(0, host_available - PLACEMENT_HOST_RESERVE - PLACEMENT_OVERHEAD)
    workers = min(policy_workers, admitted_workers, host_budget // PLACEMENT_WORKER_BYTES,
                  max(0, requested_cap - PLACEMENT_OVERHEAD) // PLACEMENT_WORKER_BYTES)
    if workers < 1:
        raise ValueError("not enough admitted RAM for one placement export worker")
    cap = min(requested_cap, host_available - PLACEMENT_HOST_RESERVE,
              PLACEMENT_OVERHEAD + workers * PLACEMENT_WORKER_BYTES)
    return {"schema": 1, "host_available": host_available, "cap_bytes": cap,
            "workers": workers, "policy_workers": policy_workers}


def placement_host_admission(requested_cap, policy_workers):
    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    from allocatable_memory import host_allocatable_memory
    return placement_host_plan(host_allocatable_memory(), requested_cap, policy_workers, default_workers())


def placement_container_limits(membership=Path("/proc/self/cgroup"), root=Path("/sys/fs/cgroup")):
    """Read finite v2 memory limit and zero effective swap limit; refuse unknown."""
    members = [line.split(":", 2)[2] for line in membership.read_text().splitlines()
               if line.startswith("0::")]
    if len(members) != 1 or not members[0].startswith("/"):
        raise ValueError("placement export requires a verified finite cgroup v2 memory cap")
    relative = Path(members[0].lstrip("/"))
    # A namespaced mount may expose its cgroup root instead of the whole tree.
    # Reject malformed paths; never escape the mount to infer a limit.
    if ".." in relative.parts:
        raise ValueError("invalid placement cgroup membership")
    member = root / relative
    limits, swaps = [], []
    for path in (member, *member.parents):
        if path != root and root not in path.parents:
            break
        for name, values in (("memory.max", limits), ("memory.swap.max", swaps)):
            try:
                raw = (path / name).read_text().strip()
            except FileNotFoundError:
                continue
            if raw != "max":
                if not re.fullmatch(r"[0-9]+", raw, re.ASCII):
                    raise ValueError(f"invalid placement {name}")
                values.append(int(raw))
    if not limits or min(limits) <= 0 or not swaps or min(swaps) != 0:
        raise ValueError("placement compiler requires a finite hard memory cap and no extra swap")
    return min(limits)


def _validate_container_admission(receipt, actual_limit, headroom):
    if not isinstance(receipt, dict) or set(receipt) != {
            "schema", "host_available", "cap_bytes", "workers", "policy_workers"} or receipt["schema"] != 1:
        raise ValueError("invalid placement host-admission receipt")
    # Recompute the grant envelope rather than trusting an arbitrary count.
    planned = placement_host_plan(receipt["host_available"], receipt["cap_bytes"],
                                  receipt["policy_workers"], receipt["workers"])
    if planned != receipt:
        raise ValueError("inconsistent placement host-admission receipt")
    positive(actual_limit, "actual container memory limit")
    if actual_limit > receipt["cap_bytes"]:
        raise ValueError("actual placement container memory cap exceeds host admission")
    if type(headroom) is not int or headroom < 0:
        raise ValueError("invalid placement cgroup headroom")
    return max(0, min(actual_limit - PLACEMENT_OVERHEAD, headroom))


def placement_container_plan(receipt, actual_limit, headroom, requested, admitted_workers):
    """Pure second-stage admission. The compiler process count can only shrink."""
    usable = _validate_container_admission(receipt, actual_limit, headroom)
    positive(admitted_workers, "admitted worker count")
    requested = receipt["workers"] if requested is None else positive(requested, "--workers")
    container_workers = usable // PLACEMENT_WORKER_BYTES
    workers = min(requested, receipt["workers"], admitted_workers, container_workers)
    if workers < 1:
        raise ValueError("not enough container RAM for one admitted placement worker")
    return workers


def placement_program_container_plan(receipt, actual_limit, headroom, requested_program,
                                     available_workers, *, requested_heavy=None):
    """Pure container admission for lightweight sharded programs workers only.

    Never alters the container cap or heavy-job admission. Clamps explicit
    requests strictly to the verified container RAM, CPU/host cap, and
    PROGRAM_SHARD_MAX_WORKERS.
    """
    usable = _validate_container_admission(receipt, actual_limit, headroom)
    positive(available_workers, "available program worker count")
    container_workers = usable // PROGRAM_SHARD_WORKER_BYTES
    if container_workers < 1:
        raise ValueError("not enough container RAM for one admitted program shard worker")
    admitted = min(PROGRAM_SHARD_MAX_WORKERS, available_workers, container_workers)
    if requested_program is None:
        if requested_heavy == 1:
            return 1
        return admitted
    return min(positive(requested_program, "--program-workers"), admitted)


def admitted_placement_workers(requested):
    """Cold publications must come through the owned CPU compiler launcher."""
    global _LAST_ADMITTED_BUDGET
    raw = os.environ.get("PEERSWARM_PLACEMENT_ADMISSION")
    if not raw:
        raise ValueError("placement export requires the admitted CPU dev wrapper (CUTEAFD_PLACEMENT_EXPORT=1)")
    try:
        receipt = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid placement host-admission receipt") from error
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("placement compiler must be CPU-only")
    env_program_workers = _parse_positive_env_int(
        os.environ.get("CUTEAFD_PLACEMENT_PROGRAM_WORKERS"), PROGRAM_WORKERS_ENV)
    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    from _export_jobs import host_worker_cap
    from allocatable_memory import host_allocatable_memory
    actual_limit = placement_container_limits()
    headroom = host_allocatable_memory()
    workers = placement_container_plan(receipt, actual_limit, headroom, requested, default_workers())
    available_program_workers = max(1, min(host_worker_cap(), placement_cpu_limit()))
    # All worker children, including host-wide/per-build export_slot checks,
    # retain the same or tighter admitted count. No changes to cache switches.
    os.environ["CUTEAFD_EXPORT_JOBS"] = str(workers)
    _LAST_ADMITTED_BUDGET = {
        "receipt": receipt,
        "actual_limit": actual_limit,
        "headroom": headroom,
        "heavy_workers": workers,
        "env_program_workers": env_program_workers,
        "available_program_workers": available_program_workers,
    }
    print(f"Placement admission: requested={requested}, effective={workers}, "
          f"policy={receipt['policy_workers']}, cap={actual_limit}, headroom={headroom}", flush=True)
    return workers


def admitted_placement_budgets(requested, requested_program_workers=None):
    """Resolve (heavy_workers, program_workers) from verified container admission."""
    global _LAST_ADMITTED_BUDGET
    if requested_program_workers is not None:
        positive(requested_program_workers, "--program-workers")
    _LAST_ADMITTED_BUDGET = None
    heavy_workers = admitted_placement_workers(requested)
    budget = _LAST_ADMITTED_BUDGET
    if budget is None:
        # Only reachable when unit tests stub admitted_placement_workers()
        # without container admission; stay within the stubbed worker count
        # unless --program-workers was explicitly supplied.
        program_workers = heavy_workers if requested_program_workers is None else min(
            requested_program_workers, PROGRAM_SHARD_MAX_WORKERS)
        return heavy_workers, program_workers
    if budget["env_program_workers"] is not None and requested_program_workers is not None:
        effective_requested_program = min(budget["env_program_workers"], requested_program_workers)
    elif requested_program_workers is not None:
        effective_requested_program = requested_program_workers
    else:
        effective_requested_program = budget["env_program_workers"]
    program_workers = placement_program_container_plan(
        budget["receipt"],
        budget["actual_limit"],
        budget["headroom"],
        effective_requested_program,
        budget["available_program_workers"],
        requested_heavy=requested,
    )
    print(f"Placement program-shard admission: requested={effective_requested_program}, "
          f"effective={program_workers}, max={PROGRAM_SHARD_MAX_WORKERS}, "
          f"per_worker={PROGRAM_SHARD_WORKER_BYTES}, available={budget['available_program_workers']}",
          flush=True)
    return heavy_workers, program_workers


class WorkerRuns:
    """One publication's cancellation domain; supervise actual descendants."""
    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.signal_requested = False
        self.active = set()
        self.failure = None
        self.handlers = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
                self.handlers[sig] = signal.signal(sig, self.on_signal)
        return self

    def on_signal(self, _signum, _frame):
        # Signal handler is deliberately lock-free; the main/worker poll loop
        # observes it and terminates all registered process supervisors.
        self.signal_requested = True

    def check(self):
        if self.signal_requested:
            self.cancel()
        if self.cancelled.is_set():
            raise CancelledError("placement workers cancelled")

    def cancel(self, error=None):
        with self.lock:
            if self.cancelled.is_set():
                return
            if error is not None and not isinstance(error, CancelledError):
                self.failure = error
            self.cancelled.set()
            for process in self.active:
                if process.poll() is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass

    def call(self, function, *args, **kwargs):
        self.check()
        try:
            return function(*args, **kwargs)
        except BaseException as error:
            self.cancel(error)
            raise

    def run(self, command, *, env, log, timeout):
        self.check()
        wrapped = [sys.executable, str(ROOT / "scripts/build/build-process.py"),
                   "--grace", "20", "--timeout", str(timeout), "--label", "compile job", "--", *command]
        # The supervisor owns its descendants even if export-cache.py exited
        # first. Do not apply subprocess.run(timeout) to the cache launcher.
        with self.lock:
            if self.cancelled.is_set() or self.signal_requested:
                raise CancelledError("placement workers cancelled before spawn")
            process = subprocess.Popen(wrapped, env=env, stdout=log, stderr=subprocess.STDOUT)
            self.active.add(process)
        try:
            while True:
                try:
                    status = process.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if self.signal_requested or self.cancelled.is_set():
                        self.cancel()
                        status = process.wait()
                        break
            if status:
                if hasattr(log, "flush"):
                    log.flush()
                log_path = getattr(log, "name", "<worker-log>")
                state = "cancelled" if (self.signal_requested or self.cancelled.is_set()) else "failed"
                detail = f"Placement compile worker {state}: exit={status}, timeout_limit={timeout}s, log={log_path}"
                print(detail, file=sys.stderr, flush=True)
                raise subprocess.CalledProcessError(status, command, stderr=detail)
            self.check()
        except BaseException as error:
            self.cancel(error)
            # A successful return/release requires the owned supervisor to
            # reap its descendants. It handles graceful/forced child teardown.
            process.wait()
            raise
        finally:
            with self.lock:
                self.active.discard(process)

    def __exit__(self, kind, _value, _tb):
        if kind is not None or self.signal_requested:
            self.cancel()
        try:
            # Normally workers have already waited before they leave run().
            # Fail closed rather than releasing an unobserved live supervisor.
            with self.lock:
                remaining = list(self.active)
            for process in remaining:
                process.wait()
        finally:
            for sig, handler in self.handlers.items():
                signal.signal(sig, handler)


def run_worker(payload, staging, timeout, env, log, runs):
    runs.run(worker_command(payload, staging), env=env, log=log, timeout=timeout)


def catalog_groups(catalog):
    if not isinstance(catalog, dict) or not isinstance(catalog.get("programs"), list):
        raise ValueError("malformed program catalog")
    programs = catalog["programs"]
    if not programs:
        raise ValueError("empty program catalog")
    def valid_name(value):
        return isinstance(value, str) and bool(value) and Path(value).name == value and value not in (".", "..")
    for program in programs:
        if (not isinstance(program, dict) or not valid_name(program.get("name"))
                or not isinstance(program.get("labels"), list) or not program["labels"]):
            raise ValueError("malformed program catalog group")
        if not all(valid_name(label) for label in program["labels"]):
            raise ValueError("malformed program catalog label")
    names = [program["name"] for program in programs]
    labels = [label for program in programs for label in program["labels"]]
    if len(set(names)) != len(names) or len(set(labels)) != len(labels):
        raise ValueError("program catalog contains duplicate names or labels")
    return programs, names, labels


# Measured against cand-agy-batch14 (5,212 catalog groups / 5,368 labels,
# 9,049 s with cached backend; #10636 hit 7,200 s cold after 2,122 rows because
# deciles 0-1 hold 70% of total frontend work). Strided interleaving at <=160
# whole catalog groups yields 33 balanced chunks (157-158 groups / 159-167
# labels; 169-435 s cached, ~870 s 2x cold max vs 7,200 s per-invocation limit)
# with ~297 s aggregate startup overhead (~9 s/chunk), fine-grained W2 dynamic
# work-stealing (~2 s W2 tail imbalance with packages), and periodic RSS resets
# between subprocesses, independent of admitted worker count.
PROGRAM_BATCH_MAX_GROUPS = 160
SELECTABLE_SM170_EXPORTERS = ("export_b12x_dsv4_aot.py", "package_fp8_moe_aot.py")


def program_shards(catalog, max_groups=None):
    programs, _, _ = catalog_groups(catalog)
    limit = positive(PROGRAM_BATCH_MAX_GROUPS if max_groups is None else max_groups, "program batch limit")
    count = math.ceil(len(programs) / limit)
    # Interleave entire catalog groups, not individual SM170/188 plan labels, so
    # heavy attention/dense families spread evenly across bounded batches
    # independent of admitted worker count.
    return [[label for program in programs[index::count] for label in program["labels"]]
            for index in range(count)]


def label_batches(labels, max_labels=None):
    ordered = sorted(labels)
    if not ordered:
        return []
    if len(set(ordered)) != len(ordered):
        raise ValueError("duplicate selected labels")
    limit = positive(PROGRAM_BATCH_MAX_GROUPS if max_labels is None else max_labels, "label batch limit")
    count = math.ceil(len(ordered) / limit)
    # Stride sorted labels so adjacent heavy families spread evenly across
    # bounded SM170 batches independent of admitted worker count.
    return [ordered[index::count] for index in range(count)]


def program_labels(program):
    if "card_plans" in program:
        return [plan["label"] for plan in program["card_plans"]]
    return [program["object_file"].removesuffix(".o") if "object_file" in program else program["name"]]


def merge_program_shards(catalog, directories, output, expected_shards=None):
    groups, names, labels = catalog_groups(catalog)
    label_to_group = {label: group["name"] for group in groups for label in group["labels"]}
    group_labels = {group["name"]: group["labels"] for group in groups}
    manifest = catalog["manifest"]
    programs, records, plans = {}, {}, {}
    contexts = []
    if not directories:
        raise ValueError("missing program shards")
    if expected_shards is not None:
        if len(directories) != len(expected_shards):
            raise ValueError("missing requested shard")
        if any(not shard for shard in expected_shards):
            raise ValueError("empty requested shard")
        flat = [label for shard in expected_shards for label in shard]
        if len(set(flat)) != len(flat) or set(flat) != set(labels):
            raise ValueError("requested shards do not cover catalog exactly")
    for index, directory in enumerate(directories):
        if directory is None:
            raise ValueError("missing shard directory")
        expected_groups = None
        if expected_shards is not None:
            shard_labels = set(expected_shards[index])
            expected_groups = {label_to_group[label] for label in shard_labels}
            if any(not set(group_labels[group_name]) <= shard_labels for group_name in expected_groups):
                raise ValueError("requested shard splits a catalog plan group")
            expected_artifacts = {label + suffix for label in shard_labels for suffix in (".o", ".h")}
            actual_artifacts = {path.name for path in directory.iterdir()
                                if path.suffix in (".o", ".h")}
            if actual_artifacts != expected_artifacts:
                raise ValueError("shard artifacts differ from requested labels")
        part = pmul_package.loads((directory / "dsv4_programs.json").read_bytes())
        if {key: value for key, value in part.items() if key != "programs"} != {key: value for key, value in manifest.items() if key != "programs"}:
            raise ValueError("shard manifest differs from catalog")
        part_names = set()
        for program in part["programs"]:
            key = program["object_file"].removesuffix(".o") if "object_file" in program else program["name"]
            if program_labels(program) != group_labels.get(key):
                raise ValueError("shard programs differ from requested labels or catalog plan order")
            if key in programs:
                raise ValueError("duplicate shard program")
            programs[key] = program
            part_names.add(key)
        if expected_groups is not None and part_names != expected_groups:
            raise ValueError("shard programs differ from requested labels")
        for name, target in (("program-records.json", records), ("comparison-plans.json", plans)):
            data = pmul_package.loads((directory / name).read_bytes())
            if expected_shards is not None:
                expected = {label + ".o" if name == "program-records.json" else label for label in expected_shards[index]}
                if set(data) != expected:
                    raise ValueError(f"shard differs from requested labels: {name}")
            if target.keys() & data.keys():
                raise ValueError(f"duplicate shard metadata: {name}")
            target.update(data)
        contexts.append(pmul_package.loads((directory / "comparison-context.json").read_bytes()))
        for path in directory.iterdir():
            if path.suffix in (".o", ".h") or path.name.endswith(".rank-receipt.json"):
                if (output / path.name).exists():
                    raise ValueError(f"duplicate shard artifact: {path.name}")
                shutil.copy2(path, output / path.name)
    if set(programs) != set(names) or set(records) != {label + ".o" for label in labels} or set(plans) != set(labels):
        raise ValueError("shards do not cover catalog exactly")
    artifacts = {p.name for p in output.iterdir() if p.suffix in (".o", ".h")}
    if artifacts != {label + suffix for label in labels for suffix in (".o", ".h")}:
        raise ValueError("shard artifacts do not cover catalog exactly")
    manifest = {**manifest, "programs": [programs[name] for name in names]}
    (output / "dsv4_programs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, data in (("program-records.json", records), ("comparison-plans.json", {label: plans[label] for label in labels})):
        (output / name).write_text(json.dumps(data, indent=2, sort_keys=name == "program-records.json") + "\n")
    context = dict(contexts[0])
    for part in contexts[1:]:
        if {key: value for key, value in part.items() if key not in ("seconds", "source_reads_sha256", "backend_reuse")} != {
                key: value for key, value in context.items() if key not in ("seconds", "source_reads_sha256", "backend_reuse")}:
            raise ValueError("shard worker provenance differs")
    reads = {}
    for part in contexts:
        for name, value in part["source_reads_sha256"].items():
            if name in reads and reads[name] != value:
                raise ValueError(f"conflicting shard source read: {name}")
            reads[name] = value
    context["source_reads_sha256"] = dict(sorted(reads.items()))
    context["seconds"] = sum(part["seconds"] for part in contexts)
    context["backend_reuse"] = {key: sum(part.get("backend_reuse", {}).get(key, 0) for part in contexts) for key in ("hits", "misses")}
    (output / "comparison-context.json").write_text(json.dumps(context, indent=2) + "\n")
    return context


def pinned_worker_env(export_jobs=None):
    """Keep serial, sharded and SM170 workers on the same resolved checkout."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_SOURCE_ROOT=str(ROOT),
               CUTEAFD_SPARKINFER_SOURCE_DIR=str(ROOT / "third_party/sparkinfer"),
               CUTEAFD_SPARKINFER_LOCK_FILE=str(ROOT / "third_party/sparkinfer.lock.json"))
    env.pop(ADMISSION_ENV, None)  # parent-only scheduling receipt, never a compiler argument
    env.pop(PROGRAM_WORKERS_ENV, None)  # parent-only shard concurrency override
    if export_jobs is not None:
        env["CUTEAFD_EXPORT_JOBS"] = str(positive(export_jobs, "export jobs"))
    return env


def compile_program_shards(job, staging, previous, lock, timeout, backend_cache, verify_skips,
                           pool, runs, start_packages, skipped=False, verify=None,
                           program_workers=None):
    name, exporter, extra = job
    output = staging / name
    output.mkdir(parents=True, exist_ok=True)
    scratch = staging / ".program-shards" / name
    scratch.mkdir(parents=True)
    catalog_dir = scratch / "catalog"
    catalog_dir.mkdir()
    payload = dict(sms=188, exporter=exporter, args=extra, program_records=True)
    if backend_cache:
        payload["backend_cache"] = str(backend_cache)
    env = pinned_worker_env(export_jobs=program_workers)
    started = time.monotonic()
    with (catalog_dir / "export.log").open("w") as log:
        run_worker({**payload, "output": str(catalog_dir), "catalog_only": True}, staging, timeout, env, log, runs)
    catalog = pmul_package.loads((catalog_dir / "program-catalog.json").read_bytes())
    setup = time.monotonic() - started
    shards = program_shards(catalog)

    def compile_shard(item):
        index, labels = item
        directory = scratch / str(index)
        directory.mkdir()
        with (directory / "export.log").open("w") as log:
            run_worker({**payload, "output": str(directory), "selected_objects": labels}, staging, timeout, env, log, runs)
        return directory

    if pool is None:
        directories = [runs.call(compile_shard, (index, labels)) for index, labels in enumerate(shards)]
        summary = merge_program_shards(catalog, directories, output, shards)
        if verify is not None:
            verify()
        sm170 = check_job_sm170(job, staging, previous, timeout, env, verify_all=verify_skips, runs=runs)
    else:
        pending = {pool.submit(runs.call, compile_shard, (index, labels)): index
                   for index, labels in enumerate(shards)}
        start_packages()
        directories = [None] * len(shards)
        try:
            for future in as_completed(pending):
                directories[pending[future]] = future.result()
        except BaseException as error:
            runs.cancel(error)
            for future in pending:
                future.cancel()
            raise
        summary = merge_program_shards(catalog, directories, output, shards)
        if verify is not None:
            verify()
        # Existing FIFO scheduling: package submissions precede SM170 batches here;
        # submitting each SM170 batch to pool keeps worker concurrency bounded without deadlock.
        sm170 = check_job_sm170(job, staging, previous, timeout, env, verify_all=verify_skips,
                                runs=runs, pool=pool)
    reuse = summary.get("backend_reuse", {})
    summary["execution_stats"] = {"stage0_skipped": skipped, "verified_skip": skipped and verify_skips,
                                  "backend_hits": reuse.get("hits", 0), "backend_misses": reuse.get("misses", 0),
                                  "catalog_seconds": setup, "shards": len(shards),
                                  "wall_seconds": time.monotonic() - started, **sm170}
    return summary


# Fields publication_records adds to a worker's raw program-records.json entries.
DERIVED_RECORD_FIELDS = ("family", "planner_metadata", "scratch_bytes_at_capacity", "group")
WORKER_RECORDS = "program-records.json"


def worker_records(program_records, name):
    """A job's raw worker program-records.json, rebuilt from the publication's program_records.

    Publications keep the records once (INPUTS.json program_records); the raw
    per-job file is the same entries for that group minus the derived fields.
    """
    prefix = name + "/"
    return {path[len(prefix):]: {key: value for key, value in record.items() if key not in DERIVED_RECORD_FIELDS}
            for path, record in program_records.items() if path.startswith(prefix)}


def worker_records_bytes(records):
    return (json.dumps(records, indent=2, sort_keys=True) + "\n").encode()


class PreviousPublication:
    """One read-only receipt snapshot shared by all jobs and the final change report."""

    def __init__(self, root):
        self.root = root
        self.metadata = pmul_package.loads((root / "INPUTS.json").read_bytes())


def previous_publication(previous):
    return previous if isinstance(previous, PreviousPublication) else PreviousPublication(previous)


def verified_job_files(previous, name):
    """(directory, {relative: checksum}, rebuilt program records or None) for one replayable job."""
    prior = previous_publication(previous)
    metadata = prior.metadata
    prefix = ".workers/" + name + "/"
    files = {path[len(prefix):]: checksum for path, checksum in metadata["files"].items()
             if path.startswith(prefix)}
    if not files:
        return None
    directory = prior.root / ".workers" / name
    for relative, checksum in files.items():
        path = Path(relative)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != relative or path.suffix != ".json"
                or (directory / path).is_symlink() or compare.sha((directory / path).read_bytes()) != checksum):
            raise ValueError(f"invalid or corrupt replay file: {name}/{relative}")
    if name == "programs" and "generic_replay_sha256" in metadata:
        # Check the producer's pin before refresh_replay_provenance stamps the new one.
        for relative in ("comparison-context.json", "dsv4_programs.json"):
            if (relative not in files or pmul_package.loads((directory / relative).read_bytes()).get(
                    "sparkinfer_revision") != metadata["sparkinfer_revision"]):
                raise ValueError(f"generic replay producer pin differs: {relative}")
    rebuilt = None
    if WORKER_RECORDS not in files:
        records = worker_records(metadata.get("program_records") or {}, name)
        rebuilt = worker_records_bytes(records) if records else None
    return directory, files, rebuilt


def refresh_replay_provenance(directory, lock):
    for path in directory.rglob("*.json"):
        if path == directory / WORKER_RECORDS:
            continue  # Per-object records have no top-level fork stamp.
        data = pmul_package.loads(path.read_bytes())
        if isinstance(data, dict) and "sparkinfer_revision" in data:
            data["sparkinfer_revision"] = lock["revision"]
            if "source_tree_sha256" in data:
                data["source_tree_sha256"] = lock["source_tree_sha256"]
            path.write_text(json.dumps(data, indent=2) + "\n")
    for path in directory.rglob("v41_exl3.json"):
        data = json.loads(path.read_text())
        route = data.get("route_preparation")
        if route:
            route["sha256"] = compare.sha((path.parent / route["manifest"]).read_bytes())
            path.write_text(json.dumps(data, indent=2) + "\n")


def verified_metadata_bytes(path, lock):
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "sparkinfer_revision" in data:
        data["sparkinfer_revision"] = lock.get("revision")
        if "source_tree_sha256" in data:
            data["source_tree_sha256"] = lock.get("source_tree_sha256")
    if path.name == "program-records.json":
        for record in data.values():
            record.pop("sm170_object_sha256", None)
    if path.name == "comparison-context.json":
        for key in ("seconds", "backend_reuse", "execution_stats"):
            data.pop(key, None)
    # Route-manifest checksums change when only pin provenance changes. Compare
    # the referenced manifest's complete normalized content instead of that hash.
    if path.name == "v41_exl3.json" and data.get("route_preparation"):
        route = data["route_preparation"]
        route["sha256"] = compare.sha(verified_metadata_bytes(path.parent / route["manifest"], lock))
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def verify_job_metadata(previous, current, lock, name, prior_records=None):
    old = {path.relative_to(previous): path for path in previous.rglob("*.json") if path.name != "program-timings.json"}
    new = {path.relative_to(current): path for path in current.rglob("*.json") if path.name != "program-timings.json"}
    with tempfile.TemporaryDirectory() as scratch:
        if prior_records is not None and Path(WORKER_RECORDS) not in old:
            old[Path(WORKER_RECORDS)] = Path(scratch) / WORKER_RECORDS
            old[Path(WORKER_RECORDS)].write_bytes(prior_records)
        changed = sorted(str(path) for path in old.keys() | new.keys()
                         if path not in old or path not in new
                         or verified_metadata_bytes(old[path], lock) != verified_metadata_bytes(new[path], lock))
    if changed:
        raise ValueError(f"--verify-skips changed IR or placement metadata in skipped job {name}: {changed}")


def _extract_sm170_hashes(directory, expected_paths=None):
    data = pmul_package.loads((directory / "program-records.json").read_bytes())
    if not isinstance(data, dict):
        raise ValueError("malformed SM170 program-records.json")
    if expected_paths is not None and set(data) != set(expected_paths):
        raise ValueError("SM170 batch records differ from requested labels")
    hashes = {}
    for path in (expected_paths if expected_paths is not None else data):
        record = data.get(path)
        digest = record.get("object_sha256") if isinstance(record, dict) else None
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"SM170 record missing object_sha256: {path}")
        hashes[path] = digest
    return hashes


def collect_sm170_batches(batches, directories, selected):
    if len(directories) != len(batches):
        raise ValueError("missing SM170 batch directory")
    secondary = {}
    for batch_paths, batch_dir in zip(batches, directories):
        if batch_dir is None:
            raise ValueError("missing SM170 batch directory")
        part = _extract_sm170_hashes(batch_dir, batch_paths)
        if secondary.keys() & part.keys():
            raise ValueError("duplicate SM170 batch record")
        secondary.update(part)
    if set(secondary) != set(selected):
        raise ValueError("SM170 batches do not cover selected labels exactly")
    return secondary


def check_job_sm170(job, staging, previous, timeout, env, verify_all=False, runs=None, pool=None):
    if runs is None:
        with WorkerRuns() as local:
            return check_job_sm170(job, staging, previous, timeout, env, verify_all, local, pool=pool)
    name, exporter, extra = job
    directory = staging / name
    records_path = directory / "program-records.json"
    if not records_path.exists():
        return {"sm170_seconds": 0, "sm170_programs": 0, "sm170_batches": 0}
    records = pmul_package.loads(records_path.read_bytes())
    current = publication_records(staging, [job])
    prior_records = previous_publication(previous).metadata["program_records"] if previous else {}
    old = {path: record for path, record in prior_records.items() if path.startswith(name + "/")}
    report = kernel_records.change_report(old, current)
    selected = {entry["program"].removeprefix(name + "/")
                for category in ("added", "changed") for entry in report[category]}
    if verify_all:
        selected = set(records)
    updated = {path: dict(record) for path, record in records.items()}
    for path, record in updated.items():
        prior = old.get(name + "/" + path, {})
        if path not in selected and prior.get("object_sha256") == record["object_sha256"]:
            if "sm170_object_sha256" in prior:
                record["sm170_object_sha256"] = prior["sm170_object_sha256"]
    started = time.monotonic()
    batch_count = 0
    if selected:
        if exporter in SELECTABLE_SM170_EXPORTERS:
            selected_paths = sorted(selected)
            if any(not path.endswith(".o") or Path(path).name != path for path in selected_paths):
                raise ValueError(f"invalid selectable SM170 record path in {name}")
            if len({Path(path).stem for path in selected_paths}) != len(selected_paths):
                raise ValueError(f"duplicate SM170 label stem in {name}")
            batches = label_batches(selected_paths)
            batch_count = len(batches)
            sm170_root = staging / ".sm170" / name
            sm170_root.mkdir(parents=True)

            def compile_sm170_batch(item):
                index, batch_paths = item
                batch_dir = sm170_root / str(index)
                batch_dir.mkdir()
                payload = dict(sms=170, exporter=exporter, args=extra, output=str(batch_dir),
                               program_records=True,
                               selected_objects=[Path(path).stem for path in batch_paths])
                with (batch_dir / "export.log").open("w") as log:
                    run_worker(payload, staging, timeout, env, log, runs)
                return batch_dir

            if pool is None:
                batch_dirs = [runs.call(compile_sm170_batch, (index, batch_paths))
                              for index, batch_paths in enumerate(batches)]
            else:
                pending = {pool.submit(runs.call, compile_sm170_batch, (index, batch_paths)): index
                           for index, batch_paths in enumerate(batches)}
                batch_dirs = [None] * len(batches)
                try:
                    for future in as_completed(pending):
                        batch_dirs[pending[future]] = future.result()
                except BaseException as error:
                    runs.cancel(error)
                    for future in pending:
                        future.cancel()
                    raise
            secondary = collect_sm170_batches(batches, batch_dirs, selected)
            for path in selected_paths:
                updated[path]["sm170_object_sha256"] = secondary[path]
        else:
            batch_count = 1
            output = staging / ".sm170" / name
            output.mkdir(parents=True)
            payload = dict(sms=170, exporter=exporter, args=extra, output=str(output), program_records=True)
            # EXL3 exports multiple objects within one fork call: recompile its whole
            # touched job, but only compare and publish the requested changed records.
            def compile_whole_sm170():
                with (output / "export.log").open("w") as log:
                    run_worker(payload, staging, timeout, env, log, runs)

            if pool is None:
                runs.call(compile_whole_sm170)
            else:
                pool.submit(runs.call, compile_whole_sm170).result()
            data = json.loads((output / "program-records.json").read_text())
            if not isinstance(data, dict):
                raise ValueError("malformed SM170 program-records.json")
            missing = sorted(path for path in selected if path not in data)
            if missing:
                raise ValueError(f"SM170 output missing selected records: {missing}")
            for path in sorted(selected):
                record = data[path]
                digest = record.get("object_sha256") if isinstance(record, dict) else None
                if not isinstance(digest, str) or not digest:
                    raise ValueError(f"SM170 record missing object_sha256: {path}")
                updated[path]["sm170_object_sha256"] = digest
    # Retain original primary records on disk until every secondary batch
    # succeeds and exact union validation passes.
    records_path.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n")
    return {"sm170_seconds": round(time.monotonic() - started, 3),
            "sm170_programs": len(selected), "sm170_batches": batch_count}


def compile_job(job, staging, previous, lock, timeout, backend_cache=None, verify_skips=False,
                program_pool=None, workers=1, replay=True, runs=None, start_packages=lambda: None,
                program_workers=None):
    if runs is None:
        with WorkerRuns() as local:
            return compile_job(job, staging, previous, lock, timeout, backend_cache, verify_skips,
                               program_pool, workers, replay, local, start_packages,
                               program_workers=program_workers)
    name, exporter, extra = job
    output = staging / name
    output.mkdir(parents=True)
    payload = dict(sms=188, exporter=exporter, args=extra, output=str(output), program_records=True)
    if backend_cache:
        payload["backend_cache"] = str(backend_cache)
    prior = verified_job_files(previous, name) if previous and replay else None
    skipped = False
    if prior:
        prior_directory, prior_files, prior_records = prior
        if "comparison-context.json" not in prior_files:
            raise ValueError(f"missing replay context: {name}")
        prior_context = pmul_package.loads((prior_directory / "comparison-context.json").read_bytes())
        current_inputs = kernel_records.stage0_inputs(ROOT, payload, (12, 0))
        triggers = kernel_records.job_candidates(ROOT, prior_context, current_inputs)
        print(f"Placement job {name}: candidate triggers={triggers}", flush=True)
        skipped = not triggers
        if skipped and not verify_skips:
            for relative in prior_files:
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(prior_directory / relative, target)
                if compare.sha(target.read_bytes()) != prior_files[relative]:
                    raise ValueError(f"replay file changed during copy: {name}/{relative}")
            if prior_records is not None:
                (output / WORKER_RECORDS).write_bytes(prior_records)
            refresh_replay_provenance(output, lock)
            summary = json.loads((output / "comparison-context.json").read_text())
            summary["execution_stats"] = {"stage0_skipped": True, "verified_skip": False,
                                          "backend_hits": 0, "backend_misses": 0}
            return summary
    if program_pool is not None or (name == "programs" and "--geometry" in extra):
        verify = (lambda: verify_job_metadata(prior_directory, output, lock, name, prior_records)) if skipped else None
        return compile_program_shards(job, staging, previous, lock, timeout, backend_cache,
                                      verify_skips, program_pool, runs, start_packages,
                                      skipped=skipped, verify=verify,
                                      program_workers=program_workers)
    env = pinned_worker_env()
    print(f"Placement export {name}: {extra}", flush=True)
    with (output / "export.log").open("w") as log:
        run_worker(payload, staging, timeout, env, log, runs)
    if skipped:
        verify_job_metadata(prior_directory, output, lock, name, prior_records)
    summary = json.loads((output / "comparison-context.json").read_text())
    reuse = summary.get("backend_reuse", {})
    sm170 = check_job_sm170(job, staging, previous, timeout, env, verify_all=verify_skips, runs=runs)
    summary["execution_stats"] = {"stage0_skipped": skipped, "verified_skip": skipped and verify_skips,
                                  "backend_hits": reuse.get("hits", 0), "backend_misses": reuse.get("misses", 0),
                                  **sm170}
    return summary


def refuse_current(*paths):
    """Only scripts/dev/land-pr flips a store's current link (after the merge)."""
    for path in paths:
        path = Path(path)
        for part in (path, *path.parents):
            link = part.parent / "current"
            if part.name == "current" or (link.is_symlink() and part.parent != part
                                          and os.path.realpath(link) == os.path.realpath(part)):
                raise ValueError(f"refusing {path}: publications never write a store's current link or its "
                                 "target; publish into <store>/<sha> and promote with scripts/dev/land-pr")


def pmul_inputs():
    root = os.environ.get("CUTEAFD_PMUL_AOT_ROOT")
    worker = os.environ.get("CUTEAFD_PMUL_SPARK_PROGRAMS")
    if bool(root) != bool(worker):
        raise ValueError("PMUL placement requires both CUTEAFD_PMUL_AOT_ROOT and CUTEAFD_PMUL_SPARK_PROGRAMS")
    if not root:
        return {}
    return {"sm120": compare.sha((Path(root) / "sm120/manifest.json").read_bytes()),
            "sm121": compare.sha((Path(root) / "sm121/manifest.json").read_bytes()),
            "worker_union": compare.sha(Path(worker).read_bytes())}


def verify_generic_plan(directory, program, label, plan, measured, record):
    inputs = record["compile_inputs"]
    abi = measured["abi"]
    scalars = [[s["name"], s["type"]] for s in program["scalars"]]
    geometry = plan["geometry"].get("rank_geometry", plan["geometry"])
    if geometry.get("runtime_sm_count"):
        scalars.append(["device_sm_count", "int32"])
    pointers = [[p[k] for k in ("name", "dtype", "shape", "role")] for p in program["pointers"]]
    if (not pmul_package.same_json(measured, record["plan"])
            or not pmul_package.same_json(measured["geometry"], geometry)
            or not pmul_package.same_json(abi["pointers"], pointers)
            or not pmul_package.same_json(abi["scalars"], scalars)
            or not plan["entry"].startswith(f"_mlir_cuteafd_{label}_")
            or record["export_prefix"] != "cuteafd_" + label
            or record["object_sha256"] != plan["object_sha256"]
            or record["object_sha256"] != compare.sha((directory / (label + ".o")).read_bytes())
            or record["abi_sha256"] != compare.sha((directory / (label + ".h")).read_bytes())
            or not record.get("sm170_object_sha256") or not record["resources"]
            or [r["cubin_sha256"] for r in record["resources"]] != record["cubin_sha256"]
            or not record["ir_sha256"] or record["ir_sha256"] != inputs["ir_sha256"]
            or inputs["abi_sha256"] != record["abi_sha256"] or inputs["target"] != [12, 0]
            or record["compile_key"] != kernel_records.stable_hash(inputs)):
        raise ValueError(f"{label}: generic program differs from the measured export")


def verified_generic(directory, job, summary, records, pin, previous):
    """Bind the ordered catalog to measured records before appending PMUL."""
    _, exporter, args = job
    if (summary["exporter"], summary["args"], summary["capability"], summary["sms"]) != (exporter, args, [12, 0], 188):
        raise ValueError("generic placement worker job or target differs")
    generic = pmul_package.loads((directory / "dsv4_programs.json").read_bytes())
    pmul_package.verify_union(generic, "coordinator", pin)
    if pmul_package.entries(generic) or (directory / "PROGRAMS.spark.json").exists():
        raise ValueError("generic placement already contains reserved PMUL entries")
    plans = pmul_package.loads((directory / "comparison-plans.json").read_bytes())
    labels = [label for program in generic["programs"] for label in program_labels(program)]
    observed = {name for name in records if name.startswith("programs/")}
    if labels != list(plans) or observed != {f"programs/{label}.o" for label in labels}:
        raise ValueError("generic placement program order, plans or record inventory differs")

    # INPUTS.json stores the raw records once. Bind their reconstructed bytes
    # to the ordered manifest, both card plans and the Stage 0 job identity.
    # Only the top-level fork stamp may change after a verified generic hit.
    receipt = kernel_records.stable_hash({
        "manifest": {key: value for key, value in generic.items() if key != "sparkinfer_revision"},
        "plans": plans, "records": compare.sha((directory / WORKER_RECORDS).read_bytes()),
        "inputs": summary["stage0_inputs"], "reads": summary["source_reads_sha256"]})
    stats = summary["execution_stats"]
    if stats["stage0_skipped"] and not stats["verified_skip"]:
        if (not previous or previous.get("generic_replay_sha256") != receipt
                or any(not pmul_package.same_json(previous["program_records"].get(key), records[key])
                       for key in observed)):
            raise ValueError("generic replay differs from the sealed placement records")
        return generic, receipt

    for program in generic["programs"]:
        name = program["name"]
        if "card_plans" in program:
            if ([plan["sm_count"] for plan in program["card_plans"]] != [170, 188]
                    or program_labels(program) != [name + "_sm170", name + "_sm188"]):
                raise ValueError(f"{name}: split or reordered card plans")
        scratch = {}
        for label, plan in zip(program_labels(program), program.get("card_plans", [program]), strict=True):
            record = records[f"programs/{label}.o"]
            verify_generic_plan(directory, program, label, plan, plans[label], record)
            for key, size in plan["scratch_bytes_at_capacity"].items():
                scratch[key] = max(scratch.get(key, 0), size)
        if not pmul_package.same_json(scratch, program["scratch_bytes_at_capacity"]):
            raise ValueError(f"{name}: generic scratch differs from card plans")
    return generic, receipt


def verified_pmul(generic, expected):
    importer = load("pmul_import", ROOT / "scripts/build/import-pmul-aot.py")
    source, lock = ROOT / "third_party/sparkinfer", ROOT / "third_party/sparkinfer.lock.json"
    root = Path(os.environ["CUTEAFD_PMUL_AOT_ROOT"])
    worker = Path(os.environ["CUTEAFD_PMUL_SPARK_PROGRAMS"])
    merged, companion, rtx = importer.placement_union(generic, root, worker, source, lock, expected)
    records = {}
    for entry in rtx:
        records["pmul/" + entry["name"] + ".o"] = {
            "group": "pmul", "object_sha256": entry["object_sha256"], "resources": entry["resources"],
            "cubin_sha256": entry["cubin_sha256s"], "planner_metadata": entry,
            "scratch_bytes_at_capacity": {str(entry["capacity_rows"]): entry["scratch_bytes_at_capacity"]}}
    return merged, companion, records


def publish(destination, staging, timeout, workers, previous=None, expect=None,
            backend_cache=None, verify_skips=False, program_workers=None):
    refuse_current(destination, staging)
    heavy_workers, program_workers = admitted_placement_budgets(workers, program_workers)
    filesystem = compare.load_file("placement_filesystem", ROOT / "scripts/build/assert-build-filesystem.py")
    if backend_cache:
        filesystem.check_path(str(backend_cache))
    verify_skips = verify_skips or os.environ.get("CUTEAFD_BUILD_KIND") == "release"
    for path in (destination, staging):
        filesystem.check_path(str(path))
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"output is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    sources = source_hashes("all")
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    engine = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    require_job_specs()
    jobs = export_jobs()
    pmul_key = pmul_inputs()
    if previous:
        previous = PreviousPublication(previous)

    with WorkerRuns() as runs:
        def compile_one(job):
            return compile_job(job, staging, previous, lock, timeout, backend_cache, verify_skips, runs=runs)

        sharded_programs = bool(jobs) and jobs[0][0] == "programs" and "--geometry" in jobs[0][2]
        if heavy_workers == 1 and (not sharded_programs or program_workers == 1):
            summaries = [runs.call(compile_one, job) for job in jobs]
        elif sharded_programs and program_workers != heavy_workers:
            # Strict two-phase separation whenever sharded programs and heavy
            # package jobs have different worker budgets: Phase 1 drains all
            # primary SM188 and secondary SM170 shards before Phase 2 starts
            # any heavy package, so active_heavy * 32 GiB and
            # active_program * 6 GiB never overlap inside the container cap.
            if program_workers == 1:
                programs = compile_job(jobs[0], staging, previous, lock, timeout, backend_cache,
                                       verify_skips, program_pool=None, workers=1,
                                       runs=runs, program_workers=1)
            else:
                program_pool = ThreadPoolExecutor(max_workers=program_workers)
                try:
                    programs = compile_job(jobs[0], staging, previous, lock, timeout, backend_cache,
                                           verify_skips, program_pool=program_pool, workers=program_workers,
                                           runs=runs, program_workers=program_workers)
                except BaseException as error:
                    runs.cancel(error)
                    if runs.failure is not None and runs.failure is not error:
                        raise runs.failure from error
                    raise
                finally:
                    program_pool.shutdown(wait=True, cancel_futures=True)
            runs.check()
            if not jobs[1:]:
                package_summaries = []
            elif heavy_workers == 1:
                package_summaries = [runs.call(compile_one, job) for job in jobs[1:]]
            else:
                heavy_pool = ThreadPoolExecutor(max_workers=heavy_workers)
                try:
                    pending = [heavy_pool.submit(runs.call, compile_one, job) for job in jobs[1:]]
                    package_summaries = [future.result() for future in pending]
                except BaseException as error:
                    runs.cancel(error)
                    if runs.failure is not None and runs.failure is not error:
                        raise runs.failure from error
                    raise
                finally:
                    heavy_pool.shutdown(wait=True, cancel_futures=True)
            summaries = [programs, *package_summaries]
        else:
            pool = ThreadPoolExecutor(max_workers=heavy_workers)
            try:
                if sharded_programs:
                    pending = []
                    def start_packages():
                        if not pending:
                            pending.extend(pool.submit(runs.call, compile_one, job) for job in jobs[1:])
                    programs = compile_job(jobs[0], staging, previous, lock, timeout, backend_cache,
                                           verify_skips, program_pool=pool, workers=heavy_workers,
                                           runs=runs, start_packages=start_packages,
                                           program_workers=program_workers)
                    start_packages()  # replay can skip catalog/shards
                    summaries = [programs, *[future.result() for future in pending]]
                else:
                    pending = [pool.submit(runs.call, compile_one, job) for job in jobs]
                    summaries = [future.result() for future in pending]
            except BaseException as error:
                runs.cancel(error)
                if runs.failure is not None and runs.failure is not error:
                    raise runs.failure from error
                raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        runs.check()
        publish_compiled(destination, staging, jobs, summaries, sources, lock, engine,
                         pmul_key, previous, expect, started, runs=runs)


def publish_compiled(destination, staging, jobs, summaries, sources, lock, engine,
                     pmul_key, report_previous, expect, started, runs=None):
    """Seal completed export jobs after checking their pinned source and CUDA provenance."""
    refuse_current(destination, staging)
    if sources != source_hashes("all") or lock != json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text()):
        raise ValueError("placement export sources changed during compilation")
    if any(summary.get("sparkinfer_revision") != lock["revision"]
           or summary.get("source_tree_sha256") != lock["source_tree_sha256"]
           or summary.get("cuda_initialized") is not False for summary in summaries):
        raise ValueError("placement worker provenance mismatch or initialized CUDA")
    share = destination / "share"
    share.mkdir()
    for name, exporter, _ in jobs[1:]:
        target = destination / ("lib" if name.startswith("fp8/") else "share") / name
        if name in V41_MANIFESTS:
            source, installed = V41_MANIFESTS[name]
            target = share / installed
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staging / name / source, target)
        elif exporter == "package_exl3_aot.py":
            for source in (staging / name).rglob("v41_exl3.json"):
                copied = target / source.relative_to(staging / name)
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, copied)
        else:
            # These capacities are the production compiler's exact scratch
            # query, including the maximum across each capacity's prefill forms.
            routed = json.loads((staging / name / "routed.json").read_text())
            records = routed["programs"]
            layouts = {}
            geometry = routed["layouts"]
            for record in records:
                capacities = layouts.setdefault(record["layout"], {})
                rows = record["capacity"]
                capacities[rows] = max(capacities.get(rows, 0), record["scratch_bytes"])
            manifest = {"layouts": {layout: {**geometry[layout], "capacities": [
                {"capacity": rows, "scratch_bytes": scratch} for rows, scratch in sorted(capacities.items())]}
                for layout, capacities in layouts.items()}}
            target.mkdir(parents=True)
            for layout in layouts:
                (target / layout).mkdir()
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    copy_replay_metadata(staging, destination, jobs)
    records = publication_records(staging, jobs)
    require_reads_hashed(summaries, records, sources["engine_sources_sha256"])
    previous = previous_publication(report_previous).metadata if report_previous else None
    generic, receipt = verified_generic(staging / "programs", jobs[0], summaries[0], records, lock["revision"], previous)
    primary = generic
    if pmul_key:
        primary, companion, pmul_records = verified_pmul(generic, pmul_key)
        records.update(pmul_records)
        (share / "PROGRAMS.spark.json").write_bytes(companion)
    (share / "PROGRAMS.json").write_text(json.dumps(primary, indent=2) + "\n")
    if pmul_key != pmul_inputs():
        raise ValueError("PMUL export selection changed during publication")
    files = {str(path.relative_to(destination)): compare.sha(path.read_bytes())
             for path in sorted(destination.rglob("*.json"))}
    provenance = dict(schema=1, engine_commit=engine, sparkinfer_revision=lock["revision"],
                      source_tree_sha256=lock["source_tree_sha256"], **sources,
                      exports=summaries, files=files, wall_seconds=round(time.monotonic() - started, 3))
    if pmul_key:
        provenance["pmul_aot_inputs"] = pmul_key
    provenance["generic_replay_sha256"] = receipt
    provenance["program_records"] = records
    sm_report = kernel_records.change_report({}, records)
    if sm_report["sm170_mismatches"]:
        kernel_records.write_report(destination, sm_report)
        raise ValueError(f"SM 170 / 188 OBJECT MISMATCH: {sm_report['sm170_mismatches']}")
    if report_previous:
        old = previous.get("program_records")
        if old is None:
            raise ValueError("previous publication has no program records; seed it with a cold export")
        expected = json.loads(expect.read_text()) if expect else None
        if isinstance(expected, dict):
            expected = expected["groups"]
        if expected is not None and (not isinstance(expected, list) or not all(isinstance(x, str) for x in expected)):
            raise ValueError("--expect must contain a JSON list of export groups, or {groups: [...]}")
        report = kernel_records.change_report(old, records, expected)
        kernel_records.write_report(destination, report)
        if report["leaks"]:
            raise ValueError(f"UNEXPECTED KERNEL CHANGES outside --expect: {report['leaks']}")
    # Publish the completion marker only after the SM170/expect checks and
    # final snapshot verification. Diagnostics may remain on failure.
    if sources != source_hashes("all") or lock != json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text()) or pmul_key != pmul_inputs():
        raise ValueError("placement export sources changed before publication")
    if any(compare.sha((destination / name).read_bytes()) != digest for name, digest in files.items()):
        raise ValueError("placement file changed before publication")
    provenance["wall_seconds"] = round(time.monotonic() - started, 3)
    marker = destination / ".INPUTS.json.tmp"
    try:
        with marker.open("x") as output:
            output.write(json.dumps(provenance, indent=2) + "\n")
            output.flush()
            os.fsync(output.fileno())
        if runs is not None:
            runs.check()
        os.replace(marker, destination / "INPUTS.json")
    finally:
        marker.unlink(missing_ok=True)
    print(f"Published placement inputs: {destination}; {provenance['wall_seconds']} s; "
          f"{sum(path.stat().st_size for path in destination.rglob('*') if path.is_file())} bytes; "
          f"INPUTS.json sha256 {compare.sha((destination / 'INPUTS.json').read_bytes())}", flush=True)


def require_job_specs():
    """The checked-in job specs (the compiled-tier fingerprint's stand-in for configs) are current."""
    recorded = json.loads((ROOT / JOBS).read_text())
    if recorded != derived_jobs():
        raise ValueError(f"{JOBS} is stale: regenerate with scripts/build/export-placement-inputs.py --write-jobs")


def target_candidate_source():
    """Use the immutable archive and its explicit lock, not the published F4 pin."""
    source = os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR")
    lock_path = os.environ.get("CUTEAFD_SPARKINFER_LOCK_FILE")
    if not source or not lock_path:
        raise ValueError("--ernie55f-target requires both SparkInfer source and lock overrides")
    source, lock_path = (Path(path).expanduser().resolve() for path in (source, lock_path))
    pinned = ROOT / "third_party/sparkinfer.lock.json"
    if source == (ROOT / "third_party/sparkinfer").resolve() or lock_path == pinned.resolve():
        raise ValueError("--ernie55f-target requires a separately staged candidate source and lock")
    verifier = compare.load_file("placement_target_verifier", ROOT / "scripts/build/verify-sparkinfer-source.py")
    lock = verifier.verify(source, lock_path)
    published = json.loads(pinned.read_text())
    if lock["revision"] == published["revision"] or lock["source_tree_sha256"] == published["source_tree_sha256"]:
        raise ValueError("--ernie55f-target cannot use the published fork revision or tree")
    return source, lock_path, lock


def stage_target_candidate(staging, timeout, workers):
    """Stage only target manifests/scratch inputs; this is not an all-family publication.

    The placement worker's per-object recorder expects the repository's pinned
    third_party tree, so use its normal CPU export without publication records
    here. Master must run the combined, recorded SM170/188 publication on the
    serialized pin. No previous-publication replay or promotion of these files.
    """
    refuse_current(staging)
    workers = admit_placement_workers(workers)
    filesystem = compare.load_file("placement_filesystem", ROOT / "scripts/build/assert-build-filesystem.py")
    filesystem.check_path(str(staging))
    source, lock_path, lock = target_candidate_source()
    jobs = export_jobs(ernie55f_target=True)
    # No installed checkpoint resolution is needed for a target-only job.
    if json.loads((ROOT / JOBS).read_text()).get("ernie55f_target") != [list(job) for job in jobs]:
        raise ValueError(f"{JOBS} target recipe is stale: regenerate with --write-jobs")
    sources = source_hashes("all")
    if staging.exists() and any(staging.iterdir()):
        raise ValueError(f"staging is not empty: {staging}")
    staging.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_SOURCE_ROOT=str(ROOT),
               CUTEAFD_SPARKINFER_SOURCE_DIR=str(source), CUTEAFD_SPARKINFER_LOCK_FILE=str(lock_path))

    def run_job(job):
        name, exporter, extra = job
        output = staging / name
        output.mkdir(parents=True)
        payload = dict(sms=188, exporter=exporter, args=extra, output=str(output))
        with (output / "export.log").open("w") as log:
            subprocess.run(worker_command(payload, staging), env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=timeout)
        summary = json.loads((output / "comparison-context.json").read_text())
        if (summary.get("sparkinfer_revision") != lock["revision"]
                or summary.get("source_tree_sha256") != lock["source_tree_sha256"]
                or summary.get("cuda_initialized") is not False
                or summary.get("capability") != [12, 0]
                or summary.get("exporter") != exporter or summary.get("args") != extra):
            raise ValueError(f"target candidate worker provenance mismatch: {name}")
        return summary

    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        summaries = list(pool.map(run_job, jobs))
    if target_candidate_source() != (source, lock_path, lock) or source_hashes("all") != sources:
        raise ValueError("target candidate sources changed during compilation")
    files = {str(path.relative_to(staging)): compare.sha(path.read_bytes())
             for path in sorted(staging.rglob("*.json"))}
    # Distinct metadata name: neither reattest nor land-pr can mistake this
    # incomplete target inventory for a production planner publication.
    (staging / "CANDIDATE_INPUTS.json").write_text(json.dumps(dict(
        schema=1, scope="ernie55f-target", sparkinfer_revision=lock["revision"],
        source_tree_sha256=lock["source_tree_sha256"], **sources, exports=summaries, files=files), indent=2) + "\n")
    print(f"Staged ERNIE target-only placement exports (not a publication): {staging}", flush=True)


def unhashed_reads(summaries, records, compiled):
    """Engine files a job actually read that the compiled tier does not hash (fork files are pinned by tree).

    Every program's recorded reads count, and every job's except the scoped
    program exporter's: its job context deliberately sweeps all of python/tools
    as a conservative Stage-0 skip key (compare-sm-exports.py worker), not as
    reads; each of its programs records what it actually read."""
    reads = set()
    for summary in summaries:
        if summary.get("exporter") != "export_b12x_dsv4_aot.py":
            reads.update(summary.get("source_reads_sha256", {}))
    for record in records.values():
        reads.update(record.get("source_reads_sha256", {}))
    return sorted(path for path in reads if not path.startswith("third_party/") and path not in compiled)


def require_reads_hashed(summaries, records, compiled):
    missing = unhashed_reads(summaries, records, compiled)
    if missing:
        raise ValueError(f"exporters read files outside {SOURCES} compiled list: {missing}; add them")


def reattest(destination, source, kind="all"):
    """Publish source's compiled bytes for this checkout when only the selection tier differs.

    The checkout's fork pin and compiled tier must equal what source records,
    so every compiled byte is the one this checkout would produce; the planner
    files are copied (reflinked) unchanged and INPUTS.json records this
    checkout's selection tier and commit. No compile, seconds."""
    refuse_current(destination)
    filesystem = compare.load_file("placement_filesystem", ROOT / "scripts/build/assert-build-filesystem.py")
    filesystem.check_path(str(destination))
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output is not empty: {destination}")
    metadata = pmul_package.loads((source / "INPUTS.json").read_bytes())
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    sources = source_hashes(kind)
    pmul_key = metadata.get("pmul_aot_inputs", {})
    if kind == "all" and pmul_key != pmul_inputs():
        raise ValueError("PMUL input selection differs from the source publication; publish a fresh candidate")
    if (metadata.get("sparkinfer_revision"), metadata.get("source_tree_sha256")) != (
            lock["revision"], lock["source_tree_sha256"]):
        raise ValueError(f"{source} was compiled at a different fork pin; publish with a compile instead")
    if metadata.get("engine_sources_sha256") != sources["engine_sources_sha256"]:
        raise ValueError(f"{source} compiled tier differs from this checkout; publish with a compile instead")
    for name, checksum in metadata["files"].items():
        if compare.sha((source / name).read_bytes()) != checksum:
            raise ValueError(f"{source}/{name} differs from its INPUTS.json")
    destination.mkdir(parents=True, exist_ok=True)
    # The planner reads package directories (e.g. an empty lib/fp8/<package>/tp1)
    # as "installed", so the copy keeps the source's whole directory tree.
    for directory in sorted(path for path in source.rglob("*") if path.is_dir() and not path.is_symlink()):
        (destination / directory.relative_to(source)).mkdir(parents=True, exist_ok=True)
    for name in metadata["files"]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "--reflink=auto", "--preserve=mode,timestamps", str(source / name), str(target)],
                       check=True)
    if kind == "all":
        primary = pmul_package.loads((destination / "share/PROGRAMS.json").read_bytes())
        companion = destination / "share/PROGRAMS.spark.json"
        recorded = {k: v for k, v in metadata["program_records"].items() if k.startswith("pmul/")}
        if pmul_key:
            generic = pmul_package.loads((destination / ".workers/programs/dsv4_programs.json").read_bytes())
            merged, worker, records = verified_pmul(generic, pmul_key)
            if (not pmul_package.same_json(merged, primary) or worker != companion.read_bytes()
                    or not pmul_package.same_json(records, recorded)):
                raise ValueError("PMUL reattestation differs from the verified packets or worker")
        elif recorded or pmul_package.entries(primary) or companion.exists() or (source / "share/PROGRAMS.spark.json").exists():
            raise ValueError("unexpected PMUL entries or worker without packet selection")
    for name in ("CHANGES.json", "CHANGES.md"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
    engine = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    metadata.update(engine_commit=engine, **sources, reattested_from=dict(
        engine_commit=metadata.get("engine_commit"), inputs_sha256=compare.sha((source / "INPUTS.json").read_bytes())))
    (destination / "INPUTS.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Re-attested placement inputs: {destination} from {source}; INPUTS.json sha256 "
          f"{compare.sha((destination / 'INPUTS.json').read_bytes())}", flush=True)


def copy_replay_metadata(staging, destination, jobs):
    """Preserve the exact metadata needed to replay each job, not heavy objects.

    Program records are kept once, in INPUTS.json program_records; replay rebuilds
    each job's raw program-records.json from them (verified_job_files)."""
    for name, _, _ in jobs:
        for source in (staging / name).rglob("*.json"):
            if source.name in ("export.log", "program-timings.json") or source == staging / name / WORKER_RECORDS:
                continue
            target = destination / ".workers" / name / source.relative_to(staging / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def publication_records(staging, jobs):
    records = {}
    for name, _, _ in jobs:
        directory = staging / name
        path = directory / "program-records.json"
        if not path.exists():
            continue  # Test fixtures can represent metadata-only workers.
        job_records = pmul_package.loads(path.read_bytes())
        if (directory / "dsv4_programs.json").exists():
            manifest = pmul_package.loads((directory / "dsv4_programs.json").read_bytes())
            for program in manifest.get("programs", []):
                for label, plan in zip(program_labels(program), program.get("card_plans", [program]), strict=True):
                    if label + ".o" not in job_records:
                        raise ValueError(f"missing program record for {label}")
                    record = job_records[label + ".o"]
                    record["scratch_bytes_at_capacity"] = {
                        str(program["capacity_rows"]): plan.get("scratch_bytes_at_capacity", {})}
                    record["family"] = program["family"]
                    record["planner_metadata"] = {key: value for key, value in program.items()
                                                  if key not in ("object_sha256", "card_plans")}
                    record["planner_metadata"]["plan"] = plan
        elif name in V41_MANIFESTS:
            manifest = json.loads((directory / V41_MANIFESTS[name][0]).read_text())
            metadata = {key: value for key, value in manifest.items()
                        if key not in ("artifacts", "device", "physical_sms", "sparkinfer_revision")}
            # Bind allocation-only changes to the job without repeating the
            # complete manifest for every quantizer/projection object.
            if job_records:
                job_records[min(job_records)]["planner_metadata"] = metadata
        elif name.startswith("fp8/"):
            routed = json.loads((directory / "routed.json").read_text())
            for program in routed["programs"]:
                job_records[program["name"] + ".o"]["scratch_bytes_at_capacity"] = {
                    str(program["capacity"]): program["scratch_bytes"]}
                job_records[program["name"] + ".o"]["planner_metadata"] = {
                    **program, "geometry": routed["layouts"][program["layout"]]}
        else:
            for manifest_path in directory.rglob("v41_exl3.json"):
                manifest = json.loads(manifest_path.read_text())
                route = manifest.get("route_preparation")
                if route:
                    route["content_sha256"] = compare.sha(verified_metadata_bytes(
                        manifest_path.parent / route["manifest"], {}))
                for record_path, record in job_records.items():
                    if Path(record_path).parent == manifest_path.parent.relative_to(directory):
                        record["scratch_bytes_at_capacity"] = {
                            str(manifest["capacity"]): manifest["unique_execution_buffer_bytes"]}
                        record["planner_metadata"] = {key: value for key, value in manifest.items()
                                                      if key not in ("sparkinfer_revision", "gpu", "physical_sms", "objects")}
                        record["planner_metadata"]["objects"] = manifest["objects"]
        records.update({f"{name}/{path}": {**record, "group": name} for path, record in job_records.items()})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--staging", type=Path, help="staging directory on NVMe")
    parser.add_argument("--reattest-from", type=Path, help="publication whose compiled tier equals this checkout's: "
                        "copy its planner files and record this checkout's selection tier (no compile)")
    parser.add_argument("--v4", action="store_true", help="with --reattest-from: a V4 publication")
    parser.add_argument("--write-jobs", action="store_true", help=f"rewrite {JOBS} from the derived job specs")
    parser.add_argument("--ernie55f-target", action="store_true",
                        help="stage only ERNIE target placement jobs using separate source/lock overrides; "
                             "requires --staging, never writes a publishable INPUTS.json")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="seconds per compile worker invocation (catalog, program batch, SM170 batch, "
                             "or package job); outer durable-job --max-run must cover aggregate cold runtime "
                             "(e.g. 14400 s at W2 or 18000 s at W1; wip.sh waits CUTEAFD_WIP_EXPORT_WAIT_S, "
                             "default 14400 s, on export-mem)")
    parser.add_argument("--workers", type=int, default=None,
                        help="CPU export worker upper limit for heavy jobs (full publications use admitted "
                        "1–2 worker cap at 32 GiB/worker; V4 and ERNIE target-only retain 30 GiB/worker "
                        "admission; explicit --workers 1 without --program-workers also serializes program shards)")
    parser.add_argument("--program-workers", type=int, default=None,
                        help="CPU export worker upper limit for the sharded programs phase only "
                        "(primary SM188 and secondary SM170 batches; budgeted at 6 GiB/worker, capped at 8, "
                        "and strictly clamped by the unchanged container memory cap; also accepts "
                        "CUTEAFD_PLACEMENT_PROGRAM_WORKERS)")
    parser.add_argument("--previous", type=Path, help="previous publication to compare; writes CHANGES.json and CHANGES.md")
    parser.add_argument("--expect", type=Path, help="JSON list of export job groups expected to change")
    parser.add_argument("--backend-cache", type=Path, help="content-addressed lowered-MLIR cache on NVMe")
    parser.add_argument("--verify-skips", action="store_true", help="run skipped frontends and reject changed IR")
    parser.add_argument("--placement-admission-plan", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--placement-cap", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--placement-policy-workers", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.placement_admission_plan:
        try:
            receipt = placement_host_admission(args.placement_cap, args.placement_policy_workers)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"{receipt['cap_bytes']}|{receipt['workers']}|{json.dumps(receipt)}")
        return
    if args.worker_request is not None:
        request = args.worker_request.read_bytes()
        if args.worker_request.stem != compare.sha(request):
            parser.error("placement worker request checksum mismatch")
        sys.path.insert(0, str(ROOT / "python/tools/lib"))
        from _export_jobs import export_slot
        with export_slot():
            compare.worker({**json.loads(request), "output": str(args.worker_request.parent)}, placement_mode=True)
        return
    if args.write_jobs:
        (ROOT / JOBS).write_text(json.dumps(derived_jobs(), indent=1) + "\n")
        return
    if args.ernie55f_target:
        if (args.staging is None or args.output or args.reattest_from or args.v4 or args.previous
                or args.expect or args.backend_cache or args.verify_skips or args.program_workers is not None):
            parser.error("--ernie55f-target requires --staging only, not publication/replay options")
        if (args.workers is not None and args.workers < 1) or args.timeout < 1:
            parser.error("--workers and --timeout must be positive")
        try:
            refuse_current(args.staging.expanduser().absolute())
            stage_target_candidate(args.staging.expanduser().resolve(), args.timeout, args.workers)
        except ValueError as error:
            parser.error(str(error))
        return
    if args.output is None:
        parser.error("--output is required")
    if args.reattest_from:
        try:
            refuse_current(args.output.expanduser().absolute())
        except ValueError as error:
            parser.error(str(error))
        reattest(args.output.expanduser().resolve(), args.reattest_from.expanduser().resolve(),
                 "v4" if args.v4 else "all")
        return
    if args.staging is None:
        parser.error("--staging is required")
    if args.expect and not args.previous:
        parser.error("--expect requires --previous")
    if (args.workers is not None and args.workers < 1) or args.timeout < 1:
        parser.error("--workers and --timeout must be positive")
    if args.program_workers is not None and args.program_workers < 1:
        parser.error("--program-workers must be positive")
    try:
        refuse_current(args.output.expanduser().absolute(), args.staging.expanduser().absolute())
    except ValueError as error:
        parser.error(str(error))
    output = args.output.expanduser().resolve()
    publish(output, args.staging.expanduser().resolve(), args.timeout, args.workers,
            args.previous.expanduser().resolve() if args.previous else None,
            args.expect.expanduser().resolve() if args.expect else None,
            args.backend_cache.expanduser().resolve() if args.backend_cache else None,
            args.verify_skips,
            program_workers=args.program_workers)


if __name__ == "__main__":
    main()
