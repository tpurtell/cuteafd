#!/usr/bin/env python3
"""Coordinator GPU selection, shared by every family's launch.

COORDINATOR_GPUS is the one explicit selector: one or two host GPU indices, PCI
bus ids or GPU UUIDs, primary first. The primary is logical GPU 0 (entry, head
and V4.1's 3/2 ownership share), the second logical GPU 1. Unset selects the
lowest-index GPU, plus the next one when two are wanted.

  resolve  the ordered GPUs a launch uses (every family, and ./wip.sh)
  select   DeepSeek V4.1's one- or two-RTX choice; an explicit pair is checked,
           never replaced by the free-memory pick
  admit    after the deployment plan: each selected GPU holds its logical
           device's planned fixed owners (the KV pool sizes itself)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


MIB = 1 << 20
GIB = 1 << 30
GROUP_BYTES = 455_680
DEFAULT_POOL_TOKENS = 2 * 1_048_576

# Fixed owners include weights, execution workspaces, snapshots, CUDA contexts,
# and the constant (window/state) part of the C16 cache. These are conservative
# K7 measurements; K5 needs slightly less memory. Per-group storage follows the
# 3/2 compressed-source ownership split on logical GPUs 0/1. The fixed totals
# embed the default 20 native TP2 routed layers, so the format-aware model
# subtracts them and adds the checkpoint's own per-layer bytes.
DUAL_FIXED_WITH_HEADROOM = (93_078_948_736, 96_299_387_520)
DUAL_GROUP_BYTES = (270_336, 180_224)
# Native packed TP2 rank weights per routed layer; staging remains reserved.
DUAL_ROUTED_LAYER_BYTES = 3_609_722_880
DUAL_FIXED_EX_EXPERTS = (
    DUAL_FIXED_WITH_HEADROOM[0] - 20 * DUAL_ROUTED_LAYER_BYTES,
    DUAL_FIXED_WITH_HEADROOM[1] - 20 * DUAL_ROUTED_LAYER_BYTES,
)
# Per-TP2-rank routed-layer bytes by expert checkpoint format. The native
# value is the K7 measurement; EXL3 values come from the v7 K2 dual plan
# (69,122,129,920 B / 40 layers, ~2% slack) and the v5 K3.25 residency
# measurements. Attention, draft, vision and cache owners are format
# independent, so the fixed base is shared.
DUAL_LAYER_BYTES_BY_FORMAT = {
    "native": DUAL_ROUTED_LAYER_BYTES,
    # ModelOpt NVFP4 W4A4: 9,953,280 bytes per rank per expert (E2M1 payload
    # plus E4M3 K16 scales) x 384 experts, as measured in the startup plan.
    # Placing with the native constant instead over-fills the card.
    "nvfp4": 3_822_059_520,
}

# Elastic VMM slot estimate only. Static LFM3 uses the native deployment sizing.
# In-process LFM3-1.7B-NVFP4 sidecar VRAM model (shares the primary CUDA context,
# so 0 extra CUDA context overhead):
# - 1,745 MiB NVFP4 safetensors weights
# - 6 full-attention layers x 4 KV heads x 128 head_dim FP8 records = 6,336 B/tok
#   = 405,504 B per 64-token page (131,072 tokens = 792 MiB; 65,536 tokens = 396 MiB)
# - ~160 MiB base active/workspace/modules + ~5 MiB per concurrent sequence slot
# - 122 MiB TP1 decode graph reserve (W1=18 MiB -> soft 118 MiB + 4 MiB capture)
LFM3_SIDECAR_WEIGHTS_BYTES = 1_745 * MIB
LFM3_SIDECAR_FP8_PAGE_BYTES = 405_504
LFM3_SIDECAR_BASE_WORK_BYTES = 160 * MIB
LFM3_SIDECAR_PER_SEQ_BYTES = 5 * MIB
LFM3_SIDECAR_TP1_GRAPHS_BYTES = 122 * MIB
# Exact SM121 GB10 Spark sidecar physical pricing constants (measured on GB10 CUDA 13.2, zero arbitrary margins):
SM121_CUBLAS_INIT_BYTES = 158_674_944      # 151.32 MiB (1x per expert-native process, serving.rs:178)
SM121_CUBLASLT_INIT_BYTES = 201_461_760    # 192.13 MiB (cuBLASLt first plan on SM121, serving.rs:178)
SM121_CUBLAS_THREAD_BYTES = 67_508_224     # 64.38 MiB per cuBLAS thread (serving.rs:114)
SM121_CUFFT_INIT_BYTES = 92_274_688        # 88.00 MiB (cufftPlan1d SM121 first use, kakapo #36559)
ASR_SPARK_RUNTIME_HOST_BYTES = 203_751_424 # 194.31 MiB (151k BPE tokenizer + CUDA Shmem/slab, kakapo #36553/#36559)
ASR_SPARK_RPC_BUFFER_BYTES = 3 * 300 * 16_000 * 4  # 57,600,000 B (54.93 MiB = 1 active + 2 queued)
SPARK_WORKER_PROCESS_RESIDENT_BYTES = 1_596_606_464  # ~1.487 GiB (sm_121 measured process + context)
DEFAULT_IDLE_SPARK_FREE_BYTES = 120 * GIB
# Minimum primary KV headroom preserved on a GPU co-hosting an in-process sidecar
# when the deployment plan does not specify an explicit tighter floor.
MIN_PRIMARY_KV_HEADROOM_BYTES = 512 * MIB


def sm121_page_table_bytes(backing_bytes: int) -> int:
    return ((backing_bytes + 4095) // 4096) * 48


def price_spark_asr_bytes(
    native_ledger_bytes: int,
    *,
    has_existing_worker: bool,
    has_blas: bool,
    has_lt: bool,
) -> dict[str, int]:
    page_tables = sm121_page_table_bytes(native_ledger_bytes)
    blas_thread = SM121_CUBLAS_THREAD_BYTES
    blas_init = 0 if has_blas else SM121_CUBLAS_INIT_BYTES
    runtime_overhead = (
        (0 if has_lt else SM121_CUBLASLT_INIT_BYTES)
        + SM121_CUFFT_INIT_BYTES
        + ASR_SPARK_RUNTIME_HOST_BYTES
    )
    rpc_buffers = ASR_SPARK_RPC_BUFFER_BYTES
    process_resident = 0 if has_existing_worker else SPARK_WORKER_PROCESS_RESIDENT_BYTES
    total = (
        native_ledger_bytes
        + page_tables
        + blas_thread
        + blas_init
        + runtime_overhead
        + rpc_buffers
        + process_resident
    )
    return {
        "native_ledger_bytes": native_ledger_bytes,
        "page_table_bytes": page_tables,
        "blas_thread_bytes": blas_thread,
        "blas_init_bytes": blas_init,
        "blas_bytes": blas_thread + blas_init,
        "runtime_overhead_bytes": runtime_overhead,
        "rpc_buffer_bytes": rpc_buffers,
        "process_resident_bytes": process_resident,
        "post_context_bytes": total - process_resident,
        "total_bytes": total,
    }


def planned_asr_sidecar_bytes(deployment: dict, pool_tokens: int) -> int:
    sizing = deployment.get("asr_sizing")
    if not isinstance(sizing, dict) or type(sizing.get("pool_tokens")) is not int or sizing["pool_tokens"] != pool_tokens:
        raise SelectionError(
            f"deployment needs ASR sizing for SIDECAR_ASR_POOL_TOKENS={pool_tokens}"
        )
    native = sizing.get("native_ledger_bytes")
    if type(native) is not int or native <= 0:
        raise SelectionError("invalid deployment ASR native_ledger_bytes")
    return native


def _validate_spark_price(entry: object, expected_native: int, label: str) -> dict[str, int]:
    if not isinstance(entry, dict):
        raise SelectionError(f"invalid deployment TTS spark pricing entry {label}")
    required_keys = (
        "native_ledger_bytes",
        "page_table_bytes",
        "blas_thread_bytes",
        "blas_init_bytes",
        "runtime_overhead_bytes",
        "rpc_buffer_bytes",
        "process_resident_bytes",
        "total_bytes",
    )
    parsed: dict[str, int] = {}
    for key in required_keys:
        val = entry.get(key)
        if type(val) is not int or val < 0:
            raise SelectionError(f"invalid deployment TTS spark.{label}.{key}")
        parsed[key] = val
    if parsed["native_ledger_bytes"] != expected_native:
        raise SelectionError(
            f"deployment TTS spark.{label}.native_ledger_bytes ({parsed['native_ledger_bytes']}) "
            f"!= tts_sizing.native_ledger_bytes ({expected_native})"
        )
    expected_total = (
        parsed["native_ledger_bytes"]
        + parsed["page_table_bytes"]
        + parsed["blas_thread_bytes"]
        + parsed["blas_init_bytes"]
        + parsed["runtime_overhead_bytes"]
        + parsed["rpc_buffer_bytes"]
        + parsed["process_resident_bytes"]
    )
    if parsed["total_bytes"] != expected_total:
        raise SelectionError(
            f"deployment TTS spark.{label}.total_bytes ({parsed['total_bytes']}) != component sum ({expected_total})"
        )
    parsed["blas_bytes"] = parsed["blas_thread_bytes"] + parsed["blas_init_bytes"]
    parsed["post_context_bytes"] = parsed["total_bytes"] - parsed["process_resident_bytes"]
    return parsed


def planned_tts_sidecar_sizing(deployment: dict) -> dict:
    """Read single-source Rust planner `tts_sizing` from `cuteafd plan --deployment --sidecar-tts`."""
    sizing = deployment.get("tts_sizing")
    if not isinstance(sizing, dict):
        raise SelectionError(
            "deployment needs TTS sizing (pass --sidecar-tts to cuteafd plan --deployment)"
        )
    native = sizing.get("native_ledger_bytes")
    if type(native) is not int or native <= 0:
        raise SelectionError("invalid deployment TTS native_ledger_bytes")
    raw_owners = sizing.get("owner_bytes")
    if not isinstance(raw_owners, dict):
        raise SelectionError("invalid deployment TTS owner_bytes")
    owner_bytes: dict[str, int] = {}
    for key in ("weights", "kv", "workspace", "graphs"):
        val = raw_owners.get(key)
        if type(val) is not int or val < 0:
            raise SelectionError(f"invalid deployment TTS owner_bytes.{key}")
        owner_bytes[key] = val
    if sum(owner_bytes.values()) != native:
        raise SelectionError(
            f"deployment TTS owner_bytes sum ({sum(owner_bytes.values())}) != native_ledger_bytes ({native})"
        )
    raw_spark = sizing.get("spark")
    if not isinstance(raw_spark, dict):
        raise SelectionError("invalid deployment TTS spark pricing table")
    spark = {
        variant: _validate_spark_price(raw_spark.get(variant), native, variant)
        for variant in (
            "solo_existing_worker",
            "shared_blas_existing_worker",
            "sidecar_only_new_worker",
        )
    }
    return {
        "native_ledger_bytes": native,
        "owner_bytes": owner_bytes,
        "spark": spark,
    }


def price_spark_tts_from_sizing(
    tts_sizing: dict,
    *,
    has_existing_worker: bool,
    has_blas: bool,
    has_lt: bool,
) -> dict[str, int]:
    spark = tts_sizing["spark"]
    if not has_existing_worker:
        return spark["sidecar_only_new_worker"]
    if has_lt:
        return spark["shared_blas_existing_worker"]
    if has_blas:
        # Primary media only reserved GEMM. Keep the first audio Lt plan.
        price = spark["shared_blas_existing_worker"].copy()
        for key in ("runtime_overhead_bytes", "post_context_bytes", "total_bytes"):
            price[key] += SM121_CUBLASLT_INIT_BYTES
        return price
    return spark["solo_existing_worker"]


def planned_lfm3_sidecar_bytes(
    deployment: dict, rank: int, ranks: int, pool_tokens: int, max_sequences: int, prefill_rows: int, dflash2: bool,
) -> int:
    """Charge the retained owners for this logical rank's TP1 sidecar."""
    sizes = deployment.get("lfm3_sizing")
    if not isinstance(sizes, list) or len(sizes) != ranks or not isinstance(sizes[rank], dict):
        raise SelectionError("deployment needs LFM3 sizing per coordinator GPU (pass --sidecar-lfm3-snapshot to cuteafd plan --deployment)")
    sizing = sizes[rank]
    if (sizing.get("pool_tokens") != pool_tokens or sizing.get("max_sequences") != max_sequences
            or sizing.get("prefill_rows") != prefill_rows or sizing.get("dflash2") is not dflash2):
        raise SelectionError("deployment LFM3 sizing does not match sidecar pool, concurrency, prefill or drafter")
    total = 0
    for key in ("weights_bytes", "kv_bytes", "workspace_bytes", "graphs_bytes", "blas_handle_bytes", "blas_init_bytes"):
        value = sizing.get(key)
        required = key in ("weights_bytes", "kv_bytes", "workspace_bytes") or (dflash2 and key == "blas_handle_bytes")
        if type(value) is not int or value < 0 or (required and value == 0) or (not dflash2 and key.startswith("blas_") and value):
            raise SelectionError(f"invalid deployment LFM3 {key}")
        total += value
    return total


def estimate_lfm3_sidecar_bytes(
    pool_tokens: int,
    max_concurrent: int,
    *,
    decode_graphs: bool = True,
) -> int:
    if pool_tokens < 64 or pool_tokens % 64 != 0:
        raise SelectionError(
            f"SIDECAR_LFM3_POOL_TOKENS must be a positive multiple of 64 (got {pool_tokens})"
        )
    if not 1 <= max_concurrent <= 64:
        raise SelectionError(
            f"SIDECAR_LFM3_MAX_CONCURRENT must be in 1..64 (got {max_concurrent})"
        )
    pages = pool_tokens // 64
    kv_bytes = math.ceil((pages * LFM3_SIDECAR_FP8_PAGE_BYTES) / (2 * MIB)) * (2 * MIB)
    work_bytes = LFM3_SIDECAR_BASE_WORK_BYTES + max_concurrent * LFM3_SIDECAR_PER_SEQ_BYTES
    graphs_bytes = LFM3_SIDECAR_TP1_GRAPHS_BYTES if decode_graphs else 0
    return LFM3_SIDECAR_WEIGHTS_BYTES + kv_bytes + work_bytes + graphs_bytes


class SelectionError(ValueError):
    pass


SELECTOR = re.compile(
    r"(?P<index>[0-9]+)"
    r"|(?P<uuid>GPU-[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12})"
    r"|(?P<pci>[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    pci: str
    total_mib: int
    free_mib: int
    reclaim_mib: int = 0

    @property
    def effective_free_mib(self) -> int:
        return min(self.total_mib, self.free_mib + self.reclaim_mib)


def context_setting(value: str) -> str:
    if value == "auto" or (re.fullmatch(r"[1-9][0-9]{0,6}", value) and int(value) <= 1048576):
        return value
    raise argparse.ArgumentTypeError("context must be auto or a positive integer in 1..1048576")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvidia-smi", default="nvidia-smi")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve_parser = commands.add_parser("resolve", help="print INDEX UUID PCI per selected GPU, primary first")
    resolve_parser.add_argument("--selectors", default="", help="COORDINATOR_GPUS")
    resolve_parser.add_argument("--count", choices=("auto", "1", "2"), default="auto",
                                help="GPUs the launch asks for; an explicit list must name that many")
    resolve_parser.add_argument("--total-capacity", action="store_true",
                                help="query total GPU memory only; do not read live free memory")
    select = commands.add_parser("select", help="DeepSeek V4.1's one- or two-RTX selection, as JSON")
    select.add_argument("--selectors", default="", help="COORDINATOR_GPUS")
    select.add_argument("--mode", choices=("auto", "1", "2"), required=True)
    select.add_argument("--concurrency", type=int, required=True)
    select.add_argument("--max-context-tokens", type=context_setting, required=True, help="auto or a positive context pin")
    select.add_argument("--retained-turns", type=int, required=True)
    select.add_argument("--kv-pool-size", default="")
    select.add_argument("--gpu-memory-cap", default="", help="GPU_MEMORY_CAP: per-GPU total ceiling (a size)")
    select.add_argument("--compact-spark", "--compact-spark-tp2", dest="compact_spark",
                        action="store_true",
                        help="single-RTX compact Spark EXL3 layout (TP2 or TP3): "
                             "the ceiling is capped by physical VRAM; "
                             "--compact-spark-tp2 is the historical spelling")
    select.add_argument("--minimum-expert-layers", type=int, choices=range(1, 41), default=20)
    select.add_argument("--expert-format", choices=tuple(DUAL_LAYER_BYTES_BY_FORMAT), default="native")
    select.add_argument("--reclaim-pid", action="append", type=int, default=[])
    select.add_argument("--total-capacity", action="store_true",
                        help="check total GPU capacity only; do not read live free memory")
    admit = commands.add_parser("admit", help="check the selected GPUs against a deployment plan")
    admit.add_argument("--uuids", required=True, help="selected GPU UUIDs, logical order")
    admit.add_argument("--deployment", required=True, help="deployment plan JSON file")
    admit.add_argument("--reclaim-pid", action="append", type=int, default=[])
    admit.add_argument("--total-capacity", action="store_true",
                       help="check total GPU capacity only; do not read live free memory")
    sidecar = commands.add_parser(
        "sidecar-admit",
        help="select a coordinator RTX GPU for an in-process sidecar (lfm3, asr, or tts) and verify primary headroom",
    )
    sidecar.add_argument("--kind", choices=("lfm3", "asr", "tts"), default="lfm3",
                         help="sidecar engine kind: lfm3 (default), asr (Qwen3-ASR), or tts (Qwen3-TTS-0.6B)")
    sidecar.add_argument("--uuids", required=True, help="selected primary coordinator GPU UUIDs, logical order")
    sidecar.add_argument("--deployment", required=True, help="primary deployment plan JSON file")
    sidecar.add_argument("--sidecar-device", default="auto",
                         choices=("auto", "rtx", "spark", "spark-idle"),
                         help="global SIDECAR_DEVICE policy (default: auto)")
    sidecar.add_argument("--gpu", default="auto",
                         help="SIDECAR_*_GPU: auto, rtx, rtx:0, rtx:1, spark, or spark:0..7")
    sidecar.add_argument("--configured-sparks", type=int, default=0,
                         help="number of configured serving Sparks (0..8) available to the launch")
    sidecar.add_argument("--spark-memory-samples", default=None,
                         help="JSON array of live per-rank Spark memory samples ([{\"bytes\": N, ...}, ...])")
    sidecar.add_argument("--pool-tokens", type=int, default=None)
    sidecar.add_argument("--max-concurrent", type=int, default=8)
    sidecar.add_argument("--lfm3-speculator", choices=("off", "dflash2"), default="off")
    sidecar.add_argument("--lfm3-prefill-rows", type=int, default=4096)
    sidecar.add_argument("--no-decode-graphs", action="store_true")
    sidecar.add_argument("--reserved-bytes", action="append", default=[],
                         help="already-admitted co-resident sidecar bytes per logical rank as RANK:BYTES (repeatable)")
    sidecar.add_argument("--reserved-spark-rank", action="append", default=[],
                         help="already-admitted Spark sidecar reservation as RANK:BYTES:HAS_BLAS (repeatable)")
    sidecar.add_argument("--min-primary-kv-bytes", type=int, default=MIN_PRIMARY_KV_HEADROOM_BYTES)
    sidecar.add_argument("--elastic-vmm", action="store_true",
                         help="ELASTIC_VMM=on: require RTX PRO 6000 (1 GPU) and verify lendable KV >= elastic slot")
    sidecar.add_argument("--elastic-vmm-slab-mib", type=int, default=16)
    sidecar.add_argument("--sidecar-prefix-floor", type=float, default=0.25)
    sidecar.add_argument("--elastic-dummy-reserved", action="store_true",
                         help="per-device elastic dummy-zero slab is already counted by an earlier elastic sidecar")
    sidecar.add_argument("--reclaim-pid", action="append", type=int, default=[])
    sidecar.add_argument("--total-capacity", action="store_true",
                         help="check total GPU capacity only; do not read live free memory")
    return parser.parse_args()


def run(command: list[str]) -> str:
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "").strip()
        raise SelectionError(f"GPU query failed: {' '.join(command)}{': ' + detail if detail else ''}") from error


def inventory(tool: str, reclaim_pids: set[int], *, total_capacity: bool = False) -> list[Gpu]:
    query = "index,uuid,pci.bus_id,memory.total" if total_capacity else "index,uuid,pci.bus_id,memory.total,memory.free"
    raw = run([tool, f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    reclaim: dict[str, int] = {}
    if reclaim_pids and not total_capacity:
        apps = run([tool, "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
        for line in apps.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 3 or not fields[1].isdigit() or not fields[2].isdigit():
                continue
            if int(fields[1]) in reclaim_pids:
                reclaim[fields[0]] = reclaim.get(fields[0], 0) + int(fields[2])
    result = []
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if total_capacity and len(fields) in (4, 5):
            index, uuid, pci, total = fields[:4]
            free = total
        elif not total_capacity and len(fields) == 5:
            index, uuid, pci, total, free = fields
        else:
            raise SelectionError(f"invalid nvidia-smi GPU row: {line}")
        if not (index.isdigit() and total.isdigit() and free.isdigit()):
            raise SelectionError(f"non-numeric nvidia-smi GPU row: {line}")
        result.append(Gpu(int(index), uuid, pci, int(total), int(free), reclaim.get(uuid, 0)))
    if not result:
        raise SelectionError("nvidia-smi reported no GPUs")
    return result


def describe(gpus: list[Gpu]) -> str:
    return "; ".join(f"GPU {gpu.index} {gpu.uuid} {gpu.pci}: {gpu.effective_free_mib}/{gpu.total_mib} MiB "
                     "effective-free/total" for gpu in gpus)


def pci_key(value: str) -> tuple[int, str]:
    domain, rest = value.split(":", 1)
    return int(domain, 16), rest.lower()


def resolve(gpus: list[Gpu], selectors: str, count: str) -> tuple[list[Gpu], bool]:
    """The ordered GPUs a launch uses and whether COORDINATOR_GPUS named them."""
    text = selectors.strip()
    if not text:
        ordered = sorted(gpus, key=lambda gpu: gpu.index)
        return ordered[:1 if count == "1" else 2], False
    entries = [entry.strip() for entry in text.split(",")]
    if not 1 <= len(entries) <= 2 or not all(entries):
        raise SelectionError(f"COORDINATOR_GPUS must name one or two GPUs, primary first, not {text!r}")
    chosen = []
    for entry in entries:
        match = SELECTOR.fullmatch(entry)
        if match is None:
            raise SelectionError(f"COORDINATOR_GPUS entry {entry!r} is not a host GPU index, PCI bus id or GPU UUID")
        if match["index"] is not None:
            found = [gpu for gpu in gpus if gpu.index == int(entry)]
        elif match["uuid"] is not None:
            found = [gpu for gpu in gpus if gpu.uuid.lower() == entry.lower()]
        else:
            found = [gpu for gpu in gpus if pci_key(gpu.pci) == pci_key(entry)]
        if not found:
            raise SelectionError(f"COORDINATOR_GPUS={text} names GPU {entry}, but nvidia-smi reports no such "
                                 f"physical GPU on this host ({describe(gpus)})")
        chosen.append(found[0])
    if len(chosen) == 2 and chosen[0].uuid == chosen[1].uuid:
        raise SelectionError(f"COORDINATOR_GPUS={text} names GPU {chosen[0].index} twice; "
                             "the two coordinator GPUs must differ")
    if count != "auto" and len(chosen) != int(count):
        raise SelectionError(f"COORDINATOR_GPUS={text} names {len(chosen)} GPU(s), but RTX_GPUS/COORDINATOR_SPLIT "
                             f"ask for {count}; name exactly the GPUs to use")
    return chosen, True


def p2p_read_pairs(tool: str) -> set[tuple[int, int]]:
    raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", run([tool, "topo", "-p2p", "r"]))
    lines = [line.split() for line in raw.splitlines() if line.strip()]
    header = next((line for line in lines if len(line) >= 2 and all(re.fullmatch(r"GPU\d+", item) for item in line)), None)
    if header is None:
        raise SelectionError("cannot parse nvidia-smi peer-access matrix")
    pairs: set[tuple[int, int]] = set()
    for row in lines:
        if not row or not re.fullmatch(r"GPU\d+", row[0]) or len(row) < len(header) + 1:
            continue
        source = int(row[0][3:])
        for target_name, status in zip(header, row[1:]):
            if status == "OK":
                pairs.add((source, int(target_name[3:])))
    return pairs


def parse_bytes(value: str) -> int:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?", value)
    if not match:
        raise SelectionError(f"invalid KV pool size: {value}")
    scale = {None: 1, "B": 1, "MB": 10**6, "GB": 10**9, "MiB": MIB, "GiB": GIB}[match.group(2)]
    try:
        result = int(Decimal(match.group(1)) * scale)
    except InvalidOperation as error:
        raise SelectionError(f"invalid KV pool size: {value}") from error
    if result <= 0:
        raise SelectionError(f"memory size rounds to zero bytes: {value}")
    return result


def cap_bytes(value: str, total_mib: int) -> int:
    """GPU_MEMORY_CAP: a size (no percentages), bounded by the device total."""
    return min(parse_bytes(value), total_mib * MIB)


def desired_groups(args: argparse.Namespace) -> int:
    minimum = 2 * args.concurrency + 2 * args.retained_turns
    if args.kv_pool_size:
        groups = parse_bytes(args.kv_pool_size) // GROUP_BYTES
        if groups < minimum:
            raise SelectionError(
                f"explicit KV pool provides {groups} groups but minimum admission needs {minimum}"
            )
        return groups
    if args.gpu_memory_cap:
        return minimum
    if args.max_context_tokens == "auto":
        return minimum
    context = int(args.max_context_tokens)
    groups = math.ceil(context / 512) * args.concurrency
    return max(min(groups, DEFAULT_POOL_TOKENS // 512) + args.concurrency + 2 * args.retained_turns,
               math.ceil(context / 512) + minimum)


def required_mib(role: int, groups: int, minimum_expert_layers: int = 20,
                 expert_format: str = "native") -> int:
    layer_bytes = DUAL_LAYER_BYTES_BY_FORMAT[expert_format]
    required = (DUAL_FIXED_EX_EXPERTS[role] + DUAL_GROUP_BYTES[role] * groups
                + minimum_expert_layers * layer_bytes)
    return math.ceil(required / MIB)


def fits(gpu: Gpu, role: int, groups: int, cap: str, minimum_expert_layers: int = 20,
         expert_format: str = "native") -> bool:
    required = required_mib(role, groups, minimum_expert_layers, expert_format)
    if gpu.total_mib < required or gpu.effective_free_mib < required:
        return False
    return not cap or cap_bytes(cap, gpu.total_mib) >= required * MIB


def peer_pairs(tool: str, gpus: list[Gpu], required: bool) -> set[tuple[int, int]]:
    if len(gpus) < 2:
        return set()
    try:
        return p2p_read_pairs(tool)
    except SelectionError:
        if required:
            raise
        return set()


def bidirectional(peers: set[tuple[int, int]], first: Gpu, second: Gpu) -> bool:
    return (first.index, second.index) in peers and (second.index, first.index) in peers


def select(args: argparse.Namespace) -> dict:
    gpus = inventory(args.nvidia_smi, set(args.reclaim_pid), total_capacity=args.total_capacity)
    chosen, explicit = resolve(gpus, args.selectors, args.mode)
    primary = chosen[0]
    mode = str(len(chosen)) if explicit else args.mode
    if args.compact_spark:
        if mode != "1" or not args.gpu_memory_cap:
            raise SelectionError("compact Spark requires mode 1 and a memory ceiling")
        if parse_bytes(args.gpu_memory_cap) > 32 * GIB:
            raise SelectionError("compact Spark memory ceiling exceeds 32GiB")
    decision = "explicit" if explicit else "forced"
    if mode == "1":
        if args.kv_pool_size:
            parse_bytes(args.kv_pool_size)
        if args.gpu_memory_cap:
            # The cap is bounded by the physical total; a nominal 32GiB board
            # can report slightly less usable VRAM.
            cap_bytes(args.gpu_memory_cap, primary.total_mib)
        return {"count": 1, "groups": None, "required_mib": None,
                "gpus": [primary.__dict__ | {"effective_free_mib": primary.effective_free_mib}],
                "decision": decision}
    groups = desired_groups(args)
    requirements = [required_mib(role, groups, args.minimum_expert_layers, args.expert_format)
                    for role in (0, 1)]
    if explicit:
        # The named pair is the pair: check it, never substitute another card.
        second = chosen[1]
        if not bidirectional(peer_pairs(args.nvidia_smi, gpus, True), primary, second):
            raise SelectionError(f"COORDINATOR_GPUS={args.selectors}: GPUs {primary.index} and {second.index} "
                                 "lack bidirectional peer reads")
        unfit = [f"GPU {gpu.index} ({gpu.uuid}) as logical GPU {role} needs {requirements[role]} MiB, "
                 f"has {gpu.effective_free_mib}/{gpu.total_mib} MiB effective-free/total"
                 for role, gpu in enumerate((primary, second))
                 if not fits(gpu, role, groups, args.gpu_memory_cap, args.minimum_expert_layers,
                             args.expert_format)]
        if unfit:
            raise SelectionError(f"COORDINATOR_GPUS={args.selectors} cannot serve two-RTX V4.1: " + "; ".join(unfit))
        selected = [primary, second]
    else:
        peers = peer_pairs(args.nvidia_smi, gpus, args.mode == "2")
        candidates = sorted(
            (
                gpu for gpu in gpus
                if gpu.uuid != primary.uuid
                and bidirectional(peers, primary, gpu)
                and fits(gpu, 1, groups, args.gpu_memory_cap, args.minimum_expert_layers,
                         args.expert_format)
            ),
            key=lambda gpu: (gpu.effective_free_mib, gpu.total_mib, -gpu.index),
            reverse=True,
        )
        dual = fits(primary, 0, groups, args.gpu_memory_cap, args.minimum_expert_layers,
                    args.expert_format) and bool(candidates)
        if args.mode == "2" and not dual:
            raise SelectionError(
                f"forced two-RTX mode is infeasible; logical GPUs need {requirements[0]}/{requirements[1]} MiB; "
                + describe(gpus)
            )
        count = 2 if args.mode == "2" or (args.mode == "auto" and dual) else 1
        selected = [primary] + ([candidates[0]] if count == 2 else [])
        if args.mode == "auto":
            decision = "automatic-dual" if count == 2 else "automatic-single"
    return {
        "count": len(selected),
        "groups": groups if len(selected) == 2 else None,
        "required_mib": requirements if len(selected) == 2 else None,
        "gpus": [gpu.__dict__ | {"effective_free_mib": gpu.effective_free_mib} for gpu in selected],
        "decision": decision,
    }


def admit(args: argparse.Namespace) -> None:
    """Each selected GPU holds the plan's fixed owners for its logical device.

    The KV pool sizes itself into what remains, and with Spark expert ranks so do the
    RTX-onboarded expert layers; everything else must fit the GPU's free memory
    now. A GPU another job occupies fails here, before any container starts."""
    gpus = inventory(args.nvidia_smi, set(args.reclaim_pid), total_capacity=args.total_capacity)
    selected = []
    for uuid in (uuid for uuid in args.uuids.split(",") if uuid):
        found = [gpu for gpu in gpus if gpu.uuid == uuid]
        if not found:
            raise SelectionError(f"selected coordinator GPU {uuid} disappeared from nvidia-smi")
        selected.append(found[0])
    try:
        with open(args.deployment) as stream:
            deployment = json.load(stream)
        flexible = {"kv"} | ({"experts"} if deployment["spark_expert_world"] else set())
        devices = sorted((device for device in deployment["memory_layout"]["devices"] if device["kind"] == "rtx"),
                         key=lambda device: device["index"])
        required = [sum(item["bytes"] for item in device["items"] if item["category"] not in flexible)
                    for device in devices]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SelectionError(f"the deployment plan names no coordinator memory layout: {error}") from error
    if len(required) != len(selected):
        raise SelectionError(f"the deployment plans {len(required)} coordinator GPU(s) for {len(selected)} selected")
    unfit = [f"GPU {gpu.index} ({gpu.uuid}) as logical GPU {logical} needs {math.ceil(need / MIB)} MiB "
             f"for its fixed owners, has {gpu.effective_free_mib}/{gpu.total_mib} MiB effective-free/total"
             for logical, (gpu, need) in enumerate(zip(selected, required))
             if gpu.effective_free_mib * MIB < need]
    if unfit:
        raise SelectionError("coordinator GPU cannot hold this deployment: " + "; ".join(unfit)
                             + "; free it or name other GPUs with COORDINATOR_GPUS")


def gpu_names(tool: str) -> dict[str, str]:
    raw = run([tool, "--query-gpu=uuid,name", "--format=csv,noheader"])
    names: dict[str, str] = {}
    for line in raw.splitlines():
        if "," not in line:
            continue
        uuid, name = line.split(",", 1)
        names[uuid.strip()] = name.strip()
    return names


def sidecar_admit(args: argparse.Namespace) -> dict:
    """Resolve Spark-first or coordinator RTX placement for an opt-in sidecar
    (LFM3, Qwen3-ASR, or Qwen3-TTS) following the locked deterministic rules
    (`plan/sidecar.rs` / RFC §3.2)."""
    kind = getattr(args, "kind", "lfm3")
    device_policy = (getattr(args, "sidecar_device", "auto") or "auto").strip()
    if device_policy not in ("auto", "rtx", "spark", "spark-idle"):
        raise SelectionError(
            f"SIDECAR_DEVICE={device_policy} is invalid; expected auto, rtx, spark, or spark-idle"
        )
    if kind == "asr":
        gpu_key = "SIDECAR_ASR_GPU"
        label = "Qwen3-ASR"
        remediation = "reduce SIDECAR_ASR_POOL_TOKENS or disable SIDECAR_ASR"
        pool_tokens = 8_192 if args.pool_tokens is None else args.pool_tokens
    elif kind == "tts":
        gpu_key = "SIDECAR_TTS_GPU"
        label = "Qwen3-TTS"
        remediation = "disable SIDECAR_TTS or move to a GPU with more headroom"
    else:
        gpu_key = "SIDECAR_LFM3_GPU"
        label = "LFM3"
        remediation = "reduce SIDECAR_LFM3_POOL_TOKENS or disable SIDECAR_LFM3"
        pool_tokens = 131_072 if args.pool_tokens is None else args.pool_tokens
        if args.lfm3_speculator == "dflash2":
            if args.elastic_vmm:
                raise SelectionError("SIDECAR_LFM3_SPECULATOR=dflash2 requires ELASTIC_VMM=off")
            remediation = "set SIDECAR_LFM3_SPECULATOR=off, " + remediation

    spark_capable = kind in ("asr", "tts")
    placement = (args.gpu or "auto").strip()
    pinned_spark_rank: int | None = None
    pinned_rtx_rank: int | None = None
    if placement == "auto":
        effective = device_policy if spark_capable else ("rtx" if device_policy == "auto" else device_policy)
    elif placement == "rtx":
        effective = "rtx"
    elif re.fullmatch(r"rtx:[01]", placement):
        effective = "rtx-pin"
        pinned_rtx_rank = int(placement.split(":", 1)[1])
    elif placement == "spark":
        effective = "spark"
    elif re.fullmatch(r"spark:[0-7]", placement):
        effective = "spark-pin"
        pinned_spark_rank = int(placement.split(":", 1)[1])
    else:
        if spark_capable:
            raise SelectionError(
                f"{gpu_key}={placement} is invalid; expected auto, rtx, rtx:0, rtx:1, spark, or spark:0..7"
            )
        raise SelectionError(
            f"{gpu_key}={placement} is invalid; expected auto, rtx, rtx:0 or rtx:1"
        )

    if kind == "lfm3" and effective in ("spark", "spark-idle", "spark-pin"):
        raise SelectionError(
            f"{gpu_key}={placement} (SIDECAR_DEVICE={device_policy}) is unsupported: "
            "LFM3 has no SM121 Spark kernels yet (Phase B / PR 2c); use auto, rtx, rtx:0 or rtx:1"
        )

    try:
        with open(args.deployment) as stream:
            deployment = json.load(stream)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SelectionError(f"the primary deployment plan names no coordinator memory layout: {error}") from error

    tts_sizing: dict | None = None
    if kind == "asr":
        sidecar_bytes = planned_asr_sidecar_bytes(deployment, pool_tokens)
    elif kind == "tts":
        tts_sizing = planned_tts_sidecar_sizing(deployment)
        sidecar_bytes = tts_sizing["native_ledger_bytes"]

    # --- Spark placement attempt for SM121-capable sidecars (Qwen3-ASR, Qwen3-TTS) ---
    if spark_capable and effective in ("auto", "spark", "spark-idle", "spark-pin"):
        spark_roles_list = deployment.get("spark_roles") or []
        role_by_rank = {int(r["rank"]): r for r in spark_roles_list if "rank" in r}
        spark_devices = {
            int(d["index"]): d
            for d in (deployment.get("memory_layout", {}).get("devices") or [])
            if d.get("kind") == "spark" and "index" in d
        }
        reserved_spark_by_rank: dict[int, tuple[int, int, bool]] = {}
        for entry in getattr(args, "reserved_spark_rank", []) or []:
            match = re.fullmatch(r"([0-7]):([0-9]+):([01])", entry.strip())
            if not match:
                raise SelectionError(
                    f"invalid --reserved-spark-rank entry {entry!r} (expected RANK:BYTES:HAS_BLAS)"
                )
            r_idx, r_bytes, r_blas = int(match.group(1)), int(match.group(2)), match.group(3) == "1"
            prev_bytes, prev_cnt, prev_blas = reserved_spark_by_rank.get(r_idx, (0, 0, False))
            reserved_spark_by_rank[r_idx] = (prev_bytes + r_bytes, prev_cnt + 1, prev_blas or r_blas)
        live_spark_free_by_rank: dict[int, int] = {}
        raw_spark_samples = getattr(args, "spark_memory_samples", None)
        has_live_spark_samples = (raw_spark_samples is not None) and (not args.total_capacity)
        if has_live_spark_samples:
            stripped_samples = raw_spark_samples.strip()
            if not stripped_samples:
                raise SelectionError("--spark-memory-samples must be a JSON array, not empty")
            try:
                parsed_samples = json.loads(stripped_samples)
            except ValueError as error:
                raise SelectionError(f"invalid --spark-memory-samples JSON: {error}") from error
            if not isinstance(parsed_samples, list):
                raise SelectionError("--spark-memory-samples must be a JSON array")
            for idx, entry in enumerate(parsed_samples):
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("bytes"), (int, float))
                    and not isinstance(entry.get("bytes"), bool)
                ):
                    live_spark_free_by_rank[idx] = max(0, int(entry["bytes"]))
                elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
                    live_spark_free_by_rank[idx] = max(0, int(entry))
                else:
                    raise SelectionError(f"invalid --spark-memory-samples entry at rank {idx}: {entry!r}")
        configured_sparks = max(
            int(getattr(args, "configured_sparks", 0) or 0),
            int(deployment.get("spark_ranks") or 0),
            int(deployment.get("spark_expert_world") or 0),
            (max(role_by_rank) + 1) if role_by_rank else 0,
            (max(spark_devices) + 1) if spark_devices else 0,
        )
        spark_candidates = []
        for rank in range(configured_sparks):
            role = role_by_rank.get(rank, {})
            has_experts = bool(role.get("experts")) or (
                not role_by_rank and rank < int(deployment.get("spark_expert_world") or 0)
            )
            has_engram = bool(role.get("engram"))
            has_media = bool(role.get("encoder")) or bool(role.get("audio_encoder"))
            has_drafter = bool(role.get("drafter"))
            res_bytes, res_cnt, res_blas = reserved_spark_by_rank.get(rank, (0, 0, False))
            sidecar_count = len(role.get("sidecars") or []) + res_cnt
            is_idle = (not has_experts) and (not has_engram)
            has_worker = has_experts or has_engram or has_media or has_drafter or (sidecar_count > 0)
            # run-family.sh sets the reservation bit only for ASR and TTS.
            has_lt = res_blas or any(
                sidecar.get("kind") in ("asr", "tts") for sidecar in role.get("sidecars") or []
            )
            has_blas = has_media or has_lt
            dev = spark_devices.get(rank)
            if dev is not None:
                budget = int(dev.get("worker_budget_bytes") or dev.get("capacity_bytes") or DEFAULT_IDLE_SPARK_FREE_BYTES)
                used = sum(int(item.get("bytes") or 0) for item in (dev.get("items") or []))
                free_bytes = max(0, budget - used)
            elif rank in live_spark_free_by_rank:
                free_bytes = live_spark_free_by_rank[rank]
            elif has_live_spark_samples:
                raise SelectionError(
                    f"--spark-memory-samples provided {len(live_spark_free_by_rank)} rank(s), "
                    f"missing live headroom sample for Spark rank {rank}"
                )
            else:
                free_bytes = DEFAULT_IDLE_SPARK_FREE_BYTES
            free_bytes = max(0, free_bytes - res_bytes)
            spark_candidates.append({
                "rank": rank,
                "is_idle": is_idle,
                "has_worker": has_worker,
                "has_media": has_media,
                "has_drafter": has_drafter,
                "has_blas": has_blas,
                "has_lt": has_lt,
                "sidecar_count": sidecar_count,
                "free_bytes": free_bytes,
            })

        idle_only = effective in ("auto", "spark-idle")
        if effective == "spark-pin":
            assert pinned_spark_rank is not None
            matching = [c for c in spark_candidates if c["rank"] == pinned_spark_rank]
            if not matching:
                raise SelectionError(
                    f"{gpu_key}=spark:{pinned_spark_rank} requested rank {pinned_spark_rank}, "
                    f"but only {configured_sparks} Spark rank(s) are configured"
                )
            eligible = matching
        else:
            eligible = [c for c in spark_candidates if (not idle_only) or c["is_idle"]]
            # RFC §3.2 fixed deterministic rank order (`remaining_free` is NEVER a sort key!):
            eligible.sort(
                key=lambda c: (
                    not c["is_idle"],
                    c["sidecar_count"],
                    c["has_media"] or c["has_drafter"],
                    c["rank"],
                )
            )

        chosen_spark = None
        chosen_price = None
        spark_shortfalls = []
        for cand in eligible:
            if kind == "tts":
                assert tts_sizing is not None
                price = price_spark_tts_from_sizing(
                    tts_sizing,
                    has_existing_worker=cand["has_worker"],
                    has_blas=cand["has_blas"],
                    has_lt=cand["has_lt"],
                )
            else:
                price = price_spark_asr_bytes(
                    sidecar_bytes,
                    has_existing_worker=cand["has_worker"],
                    has_blas=cand["has_blas"],
                    has_lt=cand["has_lt"],
                )
            if cand["free_bytes"] >= price["total_bytes"]:
                chosen_spark = cand
                chosen_price = price
                break
            shortfall = price["total_bytes"] - cand["free_bytes"]
            spark_shortfalls.append(
                f"spark{cand['rank']} (free {cand['free_bytes'] // MIB} MiB, "
                f"need {math.ceil(price['total_bytes'] / MIB)} MiB, shortfall {math.ceil(shortfall / MIB)} MiB)"
            )

        if chosen_spark is not None and chosen_price is not None:
            rank = chosen_spark["rank"]
            sidecar_only = chosen_spark["is_idle"]
            # Truly dedicated means zero primary experts/engram/media/drafter on this rank
            # (co-hosted sidecars on an idle Spark are STILL dedicated `--sidecar-only`!).
            # An encoder-only or drafter-only rank still runs `expertd-native --sidecar-only`
            # (worker mode: `sidecar_only=True`), while fault isolation stays non-dedicated
            # (`truly_dedicated=False`) because the rank also serves primary media/drafter work.
            truly_dedicated = (
                sidecar_only
                and (not chosen_spark["has_media"])
                and (not chosen_spark["has_drafter"])
            )
            reason = (
                f"explicit pin spark:{rank}"
                if effective == "spark-pin"
                else (
                    f"idle Spark spark{rank} (--sidecar-only, 0 primary expert interference)"
                    if truly_dedicated
                    else (
                        f"encoder/drafter Spark spark{rank} (--sidecar-only, non-dedicated fault isolation)"
                        if sidecar_only
                        else f"shared expert Spark spark{rank} (explicit SIDECAR_DEVICE=spark / override)"
                    )
                )
            )
            return {
                "kind": kind,
                "placement": "spark",
                "spark_rank": rank,
                "idle_spark": chosen_spark["is_idle"],
                "sidecar_only": sidecar_only,
                "truly_dedicated": truly_dedicated,
                "native_ledger_bytes": chosen_price["native_ledger_bytes"],
                "page_table_bytes": chosen_price["page_table_bytes"],
                "blas_bytes": chosen_price["blas_bytes"],
                "rpc_buffer_bytes": chosen_price["rpc_buffer_bytes"],
                "process_resident_bytes": chosen_price["process_resident_bytes"],
                "deduction_bytes": chosen_price["post_context_bytes"],
                "estimated_bytes": chosen_price["total_bytes"],
                **({"owner_bytes": tts_sizing["owner_bytes"]} if kind == "tts" and tts_sizing is not None else {}),
                "primary_kv_delta_bytes": 0,
                "reason": reason,
            }

        if effective != "auto":
            detail = "; ".join(spark_shortfalls) if spark_shortfalls else (
                "no idle/non-expert Spark ranks configured"
                if idle_only
                else "no Spark ranks configured"
            )
            raise SelectionError(
                f"{label} cannot be placed on Spark ({gpu_key}={placement}, SIDECAR_DEVICE={device_policy}): {detail}"
            )
        # `auto` with no eligible idle Spark falls back cleanly to coordinator RTX below!

    reserved_by_rank: dict[int, int] = {}
    for entry in getattr(args, "reserved_bytes", []) or []:
        match = re.fullmatch(r"([0-9]+):([0-9]+)", entry.strip())
        if not match:
            raise SelectionError(f"invalid --reserved-bytes entry {entry!r} (expected RANK:BYTES)")
        r_idx, r_bytes = int(match.group(1)), int(match.group(2))
        reserved_by_rank[r_idx] = reserved_by_rank.get(r_idx, 0) + r_bytes

    elastic_vmm = bool(getattr(args, "elastic_vmm", False))
    slab_mib = int(getattr(args, "elastic_vmm_slab_mib", 16))
    prefix_floor = float(getattr(args, "sidecar_prefix_floor", 0.25))
    if elastic_vmm:
        if kind not in ("lfm3", "asr", "tts"):
            raise SelectionError(
                f"ELASTIC_VMM=on is unsupported for sidecar kind={kind}"
            )
        if slab_mib < 16 or slab_mib % 16 != 0:
            raise SelectionError(
                f"ELASTIC_VMM_SLAB_MIB={slab_mib} refused: must be a multiple of 16 MiB (>= 16)"
            )
        if not math.isfinite(prefix_floor) or not (0.05 <= prefix_floor <= 0.80):
            raise SelectionError(
                f"SIDECAR_PREFIX_FLOOR={prefix_floor} refused: must be within 0.05..0.80"
            )
    gpus = inventory(args.nvidia_smi, set(args.reclaim_pid), total_capacity=args.total_capacity)
    selected = []
    for uuid in (uuid for uuid in args.uuids.split(",") if uuid):
        found = [gpu for gpu in gpus if gpu.uuid == uuid]
        if not found:
            raise SelectionError(f"selected coordinator GPU {uuid} disappeared from nvidia-smi")
        selected.append(found[0])
    if not selected:
        raise SelectionError("no coordinator RTX GPUs selected for sidecar admission")
    if elastic_vmm and len(selected) != 1:
        raise SelectionError(
            f"ELASTIC_VMM=on requires a single RTX PRO 6000 GPU (got {len(selected)} GPUs; TP2 PageOwners::Parity is refused)"
        )
    if kind == "asr" and len(selected) > 2:
        raise SelectionError(
            f"SIDECAR_ASR supports single-GPU (1xRTX) and 2-card TP2 (2xRTX) primary launches only "
            f"(selected {len(selected)} coordinator RTX GPUs)"
        )
    if pinned_rtx_rank is not None and pinned_rtx_rank >= len(selected):
        raise SelectionError(
            f"{gpu_key}={placement} requests logical GPU {pinned_rtx_rank}, "
            f"but only {len(selected)} coordinator RTX GPU(s) are selected"
        )
    if elastic_vmm:
        names = gpu_names(args.nvidia_smi)
        for gpu in selected:
            product = names.get(gpu.uuid, "")
            upper = product.upper()
            if "RTX 5090" in upper:
                raise SelectionError(
                    f"ELASTIC_VMM=on is refused on NVIDIA RTX 5090 ({product}); requires discrete RTX PRO 6000"
                )
            if "RTX PRO 6000" not in upper:
                raise SelectionError(
                    f"ELASTIC_VMM=on requires discrete NVIDIA RTX PRO 6000 (got {product or 'unknown GPU'})"
                )

    try:
        flexible = {"kv"} | ({"experts"} if deployment.get("spark_expert_world") else set())
        devices = sorted(
            (device for device in deployment["memory_layout"]["devices"] if device["kind"] == "rtx"),
            key=lambda device: device["index"],
        )
        fixed_per_rank = [
            sum(item["bytes"] for item in device["items"] if item["category"] not in flexible)
            for device in devices
        ]
        kv_per_rank = [
            sum(item["bytes"] for item in device["items"] if item["category"] == "kv")
            for device in devices
        ]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SelectionError(f"the primary deployment plan names no coordinator memory layout: {error}") from error

    if len(fixed_per_rank) != len(selected):
        raise SelectionError(
            f"the primary deployment plans {len(fixed_per_rank)} coordinator GPU(s) for {len(selected)} selected"
        )

    candidate_ranks = [pinned_rtx_rank] if pinned_rtx_rank is not None else list(range(len(selected)))
    min_kv = max(0, int(args.min_primary_kv_bytes))
    evaluated = []
    reasons = []
    if elastic_vmm:
        slab_bytes = slab_mib * MIB
        dummy_bytes = 0 if getattr(args, "elastic_dummy_reserved", False) else slab_bytes
        if kind == "lfm3":
            graphs_bytes = 0 if args.no_decode_graphs else LFM3_SIDECAR_TP1_GRAPHS_BYTES
            static_reserve_bytes = graphs_bytes + dummy_bytes
            raw_elastic_slot = estimate_lfm3_sidecar_bytes(
                pool_tokens,
                args.max_concurrent,
                decode_graphs=False,
            )
        else:
            # Elastic Qwen3-ASR and Qwen3-TTS have zero static CUDA graph reserves and
            # hold 0 B physical VRAM while Cold (only the shared per-device dummy slab once).
            static_reserve_bytes = dummy_bytes
            raw_elastic_slot = sidecar_bytes
        elastic_slot_bytes = math.ceil(raw_elastic_slot / slab_bytes) * slab_bytes
        for logical in candidate_ranks:
            gpu = selected[logical]
            reserved = reserved_by_rank.get(logical, 0)
            fixed = fixed_per_rank[logical] + reserved
            planned_kv = kv_per_rank[logical]
            free_bytes = gpu.effective_free_mib * MIB
            after_fixed = free_bytes - fixed
            after_static = after_fixed - static_reserve_bytes
            available_kv = min(after_static, planned_kv) if planned_kv > 0 else after_static
            slab_aligned_kv = max(0, (available_kv // slab_bytes) * slab_bytes)
            floor_bytes = math.ceil(slab_aligned_kv * prefix_floor)
            max_above_slab0 = max(0, slab_aligned_kv - slab_bytes)
            lendable_kv = min(max(0, slab_aligned_kv - floor_bytes), max_above_slab0)
            if available_kv >= min_kv and lendable_kv >= elastic_slot_bytes:
                evaluated.append((lendable_kv, logical, gpu, after_fixed, available_kv))
            else:
                reasons.append(
                    f"logical GPU {logical} (host GPU {gpu.index}, {gpu.uuid}) has "
                    f"{available_kv // MIB} MiB elastic KV pool ({lendable_kv // MIB} MiB lendable "
                    f"above slab 0 and {int(round(prefix_floor * 100))}% prefix floor), "
                    f"which cannot hold {elastic_slot_bytes // MIB} MiB elastic {label} sidecar slot "
                    f"(slab={slab_mib} MiB, static reserve={math.ceil(static_reserve_bytes / MIB)} MiB)"
                )
        if not evaluated:
            raise SelectionError(
                f"insufficient lendable primary KV for ELASTIC_VMM=on {label} sidecar: "
                + "; ".join(reasons)
                + "; lower SIDECAR_PREFIX_FLOOR or set ELASTIC_VMM=off"
            )
        evaluated.sort(key=lambda item: (-item[0], item[1]))
        lendable_kv, logical, gpu, headroom, available_kv = evaluated[0]
        return {
            "kind": kind,
            "placement": "rtx",
            "logical_device": logical,
            "gpu_index": gpu.index,
            "gpu_uuid": gpu.uuid,
            "elastic_vmm": True,
            "estimated_bytes": static_reserve_bytes,
            "static_reserve_bytes": static_reserve_bytes,
            "native_ledger_bytes": raw_elastic_slot,
            "elastic_slot_bytes": elastic_slot_bytes,
            "lendable_kv_bytes": lendable_kv,
            **({"owner_bytes": tts_sizing["owner_bytes"]} if kind == "tts" and tts_sizing is not None else {}),
            "primary_kv_headroom_bytes": headroom,
            "remaining_primary_kv_bytes": available_kv,
            "primary_kv_delta_bytes": 0,
            "reason": f"coordinator rtx:{logical} (elastic VMM)",
        }

    for logical in candidate_ranks:
        gpu = selected[logical]
        if kind == "lfm3":
            sidecar_bytes = planned_lfm3_sidecar_bytes(
                deployment, logical, len(selected), pool_tokens, args.max_concurrent,
                args.lfm3_prefill_rows, args.lfm3_speculator == "dflash2",
            )
        reserved = reserved_by_rank.get(logical, 0)
        fixed = fixed_per_rank[logical] + reserved
        planned_kv = kv_per_rank[logical]
        free_bytes = gpu.effective_free_mib * MIB
        # Remaining physical free VRAM on this GPU after primary fixed owners
        # and any already-admitted co-resident sidecars.
        after_fixed = free_bytes - fixed
        # Subtract the sidecar from physical post-fixed free memory FIRST so
        # spare VRAM outside a smaller planned KV allocation still hosts the
        # sidecar cleanly, then cap remaining KV capacity at the planned KV.
        after_sidecar = after_fixed - sidecar_bytes
        remaining = min(after_sidecar, planned_kv) if planned_kv > 0 else after_sidecar
        if remaining >= min_kv:
            evaluated.append((reserved > 0, remaining, logical, gpu, after_fixed, sidecar_bytes))
        else:
            reasons.append(
                f"logical GPU {logical} (host GPU {gpu.index}, {gpu.uuid}) has "
                f"{after_fixed // MIB} MiB physical headroom after fixed owners "
                f"(planned primary KV {planned_kv // MIB} MiB), "
                f"leaving {remaining // MIB} MiB after {math.ceil(sidecar_bytes / MIB)} MiB "
                f"in-process {label} sidecar, below the {math.ceil(min_kv / MIB)} MiB primary KV floor"
            )

    if not evaluated:
        raise SelectionError(
            f"insufficient VRAM headroom for in-process {label} sidecar alongside primary model: "
            + "; ".join(reasons)
            + f"; {remediation}"
        )

    # Prefer eligible unreserved ranks (reserved_bytes == 0) first so automatic
    # sidecars separate from pinned/earlier co-resident sidecars even when both
    # ranks retain their full planned KV, then prefer the largest remaining KV
    # headroom (tie-break: lower logical rank).
    evaluated.sort(key=lambda item: (item[0], -item[1], item[2]))
    _has_reserved, remaining, logical, gpu, headroom, sidecar_bytes = evaluated[0]
    return {
        "kind": kind,
        "placement": "rtx",
        "logical_device": logical,
        "gpu_index": gpu.index,
        "gpu_uuid": gpu.uuid,
        "estimated_bytes": sidecar_bytes,
        **({"owner_bytes": tts_sizing["owner_bytes"]} if kind == "tts" and tts_sizing is not None else {}),
        "primary_kv_headroom_bytes": headroom,
        "remaining_primary_kv_bytes": remaining,
        "primary_kv_delta_bytes": max(0, kv_per_rank[logical] - remaining),
        "reason": f"coordinator rtx:{logical}",
    }


def main() -> int:
    args = parse_args()
    try:
        if args.command == "resolve":
            chosen, _ = resolve(inventory(args.nvidia_smi, set(), total_capacity=args.total_capacity),
                                args.selectors, args.count)
            for gpu in chosen:
                print(gpu.index, gpu.uuid, gpu.pci)
        elif args.command == "select":
            print(json.dumps(select(args)))
        elif args.command == "sidecar-admit":
            print(json.dumps(sidecar_admit(args)))
        else:
            admit(args)
        return 0
    except SelectionError as error:
        print(f"cuteafd release: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
