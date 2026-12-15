"""Memory profiles: chosen by host, not by family. Every owner is named and admitted once."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

OS_RESERVE_BYTES = 10 << 30
WSL2_TOTAL_HEADROOM_BYTES = 6 << 30
WSL2_AVAILABLE_HEADROOM_BYTES = 4 << 30
GPU_SHARE = .80                # of the card, for this process; on a GB10 of the unified memory
# Cached blocks go back to the driver above 70% of the cap, and a block of more than 256 MiB is never split: the pieces of
# a large one kept 13 GiB reserved and unusable in #836.
GPU_ALLOCATOR = "garbage_collection_threshold:0.7,max_split_size_mb:256"
_caps = {}                     # device index -> this process's cap in bytes


@dataclass(frozen=True)
class MemoryProfile:
    """``unified``: GB10, host and device are one pool budgeted by MemAvailable.
    ``discrete``: RTX, pinned host buffers plus a device budget with WSL2 headroom."""
    name: str
    host_class: str
    workers: int
    pin: bool


PROFILES = {"gb10": MemoryProfile("unified", "gb10", 1, False),
            "rtx": MemoryProfile("discrete", "rtx", 4, True)}


def profile(host_class):
    if host_class not in PROFILES:
        raise ValueError(f"unknown host class {host_class!r}: expected one of {sorted(PROFILES)}")
    return PROFILES[host_class]


def mem_available():
    line = next(row for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemAvailable:"))
    return int(line.split()[1]) * 1024


def container_remaining(cgroup=Path("/sys/fs/cgroup")):
    """Bytes left under the cgroup limit, counting clean file pages as reclaimable."""
    limit = (cgroup / "memory.max").read_text().strip()
    if limit == "max":
        return None
    stats = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    reclaimable = max(0, int(stats["file"]) - int(stats["file_dirty"]) - int(stats.get("shmem", 0)))
    return int(limit) - int((cgroup / "memory.current").read_text()) + reclaimable


def _card(device):
    """The index of a CUDA device; a bare ``cuda`` is the current one."""
    import torch
    return torch.cuda.current_device() if device.index is None else device.index


def limit_gpu(device, share=GPU_SHARE):
    """Cap this process's allocations at ``share`` of the card and set the allocator; print and return the values
    (None on the host). Past the cap an allocation fails: under WSL it would otherwise spill into shared system memory
    and crawl, and on a GB10, where a container's memory limit does not count CUDA allocations, take the host down."""
    import torch
    if not 0 < share <= 1:
        raise ValueError("the GPU memory share is above 0 and at most 1")
    device = torch.device(device)
    if device.type != "cuda":
        return None
    torch._C._accelerator_setAllocatorSettings(GPU_ALLOCATOR)
    torch.cuda.set_per_process_memory_fraction(float(share), device)
    total = torch.cuda.get_device_properties(device).total_memory
    cap = _caps[_card(device)] = int(total * share)
    print(f"mcq: GPU memory capped at {cap / 2**30:.1f} of {total / 2**30:.1f} GiB ({share:.2f}), allocator {GPU_ALLOCATOR}",
          file=sys.stderr, flush=True)
    return dict(share=float(share), cap_bytes=cap, device_bytes=total, allocator=GPU_ALLOCATOR)


def gpu_cap(device):
    """The cap ``limit_gpu`` set on ``device``, or None (always on the host)."""
    import torch
    device = torch.device(device)
    return _caps.get(_card(device)) if device.type == "cuda" else None


def gpu_headroom(device):
    """Bytes this process can still allocate: what the driver has free, within the cap."""
    import torch
    free, _ = torch.cuda.mem_get_info(device)
    cap = gpu_cap(device)
    return free if cap is None else min(free, cap - torch.cuda.memory_allocated(device))


def gpu_usage(device):
    """This process's GPU memory in one line, beside its cap and what the driver has free."""
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        return "not on a GPU"
    free, total = torch.cuda.mem_get_info(device)
    rows = dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device), cap=gpu_cap(device) or total, free=free, card=total)
    return ", ".join(f"{name} {value / 2**30:.2f}" for name, value in rows.items()) + " GiB"


def device_budget(free, total, reserved, *, wsl2):
    """Device bytes the run may plan for; WSL2 keeps WDDM headroom."""
    base = free + reserved
    if not wsl2:
        return base
    return max(1, min(total - min(WSL2_TOTAL_HEADROOM_BYTES, total // 8),
                      base - min(WSL2_AVAILABLE_HEADROOM_BYTES, base // 10)))


def expert_owners(tokens, width, top_k, *, input_dtype_bytes, frontier_bytes=0, weight_bytes,
                  hessian_bytes, workspace_bytes):
    """Named device owners of one routed layer: the input bank, the output sum and the route sets.

    Route bytes are a conservative peak for the native and candidate sets: ids,
    sort order, row ids, ranks, and sorted plus original coefficients.
    """
    if min(tokens, width, top_k) <= 0 or min(frontier_bytes, weight_bytes, hessian_bytes, workspace_bytes) < 0:
        raise ValueError("invalid expert working set")
    if input_dtype_bytes not in (2, 4):
        raise ValueError("expert input bank must use FP32 or native BF16")
    return dict(input_bank=tokens * width * input_dtype_bytes, output_sum=tokens * width * 4,
                routes=tokens * 2 * top_k * (4 + 8 + 8 + 8 + 4 + 4), frontier=frontier_bytes,
                weights=weight_bytes, hessians=hessian_bytes, workspace=workspace_bytes)


def admit(memory_profile, *, device_owners, host_owners=None, mem_available, container_remaining=None,
          device_free=None, device_cap=None):
    """Fail closed before allocating. Budgets are passed in: tests never read live host state. ``device_cap`` is this
    process's share of the card (``limit_gpu``), which holds on unified memory too.

    Source page cache is reclaimable and is never counted as free by the caller.
    """
    host_owners = dict(host_owners or {})
    available = mem_available - OS_RESERVE_BYTES
    if container_remaining is not None:
        available = min(available, container_remaining)
    if memory_profile.name == "unified":
        checks = [("unified RAM", {**host_owners, **device_owners}, available)]
    else:
        if device_free is None:
            raise ValueError("the discrete profile needs the device budget")
        checks = [("device", dict(device_owners), device_free), ("host RAM", host_owners, available)]
    if device_cap is not None:
        checks.append(("GPU memory share", dict(device_owners), device_cap))
    plan = dict(profile=memory_profile.name, mem_available=mem_available, pools=[
        dict(pool=pool, owners=owners, required=sum(owners.values()), available=limit) for pool, owners, limit in checks])
    for row in plan["pools"]:
        if row["required"] > row["available"]:
            raise MemoryError(f"{row['pool']} cannot admit {row['required']} bytes "
                              f"(available {row['available']}): {row['owners']}")
    return plan
