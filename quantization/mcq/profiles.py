"""Memory profiles: chosen by host, not by family. Every owner is named and admitted once."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

OS_RESERVE_BYTES = 10 << 30
WSL2_TOTAL_HEADROOM_BYTES = 6 << 30
WSL2_AVAILABLE_HEADROOM_BYTES = 4 << 30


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
          device_free=None):
    """Fail closed before allocating. Budgets are passed in: tests never read live host state.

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
    plan = dict(profile=memory_profile.name, mem_available=mem_available, pools=[
        dict(pool=pool, owners=owners, required=sum(owners.values()), available=limit) for pool, owners, limit in checks])
    for row in plan["pools"]:
        if row["required"] > row["available"]:
            raise MemoryError(f"{row['pool']} cannot admit {row['required']} bytes "
                              f"(available {row['available']}): {row['owners']}")
    return plan
