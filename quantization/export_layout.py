"""Standard HF shard planning with independently reusable V4.1 PLE groups.

Works from tensor descriptors only; never reads payloads or computes hashes.
The caller supplies the final tensor inventory after routed-weight replacement.
"""
import re

import file_layout


def tensor_group(name):
    match = re.fullmatch(r"layers\.(1|14)\.engram\.embed\.(weight|scale)", name)
    if match:
        return "ple-" + match[1]
    if ".engram.embed." in name:
        raise ValueError(f"unexpected PLE tensor: {name}")
    return "model"


def plan_shards(tensors, *, target_bytes=file_layout.MAX_FILE_BYTES):
    """Return file inventories and an HF index, preserving each tensor whole.

    Input maps final tensor names to descriptors containing payload `bytes`.
    Every PLE group must contain its weight and scale. Files follow
    ``file_layout``: routed experts and core are separate stacks of whole-layer
    files up to `target_bytes` (a larger layer gets its own file), and each PLE
    group keeps its own files. Filenames use one global sequence, PLE last.
    """
    if type(target_bytes) is not int or target_bytes < 1 or not tensors:
        raise ValueError("nonempty inventory and positive shard target required")
    groups = {"core": {}, "experts": {}, "ple-1": {}, "ple-14": {}}
    for name, descriptor in sorted(tensors.items()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError("invalid tensor name")
        size = descriptor["bytes"]
        if type(size) is not int or size < 0:
            raise ValueError("invalid tensor payload size")
        group = tensor_group(name)
        if group == "model":
            group = "experts" if file_layout.is_expert(name) else "core"
        groups[group][name] = size
    for layer in (1, 14):
        expected = {f"layers.{layer}.engram.embed.{suffix}" for suffix in ("weight", "scale")}
        if set(groups[f"ple-{layer}"]) != expected:
            raise ValueError(f"incomplete PLE group {layer}")
    all_shards = []
    for sizes in groups.values():
        all_shards.extend(file_layout.pack_stack(sizes, min_bytes=min(target_bytes, file_layout.MIN_FILE_BYTES),
                                                 max_bytes=target_bytes))
    files, weight_map = {}, {}
    for ordinal, members in enumerate(all_shards, 1):
        filename = f"model-{ordinal:05d}-of-{len(all_shards):05d}.safetensors"
        files[filename] = members
        weight_map.update((name, filename) for name in members)
    return dict(files=files, index=dict(
        metadata=dict(total_size=sum(item["bytes"] for item in tensors.values())),
        weight_map=weight_map))
