"""Native Ergo BF16 tensor roles and scale-inclusive direct MC geometry.

Kept from the legacy Ergo pipeline only for ``reply_ref.py --family ergo``; item #588 replaces
it with an MCQ Ergo adapter and deletes the rest.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import math

from kimi_k3.uniform_k2.storage import atomic_json, read_header, sha256_file
from mc_package import CODEBOOK_MULTIPLIERS


SOURCE_REPO = "Amazon-FMR/Ergo-bf16"
SOURCE_REVISION = "f47e685ec4b5095a0880e05cc514a4026859f9ed"
TARGET_REPO = "wrldsuksgo2mars/Ergo-EXL3-K4-MC"
INDEX_SHA256 = "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e"
CONFIG_SHA256 = "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b"
DOWN_GATE = "native-learned-post-expert-rms-v1"
DOWN_SENSITIVITY = "native-down-inverse-rms-per-token-v1"
LAYERS, EXPERTS, HIDDEN = 64, 256, 8192


def packed_specs(module, geometry):
    """EXL3 tensors of one dense packed matrix (moved from the deleted core_export.py)."""
    inputs = geometry['in_features']
    outputs = geometry['stored_out_features']
    bits = geometry['bits']
    if (type(bits) is not int or not 1 <= bits <= 8 or inputs <= 0 or inputs % 128
            or outputs <= 0 or outputs % 128 or not 0 < geometry['out_features'] <= outputs):
        raise ValueError('invalid dense core geometry')
    codebook = geometry.get('codebook', 'mcg')
    if codebook not in CODEBOOK_MULTIPLIERS:
        raise ValueError(f'unknown EXL3 codebook: {codebook}')
    return {module + '.trellis': ('I16', [inputs // 16, outputs // 16, bits * 16]),
            module + '.suh': ('F16', [inputs]), module + '.svh': ('F16', [outputs]),
            module + '.' + codebook: ('I32', [])}


@dataclass(frozen=True)
class TensorRole:
    role: str
    shape: tuple[int, ...]
    dtype: str = "BF16"
    input_major: bool = False

    def packed_bytes(self, bits):
        rows, cols = self.shape[-2:]
        inputs, outputs = (rows, cols) if self.input_major else (cols, rows)
        specs = packed_specs("matrix", dict(in_features=inputs, out_features=outputs,
                             stored_out_features=outputs, bits=bits, codebook="mul1"))
        matrices = math.prod(self.shape[:-2])
        return matrices * sum(math.prod(shape) * {"I16": 2, "F16": 2, "I32": 4}[dtype]
                              for dtype, shape in specs.values())


def tensor_roles():
    native, core, expert = "native", "core", "routed"
    roles = {"tok_embeddings.weight": TensorRole(native, (262144, HIDDEN), "F32"),
             "output.weight": TensorRole(core, (262144, HIDDEN)),
             "norm.weight": TensorRole(native, (HIDDEN,), "F32")}
    for i in range(LAYERS):
        layer = {
            "attention.wqkv.weight": TensorRole(core, (10240, HIDDEN)),
            "attention.wo.weight": TensorRole(core, (HIDDEN, HIDDEN)),
            **{f"attention.{name}_norm.weight": TensorRole(native, (128,), "F32") for name in ("q", "k")},
            **{f"{name}_norm.weight": TensorRole(native, (HIDDEN,), "F32")
               for name in ("attention", "ffn", "post_attention", "post_ffn")},
            **{f"post_{name}_residual.scale": TensorRole(native, (HIDDEN,), "F32") for name in ("attention", "ffn")},
        }
        if i == 0:
            layer.update({"feed_forward.up.weight": TensorRole(core, (32768, HIDDEN)),
                          "feed_forward.down.weight": TensorRole(core, (HIDDEN, 32768))})
        else:
            layer.update({
                "feed_forward.up_proj": TensorRole(expert, (EXPERTS, HIDDEN, 4096), input_major=True),
                "feed_forward.down_proj": TensorRole(expert, (EXPERTS, 4096, HIDDEN), input_major=True),
                "feed_forward.shared_up_proj": TensorRole(core, (HIDDEN, HIDDEN), input_major=True),
                "feed_forward.shared_down_proj": TensorRole(core, (HIDDEN, HIDDEN), input_major=True),
                "feed_forward.gate_kernel": TensorRole(native, (HIDDEN, EXPERTS)),
                "feed_forward.router_bias": TensorRole(native, (EXPERTS,), "F32"),
                "feed_forward.expert_output_norm.scale": TensorRole(native, (EXPERTS, HIDDEN), "F32"),
                "feed_forward.shared_expert_output_norm.scale": TensorRole(native, (HIDDEN,), "F32"),
            })
        roles.update({f"layers.{i}.{name}": spec for name, spec in layer.items()})
    return roles


def audit(snapshot):
    index_file = snapshot / "model.safetensors.index.json"
    if (snapshot.name != SOURCE_REVISION or sha256_file(index_file) != INDEX_SHA256
            or sha256_file(snapshot / "config.json") != CONFIG_SHA256):
        raise ValueError("Ergo source revision, index or configuration differs")
    index = json.loads(index_file.read_bytes())
    mapping = index["weight_map"]
    roles = tensor_roles()
    if mapping.keys() != roles.keys():
        raise ValueError("Ergo source and quantization tensor roles differ")
    sizes, ops = Counter(), Counter()
    views = Counter()
    shards = sorted(set(mapping.values()))
    for shard in shards:
        header, _ = read_header(snapshot / shard)
        header.pop("__metadata__", None)
        if set(header) != {name for name, owner in mapping.items() if owner == shard}:
            raise ValueError(f"Ergo shard membership differs: {shard}")
        for name, item in header.items():
            tensor = roles[name]
            if (item["dtype"], tuple(item["shape"])) != (tensor.dtype, tensor.shape):
                raise ValueError(f"Ergo shape/dtype differs: {name}")
            lo, hi = item["data_offsets"]
            sizes[tensor.role] += hi - lo
            if tensor.role == "native":
                views["shared_native"] += hi - lo
            elif tensor.role == "core":
                ops["core"] += 1
                views["original_core"] += hi - lo
                views["k8_core"] += tensor.packed_bytes(8)
                views["k6_core"] += tensor.packed_bytes(6)
            else:
                ops["routed_matrices"] += tensor.shape[0]
                views["shared_k4"] += tensor.packed_bytes(4)
    if sum(sizes.values()) != index["metadata"]["total_size"]:
        raise ValueError("Ergo shard payload sum differs from index")
    shared = views["shared_native"] + views["shared_k4"]
    return dict(source=SOURCE_REPO, revision=SOURCE_REVISION, target=TARGET_REPO, source_tensor_count=len(roles),
                source_shard_count=len(shards), source_bytes_by_role=dict(sizes), matrix_counts=dict(ops),
                encode_operations=ops["routed_matrices"] + 2 * ops["core"], exl3_codebook="mul1",
                payload_components=dict(views), package_payload_bytes=sum(views.values()),
                indexed_payload_bytes={view: shared + views[component] for view, component in
                    (("original", "original_core"), ("k8-compact", "k8_core"), ("k6-compact", "k6_core"))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = audit(args.snapshot)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
