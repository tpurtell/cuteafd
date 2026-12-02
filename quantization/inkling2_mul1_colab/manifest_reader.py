"""Read-only exact source inventory and adapter for the pinned native reader."""
from __future__ import annotations

import hashlib
import json
import re

from .source_manifest import EXPECTED_PAYLOAD, EXPECTED_TENSORS, REPO, REVISION, SHARDS

CONFIG_SHA = "e9e381965ab3be7d680e94aa0660b083a83d92bd783655190f69a66ec0d5aa9a"
QUANT_SHA = "2fe102d245a7f9d1660e52707d888af82d092052ba298836ac123ec704deb950"
SPECS_SHA = "fb902234676fa9d33ec2f339ad34fde680a9034b2b6439ae90f2941005ace577"
ACTIVATION = dict(block_size=32, format="mxfp8_e4m3", rounding="nearest", scale_dtype="ue8m0")
LAYER_NAME = re.compile(r"model\.llm\.layers\.(\d+)\.")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class ManifestSource:
    def __init__(self, manifest, cache):
        if (manifest["repo"], manifest["revision"], manifest["payload_bytes"]) != (REPO, REVISION, EXPECTED_PAYLOAD):
            raise ValueError("source manifest identity differs")
        if cache.manifest != manifest or set(manifest["shards"]) != SHARDS:
            raise ValueError("source manifest/cache identity differs")
        self.cache = cache
        self.snapshot = cache.root
        self.document = manifest["metadata"]["config.json"]["json"]
        self.config = self.document["text_config"]
        self.quantization_config = manifest["metadata"]["hf_quant_config.json"]["json"]
        self.index = manifest["metadata"]["model.safetensors.index.json"]["json"]
        self.specs = {n: (v["dtype"], v["shape"]) for n, v in manifest["tensors"].items()}
        if (digest(self.document), digest(self.quantization_config), digest(self.specs),
                len(self.specs)) != (CONFIG_SHA, QUANT_SHA, SPECS_SHA, EXPECTED_TENSORS):
            raise ValueError("source config or tensor geometry differs from reviewed revision")
        groups = [g for g in self.quantization_config["model"]["parameter_groups"] if g["compute_dtype"] == "mxfp8"]
        if len(groups) != 1 or groups[0]["required_activation_quantization"] != ACTIVATION:
            raise ValueError("native MXFP8 activation contract differs")
        self.locations = {n: {"shard": v["shard"], "source_name": v["source_name"]}
                          for n, v in manifest["tensors"].items()}
        self.weight_map = {n: v["shard"] for n, v in self.locations.items()}
        self.sizes = {n: v["data_offsets"][1] - v["data_offsets"][0]
                      for n, v in manifest["tensors"].items()}
        self.tensor_count = len(self.specs)
        self.payload_bytes = sum(self.sizes.values())
        if self.payload_bytes != EXPECTED_PAYLOAD:
            raise ValueError("source payload extent differs")
        # The immutable identity is content-addressed rather than a VM inode.
        self.source_fingerprints = {n: {"bytes": v["bytes"], "sha256": v["sha256"],
                                       "header_sha256": v["header_sha256"]}
                                    for n, v in manifest["shards"].items()}
        self.payload_totals = dict(declared=self.index["metadata"]["total_size"],
                                   measured=self.payload_bytes, reviewed=EXPECTED_PAYLOAD)
        self.layer_shards = {i: set() for i in range(48)}
        self.native_shards, self.mtp_shards = set(), set()
        for name, location in self.locations.items():
            match = LAYER_NAME.match(name)
            if match:
                self.layer_shards[int(match[1])].add(location["shard"])
            elif name.startswith("mtp."):
                self.mtp_shards.add(location["shard"])
            else:
                self.native_shards.add(location["shard"])
        if not all(self.layer_shards.values()) or self.mtp_shards != {"mtp.safetensors"}:
            raise ValueError("source phase mapping differs")

    def as_inventory(self):
        return dict(mapping=self.weight_map, locations=self.locations, specs=self.specs,
                    sizes=self.sizes, payload_bytes=self.payload_bytes,
                    tensor_count=self.tensor_count, payload_totals=self.payload_totals)

    def phase_shards(self, layer):
        """Pin exactly the tensors the native consumer and group writer access.

        The shared attention-residual queries all live on one source shard.
        Avoid pinning unrelated embedding/head/vision shards at every layer.
        Native export is its own phase (may touch multiple retained shards).
        """
        if (isinstance(layer, tuple) and len(layer) == 2 and layer[0] == "experts"
                and type(layer[1]) is int and 0 <= layer[1] < 48):
            # After the pending attention/route banks are complete, the
            # shared attn-res query shard is no longer consumed. The layer
            # owns expert weights, MLP convolution, and all export aliases.
            return set(self.layer_shards[layer[1]])
        if type(layer) is int and 0 <= layer < 48:
            names = {f"model.llm.attn_res.mlp_queries.{layer}"}
            if layer:
                names.add(f"model.llm.attn_res.attn_queries.{layer-1}")
            return self.layer_shards[layer] | {self.weight_map[n] for n in names}
        if layer == "initialize":
            return {self.weight_map[n] for n in ("model.llm.embed.weight", "model.llm.embed_norm.weight")}
        if layer == "head":
            return {self.weight_map[n] for n in ("model.llm.attn_res.output_query", "model.llm.norm.weight",
                                                  "model.llm.unembed.weight")}
        if layer == "mtp":
            return self.mtp_shards | self.phase_shards("initialize")
        if layer == "native":
            return self.native_shards
        raise ValueError("unknown source phase")

    def reader(self, reader_type):
        """Reuse the fork's exact tensor/row/embedding/MXFP8 reader math.

        The subclass only materializes the selected immutable shard before a
        native read; it doesn't override expert decoding, reference forward,
        numerical kernels, or token gathering.
        """
        source = self

        class RollingReader(reader_type):
            def __init__(self):
                self.snapshot = source.snapshot
                self.config = source.document
                self.weight_map = dict(source.weight_map)
                self._raw_names = {n: v["source_name"] for n, v in source.locations.items()}

            def tensor(self, name, **kwargs):
                source.cache.ensure(self.weight_map[name])
                return super().tensor(name, **kwargs)

            def embedding(self, name, ids, **kwargs):
                source.cache.ensure(self.weight_map[name])
                return super().embedding(name, ids, **kwargs)

        return RollingReader()


class CachedReader:
    """Cache only current-phase native non-expert tensors, never expert slices."""

    def __init__(self, reader):
        self.reader, self.cache = reader, {}
        self.config = reader.config

    def tensor(self, name, **kwargs):
        if kwargs.get("expert") is not None or kwargs.get("rows") is not None:
            return self.reader.tensor(name, **kwargs)
        key = (name, str(kwargs.get("device", "cpu")))
        if key not in self.cache:
            self.cache[key] = self.reader.tensor(name, **kwargs)
        return self.cache[key]

    def expert(self, *args, **kwargs):
        return self.reader.expert(*args, **kwargs)

    def embedding(self, *args, **kwargs):
        return self.reader.embedding(*args, **kwargs)

    def clear(self):
        self.cache.clear()
