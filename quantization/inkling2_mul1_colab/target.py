"""Target layer execution using one verified rolling-source phase at a time."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from glm5.core_k6.storage import ProjectionStore
from hy4_flash.storage import Stages
from kimi_k3.uniform_k2.storage import atomic_json

from . import experts, numerical, recipe
from .activation_transfer import MAX_SEGMENT
from .attention_bank import PendingAttentionBank, collect_attention_routes
from .frontier import Frontier, HIDDEN
from .storage_plan import group_inventory


class Target:
    """The caller owns a single producer lock, verified group and activation sinks.

    The group sink seals the direct MC group and verifies its destination.
    The checkpoint sink receives each new activation and returns only after
    verifying durable content. Old stages are retired after both barriers.
    """

    def __init__(self, root, identity, source, reader, reference, records, device,
                 writer, checkpoint, progress):
        self.root, self.identity, self.source = root, identity, source
        self.ref, self.reader, self.device = reference, reader, device
        self.writer, self.checkpoint, self.progress = writer, checkpoint, progress
        self.native = numerical.fork_module("utils.inkling2_core")
        self.records = records
        self.lengths = [len(r["input_ids"]) for r in records]
        self.tokens = sum(self.lengths)
        self.partial_bytes = self.tokens * HIDDEN * 2
        self.core = {bits: recipe.reviewed_core_modules(core_bits=bits) for bits in (8, 6)}
        self.groups = group_inventory(source)
        self.stages = Stages(root / "activations", identity)
        self.packed = Stages(root / "packed-experts", identity)

    def states(self, frontier, start=0):
        frontier.validate()
        for i in range(start, len(self.records)):
            def partial(name):
                value = self.stages.fields(name, i, ["partial"], device=self.device)["partial"]
                if value.shape != (self.lengths[i], HIDDEN) or value.dtype != torch.bfloat16:
                    raise ValueError("partial stage record differs from native geometry")
                return value
            yield i, self.native.AttnResState(partial(frontier.partial), [partial(n) for n in frontier.blocks])

    def initialize(self):
        frontier = Frontier.initial()
        def batches(start):
            for i in range(start, len(self.records)):
                ids = torch.as_tensor(self.records[i]["input_ids"], dtype=torch.long, device=self.device)
                yield i, {"partial": self.checked_partial(self.ref.start(ids).partial, i)}
        with self.source.cache.phase(self.source.phase_shards("initialize"),
                                     reserve_bytes=self.source.cache.reserve + self.partial_bytes):
            self.stages.write_activations(frontier.partial, batches, len(self.records), segment_bytes=MAX_SEGMENT)
        self.reader.clear()
        self.checkpoint(frontier, self.stages, frontier.partial, None)
        atomic_json(self.root / "frontier.json", frontier.as_dict())
        return frontier

    def checked_partial(self, tensor, index):
        if (tensor.shape != (self.lengths[index], HIDDEN) or tensor.dtype != torch.bfloat16
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError("nonfinite or mis-sized target frontier")
        return tensor

    def stores(self, label, selected):
        return {bits: ProjectionStore(self.root / "packed-core" / label / f"k{bits}",
            self.root / "errors" / f"k{bits}", self.identity, {n: self.core[bits][n] for n in selected},
            self.progress, numerical, self.device) for bits in (8, 6)}

    def encode(self, stores, name, acc):
        if acc.count <= 0:
            raise ValueError("empty core covariance")
        raw = {"H": acc.snapshot(), "count": acc.count, "finalized": False}
        weight = self.reader.tensor(name + ".weight", device=self.device)
        for store in stores.values():
            store.ensure(name, weight, raw, extra_evidence={"upstream_core_bits": 8,
                "accumulation": numerical.ACCUMULATION_CONTRACT})
        return stores[8].dense(name)

    @staticmethod
    def hook(overrides):
        def apply(name, x, weight):
            dense = overrides.get(name.removesuffix(".weight"))
            return None if dense is None else F.linear(x.to(dense.dtype), dense).to(x.dtype)
        return apply

    def attention(self, frontier, selected, stores):
        layer = frontier.next_layer
        entry = [n for n in selected if not n.endswith(".wo_ud")]
        missing = [n for n in entry if any(s.load(n) is None for s in stores.values())]
        overrides = {}
        if missing:
            accs = {n: numerical.covariance_accumulator(self.core[8][n]["in_features"],
                    device=self.device) for n in missing}
            for _, state in self.states(frontier):
                inputs = self.ref.attention_inputs(state, layer)
                for n in missing:
                    accs[n].add(inputs[n + ".weight"])
            for n in missing:
                overrides[n] = self.encode(stores, n, accs.pop(n))
        for n in entry:
            if n not in overrides:
                overrides[n] = stores[8].dense(n)
        output, = (n for n in selected if n.endswith(".wo_ud"))
        if any(s.load(output) is None for s in stores.values()):
            acc = numerical.covariance_accumulator(self.core[8][output]["in_features"], device=self.device)
            for _, state in self.states(frontier):
                _, x = self.ref.attention(state, layer, self.hook(overrides))
                acc.add(x)
            overrides[output] = self.encode(stores, output, acc)
        else:
            overrides[output] = stores[8].dense(output)
        bank = PendingAttentionBank(self.lengths, budget_bytes=self.partial_bytes)
        routes = experts.InklingRoutes(collect_attention_routes(self.states(frontier), bank, self.ref,
            layer, self.hook(overrides), experts.router), 384, self.tokens, device="cpu", recover=True)
        return bank, routes

    def native_entries(self, names):
        return {n: (self.source.snapshot / self.source.locations[n]["shard"],
                    self.source.locations[n]["source_name"]) for n in names}

    @staticmethod
    def packed_entries(store, names):
        return {f"{n}.{s}": (store.paths(n)[0], f"{n}.{s}") for n in names for s in recipe.SUFFIXES}

    def metrics(self, label, stores, selected, experts=()):
        rows = list(experts)
        for store in stores.values():
            for n in selected:
                rec = store.load(n)
                if not rec:
                    raise ValueError("missing core metric receipt")
                rows.append(rec["evidence"] | rec["metrics"] | {"module": n, "bits": rec["bits"]})
        atomic_json(self.root / "handoff" / (label + ".metrics.json"), rows)

    def layer(self, frontier):
        started = time.monotonic()
        successor, obsolete = frontier.advance()
        layer = frontier.next_layer
        label = f"layer-{layer:03d}"
        prefix = f"model.llm.layers.{layer}."
        selected = [n for n in self.core[8] if n.startswith(prefix)]
        stores = self.stores(label, selected)
        sizes = self.groups[label]
        cache = self.source.cache
        with cache.phase(self.source.phase_shards(layer), reserve_bytes=cache.reserve + sizes.packed):
            bank, routes = self.attention(frontier, selected, stores)
        self.reader.clear()

        with cache.phase(self.source.phase_shards(("experts", layer)),
                         reserve_bytes=cache.reserve + sizes.packed + sizes.output + self.partial_bytes):
            phase = experts.ExpertPhase(self.reader, self.ref, routes, self.packed, layer=layer,
                                        device=self.device, progress=self.progress.emit)
            packed, metrics, sealed, combined = phase.run()
            del phase, routes

            def batches(start):
                for i, state in self.states(frontier, start):
                    first, end = bank.bounds[i:i+2]
                    pending = self.native.PendingLayer(state, bank.read(i, device=self.device), layer)
                    output = self.ref.mlp_finish(pending, combined[first:end].to(torch.bfloat16))
                    yield i, {"partial": self.checked_partial(output.partial, i)}
            self.stages.write_activations(successor.partial, batches, len(self.records), segment_bytes=MAX_SEGMENT)
            original = {n + ".weight" for n in selected}
            native = {n for n in self.source.specs if n.startswith(prefix) and ".mlp.experts." not in n} - original
            # Save the successor before the weight commit. Raptor retires
            # the prior generation only when both independent receipts exist.
            tap = frontier.partial if layer in (5, 11, 17, 23, 29, 35, 41) else None
            self.checkpoint(successor, self.stages, successor.partial, tap)
            self.metrics(label, stores, selected, metrics)
            self.writer.write_group(label, shared=self.native_entries(native) | packed,
                original=self.native_entries(original), k8=self.packed_entries(stores[8], selected),
                k6=self.packed_entries(stores[6], selected), retire_payload=True)
        self.reader.clear()
        # Intermediate MTP taps are aliases of the incoming stage at these
        # layers. The final tap requires the normalized output of ref.finish.
        atomic_json(self.root / "frontier.json", successor.as_dict())
        self.stages.retire(*obsolete)
        self.packed.retire(*sealed)
        for store in stores.values():
            store.retire()
        self.progress.emit("layer_complete", layer=layer, seconds=time.monotonic()-started)
        return successor
