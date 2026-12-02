"""Causal MUL1 target head and five MTP blocks using the acknowledged target taps."""
from __future__ import annotations

import torch

from . import numerical
from .activation_transfer import MAX_SEGMENT
from .frontier import LAYERS


TAPS = tuple(f"boundary-{n:03d}" for n in range(5, 42, 6)) + ("target-final",)


def finish_head(target, frontier):
    if frontier.validate().next_layer != LAYERS:
        raise ValueError("target head requires the final committed frontier")
    name = "model.llm.unembed"
    group = target.groups["head"]
    cache = target.source.cache
    with cache.phase(target.source.phase_shards("head"),
                     reserve_bytes=cache.reserve + group.packed + group.output + target.partial_bytes):
        def taps(start):
            for i, state in target.states(frontier, start):
                yield i, {"partial": target.checked_partial(target.ref.finish(state), i)}
        target.stages.write_activations("target-final", taps, len(target.records), segment_bytes=MAX_SEGMENT)
        stores = target.stores("head", [name])
        if any(s.load(name) is None for s in stores.values()):
            acc = numerical.covariance_accumulator(target.core[8][name]["in_features"], device=target.device)
            for _, values in target.stages.records("target-final", keys=["partial"], device=target.device):
                acc.add(values["partial"])
            target.encode(stores, name, acc)
        target.checkpoint.save(target.stages, "target-final")
        target.metrics("head", stores, [name])
        target.writer.write_group("head", original=target.native_entries([name + ".weight"]),
            k8=target.packed_entries(stores[8], [name]), k6=target.packed_entries(stores[6], [name]),
            retire_payload=True)
    for store in stores.values():
        store.retire()
    target.reader.clear()
    # The raptor receipt covers every frontier block and all target taps.
    # Release the target working set before returning the seven earlier taps.
    target.stages.retire(*frontier.required_stages())
    target.progress.emit("target_head_complete")


def run_drafter(target, *, completed=0, initial_committed=False):
    block_size = int(target.ref.mtp_config["block_size"])
    if block_size != 8 or min(target.lengths) <= block_size:
        raise ValueError("native MTP anchor requires a preceding context and complete eight-token block")
    cache = target.source.cache
    for tap in TAPS:
        target.checkpoint.restore(target.stages, tap)
    block_payload = len(target.records) * block_size * 4608 * 2
    def features(i):
        anchor = target.lengths[i] - block_size
        return torch.stack([target.stages.fields(tap, i, ["partial"],
                device=target.device)["partial"][:anchor] for tap in TAPS], dim=1)
    stage = "mtp-boundary-000"
    def initial(start):
        for i in range(start, len(target.records)):
            anchor = target.lengths[i] - block_size
            ids = torch.as_tensor(target.records[i]["input_ids"][anchor:anchor+1],
                                  dtype=torch.long, device=target.device)
            yield i, {"block": target.ref.mtp_embed(ids)[0]}
    if completed or initial_committed:
        stage = f"mtp-boundary-{completed:03d}"
        target.checkpoint.restore(target.stages, stage)
    else:
        with cache.phase(target.source.phase_shards("mtp"), reserve_bytes=cache.reserve + block_payload):
            target.stages.write_activations(stage, initial, len(target.records), segment_bytes=MAX_SEGMENT)
        target.checkpoint.save(target.stages, stage)
    for layer in range(completed, 5):
        label = f"mtp-{layer:03d}"
        selected = [n for n in target.core[8] if n.startswith(f"mtp.layers.{layer}.")]
        groups = [[n for n in selected if n.endswith(suffixes)] for suffixes in
                  ((".q_proj", ".k_proj", ".v_proj", ".k_proj_ctx", ".v_proj_ctx"), (".o_proj",),
                   (".gate_proj", ".up_proj"), (".down_proj",))]
        if [len(names) for names in groups] != [5, 1, 2, 1]:
            raise ValueError("MTP projection groups differ from the native causal graph")
        sizes = target.groups[label]
        successor = f"mtp-boundary-{layer+1:03d}"
        with cache.phase(target.source.phase_shards("mtp"),
                         reserve_bytes=cache.reserve + sizes.packed + sizes.output + block_payload):
            stores = target.stores(label, selected)
            overrides = {}
            def apply(i, hook):
                values = target.stages.fields(stage, i, ["block"], device=target.device)
                return target.ref.mtp_layer(values["block"], features(i), layer,
                                            target.lengths[i]-block_size, hook=hook)
            for names in groups:
                missing = [n for n in names if any(s.load(n) is None for s in stores.values())]
                if missing:
                    accs = {n: numerical.covariance_accumulator(target.core[8][n]["in_features"],
                            device=target.device) for n in missing}
                    upstream = target.hook(overrides)
                    def capture(name, x, weight):
                        key = name.removesuffix(".weight")
                        if key in accs:
                            accs[key].add(x)
                        return upstream(name, x, weight)
                    for i in range(len(target.records)):
                        apply(i, capture)
                    for n in missing:
                        overrides[n] = target.encode(stores, n, accs.pop(n))
                for n in names:
                    if n not in overrides:
                        overrides[n] = stores[8].dense(n)
            def blocks(start):
                hook = target.hook(overrides)
                for i in range(start, len(target.records)):
                    value = apply(i, hook)
                    if (value.shape != (block_size, 4608) or value.dtype != torch.bfloat16
                            or not bool(torch.isfinite(value).all())):
                        raise ValueError("nonfinite or mis-sized MTP successor")
                    yield i, {"block": value}
            target.stages.write_activations(successor, blocks, len(target.records), segment_bytes=MAX_SEGMENT)
            target.checkpoint.save(target.stages, successor)
            target.metrics(label, stores, selected)
            target.writer.write_group(label, original=target.native_entries([n+".weight" for n in selected]),
                k8=target.packed_entries(stores[8], selected), k6=target.packed_entries(stores[6], selected),
                retire_payload=True)
        target.stages.retire(stage)
        for store in stores.values():
            store.retire()
        target.reader.clear()
        target.progress.emit("drafter_layer_complete", layer=layer)
        stage = successor
    return stage


def write_native(target):
    source = target.source
    groups = target.writer.writer.state["groups"]
    exported = {n for group in groups.values() for kind in ("shared", "original")
                for n in group["entries"][kind]}
    left = {n for n in source.specs if ".mlp.experts." not in n} - exported
    if any(n.removesuffix(".weight") in target.core[8] for n in left):
        raise ValueError("missing encoded source before native group")
    if not target.writer.group_complete("native"):
        shards = {source.locations[n]["shard"] for n in left}
        with source.cache.phase(shards, reserve_bytes=source.cache.reserve + target.groups["native"].output):
            target.writer.write_group("native", shared=target.native_entries(left), retire_payload=True)
