"""Payload owners and disk admission for the rolling Inkling Colab target.

This is a planning contract, not a claim that the remote transport or a GPU
encode has been qualified. Retained output/tap payloads are explicit inputs;
the cloud runner must never pretend they were offloaded merely to fit a plan.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from . import recipe
from .frontier import Frontier, HIDDEN, frontier_payload_bytes
from .manifest_reader import ManifestSource
from .source_manifest import canonical, sha
from glm5.core_k6.recipe import packed_bytes

GIB = 1 << 30
CACHE_LIMIT = 64 * GIB
TAP_LAYERS = (5, 11, 17, 23, 29, 35, 41, 48)


@dataclass(frozen=True)
class Group:
    source: int = 0
    expert: int = 0
    k8: int = 0
    k6: int = 0

    @property
    def packed(self):
        return self.expert + self.k8 + self.k6

    @property
    def output(self):
        return self.source + self.packed


def group_inventory(source):
    """Derive exact payload bytes of each disjoint MC group from the headers."""
    core = recipe.reviewed_core_modules(core_bits=8)
    experts = recipe.reviewed_expert_modules()
    groups = {}
    source_owned = set()
    for name in [*range(recipe.LAYER_COUNT), "head", *range(100, 105)]:
        if name == "head":
            label, prefix = "head", "model.llm.unembed"
            selected = [prefix]
            native = []
        elif name >= 100:
            label, prefix = f"mtp-{name-100:03d}", f"mtp.layers.{name-100}."
            selected = [n for n in core if n.startswith(prefix)]
            native = []  # frozen layout exports remaining MTP tensors in native
        else:
            label, prefix = f"layer-{name:03d}", f"model.llm.layers.{name}."
            selected = [n for n in core if n.startswith(prefix)]
            native = [n for n in source.specs if n.startswith(prefix)
                      and ".mlp.experts." not in n and n not in {m+".weight" for m in selected}]
        names = set(native) | {n+".weight" for n in selected}
        if source_owned & names:
            raise ValueError("duplicate native output ownership")
        source_owned |= names
        routed = (g for n, g in experts.items() if n.startswith(prefix)) if isinstance(name, int) and name < 48 else ()
        groups[label] = Group(sum(source.sizes[n] for n in names),
                              sum(packed_bytes(g) for g in routed),
                              sum(packed_bytes(core[n], bits=8) for n in selected),
                              sum(packed_bytes(core[n], bits=6) for n in selected))
    remaining = {n for n in source.specs if ".mlp.experts." not in n} - source_owned
    groups["native"] = Group(sum(source.sizes[n] for n in remaining))
    if sum(g.output for g in groups.values()) != recipe.TARGET_PAYLOAD_BYTES:
        raise ValueError("output group payload total differs from reviewed recipe")
    return groups


def pinned_bytes(source, phase):
    size = sum(source.cache.manifest["shards"][n]["bytes"] for n in source.phase_shards(phase))
    if size > CACHE_LIMIT:
        raise ValueError(f"phase {phase!r} exceeds the 64 GiB source pin ceiling")
    return size


def target_layer_plan(source, layer, tokens, group, *, retained_output=0, retained_taps=0, reserve_bytes):
    """Disk peaks if the caller retires attention only after successor seals.

    `retained_output` and `retained_taps` are measured on-VM byte owners from
    prior layers, excluding any tap alias still part of the incoming frontier.
    Reserve covers small nonpayload headers/receipts, VM runtime/tooling and
    operational filesystem headroom; it is explicit and must be checked using
    actual free space before each phase. No tar staging is included here.
    """
    if any(type(n) is not int or n < 0 for n in (retained_output, retained_taps, reserve_bytes)):
        raise ValueError("invalid retained disk owner")
    incoming = Frontier.from_dict({"next_layer": layer, "partial": f"boundary-{layer:03d}",
                                  "blocks": [f"boundary-{n:03d}" for n in range(0, layer, 6)]})
    if layer >= recipe.LAYER_COUNT:
        raise ValueError("invalid target layer")
    partial = tokens * HIDDEN * 2
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("expected actual calibration tokens")
    current = frontier_payload_bytes(tokens, incoming)
    common = {"source_pin": pinned_bytes(source, layer), "incoming_frontier": current,
              "retained_output": retained_output, "retained_taps": retained_taps,
              "reserve": reserve_bytes}
    # The FP32 routed-input bank and ordered expert sum are RAM/GPU owners,
    # never an unsummed disk output. Only pending attention and the next
    # partial are stored. Packed encodes are the sole transient weight group.
    generation = dict(common, attention=partial, packed=group.packed, successor=partial)
    assembly = dict(common, packed=group.packed, successor=partial, output=group.output)
    return {"layer": layer, "source_shards": sorted(source.phase_shards(layer)),
            "generation": generation, "assembly": assembly,
            "peak_bytes": max(sum(generation.values()), sum(assembly.values()))}


def host_attention_plan(source, layer, tokens, group, *, reserve_bytes):
    """Alternative ownership: BF16 pending attention in RAM, split source pin.

    No persisted attention spool; regenerate once from the immutable incoming
    frontier and already sealed K8 core on recovery. This planner assumes that
    earlier output/tap files have verified remote receipts and are retired.
    It records only named host data owners; allocator/sorter/runtime high-water
    must be measured in the actual pilot before admission.
    """
    disk = target_layer_plan(source, layer, tokens, group, reserve_bytes=reserve_bytes)
    current = disk["generation"]["incoming_frontier"]
    partial = tokens * HIDDEN * 2
    # Attention recomputation can occur after an interruption with all packed
    # expert files already present, so retain that known owner even in this
    # earlier phase. The incoming frontier remains durable until group commit.
    attention = {"source_pin": pinned_bytes(source, layer), "incoming_frontier": current,
                 "packed": group.packed, "reserve": reserve_bytes}
    expert_pin = pinned_bytes(source, ("experts", layer))
    successor = {"source_pin": expert_pin, "incoming_frontier": current, "packed": group.packed,
                 "successor": partial, "reserve": reserve_bytes}
    assembly = dict(successor, output=group.output)
    host = {"pending_attention_bf16": partial,
            "routed_input_fp32": tokens * HIDDEN * 4,
            "native_route_ids_i64": tokens * 8 * 8,
            "native_route_gamma_f32": tokens * 8 * 4,
            "candidate_ids_i32": tokens * 8 * 4,
            "candidate_gamma_f32": tokens * 8 * 4}
    return {"attention_phase": attention, "successor_phase": successor, "assembly_phase": assembly,
            "host_payload_owners": host, "host_payload_bytes": sum(host.values()),
            "peak_bytes": max(sum(t.values()) for t in (attention, successor, assembly)),
            "host_runtime_qualified": False, "transport_qualified": False}


def target_plan(source, tokens, disk_bytes, *, reserve_bytes):
    """Contrast full accumulation with a *hypothetical* verified spill sink.

    Full accumulation is intentionally refused if it cannot fit. The spill
    column is an optimistic payload bound: every prior group/tap has a durable
    verified sink, all incoming frontier aliases remain locally, and transfer
    requires no second tar copy at the peak. The storage backend must still
    qualify those assumptions, including a separate MTP/head phase.
    """
    if type(disk_bytes) is not int or disk_bytes <= 0:
        raise ValueError("invalid disk extent")
    groups = group_inventory(source)
    accumulated, taps = 0, 0
    rows = []
    partial = tokens * HIDDEN * 2
    for layer in range(recipe.LAYER_COUNT):
        group = groups[f"layer-{layer:03d}"]
        resident = target_layer_plan(source, layer, tokens, group, retained_output=accumulated,
                                      retained_taps=taps, reserve_bytes=reserve_bytes)
        spilled = target_layer_plan(source, layer, tokens, group, reserve_bytes=reserve_bytes)
        host_plan = host_attention_plan(source, layer, tokens, group, reserve_bytes=reserve_bytes)
        rows.append(dict(layer=layer, resident=resident, hypothetical_durable_spill=spilled,
                         hypothetical_host_attention=host_plan, output_group_payload=group.output))
        accumulated += group.output
        # Taps at boundary 5/11/... are not immutable completed-block aliases.
        # They remain additional retained stages once the layer has advanced.
        if layer in TAP_LAYERS:
            taps += partial
    max_resident = max(r["resident"]["peak_bytes"] for r in rows)
    max_spilled = max(r["hypothetical_durable_spill"]["peak_bytes"] for r in rows)
    max_host = max(r["hypothetical_host_attention"]["peak_bytes"] for r in rows)
    return {"schema": "inkling2-colab-disk-plan-v1", "tokens": tokens, "disk_bytes": disk_bytes,
            "reserve_bytes": reserve_bytes, "source_cache_limit": CACHE_LIMIT,
            "max_source_pin": max(pinned_bytes(source, p) for p in [*range(48), "initialize", "head", "mtp", "native"]),
            "target_output_payload": sum(g.output for g in groups.values()),
            "resident_peak_bytes": max_resident, "resident_fits": max_resident <= disk_bytes,
            "hypothetical_durable_spill_peak_bytes": max_spilled,
            "hypothetical_durable_spill_fits": max_spilled <= disk_bytes,
            "hypothetical_host_attention_peak_bytes": max_host,
            "hypothetical_host_attention_fits": max_host <= disk_bytes,
            "known_host_payload_bytes": rows[0]["hypothetical_host_attention"]["host_payload_bytes"],
            "transport_qualified": False, "production_allowed": False,
            "layers": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--disk-bytes", type=int, required=True)
    p.add_argument("--reserve-bytes", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    # ManifestSource validates header geometry without reading source payload.
    class MetadataOnly:
        root = Path(".")
    cache = MetadataOnly()
    cache.manifest = manifest
    source = ManifestSource(manifest, cache)
    recipe.validate_geometry(source)
    plan = target_plan(source, args.tokens, args.disk_bytes, reserve_bytes=args.reserve_bytes)
    plan["source_manifest_sha256"] = sha(raw)
    with args.out.open("xb") as out:
        out.write(canonical(plan) + b"\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "layers"}, indent=2))


if __name__ == "__main__":
    main()


def full_run_plan(source, tokens, record_count, disk_bytes, *, reserve_bytes):
    """Disjoint target, head, MTP and native phase payloads on the G4 and raptor."""
    base = target_plan(source, tokens, disk_bytes, reserve_bytes=reserve_bytes)
    groups = group_inventory(source)
    partial = tokens * HIDDEN * 2
    block = record_count * 8 * HIDDEN * 2
    # The standard native group also contains unquantized MTP tensors.
    selected = recipe.reviewed_core_modules(core_bits=8)
    native_names = [n for n in source.specs if ".mlp.experts." not in n and n.removesuffix(".weight") not in selected
                    and not n.startswith("model.llm.layers.")]
    native_pin = sum(source.cache.manifest["shards"][n]["bytes"]
                     for n in {source.locations[n]["shard"] for n in native_names})
    if native_pin > CACHE_LIMIT:
        raise ValueError("final native group exceeds rolling source cache")
    tail = {"head": 10 * partial + pinned_bytes(source,"head") + groups["head"].packed +
                    groups["head"].output + reserve_bytes}
    for i in range(5):
        label = f"mtp-{i:03d}"
        tail[label] = 8 * partial + 2 * block + pinned_bytes(source,"mtp") + groups[label].packed + groups[label].output + reserve_bytes
    tail["native"] = 8 * partial + block + native_pin + groups["native"].output + reserve_bytes
    generated = sum(g.output for g in groups.values())
    # Includes boundary-000...048, the separately normalized final tap and
    # six small MTP block stages. Physical container headers are additional.
    pull_activations = 50 * partial + 6 * block
    # Fresh VM recovery prepends a separate transfer of its surviving frontier.
    restore_taps = 7 * partial
    # raptor retains up to 9 live target states, 7 older taps, the outgoing
    # predecessor during commit, and final tap. At most one usable output copy.
    return {"schema":"inkling2-full-run-payload-v1", "calibration_tokens":tokens, "records":record_count,
            "target_peak":base["hypothetical_host_attention_peak_bytes"], "terminal_phases":tail,
            "g4_peak_bytes":max(base["hypothetical_host_attention_peak_bytes"],*tail.values()),
            "g4_disk_bytes":disk_bytes, "g4_reserve_bytes":reserve_bytes,
            "raptor_output_payload":generated, "raptor_steady_bound":generated+18*partial+6*block,
            "g4_to_raptor_activation_bytes":pull_activations, "g4_to_raptor_weight_bytes":generated,
            "raptor_to_g4_mtp_taps":restore_taps, "raptor_private_hf_weight_bytes":generated,
            "groups":len(groups), "mtp_block_bytes":block, "activation_bytes":partial}
