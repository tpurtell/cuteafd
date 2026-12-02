"""Run a single recoverable, full-corpus K8-causal Ergo MC wavefront on MaxQ."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time
import uuid

import torch

from ergo import forward, recipe, transfer
from ergo.experts import fit_experts
from ergo.dataflow import InputBank, ExpertSource, SlotReplay, load_core_layer
from ergo.routing import collect_routes
from ergo.export import DirectMCWriter, Source
from ergo.production_core import fit_core
from ergo.transfer import push_group
from ernie55_flash.identity import SHARED_FILES, check_diagnosis, committed_files, digest, fork_identity, read
from hy4_flash.storage import Stages
from kimi_k3.uniform_k2.storage import atomic_json, sha256_file
from panel_corpus import load_token_records


REPO = Path(__file__).resolve().parents[2]
CORPUS_SHA = "4685a1dd0f39d2de92e6d2288511a10d037f9fc56becb2daf394fa9381cbbba6"
SPLITS = ("calibration", "heldout")
NUMERICAL_FILES = [
    "quantization/ergo/" + f + ".py" for f in
    ("recipe", "forward", "preflight", "run", "routing", "experts", "production_core",
     "prepare_corpus", "extension", "export", "transfer", "handoff", "publish", "dataflow", "norm_objective", "row_objective", "finish")
] + ["quantization/" + f for f in (
    "panel_corpus.py", "inkling2/numerical.py", "hy4_flash/run.py", "hy4_flash/gates.py",
    "hy4_flash/storage.py", "ernie55_flash/routing.py", "kimi_k3/uniform_k2/storage.py",
    "kimi_k3/core_k6/storage.py", "hy4_flash/handoff.py", "inkling2/handoff.py",
    "ernie55_flash/identity.py")] + list(SHARED_FILES) + ["quantization/ergo/run-maxq.sh"]


def now():
    return datetime.now(timezone.utc).isoformat()


def frozen_identity(args):
    if (socket.gethostname().split(".")[0].lower() != "maxq"
            or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"):
        raise ValueError("production requires the MaxQ runtime and explicit IEEE FP32 GEMM policy")
    corpus = read(args.corpus / "manifest.json")
    gate = read(args.preflight)
    expected = [(i, record, rows) for i in range(4) for record, rows in
                (("hold-000", 545), ("lc-16k-hold-01/w00", 73))]
    actual = [(r["layer"], r["record"], r["rows"]) for r in gate["checks"] if r.get("bitwise") is True]
    if (sha256_file(args.corpus / "manifest.json") != CORPUS_SHA or gate["corpus_sha256"] != CORPUS_SHA
            or gate["source"] != recipe.SOURCE_REPO or gate["revision"] != recipe.SOURCE_REVISION
            or gate["torch"] != torch.__version__ or gate["cuda"] != torch.version.cuda
            or gate["gpu"] != torch.cuda.get_device_name(0) or actual != expected or len(gate["checks"]) != 8):
        raise ValueError("production requires the exact official quant-toolchain forward qualification")
    qualification = sha256_file(args.down_qualification)
    if qualification != "008dac4899149896bbaae2fa77434bf07273b2d3e03acd7ca5505272ffd6f9da":
        raise ValueError("Ergo native normalized down qualification receipt differs")
    fork = fork_identity(REPO)
    extension = read(args.extension)
    library = args.extension.parent / extension["library"]
    if (library.parent != args.extension.parent or extension["torch"] != torch.__version__
            or extension["cuda"] != torch.version.cuda or extension["architecture"] != "12.0"
            or extension["fork"] != fork["revision"] or sha256_file(library) != extension["sha256"]):
        raise ValueError("prebuilt EXL3 library differs from the committed fork, runtime or SM120 target")
    torch.ops.load_library(str(library))
    identity = dict(source_repo=recipe.SOURCE_REPO, source_revision=recipe.SOURCE_REVISION,
                corpus_sha256=CORPUS_SHA, dataset=corpus["dataset"], components=corpus["components"],
                component_order=corpus["component_order"], contract=corpus["contract"],
                splits={s: {k: corpus["splits"][s][k] for k in ("count", "tokens", "token_stream_sha256")}
                        for s in ("calibration", "screening", "heldout")},
                code=committed_files(REPO, *NUMERICAL_FILES), gptqmodel=fork, extension=extension,
                reference=forward.REFERENCE_FILES, preflight_sha256=sha256_file(args.preflight),
                down_qualification_sha256=qualification,
                software=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=gate["gpu"]),
                seed=787, sigma_reg=.025, codebook="mul1", codebook_multiplier=0x83DCD12D,
                down_objective=dict(routed_calibration="native-route-gamma-times-inverse-native-rms",
                                    shared_calibration="unit-route-times-inverse-native-rms",
                                    routed_heldout=recipe.DOWN_GATE, shared_heldout="native-shared-post-rmsnorm",
                                    raw_nmse="diagnostic", limits={"4": .01, "6": .001, "8": .0001}),
                upstream_activations="k8-compact", core_bits=[8, 6], expert_bits=4)

    parent = read(args.parent_root / "identity.json")
    transfer.validate_lineage(identity, parent)
    return dict(identity, continuation=transfer.CONTINUATION)


def parent_records(parent):
    paths = [*parent.glob("stages/*/manifest.json"), *parent.glob("metrics/*.json"),
             *parent.glob("timing/*.json"), parent / "frontier.json", parent / "attempt.json"]
    hashes = {str(p.relative_to(parent)): sha256_file(transfer.regular(p)) for p in paths}
    if transfer.digest(hashes) != transfer.CONTINUATION["parent_records_sha256"]:
        raise ValueError("immutable parent stage, gate or failed frontier differs")
    return hashes


def producer_prefix(parent):
    seals = {}
    for directory in (parent / "writers").iterdir():
        state = read(transfer.regular(directory / "direct-write-state.json"))
        if transfer.digest(state["identity"]) != transfer.PARENT_WRITER:
            raise ValueError("frozen writer differs from parent")
        for label, group in state["groups"].items():
            manifest = read(transfer.regular(directory / ".transfer-manifests" / (label + ".json")))
            transfer.validate_manifest(manifest)
            if (label in seals or label[:9] != directory.name or manifest["label"] != label
                    or manifest["identity"] != state["identity"] or manifest["group"] != group):
                raise ValueError("original writer differs from sealed group")
            for shard in group["shards"]:
                if read(transfer.regular(directory / (shard["filename"] + ".receipt.json"))) != shard["receipt"]:
                    raise ValueError("original shard receipt differs from its frozen group")
            seals[label] = transfer.digest(manifest)
    return transfer.prefix_seals(seals)


class ContinuationStages(Stages):
    """Read old stages through their original identity. Only child stages can be written or retired."""
    def __init__(self, root, identity, parent, records):
        super().__init__(root, identity)
        self.parent = Stages(parent / "stages", transfer.PARENT_KEY)
        self.inherited = {Path(p).parent.name for p in records if p.startswith("stages/")}

    def directory(self, name):
        if name in self.inherited:
            return self.parent.directory(name)
        return super().directory(name)

    def load(self, name, *, checksum=False):
        if name in self.inherited:
            manifest = self.parent.load(name, checksum=checksum)
            if manifest is None:
                raise ValueError("missing immutable parent stage " + name)
            self._manifests[name] = manifest
            return manifest
        return super().load(name, checksum=checksum)

    def write_activations(self, name, batches, count, **kwargs):
        if name in self.inherited:
            m = self.load(name)
            if len(m["entries"]) != count:
                raise ValueError("immutable activation count differs")
            return m
        return super().write_activations(name, batches, count, **kwargs)

    def write_batches(self, name, batches, metadata=None, **kwargs):
        if name in self.inherited:
            raise ValueError("cannot replace a frozen parent stage")
        return super().write_batches(name, batches, metadata, **kwargs)

    def commit(self, name, entries, metadata=None):
        if name in self.inherited:
            raise ValueError("cannot commit into a frozen parent stage")
        return super().commit(name, entries, metadata)

    def retire(self, *names):
        return super().retire(*(n for n in names if n not in self.inherited))


def start_continuation(root, parent, identity, records):
    descriptor = dict(parent_root=str(parent), parent_identity_sha256=transfer.PARENT_KEY)
    stamp = root / "parent.json"
    if stamp.exists() and read(transfer.regular(stamp)) != descriptor:
        raise ValueError("continuation uses another parent root")
    if not stamp.exists():
        atomic_json(stamp, descriptor)
    # The existing progress observer reads the four original timings. Preserve
    # exact bytes for metrics and timings in the child's own directory.
    for name, checksum in records.items():
        if not name.startswith(("metrics/", "timing/")):
            continue
        target = root / name
        if not target.exists():
            atomic_json(target, read(parent / name))
        if sha256_file(transfer.regular(target)) != checksum:
            raise ValueError("child copy of original metric or timing differs")
    point = root / "frontier.json"
    if not point.exists():
        atomic_json(point, dict(read(parent / "frontier.json"), identity_sha256=digest(identity)))
    frontier = read(transfer.regular(point))
    n = frontier["next_layer"]
    if (frontier["identity_sha256"] != digest(identity) or type(n) is not int or not 4 <= n <= recipe.LAYERS
            or (n < recipe.LAYERS and (frontier["phase"] != "layers" or frontier["stage"] != f"boundary-{n:03}"))
            or (n == recipe.LAYERS and (frontier["phase"], frontier["stage"]) not in
                (("head", f"boundary-{n:03}"), ("encoded", None)))):
        raise ValueError("invalid continuation frontier")


@contextmanager
def session(args, identity):
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    with (root / "producer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = root / "identity.json"
        if frozen.exists():
            if read(frozen) != identity:
                raise ValueError("refusing to resume after producer identity changed")
        else:
            if set(root.iterdir()) != {root / "producer.lock"}:
                raise ValueError("unidentified state exists under a new production root")
            atomic_json(frozen, identity)
        if (root / "encoding-complete.json").exists():
            raise ValueError("this production run has already completed")
        attempt = root / "attempt.json"
        key = digest(identity)
        if attempt.exists():
            prior = read(attempt)
            if prior.get("identity_sha256") != key:
                raise ValueError("unrelated production attempt")
            if prior["status"] in ("running", "failed"):
                if args.diagnosis is None:
                    raise ValueError("resume needs the root cause and resolution for this interrupted attempt")
                check_diagnosis(prior, read(args.diagnosis), key)
                atomic_json(root / "failures" / (digest(prior) + ".json"), prior)
        current = dict(identity_sha256=key, started_at=now(), id=uuid.uuid4().hex, status="running")
        atomic_json(attempt, current)
        try:
            yield
        except BaseException as exc:
            atomic_json(attempt, current | {"status": "failed", "error": type(exc).__name__, "detail": str(exc)})
            raise
        else:
            atomic_json(attempt, current | {"status": "closed"})


class Wavefront:
    def __init__(self, args, identity):
        self.args = args
        self.identity = identity
        self.key = digest(identity)
        # Bound the caching allocator to the physical budget observed after
        # CUDA context creation, including already reserved process slabs.
        free, total = torch.cuda.mem_get_info()
        self.cuda_budget = min(total, free + torch.cuda.memory_reserved())
        torch.cuda.set_per_process_memory_fraction(self.cuda_budget / total)
        self.event("device_admission", torch_budget_bytes=self.cuda_budget,
                   driver_available_bytes=free, driver_total_bytes=total)
        self.stages = ContinuationStages(args.root / "stages", self.key, args.parent_root, args.parent_records)
        self.family = forward.load_family(args.reference, args.snapshot, "cuda:0")
        self.source = Source(args.snapshot)
        self.rows = {s: load_token_records(args.corpus, s, full=True) for s in SPLITS}
        self.counts = {s: len(self.rows[s]) for s in SPLITS}
        self.tokens = {s: sum(len(r["input_ids"]) for r in self.rows[s]) for s in SPLITS}
        self.frontier = args.root / "frontier.json"

    def disk_admission(self):
        # Old + new FP32 residual boundaries, BF16 o-input, and the FP32
        # post-attention boundary coexist until the next frontier commits.
        rows = sum(self.tokens.values())
        banks = rows * recipe.HIDDEN * (4 + 4 + 2 + 4)
        # One layer of packed expert stage plus a closed group awaiting transfer.
        layer_size = self.source.audit["payload_components"]["shared_k4"] // (recipe.LAYERS - 1)
        outer = self.source.audit["payload_components"]["shared_native"] + sum(
            r.packed_bytes(8) + r.packed_bytes(6) + 2 * r.shape[0] * r.shape[1]
            for key, r in self.source.roles.items() if key == "output.weight")
        ceiling = banks + 2 * layer_size + outer
        if shutil.disk_usage(self.args.root).free < ceiling:
            raise OSError(f"Ergo rolling run requires {ceiling} free bytes before its first layer")
        self.event("disk_admission", rolling_payload_ceiling=ceiling,
                   available_bytes=shutil.disk_usage(self.args.root).free)

    def event(self, event, **fields):
        fields.update(event=event, time=now(), identity_sha256=self.key)
        with (self.args.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(fields, sort_keys=True) + "\n")
        print(json.dumps(fields, sort_keys=True), flush=True)

    def memory(self):
        encoder = sys.modules.get("gptqmodel.exllamav3.modules.quant.exl3_lib.quantize")
        workspaces = getattr(encoder, "_workspace_buffers", {})
        free, total = torch.cuda.mem_get_info()
        allocator = torch.cuda.memory_stats()
        result = dict(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                      torch_budget_bytes=self.cuda_budget,
                      inactive_split_bytes=allocator["inactive_split_bytes.all.current"],
                      peak_inactive_split_bytes=allocator["inactive_split_bytes.all.peak"],
                      allocator_retries=allocator["num_alloc_retries"], allocator_ooms=allocator["num_ooms"],
                      cuda_reserved_bytes=torch.cuda.memory_reserved(),
                      cuda_max_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_max_reserved_bytes=torch.cuda.max_memory_reserved(),
                      cuda_free_bytes=free, cuda_total_bytes=total,
                      trellis_workspace_count=len(workspaces),
                      trellis_workspace_bytes=sum(t.numel() * t.element_size()
                                                  for pair in workspaces.values() for t in pair))
        # The 80-GiB MaxQ cap includes reclaimable page cache. Keep anonymous,
        # file and actual cgroup pressure separate from GPU reservations.
        try:
            status = Path("/proc/self/status").read_text().splitlines()
            result["host_process_bytes"] = {
                key: int(value.split()[0]) * 1024
                for line in status if ":" in line for key, value in [line.split(":", 1)]
                if key in ("VmRSS", "RssAnon", "RssFile", "VmHWM")}
            relative = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                            if line.startswith("0::"))
            cgroup = Path("/sys/fs/cgroup") / relative.lstrip("/")
            result["host_cgroup_bytes"] = {name: int((cgroup / name).read_text())
                                           for name in ("memory.current", "memory.peak")}
            for line in (cgroup / "memory.stat").read_text().splitlines():
                key, value = line.split()
                if key in ("anon", "file", "kernel", "shmem"):
                    result["host_cgroup_bytes"][key] = int(value)
        except (OSError, StopIteration, ValueError):
            # Non-v2 test environments or unavailable counters are not zeros.
            result["host_cgroup_counters_unavailable"] = True
        return result

    def allocator(self, phase, *, release=False, **fields):
        """Retire idle phase slabs only after all current-stream work is done."""
        torch.cuda.synchronize()
        memory = self.memory()
        self.event("memory_phase", phase=phase, release=release, **fields, **memory)
        if memory["cuda_max_reserved_bytes"] > self.cuda_budget:
            raise MemoryError(f"Ergo phase {phase} exceeded its measured physical device budget")
        if release:
            # This is not a compiler/JIT cache clear. Release unowned PyTorch
            # allocator slabs once at an actual phase boundary, never per expert.
            torch.cuda.empty_cache()
            self.event("memory_retired", phase=phase, **fields, **self.memory())
            torch.cuda.reset_peak_memory_stats()

    def checkpoint(self, phase, next_layer, stage, retiring):
        boundary = dict(phase=phase, next_layer=next_layer, stage=stage,
                        identity_sha256=self.key, retire=list(retiring))
        atomic_json(self.frontier, boundary)
        self.cleanup(boundary)

    def cleanup(self, boundary):
        if boundary["identity_sha256"] != self.key:
            raise ValueError("frontier does not belong to this run")
        if boundary["retire"]:
            self.stages.retire(*boundary["retire"])
            atomic_json(self.frontier, boundary | {"retire": []})

    def records(self, prefix, split, start=0):
        for index, payload in self.stages.records(f"{prefix}-{split}", device="cuda:0", start=start):
            yield index, payload["state"]

    def activate(self, prefix, produce):
        for split in SPLITS:
            def records(first, split=split):
                for index, state in produce(split, first):
                    if not torch.isfinite(state).all().item():
                        raise ValueError(f"non-finite Ergo activation in {prefix}/{split}/{index}")
                    yield index, {"state": state}
            self.stages.write_activations(f"{prefix}-{split}", records, self.counts[split])
        return [f"{prefix}-{s}" for s in SPLITS]

    def embed(self):
        def embedded(split, first):
            for ordinal in range(first, self.counts[split]):
                yield ordinal, self.family.embed(self.rows[split][ordinal]["input_ids"])
        self.activate("boundary-000", embedded)
        self.family.release_outer()
        self.allocator("embedding-retired", release=True)
        self.checkpoint("layers", 0, "boundary-000", [])

    def writer(self, label):
        return DirectMCWriter(self.args.root / "writers" / label, self.source, self.identity)

    def send(self, writer, label, build):
        # A remotely sealed group can have no local payload after a prior crash.
        # The durable transfer protocol verifies its exact receipt before retiring files.
        if label not in writer.state["groups"] or not writer.state["groups"][label].get("complete"):
            build()
        push_group(writer, label, remote_root=self.args.remote_root, remote_checkout=self.args.remote_checkout)

    def layer(self, index, previous):
        started = time.monotonic()
        label = f"layer-{index:03d}"
        self.event("layer_started", layer=index)
        module = load_core_layer(self.family, index)
        mlp = module.mlp
        data = f"layers.{index}."
        fitted, metrics, refs = [], [], {8: {}, 6: {}}

        def fit(name, weight, stream, *, down_norm=None):
            stage, packed, measured = fit_core(self.stages, data + name, weight, stream,
                                               heldout_count=self.counts["heldout"], down_norm=down_norm)
            fitted.append(stage)
            metrics.extend(measured)
            for width in refs:
                refs[width].update(packed[width])
            self.allocator("core-projection-retired", release=True, module=data + name)
            self.event("core_fit", module=data + name, elapsed_seconds=time.monotonic() - started)

        def source_rows(split):
            for ordinal, state in self.records(previous, split):
                yield ordinal, forward.attention_input(module, state)
        fit("attention.wqkv", module.self_attn.qkv_proj.weight, source_rows)

        o_inputs = label + "-o-input"
        def before_o(split, first):
            for ordinal, state in self.records(previous, split, first):
                yield ordinal, forward.output_projection_input(self.family, module, index, state)
        fitted.extend(self.activate(o_inputs, before_o))
        fit("attention.wo", module.self_attn.o_proj.weight, lambda split: self.records(o_inputs, split))

        residuals = label + "-residual"
        def post_attention(split, first):
            states = self.records(previous, split, first)
            inputs = self.records(o_inputs, split, first)
            for (idx, state), (ordinal, x) in zip(states, inputs, strict=True):
                if idx != ordinal:
                    raise ValueError("Ergo attention residual and output projection have different records")
                yield ordinal, forward.attention_residual(module, state, x)
        fitted.extend(self.activate(residuals, post_attention))

        # Read normalized FFN inputs once from the sealed residual boundary.
        # BF16 is the native branch dtype; Hessian code widens it to FP32
        # in its existing bounded products. Router slots remain token-major.
        def normalized_rows(split):
            for ordinal, state in self.records(residuals, split):
                yield ordinal, forward.feed_forward_input(module, state).reshape(-1, recipe.HIDDEN)
        if index:
            banks = {split: collect_routes(mlp, normalized_rows(split), self.tokens[split],
                                         calibration=split == "calibration") for split in SPLITS}
        else:
            banks = {split: InputBank.collect(normalized_rows(split), self.tokens[split], recipe.HIDDEN)
                     for split in SPLITS}
        def ffn_inputs(split):
            yield from banks[split].records(self.family.device)

        dense = mlp if index == 0 else mlp.shared_experts
        up = "feed_forward.up" if index == 0 else "feed_forward.shared_up_proj"
        down = "feed_forward.down" if index == 0 else "feed_forward.shared_down_proj"
        fit(up, dense.up_proj.weight, ffn_inputs)
        def activated(split):
            for ordinal, inputs in ffn_inputs(split):
                yield ordinal, dense.act_fn(dense.up_proj(inputs.unsqueeze(0)))
        fit(down, dense.down_proj.weight, activated, down_norm=(dense.norm if index else None))
        for bank in banks.values():
            bank.release_transfer()
        self.allocator("core-fit-retired", release=True, layer=index,
                       host_input_bytes=sum(b.latent.numel() * b.latent.element_size() for b in banks.values()))
        writer = self.writer(label)
        replay = None
        if index:
            def commit_experts(layer, start, stop, packed, measured):
                group = f"layer-{layer:03d}-experts-{start:03d}-{stop:03d}"
                if group in transfer.PARENT_GROUPS:
                    # The old group's exact manifest and ACK were checked at admission.
                    # Its packed stage is reused by causal replay, without resealing.
                    metrics.extend(measured)
                    return
                measured = [dict(m, prior_group_sha256=transfer.CONTINUATION["prior_group_sha256"]) for m in measured]
                if writer.state["groups"].get(group, {}).get("complete"):
                    writer.seal_expert_recipes(group, measured)
                else:
                    writer.write_experts(layer, start, stop, packed, metrics=measured)
                push_group(writer, group, remote_root=self.args.remote_root, remote_checkout=self.args.remote_checkout)
                metrics.extend(measured)
                self.event("expert_group", layer=layer, first=start, stop=stop, **self.memory())
            with ExpertSource(self.family, index) as source:
                expert_stages = fit_experts(index, mlp, ffn_inputs, self.tokens, self.stages,
                                            commit_experts, expert_source=source,
                                            route_bank=(banks["calibration"], banks["heldout"]))
                self.event("native_expert_reads", layer=index, bytes=source.read_bytes)
            fitted.extend(expert_stages)
            # The entire source-native expert pair, Hessian work and training
            # staging are out of scope before allocating the reconstructed
            # replay-only arena. No 66-GiB full output bank is allocated.
            self.allocator("expert-fit-retired", release=True, layer=index)
            replay = SlotReplay(mlp.experts, self.stages, expert_stages, index, device=self.family.device)
            self.allocator("replay-created", layer=index, replay_owners=replay.owners)
        self.send(writer, label, lambda: writer.write_block(index, k4={}, k8=refs[8], k6=refs[6]))
        following = f"boundary-{index+1:03d}"
        def next_hidden(split, first):
            bank = banks[split]
            rows = (replay.records(bank, start=first) if replay is not None else
                    ((ordinal, inputs, None) for ordinal, inputs in bank.records(self.family.device, start=first)))
            for (ordinal, state), (other, inputs, routed) in zip(self.records(residuals, split, first), rows, strict=True):
                if ordinal != other:
                    raise ValueError("Ergo FFN input/replay record order changed")
                yield ordinal, forward.feed_forward_from_inputs(module, state, inputs, routed)
        self.activate(following, next_hidden)
        replay = None
        banks.clear()
        self.family.release_layer(module)
        if len(metrics) != (8 if index == 0 else 520):
            raise ValueError(f"incorrect fitted projection count for {label}")
        atomic_json(self.args.root / "metrics" / (label + ".json"), metrics)
        elapsed = time.monotonic() - started
        atomic_json(self.args.root / "timing" / (label + ".json"),
                    dict(layer=index, elapsed_seconds=elapsed, encode_operations=len(metrics), completed_at=now()))
        self.checkpoint("layers" if index+1 < recipe.LAYERS else "head", index+1, following,
                        fitted + [f"{previous}-{s}" for s in SPLITS])
        self.event("layer_complete", layer=index, elapsed_seconds=elapsed, encodes=len(metrics))

    def head(self, previous):
        self.family.load_final()
        norm, head = self.family.outer
        def normalized(split):
            for ordinal, state in self.records(previous, split):
                yield ordinal, norm(state).to(head.weight.dtype)
        stage, refs, metrics = fit_core(self.stages, "output", head.weight, normalized,
                                        heldout_count=self.counts["heldout"], head=True)
        writer = self.writer("outer")
        self.send(writer, "outer", lambda: writer.write_block(None, k4={}, k8=refs[8], k6=refs[6]))
        atomic_json(self.args.root / "metrics/outer.json", metrics)
        self.family.release_final()
        self.checkpoint("encoded", recipe.LAYERS, None, [stage, *[f"{previous}-{s}" for s in SPLITS]])

    def run(self):
        if not self.frontier.exists():
            self.disk_admission()
            self.embed()
        point = read(self.frontier)
        self.cleanup(point)
        end = 2 if self.args.qualify_first_two_layers else recipe.LAYERS
        if self.args.qualify_first_two_layers and point["next_layer"] > end:
            raise ValueError("qualification requires the initial production layers")
        for index in range(point["next_layer"], end):
            self.layer(index, f"boundary-{index:03d}")
            self.allocator("layer-retired", release=True, layer=index)
        point = read(self.frontier)
        if self.args.qualify_first_two_layers:
            if (point["phase"] != "layers" or point["next_layer"] != 2 or point["stage"] != "boundary-002"
                    or point["retire"] or point["identity_sha256"] != self.key):
                raise ValueError("two-layer qualification lacks its durable causal boundary")
            atomic_json(self.args.root / "initial-layers-complete.json", dict(
                frontier=point, completed_at=now(), measured_operations=528,
                torch_budget_bytes=self.cuda_budget))
            self.event("initial_layers_complete", next_layer=2)
            return
        if point["phase"] == "head":
            self.head(point["stage"])
        point = read(self.frontier)
        if point["phase"] != "encoded" or point["retire"]:
            raise ValueError("Ergo encoding lacks a committed final frontier")
        operations = sum(len(read(self.args.root / "metrics" / f"layer-{i:03d}.json")) for i in range(recipe.LAYERS))
        operations += len(read(self.args.root / "metrics/outer.json"))
        if operations != self.source.audit["encode_operations"]:
            raise ValueError("final Ergo metrics disagree with the audited matrix inventory")
        atomic_json(self.args.root / "encoding-complete.json", dict(status="passed", identity_sha256=self.key,
                    source_revision=recipe.SOURCE_REVISION, layers=recipe.LAYERS, encode_operations=operations,
                    completed_at=now()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "corpus", "preflight", "down-qualification", "root", "remote-root", "remote-checkout", "extension"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--qualify-first-two-layers", action="store_true",
                        help="Seal the first dense and routed layers, retaining the resumable production frontier")
    parser.add_argument("--diagnosis", type=Path)
    parser.add_argument("--parent-root", type=Path, required=True)
    args = parser.parse_args()
    args.parent_root = args.parent_root.resolve(strict=True)
    root = args.root.resolve()
    if (root == args.parent_root or root in args.parent_root.parents or args.parent_root in root.parents
            or args.qualify_first_two_layers):
        parser.error("continuation requires a disjoint new production root at boundary 004")
    with (args.parent_root / "producer.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        args.parent_records = parent_records(args.parent_root)
        seals = producer_prefix(args.parent_root)
        with transfer.remote("prefix", args.remote_checkout, args.remote_root) as (_, reply):
            if transfer.read(reply) != seals:
                raise ValueError("receiver and producer frozen prefixes differ")
        identity = frozen_identity(args)
        with session(args, identity):
            start_continuation(root, args.parent_root, identity, args.parent_records)
            runner = Wavefront(args, identity)
            try:
                runner.run()
            except Exception:
                try:
                    runner.event("failure_memory", **runner.memory())
                except (OSError, RuntimeError):
                    pass  # Keep the original numerical, CUDA or I/O failure.
                raise


if __name__ == "__main__":
    main()
