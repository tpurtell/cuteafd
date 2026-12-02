"""Pinned producer and private raptor coordinator for the full Inkling MUL1 quant."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import time
from types import SimpleNamespace

from .activation_transfer import JobSession, Producer, REMOTE, immutable, real_directory, watch
from .corpus import CONTRACT, EXACT_NATIVE_LENGTHS, SCHEMA
from .frontier import Frontier
from .manifest_reader import CachedReader, ManifestSource
from .pilot import BARS, FORK_PIN, SOURCE_MANIFEST_SHA, verify_code_kit
from .shard_cache import ShardCache
from .source_manifest import REPO, REVISION, canonical, sha
from .storage_plan import CACHE_LIMIT, full_run_plan, group_inventory
from .weight_transfer import RemoteWriter

TOKENS = 2135516
TRANSFORMERS_PIN = "62d7ebd7de4938e072b7aaeb881593b79dc56835"


def approved_run(kit):
    """Load only noncredential handoff parameters from the locally sealed kit."""
    cfg = json.loads((kit / "input/approved-run.json").read_bytes())
    if (set(cfg) != {"repo", "initial_commit", "corpus_manifest_sha256"}
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cfg["repo"])
            or cfg["repo"] == REPO or not re.fullmatch(r"[0-9a-f]{40}", cfg["initial_commit"])
            or not re.fullmatch(r"[0-9a-f]{64}", cfg["corpus_manifest_sha256"])):
        raise ValueError("invalid sealed staging parameters")
    return cfg


def inputs(kit, manifest_sha):
    code = verify_code_kit(kit, kit / "code-manifest.json", manifest_sha)
    cfg = approved_run(kit)
    source = (kit / "input/source-manifest.json").read_bytes()
    corpus = (kit / "input/corpus/manifest.json").read_bytes()
    if sha(source) != SOURCE_MANIFEST_SHA or sha(corpus) != cfg["corpus_manifest_sha256"]:
        raise ValueError("source or full approved corpus manifest differs")
    m = json.loads(corpus)
    if (m["calibration_mode"] != "full" or m["components"]["long_context"]["tokens"] != 311413
            or m["splits"]["calibration"]["tokens"] != TOKENS or m["splits"]["calibration"]["count"] != 1834):
        raise ValueError("production calibration record or token extent differs")
    identity = dict(schema="inkling2-colab-full-v1", codebook="mul1", codebook_multiplier=0x83DCD12D,
                    engine_commit=code["engine_commit"], code_manifest_sha256=manifest_sha, fork_pin=FORK_PIN,
                    transformers_pin=TRANSFORMERS_PIN, corpus_manifest_sha256=cfg["corpus_manifest_sha256"],
                    private_destination={"repo":cfg["repo"], "initial_commit":cfg["initial_commit"]},
                    source_manifest_sha256=SOURCE_MANIFEST_SHA, source_revision=REVISION,
                    dataset=m["dataset"], calibration_tokens=TOKENS, calibration_records=1834,
                    seed=787, sigma=.025, accumulation="bounded-f64-covariance",
                    routing="native-top8-rank9-16-recovery-ascending-expert-f32",
                    mtp="last-complete-block-eight-target-taps", upstream_core_bits=8)
    return json.loads(source), identity


def records(kit, split):
    from panel_corpus import load_token_records
    return load_token_records(kit / "input/corpus", split, schema=SCHEMA,
                              contract=dict(CONTRACT, exact_native_lengths=EXACT_NATIVE_LENGTHS), full=True)


def direct(output, source, identity):
    from inkling2.export import DirectMCWriter
    class Mul1Writer(DirectMCWriter):
        prove_shared_source = True
    return Mul1Writer(output, source.snapshot, REPO, REVISION, identity, source.as_inventory())


class Progress:
    def __init__(self, root):
        self.root = root
    def emit(self, event, **fields):
        line = json.dumps(dict(time=time.time(), event=event, **fields), allow_nan=False)
        with (self.root / "progress.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)


def run_gpu(kit, source_manifest, identity, *, pilot_receipt):
    import torch
    from . import numerical, recipe
    from .drafter import finish_head, run_drafter, write_native
    from .target import Target
    from kimi_k3.uniform_k2.storage import atomic_json
    receipt = json.loads(pilot_receipt.read_bytes())
    sealed = json.loads((kit / "input/pilot-identity.json").read_bytes())
    if (receipt.get("status") != "passed" or receipt.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA
            or any(receipt.get(k) != v for k,v in sealed.items()) or receipt.get("fork_pin") != FORK_PIN):
        raise ValueError("full quant requires the exact successful pilot receipt")
    if os.environ.get("INKLING_GPTQMODEL_ROOT") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("unexpected quantizer root or device count")
    device = "cuda:0"
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor) != (12, 0) or properties.total_memory < 90 << 30:
        raise ValueError("full quant requires the qualified 96 GB G4")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    root = real_directory(REMOTE)
    lock = (root / "producer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    immutable(root / "identity.json", canonical(identity) + b"\n")
    data = records(kit, "calibration")
    records(kit, "heldout")
    if not numerical.fork_module("exllamav3.ext").prewarm_exllamav3_extension():
        raise RuntimeError("pinned quantizer extension failed prewarm")
    cache = ShardCache(root / "public-source", source_manifest, budget_bytes=CACHE_LIMIT, reserve_bytes=8 << 30)
    source = ManifestSource(source_manifest, cache)
    recipe.validate_geometry(source)
    native = numerical.fork_module("utils.inkling2_core")
    reader = CachedReader(source.reader(native.SourceReader))
    model = native.Inkling2Reference(reader, device=device)
    writer = RemoteWriter(direct(root / "output", source, identity), root / "handoff", sha(canonical(identity)))
    producer = Producer(root, identity)
    target = Target(root, identity, source, reader, model, data, device, writer, producer, Progress(root))
    from .resume import obtain
    frontier, resume = obtain(producer, writer)
    if not resume["head_complete"]:
        if "boundary-000" not in resume["stages"]:
            frontier = target.initialize()
        else:
            for name in frontier.required_stages():
                producer.restore(target.stages, name)
        while frontier.next_layer < 48:
            frontier = target.layer(frontier)
        finish_head(target, frontier)
    if resume["mtp_complete"] < 5:
        run_drafter(target, completed=resume["mtp_complete"],
                    initial_committed="mtp-boundary-000" in resume["stages"])
    write_native(target)
    labels = list(group_inventory(source))
    if any(not writer.group_complete(label) for label in labels):
        raise ValueError("full quant is missing private group acknowledgements")
    atomic_json(root / "encoded.json", dict(identity=identity, groups=labels, ready_for_local_validation=True))
    print("INKLING_ENCODED", sha(canonical(identity)), flush=True)


def host_watch(kit, source_manifest, identity, args):
    from huggingface_hub import HfApi
    from .private_staging import HubTransport, PrivateStage
    from . import recipe
    backing = real_directory(args.backing)
    run_hash = sha(canonical(identity))
    run_root = real_directory(backing / run_hash)
    lock = (run_root / "host.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = ManifestSource(source_manifest, SimpleNamespace(manifest=source_manifest, root=Path(REMOTE)/"public-source"))
    recipe.validate_geometry(source)
    writer = direct(run_root / "output", source, identity)
    stager = PrivateStage(HubTransport(HfApi()), identity["private_destination"]["repo"], writer.identity, run_root/"private-journal",
                          writer.output, initial_commit=identity["private_destination"]["initial_commit"], confirmed_private=True)
    if args.mode == "host-finish":
        from .finish import finalize
        finalize(kit, source, identity, backing, stager)
    else:
        watch(JobSession(args.state, args.job_id), backing, run_hash, stager)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--code-manifest-sha256", required=True)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify")
    gpu = sub.add_parser("produce")
    gpu.add_argument("--pilot-receipt", required=True, type=Path)
    watch_p = sub.add_parser("host-watch")
    watch_p.add_argument("--backing", required=True, type=Path)
    watch_p.add_argument("--state", required=True, type=Path)
    watch_p.add_argument("--job-id", required=True, type=int)
    fin = sub.add_parser("host-finish")
    fin.add_argument("--backing", required=True, type=Path)
    args = p.parse_args()
    kit = args.kit.resolve()
    source, identity = inputs(kit, args.code_manifest_sha256)
    if args.mode == "produce":
        run_gpu(kit, source, identity, pilot_receipt=args.pilot_receipt)
    elif args.mode in ("host-watch","host-finish"):
        host_watch(kit, source, identity, args)
    else:
        from . import recipe
        from .drafter import finish_head, run_drafter
        from .target import Target
        from inkling2.export import DirectMCWriter
        from .activation_transfer import JobSession
        data = records(kit, "calibration")
        held = records(kit, "heldout")
        inventory = ManifestSource(source, SimpleNamespace(manifest=source, root=Path(REMOTE)/"public-source"))
        recipe.validate_geometry(inventory)
        plan = full_run_plan(inventory, TOKENS, len(data), 252950949888, reserve_bytes=8<<30)
        if plan["g4_peak_bytes"] > plan["g4_disk_bytes"]:
            raise ValueError("full production disk plan exceeds provisioned G4")
        print(json.dumps(dict(run_sha256=sha(canonical(identity)), heldout=len(held), **plan)))


if __name__ == "__main__":
    main()
