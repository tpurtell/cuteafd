"""Bounded layer-zero MUL1 sample using the pinned real pilot corpus.

Not a full layer/quality verdict, not a production quantizer and never a
publisher. The Colab supervisor must impose the separate wall/CU ceiling.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .source_manifest import REVISION, canonical, sha

MAX_RECORD_TOKENS = 2048
CORE = "model.llm.layers.0.attn.wr_du"
BARS = {4: 1e-2, 6: 1e-3, 8: 1e-4}
SOURCE_MANIFEST_SHA = "822d26e2cf6a3058b0b6a33077081c7a9c757daf2da84a421c468ff1fdcae57f"
FORK_PIN = "f7d0ca40783d7ae801f1dc58fe88c9227584643d"


def choose(records, component, count):
    picked = [row for row in records if row["component"] == component
              and 8 <= len(row["input_ids"]) <= MAX_RECORD_TOKENS][:count]
    if len(picked) != count:
        raise ValueError("pilot corpus does not contain required whole real records")
    return picked


def prepare_selection(root, output):
    from panel_corpus import load_token_records, default_dataset
    from .corpus import SCHEMA, CONTRACT

    raw = (Path(root) / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("calibration_mode") != "subset"
            or manifest["source"]["revision"] != REVISION
            or set(manifest["components"]) != {"agentic", "exl3_standard"}):
        raise ValueError("pilot only accepts exact declared nonproduction subset")
    options = dict(schema=SCHEMA, contract=CONTRACT, dataset=default_dataset(), full=False)
    cal = load_token_records(root, "calibration", **options)
    held = load_token_records(root, "heldout", **options)
    selected = {"calibration": choose(cal, "agentic", 2) + choose(cal, "exl3_standard", 1),
                "heldout": choose(held, "agentic", 2)}
    result = {"schema": "inkling2-colab-layer0-pilot-input-v1", "source_revision": REVISION,
              "prepared_manifest_sha256": sha(raw), "production": False, "splits": selected}
    with Path(output).open("xb") as stream:
        stream.write(canonical(result) + b"\n")
    print(json.dumps({k: [{"id": r["id"], "component": r["component"], "tokens": len(r["input_ids"])}
                         for r in v] for k, v in selected.items()}, indent=2))
    return result


def verify_selection(raw, digest):
    value = json.loads(raw)
    if (sha(raw) != digest or value["schema"] != "inkling2-colab-layer0-pilot-input-v1"
            or value["source_revision"] != REVISION or value["production"] is not False):
        raise ValueError("pilot input identity differs")
    splits = value["splits"]
    if set(splits) != {"calibration", "heldout"}:
        raise ValueError("pilot split inventory differs")
    if [r["component"] for r in splits["calibration"]] != ["agentic", "agentic", "exl3_standard"] or [
            r["component"] for r in splits["heldout"]] != ["agentic", "agentic"]:
        raise ValueError("pilot component inventory differs")
    all_ids = [r["id"] for rows in splits.values() for r in rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("pilot uses repeated record identities")
    for rows in splits.values():
        for r in rows:
            if not 8 <= len(r["input_ids"]) <= MAX_RECORD_TOKENS or any(
                    type(i) is not int or i < 0 for i in r["input_ids"]):
                raise ValueError("pilot input exceeds bounded record shape")
    return value


def verify_code_kit(root, manifest_path, expected_sha):
    from .bundle import regular
    from .shard_cache import digest_file
    raw = Path(manifest_path).read_bytes()
    doc = json.loads(raw)
    if (sha(raw) != expected_sha or doc.get("schema") != "inkling2-colab-code-kit-v1"
            or doc.get("fork_pin") != FORK_PIN):
        raise ValueError("pilot code kit identity differs")
    root = Path(root).absolute()
    manifest_path = Path(manifest_path).absolute()
    if root.resolve() != root or manifest_path.parent != root:
        raise ValueError("pilot code manifest must reside at the sealed kit root")
    found = set()
    for path in root.rglob("*"):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError("unexpected pilot kit filesystem leaf")
        if path.is_file() and path != manifest_path:
            found.add(path.relative_to(root).as_posix())
    if found != set(doc["files"]):
        raise ValueError("pilot code kit contains unsealed or missing files")
    for name, record in doc["files"].items():
        path = regular(root, name)
        if path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]:
            raise ValueError("pilot code kit file differs: " + name)
    return doc


def run(args):
    import torch
    import torch.nn.functional as F
    from hy4_flash.storage import Stages
    from inkling2.pilot import _nmse

    from .attention_bank import PendingAttentionBank, collect_attention_routes
    from . import experts, numerical, recipe
    from .manifest_reader import ManifestSource, CachedReader
    from .shard_cache import ShardCache, atomic_json

    if args.root.exists():
        raise ValueError("pilot output must be a new task directory")
    if os.getenv("INKLING_GPTQMODEL_ROOT"):
        raise ValueError("pilot rejects an alternate unsealed GPTQModel root")
    kit = verify_code_kit(Path(__file__).resolve().parents[2], args.code_manifest, args.code_manifest_sha256)
    manifest_raw = args.manifest.read_bytes()
    if sha(manifest_raw) != SOURCE_MANIFEST_SHA:
        raise ValueError("source manifest identity differs")
    manifest = json.loads(manifest_raw)
    selection = verify_selection(args.selection.read_bytes(), args.selection_sha256)
    vocab = manifest["metadata"]["config.json"]["json"]["text_config"]["vocab_size"]
    if any(t >= vocab for rows in selection["splits"].values() for row in rows for t in row["input_ids"]):
        raise ValueError("pilot token outside native vocabulary")
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("pilot requires one isolated NVIDIA accelerator")
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (12, 0) or props.total_memory < 90 * (1 << 30):
        raise ValueError("pilot requires reviewed G4 SM120 memory class")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    args.root.mkdir(mode=0o700, parents=True)
    report = {"schema": "inkling2-colab-layer0-mul1-pilot-v1", "status": "running",
              "scope": "one core K8/K6 and one selected expert K4 gate/up/down; partial K8 attention, no full layer verdict",
              "source_manifest_sha256": SOURCE_MANIFEST_SHA, "selection_sha256": args.selection_sha256,
              "fork_pin": FORK_PIN, "engine_commit": kit["engine_commit"],
              "code_manifest_sha256": args.code_manifest_sha256,
              "checks": [], "gpu": props.name, "published": False}
    start = time.monotonic()
    def check(event, **fields):
        report["checks"].append(dict(event=event, elapsed=time.monotonic()-start,
                                     cuda_allocated=torch.cuda.memory_allocated(),
                                     cuda_reserved=torch.cuda.memory_reserved(), **fields))
        atomic_json(args.root / "result.json", report)

    check("runtime_verified", torch=torch.__version__, cuda=torch.version.cuda)
    # Extension import/build first: don't transfer a large public shard to a
    # VM whose pinned quantizer stack cannot load. The supervisor bounds it.
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True, timeout=15).strip()
    quantizer = numerical.fork_module("utils.glm5_core")._quantizer()
    if not callable(quantizer.quantize_exl3):
        raise ValueError("pinned EXL3 constructor unavailable")
    # The pinned extension uses lazy torch.ops loading; import alone is not
    # compilation proof. Explicitly load it under the supervisor ceiling.
    if not numerical.fork_module("exllamav3.ext").prewarm_exllamav3_extension():
        raise ValueError("pinned EXL3 extension could not prewarm")
    check("quantizer_loaded", nvcc=nvcc)
    cache = ShardCache(args.root / "public-source", manifest, budget_bytes=64 << 30, reserve_bytes=8 << 30)
    source = ManifestSource(manifest, cache)
    recipe.validate_geometry(source)
    native = numerical.fork_module("utils.inkling2_core")
    reader = CachedReader(source.reader(native.SourceReader))
    ref = native.Inkling2Reference(reader, device=device)
    states = {}
    cal = selection["splits"]["calibration"]
    held = selection["splits"]["heldout"]
    with cache.phase(source.phase_shards(0) | source.phase_shards("initialize"), reserve_bytes=16 << 30):
        check("source_admitted", cache_bytes=cache._physical_bytes())
        for split, records in selection["splits"].items():
            states[split] = [(n, ref.start(torch.tensor(r["input_ids"], dtype=torch.int64, device=device)))
                             for n, r in enumerate(records)]
        acc = numerical.covariance_accumulator(4608, device=str(device))
        for _, state in states["calibration"]:
            acc.add(ref.attention_inputs(state, 0)[CORE+".weight"])
        hessian = experts.raw_hessian(acc, 0)
        del acc
        weight = reader.tensor(CORE+".weight", device=device)
        held_x = ref.attention_inputs(states["heldout"][0][1], 0)[CORE+".weight"][:64]
        replacements = {}
        for bits in (8, 6):
            packed, metrics, evidence = numerical.quantize_projection(weight, hessian, bits=bits, device=str(device))
            numerical.validate_projection(packed, list(weight.shape))
            dense = numerical.reconstruct_projection(packed, list(weight.shape), device=str(device), dtype=torch.bfloat16)
            nmse = _nmse(weight, dense, held_x)
            check("core_arm", module=CORE, bits=bits, heldout_nmse=nmse, bars=BARS[bits],
                  heldout_rows=len(held_x), metrics=metrics, evidence=evidence)
            if nmse > BARS[bits]:
                raise ValueError("core heldout gate failed")
            if bits == 8:
                replacements[CORE+".weight"] = dense
            del packed, dense
        del weight, hessian
        def hook(name, x, w):
            return F.linear(x.to(replacements[name].dtype), replacements[name]).to(x.dtype) if name in replacements else None
        lengths = [len(r["input_ids"]) for r in cal]
        bank = PendingAttentionBank(lengths, budget_bytes=sum(lengths)*4608*2)
        cal_routes = experts.InklingRoutes(collect_attention_routes(states["calibration"], bank, ref, 0, hook, experts.router),
                                         384, sum(lengths), device="cpu", recover=True)
        def held_routes():
            for index, state in states["heldout"]:
                attn, _ = ref.attention(state, 0, hook)
                _, latent = ref.attention_finish(state, attn, 0)
                yield index, experts.router(ref, 0, latent)
        held_routes = experts.InklingRoutes(held_routes(), 384, sum(len(r["input_ids"]) for r in held), device="cpu")
        counts = [(min(len(cal_routes.expert(e)[0]), len(held_routes.expert(e)[0])), -e) for e in range(384)]
        common, neg_expert = max(counts)
        if common == 0:
            raise ValueError("no expert with genuine natural rows in both splits")
        expert = -neg_expert
        check("route_capture", expert=expert, pending_attention_host_bytes=bank.bytes,
              natural_cal=len(cal_routes.expert(expert)[0]), natural_held=len(held_routes.expert(expert)[0]))
        # The first layer shares its query/expert shard; future target layers
        # can unpin the query shard after this stage. No private HF mutation.
        del replacements, states
        reader.clear()
    with cache.phase(source.phase_shards(("experts", 0)), reserve_bytes=16 << 30):
        store = Stages(args.root/"packed", report["selection_sha256"])
        phase = experts.ExpertPhase(reader, ref, cal_routes, store, layer=0, device=device,
                                    progress=lambda event, **fields: check(event, **fields))
        metrics = []
        packed = phase.encode_one(expert, metrics)
        stage = "pilot-expert"
        store.write_batches(stage, [(0, packed)], {"metrics": metrics})
        first = phase.combined.clone()
        phase.combined.zero_()
        phase.replay_one(expert, stage, 0)
        if not torch.equal(first.view(torch.uint8), phase.combined.view(torch.uint8)):
            raise ValueError("sealed selected expert replay differs from first ordered sum")
        check("expert_exact_replay", expert=expert, metrics=metrics)
        names = experts.expert_names(0, expert)
        rows, gamma = held_routes.expert(expert)
        rows, gamma = rows[:64], gamma[:64].to(device)
        x = numerical.mxfp8_qdq(held_routes.latent[rows].to(device, dtype=torch.bfloat16))
        prefix = "model.llm.layers.0.mlp.experts."
        gate, up = (experts.reconstruct(packed, n, [2304,4608], device) for n in names[:2])
        down = experts.reconstruct(packed, names[2], [4608,2304], device)
        down_input = phase.activated(x, gamma, gate, up)
        for role, name, w, activations in zip(("gate","up","down"), names, (gate,up,down),
                                            (x,x,down_input), strict=True):
            native_weight = reader.expert(prefix+("w2_weight" if role=="down" else "w13_weight"),
                                          expert, projection=role, device=device)
            nmse = _nmse(native_weight,w,activations)
            check("expert_heldout", module=name, bits=4, heldout_rows=len(rows), heldout_nmse=nmse, bars=BARS[4])
            if nmse > BARS[4]:
                raise ValueError("expert heldout gate failed")
        report["status"] = "passed"
        report["cuda_peak_allocated"] = torch.cuda.max_memory_allocated()
        report["cuda_peak_reserved"] = torch.cuda.max_memory_reserved()
        report["source_cache_bytes"] = cache._physical_bytes()
        report["elapsed_seconds"] = time.monotonic()-start
        atomic_json(args.root/"result.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    choose_p = sub.add_parser("select")
    choose_p.add_argument("--corpus", type=Path, required=True)
    choose_p.add_argument("--output", type=Path, required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--selection", type=Path, required=True)
    run_p.add_argument("--selection-sha256", required=True)
    run_p.add_argument("--code-manifest", type=Path, required=True)
    run_p.add_argument("--code-manifest-sha256", required=True)
    run_p.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "select":
        prepare_selection(args.corpus, args.output)
    else:
        try:
            run(args)
        except BaseException as error:
            receipt = args.root / "result.json"
            if receipt.is_file():
                from .shard_cache import atomic_json
                report = json.loads(receipt.read_text())
                report["status"] = "failed"
                report["error"] = f"{type(error).__name__}: {error}"
                atomic_json(receipt, report)
            raise


if __name__ == "__main__":
    main()
