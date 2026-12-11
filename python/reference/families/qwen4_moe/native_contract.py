"""Raw evidence and package contract for the Qwen4 true-length native F32 route."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from fidelity_windows import validate_native_standard_panel

from . import native_metrics as nm, native_sparse as sparse, sources
from .qualification import IDENTITY, digest

ROOT_ARITHMETIC = {"source":"Pinned Transformers Qwen4 MoE text source with unmodified vendor eager operators",
                   "arithmetic":"Original BF16 values promoted to IEEE F32; true-length native decoder and full rank-three head",
                   "checkpoint_dtype":"bfloat16","compute_dtype":"float32","expert_arithmetic":"native_f32_index_add",
                   "ple_arithmetic":"exact_bf16_to_f32","geometry":nm.GEOMETRY}

PROOF_FIELDS = {"schema","family","checkpoint","set_sha256","snapshot_identity","arithmetic_path_sha256",
                "cast_ledger_sha256","completed_layers","metric_spec","limits","same_length_replay",
                "cross_length_agreement","native_sparse_qsa","cast_trace","longest_window_fit","windows","passed"}
EXCLUDES = {"fixed_rows","official_forward","prefix_qualification","independent_windows","official_full"}


def file_sha(name):
    return sources.sha256(Path(__file__).with_name(name))


def native_sources():
    import layer_major
    paths = {name:file_sha(name) for name in ("native_runner.py","native_metrics.py","native_sparse.py",
                                              "native_contract.py","f32_golden.py","model.py","sources.py")}
    paths["layer_major.py"] = sources.sha256(layer_major.__file__)
    from . import stage2_probes
    from ..muse_spark import model as checkpoint_reader
    paths["cast_observer.py"] = sources.sha256(stage2_probes.__file__)
    paths["checkpoint_reader.py"] = sources.sha256(checkpoint_reader.__file__)
    raw = Path(__file__).with_name("f32_golden.py").read_bytes()
    decoder = raw[raw.index(b"    def tensors("):raw.index(b"    def payload_verification_receipt(")]
    if (hashlib.sha256(decoder).hexdigest() != "a356a2943befdbfa75d15966b6c8c1790b3a635e26de2d3bf0739004acd672ef"
            or paths["model.py"] != "c4fbe20a4c1b8bb5b799957c0e49dc1c7521ee02da762a280fc389b35333f4d1"):
        raise ValueError("original #10616 decoder, head or BF16 storage arithmetic changed")
    return {"arithmetic_path_sha256":digest(paths),"native_execution_sources":paths,
            "cast_ledger_sha256":file_sha("native-f32-cast-ledger.json")}


def inputs(root, panel, *, approved=None, inventory=None):
    """Bind input-only identities before fit. Scored artifacts never enter this manifest."""
    from . import qualification as q, hosted_text
    from .legacy import validate_hosted_context
    golden = Path(root)/"golden"
    directory = golden/"evidence"
    path, sha = q.evidence_file(directory,"evidence-manifest.json",inventory,root=Path(root))
    packet = json.loads(path.read_bytes())
    if (approved is not None and approved != sha or packet.get("schema") != "cuteafd.qwen4_moe.native-inputs/1"
            or packet.get("set_sha256") != panel["set_sha256"]):
        raise ValueError("native input manifest identity differs")
    files = packet["files"]
    archive_files = {"agreement.json", "archive-SHA256SUMS", "raw-windows.json", "native-short.json", "original-hidden.json",
                     "native-cross-length.json", "natural-routes-l22.json", *(key + ".f32" for key in nm.ARCHIVE)}
    required = {"lfs-lock.json", "runtime-lock.json", "legacy-context.json", "hosted-policy.json", "hosted-generation.json",
                *("native-archive/" + name for name in archive_files),
                *("hosted-tokenizer/" + name for name in {*IDENTITY["tokenizer_files"], "config.json"})}
    if {row["path"] for row in files} != required:
        raise ValueError("unexpected native input evidence files")
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file() and p!=path}
    if len(files)!=len(actual) or {row["path"] for row in files}!=actual:
        raise ValueError("incomplete or duplicated native evidence inventory")
    hashes = {}
    for entry in files:
        p,s = q.evidence_file(directory,entry["path"],inventory,root=Path(root))
        if s != entry["sha256"] or p.stat().st_size != entry["bytes"]:
            raise ValueError("native input file differs")
        hashes[entry["path"]] = s
    def read(name):
        return hosted_text.unique_json(nm.checked_file(directory,name).read_bytes())
    lfs, runtime = read("lfs-lock.json"), read("runtime-lock.json")
    binding = {"lfs_lock_sha256":hashes["lfs-lock.json"],"runtime_lock_sha256":hashes["runtime-lock.json"]}
    if binding != {"lfs_lock_sha256":"50244a27bbac855e7a335b5c2d088cfdd3de0f67359df74c83127b93cc02cc02",
                   "runtime_lock_sha256":"ebc020b6919e7df2ceb32bd099f37bbf707a9a06b5badad4be1a239797f5af24"}:
        raise ValueError("native runtime must match archived source")
    base = q.expected_base_source(lfs,runtime,binding)
    legacy = read("legacy-context.json")
    validate_hosted_context(legacy, IDENTITY, hashes["legacy-context.json"])
    window = panel["windows"][0]
    if (len(panel["windows"])!=64 or window["id"]!="legacy" or window["tokens"]!=legacy["windows"][0]["tokens"]
            or legacy["reference_snapshot"]!=IDENTITY or window["provenance"]["sha256"]!=hashes["legacy-context.json"]):
        raise ValueError("native panel legacy context differs")
    fixture = next(w["tokens"] for w in legacy["windows"] if w["id"] == "legacy_prefix_context")
    if any(digest(fixture[:length]) != sha for length, _, _, sha in nm.ARCHIVE.values()):
        raise ValueError("archived true-length fixture differs from original common token prefix")
    nm.archived_arrays(directory / "native-archive")
    nm.staged_agreement(directory / "native-archive")
    validate_native_standard_panel(panel)
    counts = q.validate_hosted_own_text(panel)
    hosted = hosted_text.validate_receipts(directory,panel,read("hosted-policy.json"),read("hosted-generation.json"))
    generation = {"hosted_policy_file_sha256":hashes["hosted-policy.json"],
                  "hosted_receipts_sha256":hashes["hosted-generation.json"],**hosted}
    versions = native_sources()
    base["cast_ledger_sha256"] = versions["cast_ledger_sha256"]
    payload = {"schema":"cuteafd.qwen4_moe.payload-verification/1", "binding":base,
               "all_shards_verified":True, "shards":33, "bytes":113646722552}
    source = {**base,**versions,"payload_receipt_sha256":digest(payload),**generation,"legacy_context_sha256":hashes["legacy-context.json"],
              "evidence_manifest_sha256":sha,"qualification_source_sha256":sources.sha256(q.__file__)}
    gates = {"arithmetic":{"dtype":"float32",**q.DETERMINISM},"payload_verified":True,"payload_shards":33,
             "generated_per_half":counts,"probe_compute_capability":[12,1],**generation}
    return source,gates,runtime


def longest(panel):
    windows = panel["windows"]
    length = max(len(w["tokens"]) for w in windows)
    ids = [w["id"] for w in windows if len(w["tokens"])==length]
    if not sparse.FIRST < length <= 16384:
        raise ValueError("native fit needs active sparse selection within the Standard-v2 cap")
    return ids[0],ids,length


def window_proof(window, ordinal, sha):
    length = len(window["tokens"])
    start = window["score_from"]
    return {"id":window["id"],"ordinal":ordinal,"input_length":length,"head_rows":length,"completed_layers":40,
            "tokens_sha256":digest(window["tokens"]),"roles_sha256":digest(window["roles"]),"score_from":start,
            "positions_sha256":digest(list(range(start,length))),"dtype":"<f4","shape":[length-start,nm.VOCAB],
            "bytes":4*(length-start)*nm.VOCAB,"logits_sha256":sha,"path":f"windows/{window['id']}/logits.bin"}


def fit_paths(window_id):
    return {"window_meta":f"windows/{window_id}/meta.json", "tokens":f"windows/{window_id}/tokens.bin",
            "cast":"native-fit/cast.json", "sparse":"native-fit/sparse.json",
            "cast_observations":"native-fit/cast-observations.json"}


def fit_artifacts(golden, window):
    files = {key:sources.sha256(nm.checked_file(golden, path)) for key,path in fit_paths(window["id"]).items()}
    token_bytes = np.asarray(window["tokens"], dtype="<i4").tobytes()
    if files["tokens"] != hashlib.sha256(token_bytes).hexdigest():
        raise ValueError("retained native fit tokens differ")
    return files


def cast_summary(layers, ple_layer_ids):
    if [row["layer"] for row in layers] != list(range(40)):
        raise ValueError("native cast trace lacks complete layer coverage")
    summary = []
    for row in layers:
        index = row["layer"]
        observed = row["observations"]
        names = {item["name"] for item in observed}
        required = {"decoder", "mlp", "mlp.experts", "mlp.gate", "attn_hyper_connection", "mlp_hyper_connection",
                    "self_attn" if index in sparse.LAYERS else "linear_attn"}
        # The pinned vendor constructor compares layer_idx + 1 with config.ple_layer_ids.
        if index + 1 in ple_layer_ids:
            required.add("ple")
        if (len(names) != len(observed) or not required <= names or any(
                item["dtype"] != "float32" or type(item["count"]) is not int or item["count"] <= 0
                for item in observed)):
            raise ValueError(f"native cast observations differ at layer {index}")
        summary.append({"layer":index, "float_outputs":sum(item["count"] for item in observed), "dtype":"float32"})
    return summary


def validate_fit(fit,panel,source,sha):
    first, ids, length = longest(panel)
    window=next(w for w in panel["windows"] if w["id"]==first)
    expected={"schema":"cuteafd.qwen4_moe.native-fit/1","window_id":first,"tie_ids":ids,"input_length":length,
              "set_sha256":panel["set_sha256"],"arithmetic_path_sha256":source["arithmetic_path_sha256"],
              "source_pin_sha256":digest(source), "tokens_sha256":digest(window["tokens"]),"logits_sha256":sha,"completed_layers":40,"passed":True}
    if any(fit.get(k)!=v for k,v in expected.items()) or not sources.digest_is_sha256(sha):
        raise ValueError("incorrect longest-window fit binding")
    artifacts = fit["artifacts"]
    if set(artifacts) != set(fit_paths(first)) or not all(map(sources.digest_is_sha256, artifacts.values())):
        raise ValueError("incomplete retained fit artifacts")
    seconds=fit["seconds"]
    if (not math.isfinite(seconds) or seconds<=0 or fit["seconds_per_input_token"]!=seconds/length
            or fit["input_tokens_per_second"]!=length/seconds):
        raise ValueError("invalid longest-window timing")
    r=fit["resources"]
    if (any(type(r.get(k)) is not int or r[k]<=0 for k in ("peak_allocated_bytes","peak_reserved_bytes",
                                                          "peak_rss_bytes","min_mem_available_kib"))
            or r["peak_reserved_bytes"]<r["peak_allocated_bytes"] or r["logits_bytes"]!=512*nm.VOCAB*4
            or not 0 < r["head_seconds"] <= seconds):
        raise ValueError("invalid longest-window resource receipt")


def validate_proof(meta,panel,identity):
    p=meta.get("native_f32_qualification",{})
    if (identity != IDENTITY or panel.get("checkpoint")!=sources.CHECKPOINT or panel.get("family")!="qwen4_moe"
            or meta.get("geometry")!=nm.GEOMETRY or EXCLUDES.intersection(meta) or set(p)!=PROOF_FIELDS
            or p["schema"]!=nm.SCHEMA or p["family"]!="qwen4_moe" or p["checkpoint"]!=sources.CHECKPOINT
            or p["set_sha256"]!=panel["set_sha256"] or p["snapshot_identity"]!=identity or p["passed"] is not True
            or p["completed_layers"]!=40 or p["metric_spec"]!=nm.METRIC or p["limits"]!=nm.LIMITS):
        raise ValueError("invalid Qwen4 native F32 qualification identity")
    source=meta["source_pin"]
    for key in ("arithmetic_path_sha256","cast_ledger_sha256"):
        if not sources.digest_is_sha256(p[key]) or p[key]!=source.get(key):
            raise ValueError("native source and proof differ")
    windows=panel["windows"]
    if len(windows)!=64 or len(p["windows"])!=64:
        raise ValueError("native panel must have 64 windows")
    for i,w in enumerate(windows):
        d=p["windows"][w["id"]]
        if not sources.digest_is_sha256(d["logits_sha256"]) or d!=window_proof(w,i,d["logits_sha256"]) or d["shape"][0]!=512:
            raise ValueError("native window metadata differs")
    fit=p["longest_window_fit"]
    validate_fit(fit,panel,source,p["windows"][fit["window_id"]]["logits_sha256"])
    replay=p["same_length_replay"]
    if (any(replay.get(k) != v for k,v in canary_binding(panel, source).items())
            or not sources.digest_is_sha256(replay.get("router_l22_sha256"))):
        raise ValueError("production canary source/panel differs")
    hashes=replay["layer_hidden_sha256"]
    if (any(replay.get(k)!=v for k,v in {"schema":"cuteafd.qwen4_moe.native-same-length/1","passed":True,
            "finite":True,"rows":511,"input_length":512,"head_rows":512,"vocab":nm.VOCAB,"hidden_sha256":nm.SHORT_HIDDEN,
            "tokens_sha256":nm.SHORT_TOKENS,"logits_sha256":nm.SHORT_LOGITS,"kl":0.,"relative_logit_l2":0.,
            "argmax_disagreements":0}.items()) or len(hashes)!=40 or not all(map(sources.digest_is_sha256,hashes))
            or hashes[-1]!=nm.SHORT_HIDDEN):
        raise ValueError("native S512 proof differs")
    cross=p["cross_length_agreement"]
    if (not nm.bounded(cross) or any(cross.get(k)!=v for k,v in {
            "schema":"cuteafd.qwen4_moe.native-cross-length/1","archive_seal_sha256":nm.ARCHIVE_SEAL,
            "descriptor_sha256":nm.RAW_DESCRIPTOR,"metric_spec":nm.METRIC,"lengths":[576,640],"score_from":64,
            "rows":512,"extended_rows":576,"vocab":nm.VOCAB,"passed":True,"different_rows":512,"different_words":124409082,
            "tokens_sha256":[nm.ARCHIVE[k][3] for k in ("prefix_short","prefix_extended")],
            "logits_sha256":[nm.ARCHIVE[k][2] for k in ("prefix_short","prefix_extended")]}.items())
            or not math.isfinite(cross["raw_min_kl"]) or cross["raw_min_kl"] < -1e-12):
        raise ValueError("native cross-length proof differs")
    for key,schema,indices in (("cast_trace","cuteafd.qwen4_moe.native-cast/1",range(40)),
                               ("native_sparse_qsa",sparse.SCHEMA,sparse.LAYERS)):
        data=p[key]
        if (data["schema"]!=schema or data["passed"] is not True or [r["layer"] for r in data["layers"]]!=list(indices)
                or any(data[k]!=fit[k] for k in ("window_id","input_length","tokens_sha256"))):
            raise ValueError("native fit observations lack coverage")
    cast=p["cast_trace"]
    if cast["ledger_sha256"]!=source["cast_ledger_sha256"] or any(r["dtype"]!="float32" or r["float_outputs"]<=0 for r in cast["layers"]):
        raise ValueError("native casts differ")
    sp=p["native_sparse_qsa"]
    if (sp.get("selector")!="vendor-topk" or sp.get("deterministic_algorithms") is not True
            or any(r["active_rows"]!=fit["input_length"]-sparse.FIRST or r["first_position"]!=sparse.FIRST
                   or any(r.get(k) is not True for k in ("optimal","causal","finite")) for r in sp["layers"])):
        raise ValueError("native sparse qualification differs")
    return nm.VOCAB


def canary_binding(panel, source):
    return {"set_sha256":panel["set_sha256"], "arithmetic_path_sha256":source["arithmetic_path_sha256"],
            "source_pin_sha256":digest(source)}


def reopen_canary(golden,panel,source):
    canary=json.loads(nm.checked_file(golden, "native-canary/replay.json").read_bytes())
    hidden=nm.checked_file(golden,"native-canary/hidden.bin")
    if hidden.stat().st_size!=512*8192*4 or sources.sha256(hidden)!=nm.SHORT_HIDDEN:
        raise ValueError("native S512 hidden bytes differ")
    raw=nm.checked_file(golden,"native-canary/logits.bin")
    if raw.stat().st_size!=511*nm.VOCAB*4:
        raise ValueError("native canary raw size differs")
    arr=np.memmap(raw,mode="r",dtype="<f4",shape=(511,nm.VOCAB))
    verified=nm.verify_canary(golden/"evidence/native-archive",canary["hidden_sha256"],canary["layer_hidden_sha256"],arr)
    verified.update(canary_binding(panel,source))
    verified["router_l22_sha256"] = sources.sha256(nm.checked_file(golden, "native-canary/natural-routes-l22.json"))
    if canary!=verified:
        raise ValueError("raw native S512 replay differs")
    return canary


def verify_raw(root,meta,panel,inventory=None):
    golden=Path(root)/"golden"
    validate_proof(meta,panel,IDENTITY)
    proof=meta["native_f32_qualification"]
    archive=golden/"evidence/native-archive"
    if (nm.staged_agreement(archive) != proof["cross_length_agreement"]
            or nm.archived_agreement(archive) != proof["cross_length_agreement"]):
        raise ValueError("raw native cross-length recomputation differs")
    def load(relative):
        return json.loads(nm.checked_file(golden,relative).read_bytes())
    if reopen_canary(golden,panel,meta["source_pin"]) != proof["same_length_replay"]:
        raise ValueError("native canary differs from qualification")
    for key,path in (("longest_window_fit","fit"),("cast_trace","cast"),("native_sparse_qsa","sparse")):
        if load("native-fit/"+path+".json")!=proof[key]:
            raise ValueError("raw native fit receipt differs")
    fit = proof["longest_window_fit"]
    window = next(w for w in panel["windows"] if w["id"] == fit["window_id"])
    if fit_artifacts(golden, window) != fit["artifacts"]:
        raise ValueError("retained native fit record hashes differ")
    config = sources.sealed_json(nm.checked_file(golden, "evidence/hosted-tokenizer/config.json"),
                                 sources.METADATA["config.json"])
    if cast_summary(load("native-fit/cast-observations.json"), config["text_config"]["ple_layer_ids"]) != proof["cast_trace"]["layers"]:
        raise ValueError("raw native cast observations differ")
    for recorded in proof["native_sparse_qsa"]["layers"]:
        if sparse.validate_layer(golden,recorded["layer"],proof["longest_window_fit"]["input_length"])!=recorded:
            raise ValueError("raw sparse recomputation differs")
    for d in proof["windows"].values():
        path=nm.checked_file(golden,d["path"])
        if path.stat().st_size!=d["bytes"] or sources.sha256(path)!=d["logits_sha256"]:
            raise ValueError("raw native panel window differs")
    return nm.VOCAB
