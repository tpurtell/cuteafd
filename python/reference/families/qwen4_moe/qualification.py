"""Dormant original-root reference qualification contract.

This validation requires real Stage-2 evidence on disk, independently sealed
against the reviewed source/runtime. It never creates a model, dataset,
receipt, GPU platform, or publication pin. The actual Stage-2 sparse/cast
trace producer and full scorer must supply this evidence before packaging.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from fidelity_split import standard_half, standard_layout
from fidelity_windows import canonical, validate_set, validate_qualification
from . import sources

PROVIDER = "families.qwen4_moe.qualification"
TOKENIZER_FILES = {name: sources.METADATA[name] for name in
                   ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model", "tokenizer_config.json")}
TOKENIZER_SHA = sources.canonical_digest(TOKENIZER_FILES)
IDENTITY = {"checkpoint": sources.CHECKPOINT, "snapshot_revision": sources.REVISION,
            "config_sha256": sources.METADATA["config.json"], "tokenizer_sha256": TOKENIZER_SHA,
            "tokenizer_kind": "checkpoint_python", "tokenizer_files": TOKENIZER_FILES}
DETERMINISM = {"cublas_workspace_config": ":4096:8", "matmul_precision": "highest",
               "torch_matmul_tf32": False, "cudnn_tf32": False, "deterministic_algorithms": True,
               "cudnn_deterministic": True, "cudnn_benchmark": False}
FILES = {"lfs_lock_sha256": "lfs-lock.json", "runtime_lock_sha256": "runtime-lock.json",
         "payload_receipt_sha256": "payload-verification.json",
         "generation_identity_sha256": "generation-identity.json", "generation_prompts_sha256": "identity-prompts.json",
         "sparse_receipt_sha256": "sparse-qsa.json", "cast_trace_sha256": "cast-trace.json",
         "legacy_reference_sha256": "legacy-reference.json"}


HOSTED_STAGE2_SCHEMA = "cuteafd.qwen4_moe.stage2-hosted-evidence/1"


def hosted_panel(panel):
    from .hosted_text import SCHEMA, CONTEXT_SCHEMA
    return panel.get("generation_arm", {}).get("generation_identity_schema") in (SCHEMA, CONTEXT_SCHEMA)


def stage2_files(panel):
    if not hosted_panel(panel):
        return FILES
    return {k:v for k,v in FILES.items() if k not in ("generation_identity_sha256", "generation_prompts_sha256")} | {
        "hosted_policy_file_sha256":"hosted-policy.json", "hosted_receipts_sha256":"hosted-generation.json"}


def stage2_schema(panel):
    from .hosted_text import context_arm
    if context_arm(panel.get("generation_arm", {})):
        return "cuteafd.qwen4_moe.stage2-hosted-evidence/2"
    return HOSTED_STAGE2_SCHEMA if hosted_panel(panel) else "cuteafd.qwen4_moe.stage2-evidence/2"


def validate_panel_layout(panel):
    blocks = standard_layout(panel["windows"])
    if (blocks.get("A"), blocks.get("C"), blocks.get("D"), blocks.get("E")) != (26,10,6,10):
        raise ValueError("Qwen4 MoE Standard-v2 block counts differ")
    if type(blocks.get("B")) is not int or blocks["B"] < 12 or blocks["B"] % 2:
        raise ValueError("Qwen4 MoE needs even B topups")
    from collections import Counter
    halves = {half: Counter(w["bucket"] for w in panel["windows"] if standard_half(w["id"]) == half)
              for half in ("decode","prefill")}
    if any(abs(halves["decode"][k]-halves["prefill"][k]) > 3
           for k in halves["decode"].keys() | halves["prefill"].keys()):
        raise ValueError("Standard-v2 bucket balance exceeds three windows")
    for w in panel["windows"]:
        if len(w["tokens"]) - w["score_from"] != 512 or any(i >= 248320 for i in w["tokens"]) or w.get("media"):
            raise ValueError("invalid Qwen4 MoE window extent")
        if w["id"] == "legacy" or w["block"] == "C":
            if "gen" in w["roles"] or (w["id"] == "legacy" and (w["score_from"] != 1 or len(w["tokens"]) != 513)):
                raise ValueError("legacy and plain-code rows are context only")


def validate_hosted_own_text(panel):
    from .hosted_text import valid_arm
    from fidelity_windows import validate_text_source
    validate_text_source(panel)
    from .generation_identity import has_legacy_pilot
    validate_set(panel)
    if (panel["family"] != "qwen4_moe" or panel["checkpoint"] != sources.CHECKPOINT
            or panel.get("reference_snapshot") != IDENTITY or not valid_arm(panel.get("generation_arm", {}))
            or has_legacy_pilot(panel)
            or panel.get("recipe", {}).get("version", {}).get("id") != "own-text-v2"):
        raise ValueError("Qwen4 MoE hosted own-text identity differs")
    validate_panel_layout(panel)
    counts = {half: sum(w["roles"][w["score_from"]:].count("gen") for w in panel["windows"]
                        if standard_half(w["id"]) == half) for half in ("decode", "prefill")}
    if min(counts.values()) < 10000:
        raise ValueError("new Standard-v2 needs >=10000 genuine generated rows in each half")
    return counts


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def turn_evidence(prompt, generated, generation):
    response = {"generated": generated, "prompt_sha256": digest(prompt)}
    if generation.get("raw_response_sha256") != digest(response):
        raise ValueError("native generated reply differs from sealed cache")
    return {"prompt_ids_sha256": response["prompt_sha256"], "generated_ids_sha256": digest(generated),
            "raw_response_sha256": digest(response)}


def validate_own_text(panel, *, pilot_sha=None):
    """Each claimed gen role is an actual unmodified native turn ID extent."""
    from .generation_identity import valid_arm, has_legacy_pilot
    validate_set(panel)
    arm = panel.get("generation_arm", {})
    if (panel["family"] != "qwen4_moe" or panel["checkpoint"] != sources.CHECKPOINT
            or panel.get("reference_snapshot") != IDENTITY
            or any(arm.get(k) != v for k, v in IDENTITY.items())
            or not valid_arm(arm) or has_legacy_pilot(panel)
            or any(k.startswith("hosted_") for k in arm)
            or arm.get("do_sample") is not False or arm.get("speculation") is not False
            or arm.get("prefix_cache") is not False
            or arm.get("template_kwargs") != {"preserve_thinking": True}
            or panel.get("recipe", {}).get("version", {}).get("id") != "own-text-v2"
            or (pilot_sha is not None and arm["generation_identity_sha256"] != pilot_sha)):
        raise ValueError("Qwen4 MoE requires original-root native generation identity v2")
    blocks = standard_layout(panel["windows"])
    if (blocks.get("A"), blocks.get("C"), blocks.get("D"), blocks.get("E")) != (26,10,6,10):
        raise ValueError("Qwen4 MoE Standard-v2 block counts differ")
    if type(blocks.get("B")) is not int or blocks["B"] < 12 or blocks["B"] % 2:
        raise ValueError("Qwen4 MoE needs even B topups")
    from collections import Counter
    halves = {half: Counter(w["bucket"] for w in panel["windows"] if standard_half(w["id"]) == half)
              for half in ("decode","prefill")}
    if any(abs(halves["decode"][k]-halves["prefill"][k]) > 3
           for k in halves["decode"].keys() | halves["prefill"].keys()):
        raise ValueError("Standard-v2 bucket balance exceeds three windows")
    gen_counts = {"decode": 0, "prefill": 0}
    for w in panel["windows"]:
        roles, tokens, start = w["roles"], w["tokens"], w["score_from"]
        if len(tokens) - start != 512 or any(i >= 248320 for i in tokens) or w.get("media"):
            raise ValueError("invalid Qwen4 MoE window extent")
        claimed = {pos for pos, role in enumerate(roles) if role == "gen"}
        if w["id"] == "legacy" or w["block"] == "C":
            if claimed or (w["id"] == "legacy" and (start != 1 or len(tokens) != 513)):
                raise ValueError("legacy and plain-code rows are context only")
            continue
        p = w.get("provenance", {})
        turns = p.get("turns", [])
        if (p.get("engine") != "hf" or not isinstance(turns, list) or not 1 <= len(turns) <= 8
                or p.get("scored_end_turn") != len(turns) or p.get("scored_generated") != roles[start:].count("gen")
                or p.get("generation", {}).get("source_pin") != arm.get("source_pin")
                or any(p.get("generation", {}).get(k) != arm.get(k) for k in
                       ("dtype", "generation_identity_schema", "generation_identity_sha256",
                        "generation_route", "in_request_cache"))):
            raise ValueError("native own-text turn provenance differs")
        covered = set()
        for t in turns:
            n, count = t.get("prompt_tokens"), t.get("generated_tokens")
            if (type(n) is not int or type(count) is not int or n < 1 or not 1 <= count <= 1024
                    or not all(sources.digest_is_sha256(t.get(k)) for k in
                               ("prompt_ids_sha256","generated_ids_sha256","raw_response_sha256"))):
                raise ValueError("invalid native turn ID extent")
            extent = set(range(n, n + count))
            # A history rewrite may discard an earlier turn's gen labels, never
            # claim a partial or changed byte run as original generation.
            overlap = extent & claimed
            if not overlap:
                continue
            if (overlap != extent or n + count > len(tokens) or covered & extent
                    or digest(tokens[:n]) != t["prompt_ids_sha256"]
                    or digest(tokens[n:n+count]) != t["generated_ids_sha256"]
                    or digest({"generated": tokens[n:n+count], "prompt_sha256": t["prompt_ids_sha256"]}) != t["raw_response_sha256"]):
                raise ValueError("claimed generated IDs do not match native turn evidence")
            covered |= extent
        last = turns[-1]
        if (covered != claimed or not set(range(last["prompt_tokens"], last["prompt_tokens"]+last["generated_tokens"])) <= claimed
                or p["generation"].get("raw_response_sha256") != last["raw_response_sha256"]):
            raise ValueError("native generated role coverage differs")
        gen_counts[standard_half(w["id"])] += roles[start:].count("gen")
    if min(gen_counts.values()) < 10000:
        raise ValueError("new Standard-v2 needs >=10000 genuine generated rows in each half")
    return gen_counts


def evidence_file(directory, name, inventory=None, *, root=None):
    relative = Path(name)
    path = directory / relative
    if (relative.is_absolute() or not relative.parts or ".." in relative.parts
            or not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink() or not path.is_file()):
        raise ValueError("missing/unsafe Stage2 evidence")
    sha = sources.sha256(path)
    if inventory is not None:
        key = str(path.relative_to(root))
        row = inventory.get(key)
        if not row or row.get("sha256") != sha or row.get("bytes") != path.stat().st_size:
            raise ValueError("Stage2 evidence differs from golden seal")
    return path, sha


def expected_base_source(lfs, runtime, digests):
    """Known source identities and exact digests of reviewed lock files."""
    directory = Path(__file__).parent
    ref = directory.parent.parent
    payload = sources.locked_payload_inventory(lfs)
    files = runtime.get("transformers_files", {})
    packages, records = runtime.get("packages", {}), runtime.get("package_records_sha256", {})
    versions=runtime.get("runtime_versions",{})
    if (runtime.get("schema") != "cuteafd.qwen4_moe.f32-runtime/1"
            or runtime.get("transformers_revision") != sources.TRANSFORMERS_REVISION
            or runtime.get("transformers_version") != sources.TRANSFORMERS_VERSION
            or packages.get("transformers") != sources.TRANSFORMERS_VERSION
            or versions.get("transformers") != sources.TRANSFORMERS_VERSION
            or set(versions) != {"torch","cuda","transformers","tokenizers"}
            or any(not isinstance(v,str) or not v for v in versions.values())
            or not {"torch","transformers","tokenizers","safetensors","tiktoken","accelerate"} <= set(packages)
            or set(packages) != set(records) or not all(sources.digest_is_sha256(v) for v in records.values())
            or any(files.get(k) != v for k,v in sources.FP8_LOCK["transformers_files"].items())
            or not all(sources.digest_is_sha256(v) for v in files.values())
            or not sources.digest_is_sha256(files.get("masking_utils.py"))
            or runtime.get("determinism") != DETERMINISM
            or not sources.digest_is_sha256(runtime.get("image_sha256"))
            or not isinstance(runtime.get("image"), str)
            or not runtime["image"].endswith("@sha256:" + runtime["image_sha256"])):
        raise ValueError("invalid exact vendor runtime lock")
    from .stage2_locks import validate_runtime_provenance
    validate_runtime_provenance(runtime)
    return {"checkpoint": sources.CHECKPOINT, "revision": sources.REVISION,
            "config_sha256": sources.METADATA["config.json"], "headers_sha256": sources.HEADERS_SHA256,
            "payload_inventory_sha256": payload, "lfs_lock_sha256": digests["lfs_lock_sha256"],
            "runtime_lock_sha256": digests["runtime_lock_sha256"],
            "transformers": sources.TRANSFORMERS_VERSION, "transformers_revision": sources.TRANSFORMERS_REVISION,
            "modeling_qwen4_moe_sha256": files["models/qwen4_moe/modeling_qwen4_moe.py"],
            "configuration_qwen4_moe_sha256": files["models/qwen4_moe/configuration_qwen4_moe.py"],
            "masking_utils_sha256": files["masking_utils.py"],
            "reference_adapter_sha256": sources.sha256(directory / "model.py"),
            "golden_sha256": sources.sha256(directory / "f32_golden.py"),
            "sources_sha256": sources.sha256(sources.__file__),
            "layer_major_sha256": sources.sha256(ref / "layer_major.py"),
            "shape_invariant_sha256": sources.sha256(ref / "shape_invariant.py"),
            "cast_ledger_sha256": sources.sha256(directory / "f32-cast-ledger.json")}


def valid_probe_runtime(receipt):
    capability=receipt.get("compute_capability")
    return (receipt.get("device")=="cuda" and isinstance(capability,list) and len(capability)==2
            and all(type(x) is int and x>=0 for x in capability)
            and receipt.get("probe_source_sha256")==sources.sha256(Path(__file__).with_name("stage2_probes.py")))


def validate_sparse(receipt, panel, base, *, directory, inventory=None, root=None):
    """Recompute actual active-indexer/attention metrics from sealed raw arrays.

    Stage2 producer supplies actual prefill probes (T=2560 and 4096) at each of
    the ten QSA layers. Indices are physical positions, -1 for unavailable
    slots, ascending canonical comparison; scores are unmasked compressed
    group scores. All eligible sparse rows are proved, not a short toy probe.
    """
    import numpy as np
    if (receipt.get("schema") != "cuteafd.qwen4_moe.sparse-qsa/1" or receipt.get("binding") != base
            or receipt.get("set_sha256") != panel["set_sha256"] or not valid_probe_runtime(receipt)):
        raise ValueError("sparse QSA source binding differs")
    cases = receipt.get("cases", [])
    if [c.get("tokens") for c in cases] != [2560,4096]:
        raise ValueError("real sparse QSA qualification must cover T2560 and T4096")
    windows = {w["id"]: w for w in panel["windows"]}
    summary = []
    seen_paths = set()
    for case in cases:
        length = case["tokens"]
        w = windows.get(case.get("window"))
        if not w or len(w["tokens"]) < length or digest(w["tokens"][:length]) != case.get("tokens_sha256"):
            raise ValueError("sparse trace does not use actual panel prefix")
        positions = np.arange(2051, length)
        n, groups = len(positions), length // 4
        layers = case.get("layers", [])
        if [layer.get("layer") for layer in layers] != list(range(3,40,4)):
            raise ValueError("all ten QSA layers must be qualified")
        per_layer = []
        for layer in layers:
            def raw(key, dtype, shape):
                entry = layer[key]
                name = entry.get("path")
                if (not isinstance(name,str) or name in seen_paths or not name.startswith("sparse/")):
                    raise ValueError("sparse traces must be distinct raw files")
                seen_paths.add(name)
                path, sha = evidence_file(directory, name, inventory, root=root)
                if (entry.get("sha256") != sha or path.stat().st_size != math.prod(shape)*4
                        or entry.get("shape") != list(shape)):
                    raise ValueError("sparse trace extent/digest differs")
                return np.memmap(path, dtype=dtype, mode="r", shape=shape)
            a = raw("official_indices", "<i4", (n,2051))
            b = raw("adapted_indices", "<i4", (n,2051))
            os = raw("official_scores","<f4",(n,groups))
            ts = raw("adapted_scores","<f4",(n,groups))
            oa = raw("official_attention","<f4",(n,16,256))
            ta = raw("adapted_attention","<f4",(n,16,256))
            score_err = score_norm = att_err = att_norm = 0.0
            for i, pos in enumerate(positions):
                complete, tail = divmod(int(pos)+1,4)
                left, right = os[i,:complete], ts[i,:complete]
                if not (np.isfinite(left).all() and np.isfinite(right).all()
                        and np.isfinite(oa[i]).all() and np.isfinite(ta[i]).all()):
                    raise ValueError("nonfinite sparse trace")
                def expected(scores):
                    group_ids = np.argsort(-scores, kind="stable")[:512]
                    selected = (group_ids[:,None]*4 + np.arange(4)).reshape(-1)
                    tail_ids = np.arange(complete*4, complete*4+tail)
                    return np.sort(np.concatenate((selected, tail_ids, np.full(3-tail,-1,dtype=np.int32))))
                ids = np.sort(a[i])
                if (not np.array_equal(ids,np.sort(b[i]))
                        or not np.array_equal(ids,expected(left)) or not np.array_equal(ids,expected(right))):
                    raise ValueError("sparse selected blocks/causal mask/tie policy differ")
                for x,y,which in ((left,right,"score"),(oa[i],ta[i],"attention")):
                    x,y = x.astype(np.float64),y.astype(np.float64)
                    error,norm = float(np.square(x-y).sum()),float(np.square(x).sum())
                    if which == "score": score_err += error; score_norm += norm
                    else: att_err += error; att_norm += norm
            score_l2 = math.sqrt(score_err/max(score_norm,1e-60))
            att_l2 = math.sqrt(att_err/max(att_norm,1e-60))
            if score_l2 > 1e-4 or att_l2 > 1e-4:
                raise ValueError("real sparse QSA numerical bound failed")
            per_layer.append({"layer":layer["layer"],"active_rows":n,"selected_ids_equal":True,
                              "causal_mask_equal":True,"score_relative_l2":score_l2,"attention_relative_l2":att_l2})
        summary.append({"tokens":length,"window":case["window"],"tokens_sha256":case["tokens_sha256"],
                        "layers":per_layer})
    return summary


def validate_cast(receipt, base, panel):
    layers = receipt.get("layers", [])
    if (receipt.get("schema") != "cuteafd.qwen4_moe.cast-trace/1" or receipt.get("binding") != base
            or receipt.get("set_sha256") != panel["set_sha256"]
            or receipt.get("cast_ledger_sha256") != base["cast_ledger_sha256"]
            or receipt.get("helper_source_sha256") != base["masking_utils_sha256"]
            or [row.get("layer") for row in layers] != list(range(40)) or not valid_probe_runtime(receipt)):
        raise ValueError("incomplete live F32 cast trace")
    for row in layers:
        outputs = row.get("observations", [])
        required = {"decoder","mlp","mlp.experts","attn_hyper_connection","mlp_hyper_connection",
                    "self_attn" if row["layer"] % 4 == 3 else "linear_attn"}
        if row["layer"] == 1:
            required.add("ple")
        if (not outputs or not required <= {x.get("name") for x in outputs} or any(x.get("dtype") != "float32" or not x.get("name")
                              or type(x.get("count")) is not int or x["count"] < 1 for x in outputs)):
            raise ValueError("reference floating intermediates are not F32")
    return {"layers": 40, "all_floating_dtype": "float32", "observations": sum(
        x["count"] for row in layers for x in row["observations"])}


def stage2_evidence(root, panel, inventory=None, *, reviewed_bundle_sha=None):
    """Assemble future scorer metadata from actual raw Stage2 evidence only."""
    from .generation_identity import has_legacy_pilot
    directory = root / "golden/evidence"
    bundle_path, bundle_sha = evidence_file(directory, "evidence-manifest.json", inventory, root=root)
    if reviewed_bundle_sha is not None and reviewed_bundle_sha != bundle_sha:
        raise ValueError("reviewed Stage2 evidence manifest differs")
    bundle = json.loads(bundle_path.read_bytes())
    if (bundle.get("schema") != stage2_schema(panel)
            or has_legacy_pilot(bundle) or bundle.get("set_sha256") != panel["set_sha256"]):
        raise ValueError("Stage2 evidence manifest binding differs")
    entries = bundle.get("files", [])
    named = {row.get("path"): row for row in entries}
    if len(named) != len(entries) or set(named) != {
            str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file() and p != bundle_path}:
        raise ValueError("Stage2 evidence inventory differs")
    for name, row in named.items():
        if not isinstance(name, str) or Path(name).name == "greedy-pilot.json":
            raise ValueError("invalid or mixed legacy Stage2 file identity")
        path, sha = evidence_file(directory,name,inventory,root=root)
        if row.get("sha256") != sha or row.get("bytes") != path.stat().st_size:
            raise ValueError("Stage2 evidence file differs")

    if hosted_panel(panel):
        if any(name.startswith(("generation-identity", "identity-prompts")) for name in named):
            raise ValueError("mixed native/hosted generation evidence")
    elif any(name.startswith("hosted-") for name in named):
        raise ValueError("mixed hosted/native generation evidence")

    docs, digests = {}, {}
    for key, name in stage2_files(panel).items():
        path, sha = evidence_file(directory, name, inventory, root=root)
        if key.startswith("hosted_"):
            from .hosted_text import unique_json
            docs[key] = unique_json(path.read_bytes())
        else:
            docs[key] = json.loads(path.read_bytes())
        digests[key] = sha
    base = expected_base_source(docs["lfs_lock_sha256"], docs["runtime_lock_sha256"], digests)
    if docs["payload_receipt_sha256"] != {"schema":"cuteafd.qwen4_moe.payload-verification/1",
            "binding":base, "all_shards_verified":True, "shards":33, "bytes":113_646_722_552}:
        raise ValueError("missing verified full BF16 payload receipt")
    from .legacy import validate_scored_legacy
    anchor = docs["legacy_reference_sha256"]
    validate_scored_legacy(anchor, IDENTITY)
    legacy = next((w for w in panel["windows"] if w["id"] == "legacy"),None)
    if not legacy or legacy["tokens"] != anchor["tokens"] or legacy.get("provenance",{}).get("sha256") != digests["legacy_reference_sha256"]:
        raise ValueError("actual sealed original-root legacy anchor differs from panel")
    gen_arm = panel["generation_arm"]
    if hosted_panel(panel):
        from . import hosted_text
        counts = validate_hosted_own_text(panel)
        policy = docs["hosted_policy_file_sha256"]
        evidence = docs["hosted_receipts_sha256"]
        geometry = hosted_text.validate_receipts(directory, panel, policy, evidence)
        generation = {"hosted_policy_file_sha256":digests["hosted_policy_file_sha256"],
                      "hosted_receipts_sha256":digests["hosted_receipts_sha256"], **geometry}
    else:
        counts = validate_own_text(panel, pilot_sha=digests["generation_identity_sha256"])
        from .generation_identity import validate_identity, validate_prompt_manifest, q256_source_metadata
        pilot = docs["generation_identity_sha256"]
        binding = pilot.get("binding", {})
        if (any(binding.get(k) != v for k,v in base.items()) or binding != gen_arm.get("source_pin")
                or binding.get("device") != "cuda" or binding.get("dtype") != gen_arm.get("dtype")
                or binding.get("tokenizer_sha256") != TOKENIZER_SHA
                or binding.get("generation_adapter_sha256") != sources.sha256(Path(__file__).with_name("generation_identity.py"))
                or binding.get("native_text_adapter_sha256") != sources.sha256(Path(__file__).with_name("text.py"))
                or binding.get("torch") != docs["runtime_lock_sha256"]["runtime_versions"]["torch"]
                or binding.get("cuda") != docs["runtime_lock_sha256"]["runtime_versions"]["cuda"]
                or binding.get("harness_sha256") != base["golden_sha256"]
                or pilot.get("planned_topup_b") != standard_layout(panel["windows"])["B"]-12):
            raise ValueError("generation identity/source differs")
        validate_identity(pilot,binding)
        schema = pilot["schema"]
        geometry = q256_source_metadata(binding, schema)
        validate_prompt_manifest(pilot,docs["generation_prompts_sha256"],digests["generation_prompts_sha256"])
        generation = {"generation_identity_sha256":digests["generation_identity_sha256"],
                      "generation_prompts_sha256":digests["generation_prompts_sha256"],
                      "generation_identity_schema":schema, "generation_dtype":binding["dtype"],
                      "generation_route":binding["route"], **geometry}
    sparse = validate_sparse(docs["sparse_receipt_sha256"],panel,base,directory=directory,inventory=inventory,root=root)
    cast = validate_cast(docs["cast_trace_sha256"],base,panel)
    capability=docs["sparse_receipt_sha256"]["compute_capability"]
    if docs["cast_trace_sha256"]["compute_capability"] != capability:
        raise ValueError("sparse/cast probe runtime differs")
    expected = {**base, **digests, "evidence_manifest_sha256":bundle_sha,
                "qualification_source_sha256": sources.sha256(__file__), **generation}
    if not hosted_panel(panel):
        expected.update(generation_adapter_sha256=binding["generation_adapter_sha256"],
                        native_text_adapter_sha256=binding["native_text_adapter_sha256"])
    gates = {"arithmetic": {"dtype":"float32", **DETERMINISM}, "payload_verified":True, "payload_shards":33,
             "sparse_qsa":sparse, "cast_trace":cast, "probe_compute_capability":capability,
             "generated_per_half":counts, **generation}
    return expected, gates, docs["runtime_lock_sha256"]


def expected_source_identity(root, meta, panel, inventory=None):
    """Strict local package provider, not a claim of an existing publication."""
    from .generation_identity import has_legacy_pilot
    if meta.get("diagnostic_only") is not False:
        raise ValueError("diagnostic Qwen4 MoE artifact cannot be packaged")
    if has_legacy_pilot(meta):
        raise ValueError("mixed legacy Qwen4 MoE qualification metadata")
    if meta.get("geometry") == "qwen4-native-f32-v1" or "native_f32_qualification" in meta:
        from . import native_contract
        expected, gates, runtime = native_contract.inputs(root, panel, inventory=inventory)
        if (meta.get("source_pin") != expected or meta.get("root_arithmetic") != native_contract.ROOT_ARITHMETIC
                or meta.get("source_identity_provider") != PROVIDER or meta.get("gates") != gates
                or meta.get("snapshot_identity") != IDENTITY or meta.get("arithmetic") != gates["arithmetic"]
                or meta.get("attention") != "eager" or meta.get("mtp") is not False or meta.get("use_cache") is not False
                or meta.get("platform", {}).get("capability") != [12,1] or not meta.get("platform",{}).get("gpu")):
            raise ValueError("native Qwen4 scoring source, arithmetic or platform differs")
        platform_path,_ = evidence_file(root/"golden","platform.json",inventory,root=root)
        platform = json.loads(platform_path.read_bytes())
        if (platform.get("schema") != "cuteafd.fidelity.platform/1" or platform.get("compute_capability") != [12,1]
                or platform.get("image") != runtime["image"] or platform.get("image_sha256") != runtime["image_sha256"]
                or platform.get("tokenizers_record_sha256") != runtime["package_records_sha256"]["tokenizers"]
                or any(meta.get(k) != runtime["runtime_versions"][k] for k in ("torch","transformers","tokenizers"))):
            raise ValueError("native Qwen4 runtime differs from original locked vendor")
        native_contract.verify_raw(root,meta,panel,inventory)
        return expected
    expected, gates, runtime_lock = stage2_evidence(root, panel, inventory)
    if meta.get("source_pin") != expected:
        raise ValueError("Qwen4 MoE source pin differs from audited source/evidence")
    if (meta.get("gates") != gates or meta.get("diagnostic_only") is not False
            or meta.get("source_identity_provider") != PROVIDER or meta.get("root_arithmetic") != sources.ROOT_ARITHMETIC
            or meta.get("snapshot_identity") != IDENTITY or meta.get("geometry","tiled") != "tiled"
            or meta.get("arithmetic") != gates["arithmetic"] or meta.get("transformers") != sources.TRANSFORMERS_VERSION
            or meta.get("mtp") is not False or meta.get("use_cache") is not False or meta.get("attention") != "eager"
            or not meta.get("platform",{}).get("gpu")):
        raise ValueError("diagnostic-only or incomplete Qwen4 MoE qualification")
    # Existing raw prefix validator checks actual byte equality separately.
    validate_qualification(meta.get("prefix_qualification"),panel,IDENTITY)
    official = meta.get("official_forward",{})
    forward, _ = evidence_file(root/"golden","official-forward.json",inventory,root=root)
    if json.loads(forward.read_bytes()) != official:
        raise ValueError("raw independent untiled forward receipt differs")
    if (official.get("schema") != "cuteafd.layer-major.official-forward/1"
            or official.get("passed") is not True or not .99 <= official.get("top1",0) <= 1.0
            or not 0 <= official.get("kl",float("inf")) <= 1e-4
            or not 0 <= official.get("relative_logit_l2",float("inf")) <= .01
            or [r.get("layer") for r in official.get("layers",[])] != list(range(40))):
        raise ValueError("missing full untiled official-forward gate")
    runtime, _ = evidence_file(root/"golden","platform.json",inventory,root=root)
    platform = json.loads(runtime.read_bytes())
    if (platform.get("schema") != "cuteafd.fidelity.platform/1"
            or platform.get("image") != runtime_lock["image"]
            or platform.get("image_sha256") != runtime_lock["image_sha256"]
            or platform.get("compute_capability") != meta["platform"].get("capability")
            or platform.get("compute_capability") != gates["probe_compute_capability"]
            or platform.get("tokenizers_record_sha256") != runtime_lock["package_records_sha256"]["tokenizers"]
            or meta.get("torch") != runtime_lock["runtime_versions"]["torch"]
            or meta.get("tokenizers") != runtime_lock["runtime_versions"]["tokenizers"]):
        raise ValueError("actual GPU platform differs from reviewed runtime")
    return expected
