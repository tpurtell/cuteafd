"""Build the authentic, *unscored* first-family legacy context manifest.

A real layer-major score and exact prefix qualification must precede the
schema-1 legacy reference conversion. No logits or generated roles invented.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import math
import subprocess

from fidelity_generation import qwen4_native, token_ids
from fidelity_windows import SET_SCHEMA, bucket, canonical, set_hash, validate_public_text, validate_set
from . import sources

SOURCE_PATH = "rust/crates/cuteafd-bench/src/panels/quality.rs"


def anchor_manifest(identity, tokenizer, text, provenance):
    if not qwen4_native(tokenizer):
        raise ValueError("legacy requires native Qwen4 tokenizer")
    ids = token_ids(tokenizer, text)
    if len(ids) < 640:
        raise ValueError("authentic legacy source is shorter than 640 native tokens")
    if any(type(i) is not int or not 0 <= i < 248044 for i in ids[:640]):
        raise ValueError("plain legacy text unexpectedly contains special tokens")
    validate_public_text(tokenizer.decode(ids[:640]), scored_text=True)
    windows = []
    for name, extent, start in (("legacy", 513, 1), ("legacy_prefix_context", 640, 128)):
        windows.append({"id": name, "block": "E", "bucket": bucket(start), "tokens": ids[:extent],
                        "roles": ["ctx"] * extent, "score_from": start, "provenance": provenance})
    manifest = {"schema": SET_SCHEMA, "family": "qwen4_moe", "model": sources.CHECKPOINT,
                "checkpoint": sources.CHECKPOINT, "version": "first-legacy-context",
                "tokenizer_sha256": identity["tokenizer_sha256"], "quick_windows": ["legacy"],
                "generation_arm": {**identity, "text_source": "first_party_context"},
                "reference_snapshot": identity, "windows": windows,
                "legacy_context_only": True, "sources": [provenance],
                "builder_sha256": sources.sha256(__file__)}
    manifest["set_sha256"] = set_hash(manifest)
    return validate_set(manifest)


def validate_legacy_manifest(manifest):
    validate_set(manifest)
    if (manifest.get("legacy_context_only") is not True or manifest["family"] != "qwen4_moe"
            or manifest["checkpoint"] != sources.CHECKPOINT
            or manifest.get("reference_snapshot", {}).get("snapshot_revision") != sources.REVISION):
        raise ValueError("expected original-root metadata-only legacy manifest")
    windows = {w["id"]: w for w in manifest["windows"]}
    if set(windows) != {"legacy", "legacy_prefix_context"}:
        raise ValueError("legacy manifest must include its independent prefix context")
    for name, extent, start in (("legacy", 513, 1), ("legacy_prefix_context", 640, 128)):
        w = windows[name]
        if (len(w["tokens"]) != extent or w["score_from"] != start or w["roles"] != ["ctx"] * extent
                or any(not 0 <= x < 248044 for x in w["tokens"])):
            raise ValueError("legacy context/score extent differs")
    if windows["legacy"]["tokens"] != windows["legacy_prefix_context"]["tokens"][:513]:
        raise ValueError("legacy prefix context source differs")
    return manifest


CONTEXT_SHA256 = "f979d07664b81ce5b6c54b060d444ca2c46341998366702d4958a6420da8141b"


def validate_hosted_context(manifest, snapshot, file_sha):
    """Only the immutable original unscored #10520 input may seed hosted Standard-v2."""
    from .qualification import IDENTITY
    if (file_sha != CONTEXT_SHA256 or hashlib.sha256(canonical(manifest) + b"\n").hexdigest() != file_sha
            or manifest.get("reference_snapshot") != IDENTITY or any(snapshot.get(k) != v for k,v in IDENTITY.items())):
        raise ValueError("requires exact unscored first-party legacy context and native tokenizer/root")
    return validate_legacy_manifest(manifest)


def validate_scored_legacy(reference, identity):
    src = reference.get("source", {})
    pin = src.get("snapshot_identity", {})
    if (reference.get("schema") != "cuteafd.bench.reference/1" or src.get("window") != "legacy"
            or reference.get("models") != [sources.CHECKPOINT] or reference.get("vocab") != 248320
            or reference.get("score_from") != 1 or len(reference.get("tokens", [])) != 513
            or any(type(i) is not int or not 0 <= i < 248044 for i in reference["tokens"])
            or reference.get("tokenizer_sha256") != identity["tokenizer_sha256"]
            or any(pin.get(k) != identity[k] for k in ("snapshot_revision", "config_sha256", "tokenizer_sha256"))
            or pin.get("checkpoint") != sources.CHECKPOINT):
        raise ValueError("legacy must be real root-scored 513-ID original context")
    if any(len(reference.get(k, [])) != 512 for k in ("ids", "lps", "tail_lp", "next_lp")):
        raise ValueError("legacy lacks 512 actual scored rows")
    top_k = reference.get("top_k")
    if type(top_k) is not int or not 0 < top_k < 248320:
        raise ValueError("legacy top-k extent differs")
    for ids, lps in zip(reference["ids"], reference["lps"]):
        if (len(ids) != top_k or len(lps) != top_k or len(set(ids)) != top_k
                or any(type(i) is not int or not 0 <= i < 248320 for i in ids)
                or any(type(v) not in (int,float) or not math.isfinite(v) or v > 1e-5 for v in lps)):
            raise ValueError("legacy row representation differs")
    if any(type(v) not in (int,float) or not math.isfinite(v) or v > 1e-5
           for key in ("tail_lp", "next_lp") for v in reference[key]):
        raise ValueError("legacy row probability differs")
    origin = src.get("legacy_context_source", {})
    if (origin.get("path") != SOURCE_PATH or not re.fullmatch("[0-9a-f]{40}", origin.get("revision",""))
            or not re.fullmatch("[0-9a-f]{64}", origin.get("sha256",""))):
        raise ValueError("legacy first-party context source is not bound")
    proof = src.get("prefix_qualification", {})
    if (proof.get("passed") is not True or proof.get("lengths") != [576, 640]
            or proof.get("score_from") != 64 or proof.get("fixed_rows") != 128
            or proof.get("different_rows") != [] or proof.get("argmax_disagreements") != 0
            or proof.get("rows") != 512 or proof.get("finite") is not True or proof.get("vocab") != 248320
            or proof.get("set_sha256") != src.get("set_sha256") or proof.get("snapshot_identity") != pin
            or proof.get("family") != "qwen4_moe" or proof.get("source_window") != "legacy_prefix_context"
            or len(proof.get("logits_sha256", [])) != 2
            or not all(isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) for x in proof["logits_sha256"])):
        raise ValueError("legacy missing exact prefix qualification")


def main(argv=None):
    from checkpoint_tokenizer import load_tokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "repo", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--source-sha256", required=True)
    a = p.parse_args(argv)
    if not re.fullmatch("[0-9a-f]{40}", a.revision):
        p.error("requires immutable first-party source commit")
    data = subprocess.check_output(["git", "-C", str(a.repo), "show", f"{a.revision}:{SOURCE_PATH}"])
    if hashlib.sha256(data).hexdigest() != a.source_sha256:
        p.error("legacy first-party source digest differs")
    identity = sources.verify_metadata(a.snapshot)
    manifest = anchor_manifest(identity, load_tokenizer(a.snapshot), data.decode("utf-8"),
                               {"path": SOURCE_PATH, "revision": a.revision, "sha256": a.source_sha256})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        f.write(canonical(manifest) + b"\n")
    print(f"Unscored actual native context manifest {manifest['set_sha256']}; score before legacy conversion.")


if __name__ == "__main__":
    main()
