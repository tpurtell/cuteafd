"""Prepare the first unscored legacy input for Flash or Nano from first-party source text."""
from pathlib import Path
import argparse
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from checkpoint_tokenizer import load_tokenizer
from families.nemochonk.sources import identity
from fidelity_generation import token_ids
from fidelity_windows import SET_SCHEMA, bucket, canonical, set_hash, validate_public_text, validate_set


def legacy(snapshot):
    pin = identity(snapshot)
    tokenizer = load_tokenizer(snapshot / "tekken.json")
    path = "rust/crates/cuteafd-bench/src/panels/quality.rs"
    text = (ROOT / path).read_bytes()
    ids = token_ids(tokenizer, text.decode())[:640]
    if len(ids) != 640 or not text.decode().startswith(tokenizer.decode(ids)):
        raise ValueError("need 640 round-tripping native legacy tokens")
    validate_public_text(tokenizer.decode(ids), scored_text=True)
    source = {"path": path, "sha256": hashlib.sha256(text).hexdigest()}
    windows = [{"id": name, "block": "E", "bucket": bucket(start), "tokens": ids[:start + 512],
                "roles": ["ctx"] * (start + 512), "score_from": start, "provenance": source}
               for name, start in (("legacy", 1), ("legacy_prefix_context", 128))]
    panel = {"schema": SET_SCHEMA, "family": "nemochonk", "model": pin["checkpoint"],
             "checkpoint": pin["checkpoint"], "version": "first-legacy-context",
             "tokenizer_sha256": pin["tokenizer_sha256"], "quick_windows": ["legacy"],
             "generation_arm": {**pin, "text_source": "first_party_context"},
             "reference_snapshot": pin, "windows": windows, "legacy_context_only": True,
             "sources": [source], "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    panel["set_sha256"] = set_hash(panel)
    return validate_set(panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_bytes(canonical(legacy(args.snapshot)) + b"\n")
