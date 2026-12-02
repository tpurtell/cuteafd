"""Pinned native tokenizer assets and three-component panel for new Inkling MUL1.

Only small tokenizer/config files may be fetched here. Safetensors weights
remain the exclusive responsibility of the rolling source shard cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from urllib.parse import quote

from .source_manifest import REPO, REVISION, canonical, sha

ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json",
          "chat_template.jinja", "tiktoken/tokenizer.model", "generation_config.json")
MAX_ASSET = 64 << 20
SCHEMA = "cuteafd-inkling2-mul1-colab-corpus-v1"
EXACT_NATIVE_LENGTHS = {"lc-16k-cal-04": 23569, "lc-32k-hold-02": 44303}
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False,
            padding=False, truncation=False, reasoning_effort="max", date_string="2026-11-13")
CONTRACT = dict(renderer="native-chat-template", raw_calibration="exl3-standard-pack-v1",
                batch_size=1, packing=False, sorting=False, **CHAT)


def fetch_assets(root, source_manifest, *, opener=urllib.request.urlopen):
    root = Path(root)
    if root.name != REVISION or root.exists():
        raise ValueError("asset destination must be a new exact revision directory")
    api = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with opener(api, timeout=60) as response:
        meta = json.load(response)
    if meta.get("sha") != REVISION:
        raise ValueError("asset revision differs")
    files = {x["rfilename"]: x for x in meta["siblings"]}
    root.mkdir(parents=True, mode=0o700)
    result = {}
    for name in ASSETS:
        record = files[name]
        size = record["size"]
        if type(size) is not int or not 0 < size <= MAX_ASSET:
            raise ValueError("source tokenizer asset outside fixed size cap")
        request = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{quote(name)}",
                                         headers={"Accept-Encoding": "identity"})
        with opener(request, timeout=60) as response:
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError(f"asset extent differs: {name}")
        if record.get("lfs"):
            if record["lfs"]["size"] != size or record["lfs"]["sha256"] != sha(data):
                raise ValueError(f"LFS asset identity differs: {name}")
        elif hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() != record["blobId"]:
            raise ValueError(f"git asset identity differs: {name}")
        if name == "config.json" and sha(data) != source_manifest["metadata"][name]["sha256"]:
            raise ValueError("tokenizer source config differs from pinned tensor manifest")
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as stream:
            stream.write(data)
        result[name] = {"bytes": size, "sha256": sha(data), "blob": record["blobId"]}
    info = {"schema": "inkling2-colab-tokenizer-assets-v1", "repo": REPO, "revision": REVISION, "files": result}
    (root / "assets.json").write_bytes(canonical(info) + b"\n")
    return info


def verify_assets(root, source_manifest):
    root = Path(root)
    doc = json.loads((root / "assets.json").read_text())
    if (root.name != REVISION or doc["schema"] != "inkling2-colab-tokenizer-assets-v1"
            or doc["repo"] != REPO or doc["revision"] != REVISION or set(doc["files"]) != set(ASSETS)):
        raise ValueError("tokenizer assets identity differs")
    for name, record in doc["files"].items():
        data = (root / name).read_bytes()
        if len(data) != record["bytes"] or sha(data) != record["sha256"]:
            raise ValueError(f"tokenizer asset bytes differ: {name}")
    if doc["files"]["config.json"]["sha256"] != source_manifest["metadata"]["config.json"]["sha256"]:
        raise ValueError("tokenizer config differs from source manifest")
    return doc


def prepare(root, manifest, panel_root, output, *, pilot_subset=False, native_class_lengths=False):
    from panel_corpus import prepare_panel_corpus
    from transformers import PreTrainedTokenizerFast

    if pilot_subset and native_class_lengths:
        raise ValueError("native class lengths only apply to the three-component panel")
    verify_assets(root, manifest)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(root, local_files_only=True)
    if not tokenizer.is_fast or not isinstance(tokenizer.chat_template, str):
        raise ValueError("pinned source lacks native fast tokenizer/chat template")
    if sha(tokenizer.chat_template.encode()) != sha((root / "chat_template.jinja").read_bytes()):
        raise ValueError("native tokenizer did not use exact pinned chat template")
    # The prior reviewed Inkling max-effort contract must remain true under
    # the new metadata revision. Refuse silently changed effort behavior.
    from inkling2.prepare_corpus import tokenizer_probes
    tokenizer_probes(tokenizer)
    result = prepare_panel_corpus(root, panel_root, output, source_repo=REPO,
                                  source_revision=REVISION, chat_kwargs=CHAT, schema=SCHEMA,
                                  contract=CONTRACT, assets=ASSETS, full=not pilot_subset, tokenizer=tokenizer,
                                  components=("agentic", "exl3_standard") if pilot_subset else None,
                                  long_context_mode="windowed",
                                  exact_native_lengths=EXACT_NATIVE_LENGTHS if native_class_lengths else None)
    verify_assets(root, manifest)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--panel", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--fetch-only", action="store_true")
    p.add_argument("--pilot-subset", action="store_true", help="explicit non-production two-component corpus")
    p.add_argument("--native-class-lengths", action="store_true",
                   help="require exact reviewed native lengths for the two v3 class outliers")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if not args.assets.exists():
        info = fetch_assets(args.assets, manifest)
    else:
        info = verify_assets(args.assets, manifest)
    if args.fetch_only:
        print(json.dumps(info))
    else:
        if args.panel is None or args.output is None:
            p.error("--panel and --output required for preparation")
        result = prepare(args.assets, manifest, args.panel, args.output, pilot_subset=args.pilot_subset,
                         native_class_lengths=args.native_class_lengths)
        print(json.dumps({k: {f: v[f] for f in ("count", "tokens", "longest")}
                          for k, v in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
