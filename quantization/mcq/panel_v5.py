"""Render the pinned Panel v5 calibration records for one checkpoint.

The output is the prepared directory that ``panel_corpus.load_v5_token_records`` reads: every record whole, in file
order, rendered once with the checkpoint's own chat template, without a generation prompt.

A chat template writes one reasoning effort per conversation. For a family in ``FAMILIES`` with an "off" value, a
conversation whose answers contain no reasoning is rendered with it. A conversation with reasoning in at least one
answer keeps the effort: "off" would contradict that reasoning, and the Hy4 template would even drop it.

    python -m quantization.mcq.panel_v5 --source SNAPSHOT --source-repo ORG/NAME --panel calibration.jsonl --output DIR
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, NamedTuple

from . import panel_corpus as pc

CALIBRATION_SHA256 = "26b6b15feb64ef655f2cbb82df22204533c5fd335451878b8af3c095e688db07"
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")


class Family(NamedTuple):
    chat: dict[str, Any]
    off: str | None  # reasoning_effort for a conversation without reasoning; None keeps chat's effort


_ADAPTIVE = Family(dict(reasoning_effort="high", preserve_thinking=True), None)
_HY4 = Family(dict(reasoning_effort="high", preserved_thinking=True), "no_think")
_INKLING2 = Family(dict(reasoning_effort="high"), "none")
# By config.json model_type. A new family is added here only after reading its template for an "off" value.
FAMILIES = {
    # The GLM templates have no "off"; an answer without reasoning is an empty think block at every effort.
    "glm5_next": _ADAPTIVE, "glm_loop": _ADAPTIVE, "glm_moe_dsa": _ADAPTIVE,
    # Qwen4 has "off", but its official encoder lets every other effort answer without reasoning too ("adaptive
    # mode"). The published Qwen4 set uses "high" throughout and stays as it is.
    "qwen4_moe": _ADAPTIVE,
    "hy_v4_flash": _HY4, "hy_v4_vl": _HY4,
    "inkling2": _INKLING2, "inkling2_loop": _INKLING2,
}


def render_record(record, tokenizer, family: Family) -> tuple[list[int], str | None]:
    """Return one record's token IDs and the effort in its header (None for raw text)."""
    if "text" in record:
        return tokenizer.encode(record["text"], add_special_tokens=False), None
    meta = pc._validate_conversation(dict(record, split="calibration"))
    ids, entry = pc._render_conversation(record, tokenizer, meta, family.chat)
    effort = family.chat["reasoning_effort"]
    if family.off is None:
        return ids, effort
    if meta["has_reasoning"]:
        if False in (entry["history_reasoning_preserved"], entry["final_reasoning_preserved"]):
            raise ValueError(f"{record['id']}: the template dropped reasoning under effort {effort!r}")
        return ids, effort
    off_ids, _ = pc._render_conversation(record, tokenizer, meta, dict(family.chat, reasoning_effort=family.off))
    if off_ids == ids:
        raise ValueError(f"{record['id']}: effort {family.off!r} does not change the rendered header")
    return off_ids, family.off


def rendering(model_type: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """The template options behind a prepared directory, as a package records them: no generation prompt, and the reasoning
    effort by how many conversations have it."""
    return dict(FAMILIES[model_type].chat, tokenize=True, add_generation_prompt=False,
                **({"reasoning_effort": manifest["reasoning_effort_rows"]} if "reasoning_effort_rows" in manifest else {}))


def prepare_panel_v5(source: Path | str, panel: Path | str, output: Path | str, *, source_repo: str,
                     tokenizer_subfolder: str = "", panel_sha256: str = CALIBRATION_SHA256) -> dict[str, Any]:
    """Write ``calibration.safetensors`` and ``manifest.json`` to a fresh directory; return the manifest."""
    import numpy as np
    from safetensors.numpy import save_file
    from transformers import AutoTokenizer

    source, panel, output = Path(source).absolute(), Path(panel), Path(output).absolute()
    if output.exists():
        raise ValueError(f"output exists: {output}")
    if pc.sha256_file(panel) != panel_sha256:
        raise ValueError("Panel v5 calibration.jsonl hash differs")
    model_type = json.loads((source / "config.json").read_text())["model_type"]
    if model_type not in FAMILIES:
        raise ValueError(f"no reasoning setting for model_type {model_type!r}: read its chat template for an "
                         "\"off\" value and add it to FAMILIES")
    family = FAMILIES[model_type]
    folder = source / tokenizer_subfolder
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)

    flat, offsets, records, rows, tokens = [], [0], [], Counter(), Counter()
    with panel.open(encoding="utf-8") as lines:
        for record in map(json.loads, lines):
            ids, effort = render_record(record, tokenizer, family)
            records.append(dict(id=record["id"], component=record["component"], offset=len(flat), tokens=len(ids),
                                input_ids_sha256=pc.ids_sha256(ids)))
            flat.extend(ids)
            offsets.append(len(flat))
            rows[effort] += 1
            tokens[effort] += len(ids)
    vocab = max(tokenizer.get_vocab().values()) + 1

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        path = stage / "calibration.safetensors"
        save_file(dict(input_ids=np.array(flat, dtype=np.int64), offsets=np.array(offsets, dtype=np.int64)), path)
        manifest = dict(
            schema=pc.V5_PREPARED_SCHEMA, checkpoint=source_repo, revision=source.name,
            tokenizer=dict(vocab_size=vocab, subfolder=tokenizer_subfolder,
                           files={name: pc.sha256_file(folder / name) for name in TOKENIZER_FILES
                                  if (folder / name).is_file()}),
            tokens=len(flat), sha256=pc.sha256_file(path), records=records, status="passed")
        if family.off is not None:
            manifest["reasoning_effort_rows"] = {k: n for k, n in rows.items() if k is not None}
        content = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        (stage / "manifest.json").write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        pc.load_v5_token_records(stage, checkpoint=source_repo, revision=source.name, manifest_sha256=digest)
        stage.chmod(0o755)
        stage.rename(output)
        pc.fsync_directory(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    for effort, count in rows.most_common():
        print(f"{'raw text' if effort is None else 'effort ' + effort}: {count} rows, {tokens[effort]} tokens")
    return dict(manifest, manifest_sha256=digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-subfolder", default="")
    args = parser.parse_args()
    prepare_panel_v5(args.source, args.panel, args.output, source_repo=args.source_repo,
                     tokenizer_subfolder=args.tokenizer_subfolder)
    print("manifest sha256", pc.sha256_file(args.output / "manifest.json"))


if __name__ == "__main__":
    main()
