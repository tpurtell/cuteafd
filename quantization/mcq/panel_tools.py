"""Load local v4 calibration tool tranches in their pinned native-render order.

Each target tokenizer and template requires its own packing audit.
"""
import hashlib
import json
from pathlib import Path

from .panel_corpus import (
    _FORBIDDEN_KEYS,
    _render_conversation,
    _validate_conversation,
)


class ToolTranches(dict):
    """Tranche mapping with the size of the unused calibration selection pool."""

    def __init__(self, tranches, *, unselected_count):
        super().__init__(tranches)
        self.unselected_count = unselected_count


def _checked_bytes(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{path.name}: payload digest differs from audit")
    return payload


def _checked_rows(path, digest):
    return (json.loads(line) for line in _checked_bytes(path, digest).splitlines())


def load_tool_tranches(tools_root: Path, packing_root: Path, tokenizer, *, audit_sha256: str,
                       max_context: int):
    """Return whole (token IDs, provenance) pairs per tranche or reject the panel."""
    audit_path = packing_root / "native-tools-audit.json"
    audit = json.loads(_checked_bytes(audit_path, audit_sha256))
    if type(max_context) is not int or max_context <= 0:
        raise ValueError("max_context must be positive")
    calibration = {}
    seen_ids, seen_content, schema_names = set(), set(), set()
    for split in ("screening", "calibration"):
        names = set()
        for row in _checked_rows(tools_root / f"{split}.jsonl", audit["inputs"][split]):
            rid = row["id"]
            meta = _validate_conversation(row)
            if (row["split"] != split or _FORBIDDEN_KEYS.intersection(row)
                    or not all(meta[k] for k in ("has_tools", "has_tool_calls", "has_tool_results"))
                    or row["content_sha256"] != meta["content_sha256"]):
                raise ValueError(f"{rid}: invalid {split} tool record")
            if rid in seen_ids or row["content_sha256"] in seen_content:
                raise ValueError(f"{rid}: duplicate tool ID or content")
            seen_ids.add(rid)
            seen_content.add(row["content_sha256"])
            names.update(t["function"]["name"] for t in row["tools"])
            if split == "calibration":
                calibration[rid] = row
        if names & schema_names:
            raise ValueError("screening tool schema names overlap calibration")
        schema_names.update(names)

    tranches = {}
    seen_hashes = set()
    for tranche in "ABC":
        declaration = audit["tranches"][tranche]
        entries = _checked_rows(packing_root / f"native-tools-{tranche}.jsonl",
                                declaration["manifest_sha256"])
        pairs = []
        for entry in entries:
            rid = entry["id"]
            row = calibration.pop(rid, None)
            if row is None or any(row[k] != entry[k] for k in ("family", "schema_version", "content_sha256")):
                raise ValueError(f"{rid}: unavailable or mismatched calibration record")
            ids, rendered = _render_conversation(row, tokenizer, _validate_conversation(row), audit["flags"])
            digest = rendered["input_ids_sha256"]
            if (len(ids) != entry["tokens"] or digest != entry["input_ids_sha256"]
                    or len(ids) > max_context or digest in seen_hashes):
                raise ValueError(f"{rid}: invalid native token length or digest")
            seen_hashes.add(digest)
            pairs.append((ids, dict(rendered, component="tools", tranche=tranche, family=row["family"],
                                    schema_version=row["schema_version"])))
        if len(pairs) != declaration["records"] or sum(len(ids) for ids, _ in pairs) != declaration["tokens"]:
            raise ValueError(f"{tranche}: tool tranche size differs")
        tranches[tranche] = pairs
    return ToolTranches(tranches, unselected_count=len(calibration))
