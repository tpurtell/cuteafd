"""Local panel loader contracts using five unmodified #1103 tool-bank records.

The sample contains the four shortest calibration rows and the shortest screening
row, selected stably by byte length from the 2026-12-22 generated JSONL files.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq.panel_corpus import _content_hash, ids_sha256
from mcq.panel_tools import load_tool_tranches


class ByteTokenizer:
    """Exercise native-template dispatch with a deterministic reversible encoding."""

    def apply_chat_template(self, messages, *, tools, **flags):
        assert flags == dict(tokenize=True, add_generation_prompt=False, return_dict=False,
                             padding=False, truncation=False)
        return list(self.text(messages, tools).encode())

    @staticmethod
    def text(messages, tools):
        return "\n".join([json.dumps(tools), json.dumps(messages), *(m["content"] for m in messages)])

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def __len__(self):
        return 256


def write(path, payload):
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def jsonl(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def load_sample(root, fault=None):
    tokenizer = ByteTokenizer()
    sample = Path(__file__).parent / "data/panel_v4_tool_sample.jsonl"
    rows = [json.loads(line) for line in sample.read_bytes().splitlines()]
    calibration, screening = rows[:4], rows[4:]
    if fault == "split":
        screening[0]["split"] = "calibration"
    if fault == "duplicate_id":
        calibration[-1]["id"] = screening[0]["id"]
    if fault == "duplicate_content":
        calibration[-1] = dict(calibration[0], id=calibration[-1]["id"])
    if fault == "schema_overlap":
        row = screening[0]
        row["tools"] = deepcopy(calibration[0]["tools"])
        row["content_sha256"] = _content_hash(row["messages"], row["tools"])
    audit = dict(inputs={}, flags={}, tranches={})
    for split, records in (("calibration", calibration), ("screening", screening)):
        digest = write(root / f"{split}.jsonl", jsonl(records))
        audit["inputs"][split] = "" if fault == "input_digest" else digest
    for tranche, row in zip("ABC", calibration[:3]):
        entry = {k: row[k] for k in ("id", "family", "schema_version", "content_sha256")}
        ids = list(tokenizer.text(row["messages"], row["tools"]).encode())
        entry.update(tokens=len(ids), input_ids_sha256=ids_sha256(ids))
        if tranche == "C":
            if fault == "count":
                entry["tokens"] += 1
            if fault == "digest":
                entry["input_ids_sha256"] = ""
            if fault == "screening_selection":
                entry["id"] = screening[0]["id"]
        digest = write(root / f"native-tools-{tranche}.jsonl", jsonl([entry]))
        audit["tranches"][tranche] = dict(manifest_sha256="" if fault == "manifest_digest" else digest,
                                           records=2 if fault == "tranche_records" else 1,
                                           tokens=len(ids) + (fault == "tranche_tokens"))
    digest = write(root / "native-tools-audit.json", json.dumps(audit).encode())
    return load_tool_tranches(root, root, tokenizer, audit_sha256="" if fault == "audit_digest" else digest,
                              max_context=1 if fault == "context" else 16384)


def test_load_tool_sample(tmp_path):
    selected = load_sample(tmp_path)
    assert list(selected) == list("ABC")
    assert selected.unselected_count == 1
    assert all(len(pairs) == 1 and pairs[0][1]["split"] == "calibration" for pairs in selected.values())


@pytest.mark.parametrize(("fault", "message"), [
    ("audit_digest", "native-tools-audit.json: payload digest differs"),
    ("input_digest", "screening.jsonl: payload digest differs"),
    ("manifest_digest", "native-tools-A.jsonl: payload digest differs"),
    ("split", "invalid screening tool record"),
    ("duplicate_id", "duplicate tool ID or content"),
    ("duplicate_content", "duplicate tool ID or content"),
    ("schema_overlap", "screening tool schema names overlap"),
    ("screening_selection", "unavailable or mismatched calibration record"),
    ("count", "invalid native token length or digest"),
    ("digest", "invalid native token length or digest"),
    ("context", "invalid native token length or digest"),
    ("tranche_tokens", "tool tranche size differs"),
    ("tranche_records", "tool tranche size differs"),
])
def test_refuse_tool_sample(tmp_path, fault, message):
    with pytest.raises(ValueError, match=message):
        load_sample(tmp_path, fault)
