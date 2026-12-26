"""FITQ2 generation for an encoder swap on the same GLM-5.4 LM, never a text golden."""
import json
from pathlib import Path
import re

from families.glm54 import model


def reference_snapshot():
    return {"checkpoint": model.CHECKPOINT, "snapshot_revision": model.REVISION,
            "config_sha256": model.SNAPSHOT_PINS["config.json"],
            "tokenizer_sha256": model.SNAPSHOT_PINS["tokenizer.json"]}


def _digest(value, length):
    return isinstance(value, str) and len(value) == length and re.fullmatch(r"[0-9a-f]+", value)


def validate_arm(arm, checkpoint):
    if (not isinstance(arm, dict) or not isinstance(checkpoint, str) or not checkpoint
            or checkpoint != arm.get("checkpoint")
            or not _digest(arm.get("snapshot_revision"), 40)
            or not _digest(arm.get("config_sha256"), 64)
            or arm.get("tokenizer_sha256") != model.SNAPSHOT_PINS["tokenizer.json"]
            or arm.get("head") != "fq6" or arm.get("speculation") is not False
            or arm.get("prefix_cache") is not False
            or any(arm.get(k) not in ("bf16", "family_native", "checkpoint")
                   for k in ("activations", "kv", "state"))):
        raise ValueError("tower-only generation requires a pinned cold GLM-5.4 FQ6-head arm")


def matches_snapshot(snapshot, arm):
    return (snapshot.parent.name == "snapshots"
            and snapshot.parent.parent.name == "models--" + arm["checkpoint"].replace("/", "--")
            and snapshot.name == arm["snapshot_revision"])


def check_snapshot(snapshot, checkpoint, arm, tokenizer_sha256):
    validate_arm(arm, checkpoint)
    if (not matches_snapshot(snapshot, arm)
            or model.sha256(snapshot / "config.json") != arm["config_sha256"]
            or model.sha256(snapshot / "tokenizer.json") != arm["tokenizer_sha256"]
            or tokenizer_sha256 != arm["tokenizer_sha256"]):
        raise ValueError("tower-only generation snapshot differs from the pinned arm")
    source = json.loads((snapshot / "cuteafd.json").read_bytes()).get("source", {})
    fitq = json.loads((snapshot / "fitq_manifest.json").read_bytes())
    head = fitq.get("tensors", {}).get(model.HEAD, {})
    if (source.get("repo") != model.CHECKPOINT or source.get("revision") != model.REVISION
            or fitq.get("meta", {}).get("model", {}).get("config_sha256") != model.SNAPSHOT_PINS["config.json"]
            or head.get("role") != "head" or head.get("code") != arm["head"]):
        raise ValueError("GLM-5.4 FITQ source or head differs from the tower-only arm")


def check_server(server, arm):
    if (not isinstance(server, dict) or server.get("family") != "glm54"
            or server.get("model") != arm["checkpoint"]
            or not matches_snapshot(Path(server.get("snapshot") or ""), arm)):
        raise ValueError("tower-only probe server differs from the pinned generation snapshot")


def check_panel(panel):
    arm = panel.get("generation_arm", {})
    validate_arm(arm, panel.get("checkpoint"))
    check_server(panel.get("generation_server", {}), arm)
    spans = [s for w in panel["windows"] for s in w.get("media", [])]
    if (panel.get("family") != "glm54" or panel.get("model") != arm["checkpoint"]
            or panel.get("tokenizer_sha256") != arm["tokenizer_sha256"]
            or panel.get("reference_snapshot") != reference_snapshot()
            or not spans or any(s["kind"] != "image" for s in spans)):
        raise ValueError("tower-only panel requires GLM-5.4 images and the pinned BF16 reference")
