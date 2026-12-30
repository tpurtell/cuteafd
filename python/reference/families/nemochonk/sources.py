"""Pinned text and weight identities for NemoChonk Flash and Nano fidelity capture."""
from pathlib import Path
import hashlib

CHECKPOINT = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
REVISION = "418b84aa0a1f4c912fe220f544f515a44b259389"
PARAMS = "3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65"
NANO_CHECKPOINT = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
NANO_REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
NANO_PARAMS = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"
# Both releases ship the same tekken.json.
TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
# revision -> (checkpoint, params.json digest, decoder blocks)
CHECKPOINTS = {REVISION: (CHECKPOINT, PARAMS, 52), NANO_REVISION: (NANO_CHECKPOINT, NANO_PARAMS, 40)}


def root_arithmetic(revision):
    source = "Official NemoChonk Flash consolidated BF16/MXFP4 weights"
    note = ""
    if revision == NANO_REVISION:
        source = "Official NemoChonk Nano consolidated BF16/MXFP4 weights"
        note = " The optional MXFP8 core scales (qscale_weight) are not applied."
    elif revision != REVISION:
        raise ValueError(f"unknown NemoChonk snapshot revision {revision}")
    return {"source": source,
            "arithmetic": "F32 upcast BF16 core and exact MXFP4 E2M1 x E8M0 expert dequantization. "
            "F32 activations, GDP, DSA indexer, KV, residuals and head. No TF32, MTP or cache." + note}


def identity(snapshot: Path):
    if snapshot.name not in CHECKPOINTS:
        raise ValueError(f"unknown NemoChonk snapshot revision {snapshot.name}")
    checkpoint, params, _ = CHECKPOINTS[snapshot.name]
    if (hashlib.sha256((snapshot / "params.json").read_bytes()).hexdigest() != params
            or hashlib.sha256((snapshot / "tekken.json").read_bytes()).hexdigest() != TEKKEN):
        raise ValueError(f"expected {checkpoint} at {snapshot.name} with original params and tekken")
    return dict(checkpoint=checkpoint, snapshot_revision=snapshot.name, config_sha256=params,
                tokenizer_sha256=TEKKEN, tokenizer_kind="tekken")
