"""Pinned text and weight identities for NemoChonk Flash fidelity capture."""
from pathlib import Path
import hashlib

CHECKPOINT = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
REVISION = "418b84aa0a1f4c912fe220f544f515a44b259389"
PARAMS = "3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65"
TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"


def identity(snapshot: Path):
    if (snapshot.name != REVISION or hashlib.sha256((snapshot / "params.json").read_bytes()).hexdigest() != PARAMS
            or hashlib.sha256((snapshot / "tekken.json").read_bytes()).hexdigest() != TEKKEN):
        raise ValueError(f"expected {CHECKPOINT} at {REVISION} with original params and tekken")
    return dict(checkpoint=CHECKPOINT, snapshot_revision=REVISION, config_sha256=PARAMS,
                tokenizer_sha256=TEKKEN, tokenizer_kind="tekken")
