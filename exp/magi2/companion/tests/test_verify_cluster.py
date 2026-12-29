"""Pure-CPU tests for `exp/magi2/scripts/verify_magi2_cluster.py` and `raptor_2rtx_6sparks.json`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "verify_magi2_cluster.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("verify_magi2_cluster", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_raptor_cluster_spec_and_programs_manifest_and_m2cp_offline():
    mod = _load_verify_module()
    res = mod.run_offline_verification(
        model_dir=mod.DEFAULT_HF_HUB_DIR,
        cluster_spec_path=mod.DEFAULT_CLUSTER_SPEC,
        programs_dir=None,
        magi2_bin=None,
        synthetic=False,  # audits real mounted 37-shard headers when present!
    )
    assert res["mode"] == "offline_cpu"
    assert res["cluster_spec"]["rtx_count"] == 2
    assert res["cluster_spec"]["spark_count"] == 6
    assert res["cluster_spec"]["heads_rtx"] == 4
    assert res["checkpoint"]["shards_verified"] == 37
    assert res["checkpoint"]["tensors_verified"] == 1936
    assert res["checkpoint"]["packed_nvfp4_bytes"] == 243 * (1 << 30)
    assert res["checkpoint"]["quantized_persistent_storage_ok"] is True
    assert res["programs"]["verified"] is True
    assert res["programs"]["sms"] == [120, 121]
    assert res["m2cp"]["m2cp_ping_ok"] is True
    assert res["m2cp"]["m2cp_decode_valid_ftyp"] is True
