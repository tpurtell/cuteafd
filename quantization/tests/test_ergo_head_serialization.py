"""CPU scheduling/control guards; no generated weight or numerical witness."""
from copy import deepcopy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import lineage, production_core
from ernie55_flash.identity import digest
from kimi_k3.uniform_k2.storage import atomic_json
from test_ergo_lineage import _make_identity


def _pair():
    parent = _make_identity(code_overrides={
        lineage.HEAD_SERIAL_CORE: lineage.HEAD_SERIAL_BEFORE,
        "quantization/ergo/lineage.py": "1" * 64,
    })
    child = deepcopy(parent)
    child["code"][lineage.HEAD_SERIAL_CORE] = lineage.HEAD_SERIAL_AFTER
    child["code"]["quantization/ergo/lineage.py"] = "2" * 64
    child["down_qualification_sha256"] = "9" * 64
    return parent, child


def _scope(parent, prior):
    key = digest(parent)
    # Pure control metadata witness, not a fabricated fit result. Actual
    # production validation is a separate read-only receipt audit.
    return dict(
        identity_sha256=key, failure_sha256=digest(prior),
        cause="interrupted process", resolution="serialize host-offloaded widths",
        scope=lineage.HEAD_SERIAL_SCOPE,
        head_serialization=dict(
            frontier=lineage._head_expected_frontier(key), frontier_sha256="3" * 64,
            boundary_manifest_sha256={name: "4" * 64 for name in lineage._head_stage_names()},
            decoder_metrics_sha256={name: "5" * 64 for name in lineage._head_metric_names()},
            decoder_transfer_digest="6" * 64, decoder_metric_count=32768,
            decoder_group_count=2080, producer_audit_sha256="7" * 64,
            receiver_audit_sha256="8" * 64),
    )


def test_exact_production_core_sha_pair():
    assert hashlib.sha256(Path(production_core.__file__).read_bytes()).hexdigest() == lineage.HEAD_SERIAL_AFTER
    parent, child = _pair()
    lineage.check_compatible_identities(parent, child)
    # New source-bound qualification is mandatory for the exact exception.
    with pytest.raises(ValueError, match="immutable numerical file"):
        lineage._check_code_upgrade_only(parent["code"], child["code"], for_qualification=True)


@pytest.mark.parametrize("cells", [500_000_001, 262144 * 8192])
def test_host_offload_geometry_serializes_before_any_cuda_or_slot_call(monkeypatch, cells):
    # Only shape/numel control geometry, not synthetic model weights.
    weight = SimpleNamespace(shape=(262144, 8192), numel=lambda: cells)
    cov, metrics, sentinel = object(), [], object()
    calls = []

    def encode(name, mat, H, widths, device, out):
        assert (name, mat, H, widths, out) == ("output", weight, cov, (8, 6), metrics)
        calls.append(widths)
        return sentinel

    def forbidden(*args, **kwargs):
        raise AssertionError("huge matrix must not enter concurrent CUDA scheduling")

    monkeypatch.setattr(production_core, "encode", encode)
    monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)
    monkeypatch.setattr(production_core, "run_on_slot", forbidden)
    assert production_core.encode_dual_width("output", weight, cov, (8, 6), "cuda:0", metrics) is sentinel
    assert calls == [(8, 6)]


@pytest.mark.parametrize("cells", [499_999_999, 500_000_000])
def test_exact_offload_threshold_preserves_smaller_parallel_selection(monkeypatch, cells):
    weight = SimpleNamespace(shape=(8192, 8192), numel=lambda: cells)

    class ReachedParallelPath(Exception):
        pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (32 << 30, 96 << 30))
    monkeypatch.setattr(production_core, "_warmup_exl3_caches",
                        lambda dev: (_ for _ in ()).throw(ReachedParallelPath()))
    with pytest.raises(ReachedParallelPath):
        production_core.encode_dual_width("small", weight, object(), (8, 6), "cuda:0", [])


@pytest.mark.parametrize("change, message", [
    ("wrong_core", "immutable numerical file"),
    ("reuse_qualification", "fresh qualification"),
    ("extra_orchestration", "exact core/lineage patch"),
    ("old_core_unknown", "immutable numerical file"),
])
def test_no_broad_lineage_exception(change, message):
    parent, child = _pair()
    if change == "wrong_core":
        child["code"][lineage.HEAD_SERIAL_CORE] = "a" * 64
    elif change == "reuse_qualification":
        child["down_qualification_sha256"] = parent["down_qualification_sha256"]
    elif change == "extra_orchestration":
        child["code"]["quantization/ergo/run.py"] = "b" * 64
    else:
        parent["code"][lineage.HEAD_SERIAL_CORE] = "c" * 64
    with pytest.raises(ValueError, match=message):
        lineage.check_compatible_identities(parent, child)


def test_head_scope_rejects_other_frontier_and_missing_decoders(tmp_path):
    parent, _ = _pair()
    key = digest(parent)
    prior = dict(identity_sha256=key, id="old-interrupted", status="running")
    diag = _scope(parent, prior)
    (tmp_path / "metrics").mkdir()
    (tmp_path / "writers").mkdir()
    # Persisted scope must be exact head; no decoder-layer transition.
    wrong = deepcopy(diag)
    wrong["head_serialization"]["frontier"]["next_layer"] = 63
    with pytest.raises(ValueError, match="boundary-064 scope"):
        lineage._head_serialization_diagnosis(wrong, key)
    actual = lineage._head_expected_frontier(key)
    atomic_json(tmp_path / "frontier.json", actual | {"phase": "layers"})
    with pytest.raises(ValueError, match="interrupted final-head"):
        lineage._verify_head_serialization_frontier(tmp_path, diag, key, prior)
    atomic_json(tmp_path / "frontier.json", actual)
    diag["head_serialization"]["frontier_sha256"] = hashlib.sha256((tmp_path / "frontier.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="all 64 sealed decoder metrics"):
        lineage._verify_head_serialization_frontier(tmp_path, diag, key, prior)
    with pytest.raises(ValueError, match="interrupted final-head"):
        lineage._verify_head_serialization_frontier(tmp_path, diag, key, prior | {"status": "closed"})


def test_stale_running_attempt_archived_exactly_by_scoped_transition(tmp_path, monkeypatch):
    parent, child = _pair()
    key = digest(parent)
    prior = dict(identity_sha256=key, id="original-interrupted-id", status="running")
    diag = _scope(parent, prior)
    atomic_json(tmp_path / "identity.json", parent)
    atomic_json(tmp_path / "attempt.json", prior)
    path = tmp_path / "diagnosis.json"
    atomic_json(path, diag)
    calls = []

    def checked(root, actual_diag, parent_key, actual_attempt):
        # Isolate the transition transaction from the live data verifier.
        # The positive live verifier is run against actual sealed receipts,
        # not invented decoder metrics.
        assert root == tmp_path and actual_diag == diag and parent_key == key and actual_attempt == prior
        lineage._head_serialization_diagnosis(actual_diag, parent_key)
        calls.append(parent_key)

    monkeypatch.setattr(lineage, "_verify_head_serialization_frontier", checked)
    result = lineage.record_transition(tmp_path, parent_identity=parent, child_identity=child,
                                       prior_attempt=prior, diagnosis_path=path, diagnosis=diag)
    assert calls == [key] and result.active_key == digest(child)
    archived = tmp_path / "failures" / (digest(prior) + ".json")
    assert json.loads(archived.read_bytes()) == prior
    assert json.loads((tmp_path / "attempt.json").read_bytes()) == prior  # no relabel
    assert lineage.load_lineage(tmp_path).active_key == digest(child)
    bad = deepcopy(diag)
    bad.pop("scope")
    atomic_json(path, bad)
    other = tmp_path / "other"
    other.mkdir()
    atomic_json(other / "identity.json", parent)
    atomic_json(other / "attempt.json", prior)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="boundary-064 scope"):
        lineage.record_transition(other, parent_identity=parent, child_identity=child,
                                   prior_attempt=prior, diagnosis_path=path, diagnosis=bad)
    assert not (other / "lineage.json").exists()
