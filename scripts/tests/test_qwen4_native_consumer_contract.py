"""CPU-only dispatch/provenance contract tests, deliberately not golden fixtures.

The native producer's numerical proof is tested separately against real sealed
artifacts. A protocol stub here verifies that the consumer cannot accidentally
route a native claim through the older tiled/official/Ergo proof validators.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_windows import (NATIVE_QWEN4_GEOMETRY as NATIVE, NATIVE_QWEN4_PROOF as PROOF,
                              reference_geometry, validate_reference, validated_text_geometry,
                              validate_native_standard_panel, REFERENCE_PROOF_KEYS)

QWEN = {"family": "qwen4_moe", "checkpoint": "Qwen/Qwen4-35B-A3B"}
OTHER = {"family": "qwen3_5", "checkpoint": "another/model"}


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/bench" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("meta,panel,pattern", [
    ({"geometry": NATIVE, PROOF: {}}, OTHER, "requires the original"),
    ({"geometry": NATIVE, PROOF: {}}, {**QWEN, "checkpoint": QWEN["checkpoint"]+"-FP8"}, "requires the original"),
    ({"geometry": NATIVE, PROOF: {}, "checkpoint": OTHER["checkpoint"]}, QWEN, "requires the original"),
    ({"geometry": NATIVE, PROOF: {}, "family": OTHER["family"]}, QWEN, "requires the original"),
    ({"geometry": NATIVE}, QWEN, "lacks its versioned"),
    ({"geometry": "official-full", "official_full": {}}, QWEN, "requires native F32"),
    ({"geometry": "independent-windows", "independent_windows": {}}, QWEN, "requires native F32"),
    ({"geometry": "qwen4-native-f32-v2", "prefix_qualification": {}}, QWEN, "unsupported"),
    ({"geometry": "other", "prefix_qualification": {}}, OTHER, "unsupported"),
    ({"geometry": None, "prefix_qualification": {}}, OTHER, "unsupported"),
    ({"geometry": "tiled", "prefix_qualification": {}, PROOF: {}}, OTHER, "mixed"),
    ({"geometry": "official-full", "official_full": {}, PROOF: {}}, OTHER, "mixed"),
    ({"geometry": "independent-windows", "independent_windows": {}, PROOF: {}}, OTHER, "mixed"),
    ({"prefix_qualification": {}, "independent_windows": {}}, OTHER, "mixed"),
    ({"prefix_qualification": {}}, {**OTHER, "checkpoint": QWEN["checkpoint"]}, "another family"),
    ({"prefix_qualification": {}, "checkpoint": QWEN["checkpoint"]}, OTHER, "another family"),
])
def test_geometry_selector_fails_closed_before_family_proof(meta, panel, pattern):
    with pytest.raises(ValueError, match=pattern):
        validate_reference(meta, panel)


@pytest.mark.parametrize("other_proof", sorted(REFERENCE_PROOF_KEYS - {PROOF}))
def test_native_excludes_every_old_geometry_proof(other_proof):
    with pytest.raises(ValueError, match="mixed"):
        validate_reference({"geometry": NATIVE, PROOF: {}, other_proof: None}, QWEN)


def test_old_tiled_diagnostic_only_and_other_families_keep_original_path():
    incomplete_tiled = {"prefix_qualification": {}}
    # This is a dispatch-only assertion, not a valid qualification proof.
    assert reference_geometry(incomplete_tiled, QWEN) == "tiled"
    assert reference_geometry(incomplete_tiled, OTHER, require_native_qwen4=True) == "tiled"
    with pytest.raises(ValueError, match="requires native F32"):
        validated_text_geometry(incomplete_tiled, QWEN, require_native_qwen4=True)
    with pytest.raises(ValueError, match="lacks snapshot identity"):
        validate_reference(incomplete_tiled, OTHER)


def test_native_dispatch_calls_only_native_proof_and_carries_identity(monkeypatch):
    stub = ModuleType("families.qwen4_moe.native_contract")
    calls = []
    meta = {"geometry": NATIVE, PROOF: {"protocol_only": True}, "snapshot_identity": {"protocol_only": True}}
    # Stub only demonstrates dispatch/identity propagation, not passing model
    # evidence: no valid golden/qualification/package artifacts are produced.
    def verify(received, panel, identity):
        calls.append((received, panel, identity))
        return 248320
    stub.validate_proof = verify
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    vocab, evidence = validated_text_geometry(meta, QWEN, require_native_qwen4=True)
    assert calls == [(meta, QWEN, meta["snapshot_identity"])]
    assert vocab == 248320 and evidence == {"geometry": NATIVE, PROOF: meta[PROOF]}
    assert evidence[PROOF] is meta[PROOF]
    stub.validate_proof = lambda *args: (_ for _ in ()).throw(ValueError("native proof refused"))
    with pytest.raises(ValueError, match="native proof refused"):
        validated_text_geometry(meta, QWEN)


@pytest.mark.parametrize("meta,panel", [
    ({"geometry": NATIVE, PROOF: {}}, OTHER),
    ({"geometry": NATIVE}, QWEN),
    ({"geometry": "official-full", "official_full": {}}, QWEN),
    ({"prefix_qualification": {}}, QWEN),
    ({"geometry": NATIVE, PROOF: {}, "prefix_qualification": {}}, QWEN),
    ({"geometry": "unknown", "prefix_qualification": {}}, OTHER),
])
def test_direct_package_refuses_invalid_geometry_before_opening_evidence(tmp_path, meta, panel):
    package = tool("package-reference-only-fidelity")
    root = tmp_path / "source"
    (root / "golden").mkdir(parents=True)
    (root / "golden/meta.json").write_text(json.dumps(meta))
    (root / "golden/windows.json").write_text(json.dumps(panel))
    with pytest.raises(ValueError):
        package.package(root, tmp_path / "out", "unit", tmp_path / "tokenizer", tmp_path / "license")
    assert not (tmp_path / "out").exists()


def test_native_layout_refuses_partial_and_non_text_panel():
    for windows in ([], [{"block": "E", "id": "legacy", "tokens": [1], "score_from": 0,
                          "media": [{"protocol_only": True}]}]):
        with pytest.raises(ValueError, match="frozen Standard-v2"):
            validate_native_standard_panel({"windows": windows})


def test_native_converter_requests_raw_verification_and_never_old_prefix(tmp_path, monkeypatch):
    converter = tool("make-fidelity-reference")
    stub = ModuleType("families.qwen4_moe.native_contract")
    calls = []
    meta = {"geometry": NATIVE, PROOF: {"invalid": True}}
    panel = {**QWEN, "protocol_only": True}
    def refuse(root, document, manifest):
        calls.append((root, document, manifest))
        raise ValueError("native raw verification refused")
    stub.verify_raw = refuse
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    # Layout validation is covered separately; isolate the raw dispatch seam.
    monkeypatch.setattr(converter, "validate_native_standard_panel", lambda _: None)
    with pytest.raises(ValueError, match="native raw verification refused"):
        converter.verify_native_geometry(tmp_path / "golden", meta, panel, meta)
    assert calls == [(tmp_path, meta, panel)]
    with pytest.raises(ValueError, match="dataset golden directory"):
        converter.verify_native_geometry(tmp_path / "other", meta, panel, meta)
    converter.verify_native_geometry(tmp_path / "old", {}, OTHER, {"prefix_qualification": {}})
    assert len(calls) == 1
    assert not list(tmp_path.iterdir())
