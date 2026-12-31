from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "build/kernel-cache-identity.py"
ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location("kernel_cache_identity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
IDENTITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IDENTITY)


def fixture_payload(source: Path, environment_id: str = "sha256:image") -> dict:
    return {
        "schema": IDENTITY.SCHEMA,
        "environment_id": environment_id,
        "flashinfer": {
            "root": str(source.resolve()),
            "source_tree_sha256": IDENTITY.tree_sha256(source),
        },
    }


def test_tree_digest_tracks_source_and_ignores_python_cache(tmp_path: Path) -> None:
    source = tmp_path / "flashinfer"
    source.mkdir()
    kernel = source / "kernel.py"
    kernel.write_text("VALUE = 1\n", encoding="utf-8")
    initial = IDENTITY.tree_sha256(source)

    pycache = source / "__pycache__"
    pycache.mkdir()
    (pycache / "kernel.cpython-312.pyc").write_bytes(b"generated")
    assert IDENTITY.tree_sha256(source) == initial

    kernel.write_text("VALUE = 2\n", encoding="utf-8")
    assert IDENTITY.tree_sha256(source) != initial


def test_identity_changes_with_environment_or_source(tmp_path: Path) -> None:
    source = tmp_path / "flashinfer"
    source.mkdir()
    kernel = source / "kernel.py"
    kernel.write_text("VALUE = 1\n", encoding="utf-8")
    first = IDENTITY.identity_key(fixture_payload(source))
    assert first != IDENTITY.identity_key(fixture_payload(source, "sha256:new-image"))
    kernel.write_text("VALUE = 2\n", encoding="utf-8")
    assert first != IDENTITY.identity_key(fixture_payload(source))


def test_materialize_is_deterministic_and_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "flashinfer"
    source.mkdir()
    (source / "kernel.py").write_text("VALUE = 1\n", encoding="utf-8")
    payload = fixture_payload(source)
    key = IDENTITY.identity_key(payload)
    first = IDENTITY.materialize(tmp_path / "cache", payload, key)
    assert IDENTITY.materialize(tmp_path / "cache", payload, key) == first
    manifest_path = first / "IDENTITY.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["identity"] == key

    manifest["payload"]["environment_id"] = "corrupt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IDENTITY.CacheIdentityError, match="manifest mismatch"):
        IDENTITY.materialize(tmp_path / "cache", payload, key)


def test_missing_environment_identity_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "flashinfer"
    source.mkdir()
    with pytest.raises(IDENTITY.CacheIdentityError, match="missing or invalid"):
        IDENTITY.identity_payload(source, "")


def test_release_image_packages_cache_identity_helper() -> None:
    dockerfile = (ROOT / "docker" / "Dockerfile.release").read_text(encoding="utf-8")
    assert (
        "COPY scripts/build/kernel-cache-identity.py "
        "/opt/cuteafd/scripts/build/kernel-cache-identity.py"
    ) in dockerfile


def test_release_image_packages_kernel_records_for_pinned_sparkinfer() -> None:
    dockerfile = (ROOT / "docker" / "Dockerfile.release").read_text(encoding="utf-8")
    assert (
        "COPY scripts/build/kernel-records.py "
        "/opt/cuteafd/scripts/build/kernel-records.py"
    ) in dockerfile
    pinned = (ROOT / "python" / "tools" / "lib" / "_pinned_sparkinfer.py").read_text(
        encoding="utf-8"
    )
    assert "scripts/build/kernel-records.py" in pinned


