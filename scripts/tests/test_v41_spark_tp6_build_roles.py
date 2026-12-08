"""Focused wide V4.1 native decode export attestation."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "scripts" / "build" / "write-v41-expert-tp-manifest.py"


def _role_geometry(role: str) -> tuple:
    sys.path.insert(0, str(REPO / "python" / "tools"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_tp6_export_tables", REPO / "python" / "tools" / "aot" / "export_b12x_slices_aot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ROLE_GEOMETRY[role]


CAPACITIES = (1, 16, 64, 256, 1024, 4096)


def _write_export(directory: Path, role: str) -> Path:
    import hashlib

    experts, intermediate, kernel_intermediate, topk = _role_geometry(role)
    directory.mkdir(parents=True, exist_ok=True)
    variants = []
    artifact_sha256 = {}
    wide = role in ("spark", "spark_tp6", "spark_tp8")
    capacities = sorted((*CAPACITIES, 128)) if wide else CAPACITIES
    for capacity in capacities:
        header = directory / f"v41_{role}_m{capacity}.h"
        obj = directory / f"v41_{role}_m{capacity}.o"
        header.write_text("// stub\n", encoding="utf-8")
        obj.write_bytes(f"stub-object-{capacity}\n".encode())
        variants.append({"name": f"v41_{role}_m{capacity}", "capacity_rows": capacity})
        artifact_sha256[header.name] = hashlib.sha256(header.read_bytes()).hexdigest()
        artifact_sha256[obj.name] = hashlib.sha256(obj.read_bytes()).hexdigest()
    manifest = {
        "schema": 1,
        "role": role,
        "spark_tp_degree": {"spark": 4, "spark_tp2": 2, "spark_tp3": 3, "spark_tp6": 6, "spark_tp8": 8}[role],
        "capability": [12, 1],
        "sparkinfer_revision": "0" * 40,
        "geometry": {
            "experts": experts,
            "hidden": 5120,
            "intermediate": intermediate,
            "kernel_intermediate": kernel_intermediate,
            "topk": topk,
        },
        "variants": variants,
        "decode_capacities": [1, 16, 64, 128, 256] if wide else [1, 16, 64],
        "artifact_sha256": artifact_sha256,
    }
    path = directory / "v41_experts.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize("role", ["spark", "spark_tp6", "spark_tp8"])
def test_native_wide_decode_attestation_fails_without_m128(tmp_path, role):
    spec = importlib.util.spec_from_file_location("v41_tp_manifest", MANIFEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = _write_export(tmp_path, role)
    payload = json.loads(path.read_text())
    module.validate_native_wide_decode(path, payload)
    with pytest.raises(SystemExit):
        module.validate_native_wide_decode(path, {**payload, "decode_capacities": [1, 16, 64]})
    with pytest.raises(SystemExit):
        module.validate_native_wide_decode(path, {**payload, "variants": [
            v for v in payload["variants"] if v["capacity_rows"] != 128]})
    (tmp_path / f"v41_{role}_m128.o").unlink()
    with pytest.raises(SystemExit):
        module.validate_native_wide_decode(path, payload)
