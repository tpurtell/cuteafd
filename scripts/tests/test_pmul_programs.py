import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pmul_packaging", ROOT / "scripts/build/package-pmul-programs.py")
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)


def test_legacy_union_remains_byte_identical_and_drops_stale_companion(tmp_path):
    primary = tmp_path / "PROGRAMS.json"
    data = b'{"schema":1, "programs":[]}\n'
    primary.write_bytes(data)
    companion = tmp_path / "PROGRAMS.spark.json"
    companion.touch()
    with pytest.raises(ValueError, match="unexpected"):
        package.package(ROOT, primary, "coordinator", None, check=True)
    package.package(ROOT, primary, "coordinator", None)
    assert primary.read_bytes() == data
    assert not companion.exists()
    package.package(ROOT, primary, "coordinator", None, check=True)


def test_supplied_companion_requires_pmul_coordinator(tmp_path):
    primary = tmp_path / "PROGRAMS.json"
    primary.write_text('{"schema":1, "programs":[]}')
    with pytest.raises(ValueError, match="requires a PMUL coordinator"):
        package.package(ROOT, primary, "coordinator", primary)


@pytest.mark.parametrize(("pin", "capability"), [("wrong", [12, 1]), ("pinned", [12, 0])])
def test_wrong_role_and_revision_fail_before_native_validation(pin, capability):
    with pytest.raises(ValueError, match="fork pin or capability"):
        package.verify(dict(schema=1, sparkinfer_revision=pin, capability=capability), "spark", "pinned", None)


def test_installed_pair_uses_exact_worker_bytes(tmp_path):
    rtx = os.getenv("CUTEAFD_PMUL_TEST_RTX_PROGRAMS")
    spark = os.getenv("CUTEAFD_PMUL_SPARK_PROGRAMS")
    if not (rtx and spark):
        pytest.skip("requires both actual native role exports at the checkout pin")
    primary = tmp_path / "coordinator/PROGRAMS.json"
    worker = tmp_path / "expert/PROGRAMS.json"
    for target, source in ((primary, rtx), (worker, spark)):
        target.parent.mkdir()
        target.write_bytes(Path(source).read_bytes())
        assert package.entries(json.loads(target.read_bytes()))
    package.package(ROOT, worker, "spark", None)
    package.package(ROOT, primary, "coordinator", None)
    assert primary.with_name("PROGRAMS.spark.json").read_bytes() == worker.read_bytes()
    package.package(ROOT, primary, "coordinator", None, check=True)
    with pytest.raises(ValueError, match="fork pin or capability"):
        package.package(ROOT, primary, "coordinator", primary)


def test_release_waits_for_both_exports_before_assembling_pmul_image(tmp_path):
    build = (ROOT / "build.sh").read_text()
    after_join = build.split("\nrelease_build_legs\n", 1)[1].split('echo "== exporting release binaries =="', 1)[0]
    (tmp_path / "pmul-coordinator").touch()
    result = subprocess.run(
        ["bash", "-c", 'set -eu\nrelease_leg_log_dir="$1"\nrelease_die() { echo "$*" >&2; exit 8; }\n'
         + after_join, "release", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 8
    assert "both release exports must include PMUL programs" in result.stderr
    assert after_join.index("package-pmul-programs.py") < after_join.index("build_coordinator_image")


def test_kimi_k2_shared_aot_exports_match_pinned_sparkinfer_contract():
    import sys
    from types import ModuleType
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        pkg = ModuleType("_test_pmul_k2_pkg")
        pkg.__path__ = []
        sys.modules[pkg.__name__] = pkg
        base = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
        for mod_name in ("pmul_contract", "pmul_k2_contract"):
            full = f"{pkg.__name__}.{mod_name}"
            spec = importlib.util.spec_from_file_location(full, base / f"{mod_name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        inventory = sys.modules[f"{pkg.__name__}.pmul_k2_contract"].inventory
    finally:
        sys.dont_write_bytecode = old_bytecode
    expected = {spec.name: spec for spec in inventory()}
    assert len(expected) == 24
    aot_text = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text()
    assert 'def kimi_pmul_k2_shared_programs():' in aot_text
    assert 'work += [("kimi_pmul1x_k2_shared", *item) for item in kimi_pmul_k2_shared_programs()]' in aot_text
    for name, spec in expected.items():
        assert name.startswith("kimi_pmul1x_k2_shared_")
        geom = spec.geometry()
        assert geom["abi_version"] == 1 and geom["sm"] == 120 and geom["role"] == "coordinator"
        assert geom["max_rows"] == (64 if spec.live else 4096)


def test_reject_duplicate_keys_even_inside_program_descriptors():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        package.loads(b'{"programs":[{"header":{"symbol":"first","symbol":"last"}}]}')


def test_linked_worker_requires_exact_order_and_typed_record_equality(tmp_path):
    root, source = os.getenv("CUTEAFD_PMUL_AOT_ROOT"), os.getenv("CUTEAFD_PMUL_SPARK_PROGRAMS")
    if not (root and source):
        pytest.skip("requires the native SM121 packet and linked worker")
    pin, contract = package.verified_authority(
        ROOT, ROOT / "third_party/sparkinfer", ROOT / "third_party/sparkinfer.lock.json")
    _, manifest = package.load_union(Path(root) / "sm121/manifest.json")
    raw, worker = package.load_union(Path(source))
    expected = manifest["programs"]
    assert package.verified_worker(Path(source), pin, contract, expected) == raw
    path = tmp_path / "PROGRAMS.json"
    prefix = [p for p in worker["programs"] if not p["name"].startswith(package.PREFIX)]
    path.write_text(json.dumps({**worker, "programs": prefix + expected[::-1]}))
    with pytest.raises(ValueError, match="linked worker union differs"):
        package.verified_worker(path, pin, contract, expected)
    entry = package.entries(worker)[0]
    entry["entry"] += "é"
    with pytest.raises(ValueError, match="no native entry"):
        package.verify(worker, "spark", pin, contract)
    entry["entry"] = entry["entry"][:-1]
    entry["resources"][0]["stack"] = False
    path.write_text(json.dumps(worker))
    with pytest.raises(ValueError, match="linked worker union differs"):
        package.verified_worker(path, pin, contract, expected)
