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
