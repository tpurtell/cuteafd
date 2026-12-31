"""FP8 MoE package prediction and pre-publication parity (#1729)."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


EXPORTER = Path(__file__).resolve().parents[2] / "python/tools/aot/package_fp8_moe_aot.py"
spec = importlib.util.spec_from_file_location("fp8_metadata_package", EXPORTER)
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


def test_metadata_mode_needs_no_toolchain_and_cannot_verify_itself(tmp_path):
    parser = package.command_line()
    build = ["build", "--geometry", "glm", "--role", "spark", "--output", str(tmp_path)]
    assert parser.parse_args([*build, "--metadata-only"]).metadata_only
    with pytest.raises(SystemExit):
        parser.parse_args([*build, "--metadata-only", "--verify-metadata", "metadata.json"])
    with pytest.raises(SystemExit, match="--build-dir"):
        package.build(parser.parse_args(build))


def test_only_object_fields_drop_and_full_program_drift_fails_closed():
    # The package summary loses individual scratch sizes and core reply layouts.
    # A change to either must be caught even if the aggregate stays identical.
    programs = {"tp2": [
        {"capacity": 16, "scratch": 4096},
        {"capacity": 16, "scratch": 2048, "core_only": True,
         "reply_layouts": [{"end_rows": 16, "metadata_bytes": 1024}]},
    ]}
    layout = {"capacities": package.capacity_scratch(programs["tp2"])}
    manifest = {"layouts": {"tp2": layout}}
    predicted = copy.deepcopy(package.package_metadata(manifest, programs))
    programs["tp2"][0].update(entry="symbol", decode_recipe={})
    layout["decode_recipe"] = []
    manifest.update(files={}, runtime={})
    package.check_metadata(predicted, package.package_metadata(manifest, programs))
    for change in ({"scratch": 3072}, {"core_only": 1},
                   {"reply_layouts": [{"end_rows": 16, "metadata_bytes": 2048}]},
                   {"extra": None}):
        changed = copy.deepcopy(programs)
        changed["tp2"][1].update(change)
        assert package.capacity_scratch(changed["tp2"]) == layout["capacities"]
        with pytest.raises(ValueError, match="FP8 MoE metadata mismatch"):
            package.check_metadata(predicted, package.package_metadata(manifest, changed))


@pytest.mark.parametrize("role", ["coordinator", "spark"])
def test_pinned_fp8_prediction_without_build_directory(tmp_path, role):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("needs the pinned dev container")
    out = tmp_path / "prediction"
    subprocess.run([sys.executable, str(EXPORTER), "build", "--metadata-only", "--role", role,
                    "--geometry", "glm", "--layouts", "tp2", "--capacities", "1,16,4096",
                    "--output", str(out)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release"))
    assert sorted(p.name for p in out.iterdir()) == ["metadata.json"]
    metadata = json.loads((out / "metadata.json").read_text())
    programs = metadata["programs"]["tp2"]
    layout = metadata["manifest"]["layouts"]["tp2"]
    assert layout["capacities"] == package.capacity_scratch(programs)
    assert [c["capacity"] for c in layout["capacities"]] == [1, 16, 4096]
    assert "decode_recipe" not in layout
    assert all("entry" not in p and "decode_recipe" not in p for p in programs)
    assert all(p["arithmetic_routes"] and p["scratch"] > 0 for p in programs)
    assert any(p["segmented"] for p in programs) == (role == "spark")
    assert any(p.get("reply_layouts") for p in programs) == (role == "spark")
