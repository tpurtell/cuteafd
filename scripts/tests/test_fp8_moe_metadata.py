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


def test_verified_package_reuse_binds_reply_layout_and_saved_plan(tmp_path):
    programs = {"tp2": [{"capacity": 4096, "scratch": 4096, "core_only": True,
                         "reply_layouts": [{"end_rows": 4096, "metadata_bytes": 1024}]}]}
    layout = dict(abi_version=package.ABI_VERSION, activation="silu_fp32_once", projection="bf16",
                  weights="fp8", swiglu_alpha=1, swiglu_beta=0, swiglu_limit=0,
                  capacities=package.capacity_scratch(programs["tp2"]))
    library = tmp_path / "tp2" / package.LIBRARY
    library.parent.mkdir()
    library.touch()
    manifest = {"schema": package.SCHEMA, "role": "spark", "layouts": {"tp2": layout},
                "files": {f"tp2/{package.LIBRARY}": {"bytes": 0, "sha256": package.digest(library)}}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    prediction = package.package_metadata(package.verify(tmp_path), programs)
    with pytest.raises(ValueError, match="metadata_sha256"):
        package.verify(tmp_path, expected_metadata=prediction)

    manifest["metadata_sha256"] = package.metadata_digest(prediction)
    path.write_text(json.dumps(manifest))
    reordered = json.loads(json.dumps(prediction, sort_keys=True))
    package.verify(tmp_path, expected_metadata=reordered)
    changed = copy.deepcopy(prediction)
    changed["programs"]["tp2"][0]["reply_layouts"][0]["metadata_bytes"] += 1024
    with pytest.raises(ValueError, match="metadata_sha256"):
        package.verify(tmp_path, expected_metadata=changed)
    manifest["role"] = "coordinator"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata mismatch"):
        package.verify(tmp_path, expected_metadata=prediction)


@pytest.mark.parametrize("role,geometry", [
    ("coordinator", "glm"), ("coordinator", "step5_bf16"), ("coordinator", "glm_nvfp4a4"),
    ("spark", "glm"), ("spark", "inkling2_mxfp8"), ("spark", "nemochonk_nano"),
])
def test_pinned_fp8_prediction_without_build_directory(tmp_path, role, geometry):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("needs the pinned dev container")
    out = tmp_path / "prediction"
    cache = tmp_path / "cache"
    subprocess.run([sys.executable, str(EXPORTER), "build", "--metadata-only", "--role", role,
                    "--geometry", geometry, "--layouts", "tp2", "--capacities", "1,16,128,4096",
                    "--output", str(out)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release",
                            CUTEAFD_EXPORT_CACHE=str(cache), CUTEAFD_EXPORT_IMAGE_ID="sha256:" + "0" * 64))
    assert not cache.exists()
    assert out.stat().st_mode & 0o777 == 0o755
    assert (out / "metadata.json").stat().st_mode & 0o777 == 0o644
    assert sorted(p.name for p in out.iterdir()) == ["metadata.json"]
    metadata = json.loads((out / "metadata.json").read_text())
    programs = metadata["programs"]["tp2"]
    layout = metadata["manifest"]["layouts"]["tp2"]
    assert layout["capacities"] == package.capacity_scratch(programs)
    assert [c["capacity"] for c in layout["capacities"]] == [1, 16, 128, 4096]
    assert "decode_recipe" not in layout
    assert all("entry" not in p and "decode_recipe" not in p for p in programs)
    assert all(p["arithmetic_routes"] and p["scratch"] > 0 for p in programs)
    assert any(p["segmented"] for p in programs) == (role == "spark")
    assert any(p.get("reply_layouts") for p in programs) == (role == "spark")


def test_pinned_guards_and_verified_publication(tmp_path):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("needs the pinned dev container")
    # describe_target owns process-wide Torch state. Keep this test isolated.
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_EXPORT_CACHE="off"))


def exercise_publication(root):
    """Use the pinned planners, substituting only object export, link and cache I/O."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import _pinned_sparkinfer  # noqa: F401
    from b12x._lib.aot_target import describe_target
    describe_target(package.ROLE_COMPUTE["coordinator"])
    from b12x._lib import compiler, runtime_control
    from b12x.integration.cuteafd import fp8_moe, _common
    from cutlass import cute

    originals = fp8_moe.compile_program, _common.compile_cute, compiler.compile, cute.compile
    with pytest.raises(RuntimeError, match="unexpected FP8 code generation"):
        with package._geometry_only():
            assert runtime_control.kernel_resolution_frozen()
            assert fp8_moe.compile_program(None, name="test", key=(), operands=(), scalars=()).compiled is None
            for generate in (_common.compile_cute, compiler.compile):
                with pytest.raises(RuntimeError, match="unexpected FP8 code generation"):
                    generate()
            cute.compile()
    assert originals == (fp8_moe.compile_program, _common.compile_cute, compiler.compile, cute.compile)
    assert not runtime_control.kernel_resolution_frozen()
    with patch.object(fp8_moe, "compile_fp8_moe_aot", return_value=SimpleNamespace(compiled=object())):
        with pytest.raises(RuntimeError, match="compiled a program"):
            package._compile_fp8_moe_program(None, "bad", fp8_moe.GEOMETRIES["glm"], 256,
                                             "auto", False, False, False, None)

    command = ["build", "--geometry", "glm", "--role", "coordinator", "--layouts", "tp2",
               "--capacities", "256,4096"]
    parse = package.command_line().parse_args
    plan = root / "plan"
    cache = Mock()
    cache.lookup.return_value = None
    backend = Mock()
    backend.standalone_program_cache.return_value = cache
    with patch.dict(sys.modules, {"_export_cache": backend}):
        package.build(parse([*command, "--metadata-only", "--output", str(plan)]))
        backend.standalone_program_cache.assert_not_called()
        prediction = plan / "metadata.json"
        expected = json.loads(prediction.read_text())
        output = root / "package"
        args = parse([*command, "--build-dir", str(root / "objects"), "--output", str(output),
                      "--runtime", __file__, "--cuda-libdir", ".", "--cuda-include", ".",
                      "--verify-metadata", str(prediction)])
        recipe = package._compile_fp8_moe_program

        def describe_object(raw, *inputs):
            return dict(recipe(None, *inputs), entry="test_symbol")

        def link(command, *, check):
            Path(command[-1]).touch()

        def scope(*, recipe):
            marker = object()
            cache.executed.last_files = {marker}
            return nullcontext(marker)

        cache.scope.side_effect = scope
        with patch.object(package, "_compile_fp8_moe_program", describe_object), \
             patch.object(package.subprocess, "run", link), \
             patch.dict(os.environ, {"CUTEAFD_EXPORT_CACHE_TRACE": "enabled"}):
            wrong = copy.deepcopy(expected)
            wrong["manifest"]["sms"] += 1
            prediction.write_text(json.dumps(wrong))
            with pytest.raises(ValueError, match="metadata mismatch"):
                package.build(args)
            cache.lookup.assert_not_called()
            wrong = copy.deepcopy(expected)
            wrong["programs"]["tp2"][0]["scratch"] += 1
            prediction.write_text(json.dumps(wrong))
            with pytest.raises(ValueError, match="metadata mismatch"):
                package.build(args)
            assert not output.exists()
            cache.store_program.assert_not_called()

            def store(identity, marker, files, entry, *, output_dir):
                assert not output.exists()
                assert cache.executed.last_files == {marker}
                assert entry["stem"] == identity["stem"]
                assert output_dir.is_dir()

            cache.store_program.side_effect = store
            prediction.write_text(json.dumps(expected))
            package.build(args)
            assert cache.store_program.call_count == len(expected["programs"]["tp2"]) >= 2
            package.verify(output, expected_metadata=expected)
            cache.store_program.side_effect = None
            args.verify_metadata = None
            args.output = root / "default"
            package.build(args)
            assert "metadata_sha256" not in package.verify(args.output)


def test_record_and_restore_check_identity_and_both_program_members(tmp_path):
    from unittest.mock import Mock

    # Exercise the private snapshot contract on real object and header bytes.
    stem = "fp8moe_glm_w512_m1"
    library = Path(subprocess.check_output(["cc", "-print-file-name=crti.o"], text=True).strip())
    header = EXPORTER.parents[3] / "native/shared/include/cuteafd_fp8_moe.h"
    raw = tmp_path / "raw"
    raw.mkdir()
    names = [stem + ".o", stem + ".h"]
    for name, source in zip(names, [library, header]):
        (raw / name).write_bytes(source.read_bytes())
    identity = {"stem": stem, "recipe": {"slice": 512}, "capacity": 1}
    entry = {"stem": stem, "entry": "_init"}
    recorder = Mock()
    recorder.input_receipt.side_effect = lambda ident, _, digest: {
        "identity": dict(ident, static_environment={}), "object_sha256": digest,
    }
    reuse = tmp_path / "reuse"
    package.record_program(recorder, reuse / stem, identity, None, names, entry, raw)
    recorder.input_receipt.assert_called_once_with(identity, None, package.digest(library))
    target = tmp_path / "restored"
    target.mkdir()
    assert package.restore_program(reuse, target, dict(identity, recipe={"slice": 384})) is None
    assert not list(target.iterdir())
    assert package.restore_program(reuse, target, identity) == entry
    for name in names:
        member = reuse / stem / name
        original = (raw / name).read_bytes()
        assert (target / name).read_bytes() == original
        member.write_bytes(original[:-1])
        with pytest.raises(ValueError, match="changed reuse input"):
            package.restore_program(reuse, target, identity)
        member.write_bytes(original)


def test_pinned_spark_glm_uses_one_compile_recipe_per_width(tmp_path):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("needs the pinned dev container")
    recipes = []
    for layout in ("tp4", "tp5", "tp5-w512"):
        out = tmp_path / layout
        subprocess.run([sys.executable, str(EXPORTER), "build", "--metadata-only", "--role", "spark",
                        "--geometry", "glm", "--layouts", layout, "--capacities", "1,128", "--output", out],
                       check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release"))
        plan = json.loads((out / "metadata.json").read_bytes())
        assert plan["manifest"]["compute"] == [12, 1]
        assert plan["manifest"]["layouts"][layout]["tp"] == int(layout[2])
        assert set(plan["identities"]) == {row["stem"] for row in plan["programs"][layout]}
        assert all(record["recipe"]["slice"] == 512 for record in plan["identities"].values())
        recipes.append(plan["identities"])
    assert recipes[0] == recipes[1] == recipes[2]


if __name__ == "__main__":
    exercise_publication(Path(sys.argv[1]))
