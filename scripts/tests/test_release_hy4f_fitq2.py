"""Regular builds carry the expert programs of the Hy4.1-flash FITQ 2.0 package, slot class X (#1187)."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def release():
    spec = importlib.util.spec_from_file_location("release_scope_hy4f_fitq2", ROOT / "scripts/build/release-scope.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """No package on this host."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _entry(release, folder, config, **settings):
    """What the release check wants for one example config named by itself."""
    matrix = folder / "matrix.json"
    matrix.write_text(json.dumps({"entries": [
        {"name": config, "config": f"examples/configs/hy4.1-flash-fitq2-4bpw-{config}.config", "set": settings}]}))
    entry, = release.requirements(ROOT, matrix, config)
    return json.loads(json.dumps(entry))  # it travels to a Spark as JSON


FILES = ("v41_exl3.json", "trellis_lut.bin", "libcuteafd_exl3.so", "routes/v41_exl3_routes.json", "routes/libv41_exl3_routes.so")


def _package(root, item, contract, role, layouts, without=None):
    """The package as the packager leaves it, except for one program."""
    path = root / "lib/exl3" / ("exl3-" + item.replace(":exl3-", "-"))
    variants, files = [], {}
    for layout in layouts:
        for program in contract["programs"][role]:
            directory = f"{layout}/{program}"
            if directory == without:
                continue
            variants.append({"directory": directory, "bits": contract["bits"], "codebook": "fitq", "fitq_abi": 1})
            for name in FILES:
                file = path / directory / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"x")
                files[f"{directory}/{name}"] = {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
    path.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "cuteafd.exl3-package.v1", "role": "spark" if role == "expert" else role,
                "geometry": contract["geometry"], "codebook": "fitq", "fitq_abi": 1, "variants": variants, "files": files}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path / "manifest.json", manifest


def _cells():
    for config, settings in (("min", {}), ("max", {}), ("1rtx-1spark", {}), ("1rtx-1spark", {"SPARK_COUNT": "2"}),
                             ("1rtx-1spark", {"SPARK_COUNT": "4"})):
        yield config, settings


def test_every_named_config_wants_every_program_of_its_experts(release, offline, tmp_path):
    """Each example config by itself: a build without any one of its expert programs is refused, on both roles."""
    seen = set()
    for number, (config, settings) in enumerate(_cells()):
        entry = _entry(release, tmp_path, config, **settings)
        item, = entry["experts"]
        contract = entry["fitq_slot_packages"][item]
        assert contract["bits"][-2:] == [10355, 1046]  # class X, with fq5p5
        sparks = int(settings.get("SPARK_COUNT", config == "1rtx-1spark"))
        roles = {"coordinator": ["rtx-tp1", *(["rtx-tp2"] if config == "max" else [])]}
        if sparks:
            roles["expert"] = [f"tp{sparks}-rank{rank}" for rank in range(sparks)]
        assert bool(entry["spark_count"]) == ("expert" in roles) and entry["spark_experts"] == ([item] if sparks else [])
        assert entry["fitq2_vision_group"] == "fitq2_hy4f"
        vision_symbols = set(entry["fitq2_vision_symbols"])
        assert len(vision_symbols) == 3
        for role, layouts in roles.items():
            # The dense programs have their own tests (test_fitq_a8_decode_defaults.py).
            alone = {**entry, "programs": []}
            alone.pop("fitq_dense_int8_decode")
            root = tmp_path / f"{number}-{role}"
            _package(root, item, contract, role, layouts)
            release.check_inventory(root, role, [alone], symbols=vision_symbols)
            # Missing any single fitq2_hy4f vision AOT symbol is refused on both coordinator and Spark.
            for sym in sorted(vision_symbols):
                with pytest.raises(ValueError, match=rf"entry {config} .*{re.escape(sym)}"):
                    release.check_inventory(root, role, [alone], symbols=vision_symbols - {sym})
            for layout in layouts:
                for program in contract["programs"][role]:
                    seen.add((role, program))
                    _package(root, item, contract, role, layouts, without=f"{layout}/{program}")
                    with pytest.raises(ValueError, match=rf"entry {config} .*{layout}/{program}\b"):
                        release.check_inventory(root, role, [alone], symbols=vision_symbols)
            path, manifest = _package(root, item, contract, role, layouts)

            def refused(match, **broken):
                path.write_text(json.dumps({**manifest, **broken}))
                with pytest.raises(ValueError, match=rf"entry {config} .*{match}"):
                    release.check_inventory(root, role, [alone], symbols=vision_symbols)

            # GLM Flash has the same class: the same codes and program names.
            refused("wrong FITQ 2.0 slot geometry", geometry="glmf")
            refused("wrong FITQ 2.0 slot geometry or codebook", codebook="mul1")
            refused("FITQ ABI mismatch", fitq_abi=0)
            for program in contract["programs"][role]:
                name = f"{layouts[-1]}/{program}"
                for file in FILES:  # each file of each program, by itself
                    refused("missing .*" + re.escape(f"{name}/{file}"),
                            files={k: v for k, v in manifest["files"].items() if k != f"{name}/{file}"})
                for edit in ({"fitq_abi": 0}, {"fitq_abi": None}, {"bits": contract["bits"][:-1]}, {"codebook": "mul1"}):
                    refused(rf"wrong FITQ 2.0 slot ABI or codes \['{name}'\]", variants=[
                        {**v, **edit} if v["directory"] == name else v for v in manifest["variants"]])
            refused("wrong FITQ 2.0 slot ABI", variants=[{**v, "fitq_abi": 0} for v in manifest["variants"]])
            path.write_text(json.dumps(manifest))
            release.check_inventory(root, role, [alone], symbols=vision_symbols)
    # Decode and prefill, each in 16 bits and INT8, on both roles (#1246).
    programs = {f"m{rows}" for rows in release.EXL3_CAPACITIES} | {f"m{rows}-a8" for rows in release.EXL3_CAPACITIES if rows > 128}
    programs |= {f"m{rows}-a8-decode" for rows in release.FITQ_ROUTED_A8_DECODE_CAPACITIES}
    assert seen == {(role, program) for role in ("coordinator", "expert") for program in programs}


def test_the_full_release_builds_the_package_for_every_layout_of_the_engine(release, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    matrix = ROOT / release.DEFAULT_MATRIX
    entries = {entry["name"]: entry for entry in release.requirements(ROOT, matrix, "all")
               if any(item.startswith("hy4f:") and item.endswith("-fitq") for item in entry["experts"])}
    assert {(entry["dual"], entry["spark_count"]) for entry in entries.values()} == {
        (False, 0), (True, 0), (False, 1), (False, 2), (False, 4)}
    item, = {item for entry in entries.values() for item in entry["experts"]}
    assert all(item in entry["fitq_slot_packages"] for entry in entries.values())
    env, _ = release.derive(ROOT, matrix, "all", {})
    assert item in release.tokens(env["CUTEAFD_RELEASE_EXPERT_FAMILIES"])
    counts = {count for count in release.tokens(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"]) if count.startswith("hy4f:fitq=")}
    engine = (ROOT / "rust/crates/cuteafd-loader-hy4/src/families/hy4_flash/fitq2/routed.rs").read_text()
    assert "SPARK_WORLDS: [usize; 8] = cuteafd_core::tp_units::FITQ_SPARK_WORLDS" in engine
    tp_units = (ROOT / "rust/crates/cuteafd-core/src/tp_units.rs").read_text()
    worlds = json.loads(re.search(r"FITQ_SPARK_WORLDS: \[usize; [^\]]+\] = (\[[^\]]+\])", tp_units)[1])
    assert counts == {f"hy4f:fitq={world}" for world in worlds} and tuple(worlds) == release.FITQ_SPARK_WORLDS


def test_the_wanted_files_are_those_the_packager_ships(release):
    source = ast.parse((ROOT / "python/tools/aot/package_exl3_aot.py").read_text())
    build, = (node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_compile_exl3_variant")
    shipped = [name for node in ast.walk(build) if isinstance(node, (ast.Assign, ast.AugAssign))
               and ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target) == "runtime_files"
               for name in ast.literal_eval(node.value)]
    assert sorted(shipped) == sorted(release.FITQ_PROGRAM_FILES) == sorted(FILES)


def test_the_wanted_capacities_are_those_of_a_regular_build(release):
    recipe = (ROOT / "native/cmake/shared/exl3.cmake").read_text()
    capacities = re.search(r'set\(CUTEAFD_EXL3_CAPACITIES "([0-9;]+)" CACHE', recipe)[1]
    assert tuple(map(int, capacities.split(";"))) == release.EXL3_CAPACITIES


def test_glmf_fitq2_release_exports_the_target_for_cards_and_sparks(release, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    matrix = ROOT / release.DEFAULT_MATRIX
    target = "glmf:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq"
    env, _ = release.derive(ROOT, matrix, "all", {})
    key = "CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"
    assert target not in release.tokens(env[key])
    assert target in release.tokens(env["CUTEAFD_RELEASE_EXPERT_FAMILIES"])
    counts = release.tokens(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"])
    assert {count for count in counts if count.startswith("glmf:fitq=")} == {f"glmf:fitq={w}" for w in range(1, 9)}
    entries = [e for e in release.requirements(ROOT, matrix, "all") if e["name"].startswith("glmf-fitq2-export")]
    assert [entry["spark_count"] for entry in entries] == list(range(1, 9))
    for entry in entries:
        assert entry["dual"] and entry["spark_experts"] == [target] and entry["experts"] == [target]
        contract = entry["fitq_slot_packages"][target]
        layouts = {"coordinator": ["rtx-tp1", "rtx-tp2"],
                   "expert": [f"tp{entry['spark_count']}-rank{rank}" for rank in range(entry["spark_count"])]}
        assert entry["spark_layouts"][target] == layouts["expert"]
        for role, names in layouts.items():
            assert {"m1-a8-decode", "m16-a8-decode", "m64-a8-decode"} <= set(contract["programs"][role])
        # A Spark build without the INT8 decode programs is refused.
        alone = {**entry, "programs": []}
        alone.pop("fitq_dense_int8_decode", None)
        root = tmp_path / entry["name"]
        _package(root, target, contract, "expert", layouts["expert"])
        release.check_inventory(root, "expert", [alone], symbols=set())
        missing = f"{layouts['expert'][-1]}/m64-a8-decode"
        _package(root, target, contract, "expert", layouts["expert"], without=missing)
        with pytest.raises(ValueError, match=missing):
            release.check_inventory(root, "expert", [alone], symbols=set())
    assert not release.derive(ROOT, matrix, "glm5_flash", {})[0][key]
