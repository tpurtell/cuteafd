"""Release images carry the Qwen4 MoE ProgramKit and the expert packages of the Qwen4 MoE and Ergo cards (#875)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ROOT / "scripts/build/release-scope.py"
MATRIX = ROOT / "scripts/bench/release-smoke-v7.json"
PREFIX = "CUTEAFD_RELEASE_"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def release():
    return _load("release_scope_qwen4_moe", SCOPE)


@pytest.fixture(scope="module")
def packager():
    return _load("qwen4_moe_packager", ROOT / "scripts/build/package-qwen4moe-program-kit.py")


def _image(root, role, contract, programs=None):
    """A copied image inventory whose kit binds exactly the files beside it."""
    share, lib = root / "share", root / "lib"
    (share / "qwen4moe").mkdir(parents=True)
    lib.mkdir()
    (lib / "libcuteafd_native.so").write_bytes(b"native")
    if programs is None:
        programs = [f"{contract['routed_prefix']}{n}" for n in range(contract["routed"])]
        programs += contract["core"] if role == "coordinator" else []
    (share / "PROGRAMS.json").write_text(json.dumps(
        {"schema": 1, "programs": [{"name": name, "family": "qwen4moe"} for name in programs]}))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

    def receipt(name):
        path = share / "qwen4moe" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"receipt": name}))
        return {"receipt": name, "receipt_sha256": digest(path)}

    (share / "qwen4moe/kit.json").write_text(json.dumps({
        "schema": contract["schema"], "role": role, "sm": contract["sm"][role],
        "manifest_sha256": digest(share / "PROGRAMS.json"),
        "library_sha256": digest(lib / "libcuteafd_native.so"),
        "roles": {name: receipt(f"roles/{name}/role-receipt.json")
                  for name in {"coordinator": ("coordinator", "spark"), "spark": ("spark",)}[role]},
        "core": receipt("core/core-receipt.json") if role == "coordinator" else None}))
    return root


def _entry(contract):
    return dict(name="qwen", family="qwen4_moe", programs=["qwen4moe"], experts=[], spark_experts=[],
                spark_layouts={}, spark_count=1, spark_tp=1, dual=False, audio=False, context_split=False,
                qwen4_moe_kit=contract)


def test_kit_contract_is_the_packagers_inventory(release, packager):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    assert contract["routed"] == len(packager.WIDENED_GEOMETRIES)
    assert set(contract["core"]) == packager.EXPECTED_CORE_SET
    assert contract["sm"] == {"coordinator": 120, "spark": 121} and contract["schema"] == packager.KIT_SCHEMA


@pytest.fixture(scope="module")
def grown(release, tmp_path_factory):
    """Release scopes before Qwen4 MUL1, as shipped, and without Ergo."""
    payload = json.loads(MATRIX.read_text())
    payload.pop("export_qwen4_moe_fitq")
    folder = tmp_path_factory.mktemp("matrix") / "scripts/bench"
    folder.mkdir(parents=True)
    folder.joinpath("release-smoke-v6.json").write_bytes(MATRIX.with_name("release-smoke-v6.json").read_bytes())
    scopes = []
    for left_out in (("-moe-k45-mul1-",), (), ("ergo-",)):
        entries = [entry for entry in payload["export_only_entries"] if not any(key in entry["name"] for key in left_out)]
        matrix = folder / MATRIX.name
        matrix.write_text(json.dumps({**payload, "export_only_entries": entries}))
        scopes.append((release.derive(ROOT, matrix, "all", {})[0],
                       {entry["name"]: entry for entry in release.requirements(ROOT, matrix, "all")}))
    return scopes


def _added(release, before, after):
    """What the derived switches gained and lost, and the new entries; every other entry is unchanged."""
    (old, old_wanted), (new, wanted) = before, after
    assert {name: wanted.get(name) for name in old_wanted} == old_wanted
    gained = lambda a, b: release.tokens(a) - release.tokens(b)
    return {key.removeprefix(PREFIX): (gained(new[key], old[key]), gained(old[key], new[key]))
            for key in new if new[key] != old[key]}, {name: wanted[name] for name in wanted if name not in old_wanted}


def test_full_release_exports_qwen4_fitq_without_checkpoints(release, grown, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    complete = (release.derive(ROOT, MATRIX, "all", {})[0],
                {e["name"]: e for e in release.requirements(ROOT, MATRIX, "all")})
    changed, added = _added(release, grown[1], complete)
    registry = release.scopes_module(ROOT)._load_fitq_aot_registry()
    experts = {f"qwen4moe:exl3-k{tag}-fitq" for tag in
               (*registry.FITQ_NATIVE_TAGS.values(),
                *(registry.FITQ_SLOT_TAGS[menu] for menu in registry.fitq_slot_classes("qwen4moe").values()))}
    assert changed == {
        "EXPERT_FAMILIES": (experts, set()),
        "GENERIC_SPARK_COUNTS": ({f"qwen4moe:fitq={tp}" for tp in (1, 2, 4)}, set()),
    }
    assert {e["spark_tp"] for e in added.values()} == {1, 2, 4}
    for entry in added.values():
        assert entry["dual"] and entry["experts"] == entry["spark_experts"] == sorted(experts)
        assert entry["qwen4_moe_kit"] == release.scopes_module(ROOT).qwen4_moe_kit_contract()
        assert entry["programs"] == ["dense_trellis_k6", "qwen4moe"]
        for item, contract in entry["fitq_packages"].items():
            assert contract["a8"] == ([] if 1035 in contract["bits"] else [1, 16, 64])
            assert len(entry["spark_layouts"][item]) == entry["spark_tp"]
    for scope in ("explicit", "qwen4_moe"):
        assert not any("fitq_packages" in e for e in release.entries_for(ROOT, MATRIX, scope))


def test_qwen4_fitq_packages_hold_only_the_classes_qwen4_has(release):
    # Slot class X (fq5p5, #1160) belongs to other families: the release list stays what it was before it.
    low = "fq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5"
    packages = release.qwen4_fitq_packages(ROOT)
    assert {name.removeprefix("qwen4moe:exl3-k").removesuffix("-fitq"): len(entry["bits"])
            for name, entry in packages.items()} == {
        "fq2fq3": 2, "fq2q3k2p5": 2, "q3k2p5fq3": 2, "fq3q2k3p5": 2, "fq34": 2, "q3k2p5q2k3p5": 2, "q2k3p54": 2,
        "q2k3p5q3k4p5": 2, "4q3k4p5": 2, "4q3k5": 2, "q3k4p5q3k5": 2, "4q4k6": 2,
        low: 8, f"{low}fq3q2k3p5": 10, f"{low}fq3q2k3p54q3k4p5q4k6": 13}
    assert not any(10355 in entry["bits"] for entry in packages.values())
    assert {name for name, entry in packages.items() if not entry["a8"]} == {
        "qwen4moe:exl3-k4q3k5-fitq", "qwen4moe:exl3-kq3k4p5q3k5-fitq"}


def test_fitq_inventory_checks_tiers_and_int8_siblings(release):
    contracts = release.qwen4_fitq_packages(ROOT)
    package = "qwen4moe:exl3-kfq2fq3-fitq"
    contract = contracts[package]
    metadata = dict(geometry="qwen4moe", codebook="fitq", files={}, variants=[{"bits": contract["bits"]}])
    with pytest.raises(ValueError, match="missing INT8 decode"):
        release.check_fitq_package(package, metadata, contract, ["rtx-tp1"], "coordinator")
    release.check_fitq_package(package, metadata, contract, ["tp1-rank0"], "expert")
    with pytest.raises(ValueError, match="wrong Qwen4 FITQ tiers"):
        release.check_fitq_package(package, metadata, contracts["qwen4moe:exl3-kfq34-fitq"], ["tp1-rank0"], "expert")


@pytest.mark.parametrize("role", ("coordinator", "expert"))
@pytest.mark.parametrize("item, complete", (("qwen4moe:exl3-kfq2fq3-fitq", True), ("qwen4moe:exl3-kfq2fq3-fitq", False),
                                            ("glmf:exl3-k4q4k6-fitq", False)))
def test_a_fitq_package_needs_every_16_bit_program_and_all_files_of_each_program(release, tmp_path, item, complete, role):
    """A complete release and a build for named configs check a package in different ways; the engine reads the same
    files (#1257)."""
    contract = release.qwen4_fitq_packages(ROOT)["qwen4moe:exl3-kfq2fq3-fitq"]
    layout = "rtx-tp1" if role == "coordinator" else "tp1-rank0"
    entry = dict(name="files", family="files", programs=[], experts=[item], spark_experts=[item], spark_count=1, dual=False,
                 spark_layouts={item: ["tp1-rank0"]}, context_split=False, audio=False)
    if complete:
        entry["fitq_packages"] = {item: contract}
    path = tmp_path / "lib/exl3" / ("exl3-" + item.replace(":exl3-", "-"))
    variants, files = [], {}
    for program, extra in (*((f"m{rows}", {}) for rows in release.EXL3_CAPACITIES), ("m1024-a8", dict(schedule="a8")),
                           *((f"m{rows}-a8-decode", dict(schedule="a8-decode", activations="a8")) for rows in (1, 16, 64))):
        variants.append(dict(directory=f"{layout}/{program}", bits=contract["bits"], codebook="fitq", fitq_abi=1, **extra))
        for name in ("v41_exl3.json", "trellis_lut.bin", "libcuteafd_exl3.so", "routes/v41_exl3_routes.json",
                     "routes/libv41_exl3_routes.so"):
            file = path / layout / program / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"x")
            files[f"{layout}/{program}/{name}"] = dict(bytes=1, sha256=hashlib.sha256(b"x").hexdigest())
    manifest = dict(schema="cuteafd.exl3-package.v1", role="spark" if role == "expert" else role, codebook="fitq", fitq_abi=1,
                    geometry=item.split(":")[0], variants=variants, files=files)

    def check(present, listed=variants):
        (path / "manifest.json").write_text(json.dumps({**manifest, "files": present, "variants": listed}))
        release.check_inventory(tmp_path, role, [entry], symbols=set())

    check(files)
    assert len(files) == 5 * 13
    for gone in files:
        with pytest.raises(ValueError, match="entry files .*missing FITQ 2.0 program files .*" + re.escape(gone)):
            check({name: record for name, record in files.items() if name != gone})
    for rows in release.EXL3_CAPACITIES:
        gone = f"{layout}/m{rows}"
        with pytest.raises(ValueError, match=rf"entry files .*missing (16-bit FITQ 2.0 programs|required variants) \['{gone}'\]"):
            check({name: record for name, record in files.items() if not name.startswith(gone + "/")},
                  [variant for variant in variants if variant["directory"] != gone])


@pytest.mark.parametrize("role", ("coordinator", "expert"))
def test_an_int8_only_package_needs_every_int8_program_and_no_16_bit_one(release, tmp_path, role):
    """GLM-5.4's experts have no 16-bit programs, so the check above would refuse a whole package and pass a partial one."""
    packager, registry = release.expert_packager(ROOT), release.scopes_module(ROOT)._load_fitq_aot_registry()
    assert release.FITQ_INT8_ONLY_GEOMETRIES == registry.FITQ_SLOT_ONLY_GEOMETRIES == ("glm",)
    name, menu = next(iter(registry.fitq_slot_classes("glm").items()))
    item = f"glm:exl3-k{registry.FITQ_SLOT_TAGS[menu]}-fitq"
    layout = "rtx-tp1" if role == "coordinator" else "tp1-rank0"
    exports = packager["slot_exports"]("glm", "spark" if role == "expert" else role, 128, name, release.EXL3_CAPACITIES)
    programs = [f"m{capacity}-{schedule}" for capacity, schedule, _ in exports]
    assert len(programs) == 8 and all("-a8" in program for program in programs)
    entry = dict(name="files", family="files", programs=[], experts=[item], spark_experts=[item], spark_count=1, dual=False,
                 spark_layouts={item: ["tp1-rank0"]}, context_split=False, audio=False)
    path = tmp_path / "lib/exl3" / ("exl3-" + item.replace(":exl3-", "-"))

    def check(programs, files=release.FITQ_PROGRAM_FILES, geometry="glm"):
        variants, records = [], {}
        for program in programs:
            variants.append(dict(directory=f"{layout}/{program}", bits=list(menu), codebook="fitq", fitq_abi=1,
                                 schedule="a8-decode" if program.endswith("decode") else "a8", activations="a8"))
            for file in files:
                target = path / layout / program / file
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x")
                records[f"{layout}/{program}/{file}"] = dict(bytes=1, sha256=hashlib.sha256(b"x").hexdigest())
        (path / "manifest.json").write_text(json.dumps(dict(
            schema="cuteafd.exl3-package.v1", role="spark" if role == "expert" else role, codebook="fitq", fitq_abi=1,
            geometry=geometry, variants=variants, files=records)))
        release.check_inventory(tmp_path, role, [entry], symbols=set())

    check(programs)
    for gone in programs:
        with pytest.raises(ValueError, match=rf"entry files .*missing (INT8 FITQ 2.0 programs|required variants) \['{layout}/{gone}'\]"):
            check([program for program in programs if program != gone])
    for gone in release.FITQ_PROGRAM_FILES:
        with pytest.raises(ValueError, match="entry files .*missing FITQ 2.0 program files .*" + re.escape(gone)):
            check(programs, [file for file in release.FITQ_PROGRAM_FILES if file != gone])


def test_release_scope_adds_only_the_qwen4_mul1_package(release, grown):
    changed, wanted = _added(release, *grown[:2])
    package = "qwen4moe:exl3-k45-mul1"
    assert changed == {
        "QWEN4_MOE_AOT": ({"ON"}, {"OFF"}),
        "EXPERT_FAMILIES": ({package}, set()),
        "GENERIC_SPARK_COUNTS": ({"qwen4moe=1", "qwen4moe:exl3=1", "qwen4moe:exl3=2", "qwen4moe:exl3=4"}, set()),
    }
    assert set(wanted) == {"qwen4-moe-k45-mul1-export-1rtx-1spark", "qwen4-moe-k45-mul1-export-2rtx"}
    spark, dual = (wanted[f"qwen4-moe-k45-mul1-export-{layout}"] for layout in ("1rtx-1spark", "2rtx"))
    assert spark["experts"] == spark["spark_experts"] == dual["experts"] == [package] and dual["dual"]
    assert spark["spark_layouts"] == {package: ["tp1-rank0"]}


def test_release_scope_adds_only_ergo_for_its_four_cards(release, grown):
    changed, wanted = _added(release, grown[2], grown[1])
    package = "ergo:exl3-k45-mul1"
    assert changed == {
        "ERGO_AOT": ({"ON"}, {"OFF"}),
        "EXPERT_FAMILIES": ({package}, set()),
        "GENERIC_SPARK_COUNTS": ({"ergo:exl3=6"}, set()),
    }
    assert set(wanted) == {f"ergo-{quant}-export-{size}" for quant in ("mxfp4", "k45-mul1") for size in ("min", "max")}
    for name, entry in wanted.items():
        # The K4 package runs on the Sparks only; MXFP4 needs no package beside PROGRAMS.json.
        spark = [package] if "k45" in name else []
        assert (entry["experts"], entry["spark_experts"]) == ([], spark)
        assert entry["spark_count"] == 6 and entry["dual"] == name.endswith("-max")
        assert {"ergo_attention", "ergo_mxfp4", "ergo_exl3", "ergo_tp"} <= set(entry["programs"])


def test_publication_requirements_derive_the_kit_contract_from_the_revision(release):
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    wanted = {entry["name"]: entry for entry in release.revision_requirements(ROOT, head)}
    assert wanted["qwen4-moe-k45-mul1-export-2rtx"]["qwen4_moe_kit"] == \
        release.scopes_module(ROOT).qwen4_moe_kit_contract()


@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_image_kit_check(release, tmp_path, role):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    kit_role = "spark" if role == "expert" else role
    check = lambda root: release.check_inventory(root, role, [_entry(contract)], symbols=set())
    check(_image(tmp_path / "good", kit_role, contract))

    # The Spark leg runs this file over stdin, with no checkout beside it.
    done = subprocess.run([sys.executable, "-I", "-", "check-files", "--role", role, "--root", str(tmp_path / "good"),
                           "--requirements", json.dumps([_entry(contract)])],
                          input=SCOPE.read_text().replace("symbols = native_symbols(root)", "symbols = set()"),
                          cwd=tmp_path, text=True, capture_output=True)
    assert done.returncode == 0, done.stderr

    # An image of a build without the switch holds an empty directory.
    empty = _image(tmp_path / "empty", kit_role, contract)
    subprocess.run(["rm", "-r", str(empty / "share/qwen4moe")], check=True)
    (empty / "share/qwen4moe").mkdir()
    with pytest.raises(ValueError, match="invalid kit.json"):
        check(empty)

    other = _image(tmp_path / "library", kit_role, contract)
    (other / "lib/libcuteafd_native.so").write_bytes(b"other")
    with pytest.raises(ValueError, match="another native library"):
        check(other)
    other = _image(tmp_path / "manifest", kit_role, contract)
    (other / "share/PROGRAMS.json").write_text((other / "share/PROGRAMS.json").read_text() + "\n")
    with pytest.raises(ValueError, match="another PROGRAMS.json"):
        check(other)
    other = _image(tmp_path / "receipt", kit_role, contract)
    (other / f"share/qwen4moe/roles/{kit_role}/role-receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt mismatch"):
        check(other)
    routed = [f"{contract['routed_prefix']}{n}" for n in range(contract["routed"])]
    with pytest.raises(ValueError, match="routed Qwen4 MoE programs"):
        check(_image(tmp_path / "routed", kit_role, contract, routed[1:] + contract["core"]))
    if role == "coordinator":
        with pytest.raises(ValueError, match="missing Qwen4 MoE core programs"):
            check(_image(tmp_path / "core", kit_role, contract, routed + contract["core"][1:]))


def _edit_kit(root, edit):
    path = root / "share/qwen4moe/kit.json"
    kit = json.loads(path.read_text())
    edit(kit)
    path.write_text(json.dumps(kit))


def test_coordinator_image_needs_the_spark_receipt(release, tmp_path):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    check = lambda root: release.check_inventory(root, "coordinator", [_entry(contract)], symbols=set())
    root = _image(tmp_path / "unattached", "coordinator", contract)
    _edit_kit(root, lambda kit: kit["roles"].pop("spark"))
    with pytest.raises(ValueError, match="has no Spark receipt"):
        check(root)
    root = _image(tmp_path / "missing", "coordinator", contract)
    (root / "share/qwen4moe/roles/spark/role-receipt.json").unlink()
    with pytest.raises(ValueError, match="roles/spark/role-receipt.json receipt mismatch"):
        check(root)


@pytest.mark.parametrize("role,name", [("coordinator", "coordinator"), ("coordinator", "spark"),
                                       ("coordinator", "core"), ("expert", "spark")])
def test_image_kit_receipts_are_at_the_packagers_paths(release, tmp_path, role, name):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    root = _image(tmp_path, "spark" if role == "expert" else role, contract)
    record = lambda kit: kit["core"] if name == "core" else kit["roles"][name]
    folder = root / "share/qwen4moe"
    original = record(json.loads((folder / "kit.json").read_text()))["receipt"]
    (folder / "elsewhere.json").write_bytes((folder / original).read_bytes())
    _edit_kit(root, lambda kit: record(kit).update(receipt="elsewhere.json"))
    with pytest.raises(ValueError, match=f"{original} receipt mismatch"):
        release.check_inventory(root, role, [_entry(contract)], symbols=set())


def test_image_kit_is_checked_once_per_role_and_image(release, tmp_path, monkeypatch):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    calls, check = [], release.check_qwen4_moe_kit
    monkeypatch.setattr(release, "check_qwen4_moe_kit", lambda *args: (calls.append(args[:2]), check(*args)))
    images = [(_image(tmp_path / role, "spark" if role == "expert" else role, contract), role)
              for role in ("coordinator", "expert")]
    for root, role in images:
        release.check_inventory(root, role, [_entry(contract), {**_entry(contract), "name": "other"}], symbols=set())
    assert calls == images


def test_image_without_qwen4_moe_needs_no_kit(release, tmp_path):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    root = _image(tmp_path / "off", "spark", contract, [])
    subprocess.run(["rm", "-r", str(root / "share/qwen4moe")], check=True)
    (root / "share/qwen4moe").mkdir()
    release.check_inventory(root, "expert", [{**_entry(contract), "family": "qwen4", "programs": []}], symbols=set())


@pytest.mark.parametrize("switch", [None, "OFF", "ON"])
@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_release_build_always_leaves_the_directory_the_image_copies(tmp_path, switch, role):
    script = (ROOT / "scripts/build/build-release-artifacts.sh").read_text()
    start = script.index('rm -rf "${output_dir:?}/qwen4moe"')
    block = script[start:script.index("\nfi\n", start) + 4]
    output = tmp_path / "output"
    (output / "qwen4moe").mkdir(parents=True)
    (output / "qwen4moe/stale").touch()
    # Stands for the packager: `package` writes the kit, `verify` reads it back.
    fake = ('python3() { while (($#)); do case $1 in --role) r=$2 ;; --output) mkdir "$2"; echo "$r" >"$2/kit.json" ;;'
            ' --kit) test -f "$2/kit.json" ;; esac; shift; done; }\n')
    environ = {"PATH": "/usr/bin:/bin", **({} if switch is None else {"CUTEAFD_RELEASE_QWEN4_MOE_AOT": switch})}
    subprocess.run(["bash", "-euo", "pipefail", "-c", fake + block], check=True, env={
        **environ, "role": role, "output_dir": str(output), "build_root": str(tmp_path / "build")})
    files = [path.name for path in (output / "qwen4moe").iterdir()]
    assert files == (["kit.json"] if switch == "ON" else [])
    if switch == "ON":
        assert (output / "qwen4moe/kit.json").read_text().strip() == ("spark" if role == "expert" else role)
    copies = [line.split()[1:] for line in (ROOT / "docker/Dockerfile.release").read_text().splitlines()
              if line.startswith("COPY .cuteafd-release-image/qwen4moe")]
    assert copies == [[".cuteafd-release-image/qwen4moe/", "/opt/cuteafd/share/qwen4moe/"]]


BUILD = (ROOT / "build.sh").read_text()
LEG_TAIL = BUILD[BUILD.index('if grep -q kimi_pmul1x_k1p5_ "$artifact_dir/PROGRAMS.json"'):]
LEG_TAIL = LEG_TAIL[:LEG_TAIL.index("\nfi\n") + 4]
SPARK_TAIL = BUILD.split("# Make this generation's completed worker union", 1)[1]
SPARK_TAIL = "#" + SPARK_TAIL[:SPARK_TAIL.index("verify_remote_source_manifest\n")]
AFTER_LEGS = BUILD.split("\nrelease_build_legs\n", 1)[1].split('echo "== exporting release binaries =="', 1)[0]


def _bash(script, root, switch, **env):
    environ = {"PATH": "/usr/bin:/bin", "root": str(root), "artifact_dir": str(root / "artifacts"),
               "release_leg_log_dir": str(root / "legs"), "repo_root": str(root / "repo"), "seed_host": "seed",
               "remote_dir": "/remote", **env}
    if switch is not None:
        environ["CUTEAFD_RELEASE_QWEN4_MOE_AOT"] = switch
    return subprocess.run(["bash", "-euo", "pipefail", "-c", script], env=environ, text=True, capture_output=True)


@pytest.mark.parametrize("pmul", [False, True])
@pytest.mark.parametrize("switch", [None, "OFF", "ON"])
def test_release_assembles_the_coordinator_image_once_after_what_it_waits_for(tmp_path, switch, pmul):
    for name in ("artifacts", "legs"):
        (tmp_path / name).mkdir()
    (tmp_path / "artifacts/PROGRAMS.json").write_text("kimi_pmul1x_k1p5_" if pmul else "{}")
    (tmp_path / "artifacts/PROGRAMS.spark.json").touch()
    (tmp_path / "artifacts/qwen4moe").mkdir()
    stubs = f"""
log() {{ echo "$*" >>"$root/trace"; }}
release_die() {{ echo "$*" >&2; exit 8; }}
build_coordinator_image() {{ log image; }}
build_spark_release_leg() {{ log "spark $1"; }}
release_ssh() {{ {"true" if pmul else "false"}; }}
release_sync() {{ log "fetch ${{1#seed:/remote/.cuteafd-release-image/}}"; touch "${{@: -1}}"; }}
python3() {{ log "$(basename "$1") $2"; }}
"""
    done = _bash(stubs + LEG_TAIL + "log legs\n" + SPARK_TAIL + AFTER_LEGS, tmp_path, switch)
    assert done.returncode == 0, done.stderr
    on = switch == "ON"
    assert (tmp_path / "trace").read_text().splitlines() == [
        *([] if on or pmul else ["image"]), "legs",
        *(["fetch PROGRAMS.json"] if pmul else []),
        *(["fetch qwen4moe/roles/spark/role-receipt.json"] if on else []), "spark image",
        *(["package-pmul-programs.py --role"] if pmul else []),
        *([f"package-qwen4moe-program-kit.py {action}" for action in ("attach-spark", "verify")] if on else []),
        *(["image"] if on or pmul else [])]


def _elf(kind, machine):
    return b"\x7fELF\x02\x01".ljust(16, b"\0") + struct.pack("<HH", kind, machine) + bytes(44)


def _built_kit(packager, root, role, lock):
    """A role's PROGRAMS.json, native library and the kit the release build packages from them."""
    spec, objects = packager.ROLES[role], root / "objects"
    objects.mkdir(parents=True)
    programs = []
    for rows, units, owned in packager.WIDENED_GEOMETRIES:
        label, scratch = f"qwen4moe_fp8_r{rows}_u{units}_n{owned}", 4096
        (objects / f"{label}.o").write_bytes(_elf(1, spec["elf_machine"]) + label.encode())
        (objects / f"{label}.h").write_text(label)
        sha = lambda suffix: hashlib.sha256((objects / f"{label}{suffix}").read_bytes()).hexdigest()
        pointers = packager.expected_routed_pointers(owned)
        rank = {"recipe": packager.PACKAGE, "hidden": 2048, "intermediate": 512, "experts": 256, "top_k": 8,
                "tile_m": 16, "unit_order": "ascending_expert_then_logical_unit",
                "activation": "dynamic_e4m3_f32_k128", "weight_scale": "f32_128x128", "wire": "bf16",
                "max_rows": rows, "units_per_expert": units, "owned_units": owned,
                "scratch_regions": {"main": [0, scratch]}}
        (objects / f"{label}.rank-receipt.json").write_bytes(packager.canonical_json_bytes({
            "schema": "qwen4moe.union-rank-program.v1", "label": label, "arch": spec["sm"], "geometry": rank,
            "scratch_bytes": {"scratch": scratch}, "object_sha256": sha(".o"), "header_sha256": sha(".h"),
            "abi": {"pointers": [[p[k] for k in ("name", "dtype", "shape", "role")] for p in pointers],
                    "scalars": [["rows", "int32"]], "stream": "stream"},
            "rank_bindings": [{"world": 1}]}))
        receipt = sha(".rank-receipt.json")
        programs.append({
            "name": packager.expected_table_name(receipt), "family": "qwen4moe", "op": "routed_w8a8",
            "params": {"max_rows": rows, "units_per_expert": units, "owned_units": owned}, "capacity_rows": rows,
            "scratch_bytes_at_capacity": {"scratch": scratch}, "pointers": pointers,
            "scalars": [{"name": "rows", "type": "int32"}],
            "geometry": {"arch": spec["sm"], "receipt_sha256": receipt, "object_sha256": sha(".o"),
                         "rank_geometry": rank},
            "object_file": f"{label}.o", "rank_receipt_file": f"{label}.rank-receipt.json",
            "object_sha256": sha(".o")})
    for name in sorted(packager.EXPECTED_CORE_SET) if role == "coordinator" else ():
        programs.append({
            "name": name, "family": "qwen4moe", "op": name.removeprefix("qwen4moe_"), "params": {"max_rows": 4096},
            "capacity_rows": 4096, "scratch_bytes_at_capacity": {},
            "pointers": [{"name": "x", "dtype": "bfloat16", "shape": "[rows]", "role": "in"}],
            "scalars": [{"name": "rows", "type": "int32"}], "geometry": {"max_rows": 4096}})
    (root / "PROGRAMS.json").write_text(json.dumps({"schema": 1, "programs": programs}))
    (root / "libcuteafd_native.so").write_bytes(_elf(3, spec["elf_machine"]))
    packager.package_kit(role=role, manifest_path=root / "PROGRAMS.json", objects_dir=objects,
                         native_lib_path=root / "libcuteafd_native.so", output_dir=root / "qwen4moe",
                         sparkinfer_lock_path=lock)
    return root


@pytest.mark.parametrize("receipt", ["this build's", "none", "another pin's"])
def test_release_image_needs_this_builds_spark_receipt(release, packager, tmp_path, receipt):
    lock, other = tmp_path / "repo/third_party/sparkinfer.lock.json", tmp_path / "other.lock.json"
    lock.parent.mkdir(parents=True)
    for path, digit in ((lock, "1"), (other, "2")):
        path.write_text(json.dumps({"revision": digit * 40, "source_tree_sha256": digit * 64}))
    (tmp_path / "repo/scripts").symlink_to(ROOT / "scripts")
    _built_kit(packager, tmp_path / "artifacts", "coordinator", lock)
    spark = _built_kit(packager, tmp_path / "spark", "spark", other if receipt == "another pin's" else lock)
    (tmp_path / "legs").mkdir()
    if receipt != "none":
        (tmp_path / "legs/qwen4moe-spark-role-receipt.json").write_bytes(
            (spark / "qwen4moe/roles/spark/role-receipt.json").read_bytes())
    image = """
release_die() { echo "$*" >&2; exit 8; }
build_coordinator_image() {
  mkdir -p "$root/image/share" "$root/image/lib"
  cp -r "$artifact_dir/qwen4moe" "$artifact_dir/PROGRAMS.json" "$root/image/share"
  cp "$artifact_dir/libcuteafd_native.so" "$root/image/lib"
}
"""
    done = _bash(image + AFTER_LEGS, tmp_path, "ON", PYTHONDONTWRITEBYTECODE="1")
    if receipt != "this build's":
        assert done.returncode and not (tmp_path / "image").exists()
        assert ("missing Spark role receipt" if receipt == "none" else "sparkinfer_revision mismatch") in done.stderr, done.stderr
        return
    assert done.returncode == 0, done.stderr
    kit = json.loads((tmp_path / "image/share/qwen4moe/kit.json").read_text())
    assert kit["roles"]["spark"]["library_sha256"] == hashlib.sha256(
        (spark / "libcuteafd_native.so").read_bytes()).hexdigest()
    release.check_qwen4_moe_kit(tmp_path / "image", "coordinator", release.scopes_module(ROOT).qwen4_moe_kit_contract())


def test_dense_glimmer_fitq_requires_abi_without_experts(release, tmp_path):
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [
        {"name": code, "config": f"examples/configs/muse-glimmer-1.5-30b-{code}-min.config"}
        for code in ("fitq2-k6", "bf16")
    ]}))
    fitq, bf16 = release.requirements(ROOT, matrix, "fitq2-k6,bf16")
    assert not fitq["experts"] and not bf16["experts"]
    assert "dense_trellis_k6" not in bf16["programs"]
    share = tmp_path / "share"
    share.mkdir()
    manifest = {"programs": [{"family": "dense_trellis_k6"}], "families": {"dense_trellis_k6": {}}}
    path = share / "PROGRAMS.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="FITQ ABI mismatch"):
        release.check_inventory(tmp_path, "coordinator", [fitq], symbols=set())
    manifest["families"]["dense_trellis_k6"]["fitq_abi"] = 1
    path.write_text(json.dumps(manifest))
    # Which programs it lacks: test_fitq_a8_decode_defaults.py removes them one at a time.
    with pytest.raises(ValueError, match="lacks dense INT8 decode programs that its families need: glimmer"):
        release.check_inventory(tmp_path, "coordinator", [fitq], symbols=set())


def test_cal_v5_offline_placement_matches_release_registry(release, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = "examples/configs/qwen4-35b-a3b-fitq2-k3-cal-v5-min.config"
    family, _, scopes = release.entry_scopes(ROOT, {"config": config, "set": {}})
    assert family == "qwen4_moe"
    package = scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"]
    assert package == "qwen4moe:exl3-kfq2fq3-fitq"
    assert package in release.qwen4_fitq_packages(ROOT)
    with pytest.raises(ValueError, match="config.json is missing"):
        release.entry_scopes(ROOT, {"config": config, "set": {"MODEL_REVISION": "a" * 40}})
