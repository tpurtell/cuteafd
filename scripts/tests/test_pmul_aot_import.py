import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pmul_import", ROOT / "scripts/build/import-pmul-aot.py")
importer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(importer)


def test_union_cannot_replace_standalone_export():
    # The pre-existing program packager writes this genuine empty union for builds
    # without a native table. It has no standalone source_commit or exported files.
    with pytest.raises(ValueError, match="does not match source pin"):
        importer.verify_export_manifest({"schema": 1, "programs": []}, 120, "missing", None)


def test_native_table_is_augmented_before_objects_are_archived():
    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    command = cmake.split("add_custom_command(", 1)[1]
    assert command.index("-E rm -rf") < command.index("export_b12x_dsv4_aot.py")
    assert command.index("export_b12x_dsv4_aot.py") < command.index("${pmul_import_command}") < command.index("${CMAKE_AR} qcs")
    assert '"${stamp}" ${pmul_import_inputs}' in command


@pytest.mark.parametrize("sm", [120, 121])
def test_track_a_native_descriptors_and_missing_objects(sm, tmp_path):
    evidence, source = os.getenv("CUTEAFD_PMUL_TRACK_A_EVIDENCE"), os.getenv("CUTEAFD_PMUL_TRACK_A_SOURCE")
    if not (evidence and source):
        pytest.skip("requires native Track A standalone evidence and its source checkout")
    data = (Path(evidence) / f"manifest_sm{sm}.json").read_bytes()
    sealed = {120: "426b3f10a0d3664825a2ece02f4caa22a2f5891c9a801e3d3870c2fb365370ed",
              121: "d24223abd837c7b0a05debdf4d169992796be2c198ad040b4a207a73a9b90154"}
    assert importer.sha(data) == sealed[sm]
    raw = json.loads(data)
    pin = "3ce59f28c8ec80dc9462e577c83205fac5df8e47"
    assert raw["source_commit"] == pin
    blob = f"{pin}:b12x/integration/cuteafd/pmul_contract.py"
    code = subprocess.check_output(["git", "-C", source, "show", blob])
    module = ModuleType("test_pmul_track_a_contract")
    sys.modules[module.__name__] = module
    exec(compile(code, blob, "exec"), module.__dict__)
    programs = importer.verify_export_manifest(raw, sm, pin, module)
    assert len(programs) == 6
    with pytest.raises(ValueError, match="does not match source pin"):
        importer.verify_export_manifest(raw, 121 if sm == 120 else 120, raw["source_commit"], module)
    with pytest.raises(ValueError, match="does not match source pin"):
        importer.verify_export_manifest(raw, sm, "wrong", module)
    with pytest.raises(ValueError, match="missing"):
        importer.verify_export_manifest({**raw, "programs": programs[:-1]}, sm, raw["source_commit"], module)
    with pytest.raises(FileNotFoundError):
        importer.object_entry(tmp_path, programs[0], sm, "x86_64" if sm == 120 else "aarch64")
    name = programs[0]["name"]
    (tmp_path / (name + ".o")).touch()
    (tmp_path / (name + ".h")).touch()
    with pytest.raises(ValueError, match="differs from native manifest"):
        importer.object_entry(tmp_path, programs[0], sm, "x86_64" if sm == 120 else "aarch64")

@pytest.mark.parametrize(("sm", "host"), [(120, "x86_64"), (121, "aarch64")])
def test_current_pin_native_objects_and_host(sm, host):
    root = os.getenv("CUTEAFD_PMUL_AOT_ROOT")
    if not root:
        pytest.skip("requires the two native role exports at the engine pin")
    directory = Path(root) / f"sm{sm}"
    programs = importer.integrate(directory, sm, host, ROOT / "third_party/sparkinfer",
                                  ROOT / "third_party/sparkinfer.lock.json")
    other_host = "x86_64" if host == "aarch64" else "aarch64"
    with pytest.raises(ValueError, match="relocatable host object"):
        importer.object_entry(directory, programs[0], sm, other_host)


@pytest.mark.parametrize("field", ["stack", "local"])
def test_embedded_spill_cannot_be_hidden_by_manifest(tmp_path, field):
    import copy
    import struct

    root = os.getenv("CUTEAFD_PMUL_AOT_ROOT")
    if not root:
        pytest.skip("requires the source-bound SM120 export")
    directory = Path(root) / "sm120"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    entry = next(e for e in manifest["programs"] if e["name"].endswith("_decode_group"))
    claimed = copy.deepcopy(entry)
    for invalid in (16, False):
        claimed["resources"][0][field] = invalid
        with pytest.raises(ValueError, match="resources differ from native audit"):
            importer.object_entry(directory, claimed, 120, "x86_64")

    obj = bytearray((directory / (entry["name"] + ".o")).read_bytes())
    start, image = next(importer.inspect_object.cuda_images(bytes(obj)))
    cubin = bytearray(image)
    headers = struct.unpack_from("<Q", cubin, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", cubin, 58)
    strings = struct.unpack_from("<Q", cubin, headers + stride * names + 24)[0]
    for n in range(count):
        header = headers + n * stride
        pos = strings + struct.unpack_from("<I", cubin, header)[0]
        name = cubin[pos:cubin.index(0, pos)]
        if field == "stack" and name == b".nv.info":
            offset, size = struct.unpack_from("<QQ", cubin, header + 24)
            # EIATTR_MIN_STACK_SIZE holds the symbol index and per-thread bytes.
            record = cubin.index(b"\x04\x12\x08\x00", offset, offset + size)
            struct.pack_into("<I", cubin, record + 8, 16)
            expected = "STACK=16 LOCAL=0"
            break
        if field == "local" and name.startswith(b".nv.shared.kernel"):
            # Attribute the existing NOBITS section to kernel-local storage.
            cubin[pos:pos + len(name)] = b".nv.local." + name[len(b".nv.shared."):] + b"\0"
            local_size = struct.unpack_from("<Q", cubin, header + 32)[0]
            assert local_size > 0
            expected = f"STACK=0 LOCAL={local_size}"
            break
    else:
        pytest.fail(f"missing real cubin ELF section for {field}")

    obj[start:start + len(cubin)] = cubin
    (tmp_path / (entry["name"] + ".o")).write_bytes(obj)
    (tmp_path / (entry["name"] + ".h")).write_bytes((directory / (entry["name"] + ".h")).read_bytes())
    entry["object_sha256"] = importer.sha(obj)
    entry["cubin_sha256s"][0] = importer.sha(cubin)
    # Both a false spill-free claim and an accurately advertised spill must fail.
    for claimed_bytes in (0, 16 if field == "stack" else local_size):
        entry["resources"][0][field] = claimed_bytes
        with pytest.raises(ValueError, match=expected):
            importer.object_entry(tmp_path, entry, 120, "x86_64")


def test_native_table_rejects_missing_duplicate_and_reordered_macros(tmp_path):
    from test_compare_sm_exports import removal_exports

    base, _ = removal_exports(tmp_path)
    union = dict(json.loads((base / "table.json").read_bytes()), capability=[12, 0])
    table = (base / "dsv4_programs.h").read_text().splitlines()
    index = importer._native_table(table, union)
    for invalid in (table[:index], table + [" " + table[index]], table + [table[index - 1]],
                    [line.replace("CC_MINOR 0", "CC_MINOR 1") for line in table]):
        with pytest.raises(ValueError, match="table or CC_MINOR"):
            importer._native_table(invalid, union)
    with pytest.raises(ValueError, match="names differ"):
        importer._native_table(table, dict(union, programs=union["programs"][::-1]))


@pytest.mark.parametrize(("sm", "host"), [(120, "x86_64"), (121, "aarch64")])
def test_native_only_emits_after_checks_and_appends_exact_dispatch_abi(tmp_path, sm, host):
    from test_compare_sm_exports import removal_exports

    root = os.getenv("CUTEAFD_PMUL_AOT_ROOT")
    if not root:
        pytest.skip("requires the two native role exports at the engine pin")
    pin, contract = importer.package.verified_authority(
        ROOT, ROOT / "third_party/sparkinfer", ROOT / "third_party/sparkinfer.lock.json")
    packet = importer._verify_export(Path(root) / f"sm{sm}", sm, host, pin, contract)
    base, _ = removal_exports(tmp_path)
    union = dict(json.loads((base / "table.json").read_bytes()), schema=1,
                 sparkinfer_revision=pin, capability=[12, sm - 120])
    primary = base / "dsv4_programs.json"
    primary.write_text(json.dumps(union))
    path = base / "dsv4_programs.h"
    table = path.read_text().replace("CC_MINOR 0", f"CC_MINOR {sm - 120}")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        importer._emit_native(base, packet, pin, contract)
    path.write_text(table)
    collision = base / next(reversed(packet.files))
    collision.touch()
    with pytest.raises(ValueError, match="already contains"):
        importer._emit_native(base, packet, pin, contract)
    assert path.read_text() == table and json.loads(primary.read_bytes()) == union
    assert list(base.glob(importer.package.PREFIX + "*")) == [collision]
    collision.unlink()
    importer._emit_native(base, packet, pin, contract)
    merged = json.loads(primary.read_bytes())
    assert merged["programs"] == union["programs"] + packet.programs
    assert all((base / name).read_bytes() == data for name, data in packet.files.items())
    invalid = path.read_text().replace('"ii", 0}', '"iii", 0}')
    with pytest.raises(ValueError, match="PMUL ABI"):
        importer._native_table(invalid.splitlines(), merged)


def test_placement_union_matches_full_native_inventory_and_does_not_mutate_replay():
    paths = [os.getenv(key) for key in ("CUTEAFD_PMUL_AOT_ROOT", "CUTEAFD_PMUL_SPARK_PROGRAMS",
                                        "CUTEAFD_PMUL_TEST_RTX_PROGRAMS")]
    if not all(paths):
        pytest.skip("requires the two standalone packets and both integrated native unions")
    root, worker, source = map(Path, paths)
    expected = {sm: importer.sha((root / sm / "manifest.json").read_bytes()) for sm in ("sm120", "sm121")}
    expected["worker_union"] = importer.sha(worker.read_bytes())
    native = json.loads(source.read_bytes())
    generic = dict(native, programs=native["programs"][:-6])
    args = generic, root, worker, ROOT / "third_party/sparkinfer", ROOT / "third_party/sparkinfer.lock.json"
    merged, data, entries = importer.placement_union(*args, expected)
    assert merged == native and data == worker.read_bytes()
    assert len(entries) == 6 and entries == importer.package.entries(native)
    assert generic["programs"] == native["programs"][:-6]
    with pytest.raises(ValueError, match="changed during placement"):
        importer.placement_union(*args, dict(expected, worker_union=expected["sm121"]))
    with pytest.raises(ValueError, match="reserved PMUL"):
        importer.placement_union(native, *args[1:], expected)


def test_individual_header_tamper_even_if_packet_claims_new_hash(tmp_path):
    root = os.getenv("CUTEAFD_PMUL_AOT_ROOT")
    if not root:
        pytest.skip("requires the standalone SM120 export")
    source = Path(root) / "sm120"
    entry = json.loads((source / "manifest.json").read_bytes())["programs"][0]
    name = entry["name"]
    obj, hdr = name + ".o", name + ".h"
    (tmp_path / obj).write_bytes((source / obj).read_bytes())
    corrupt = (source / hdr).read_bytes().replace(b"int32_t rows", b"int64_t rows")
    (tmp_path / hdr).write_bytes(corrupt)
    with pytest.raises(ValueError, match="object/header differs"):
        importer.object_entry(tmp_path, entry, 120, "x86_64")
    with pytest.raises(ValueError, match="wrapper differs"):
        importer.object_entry(tmp_path, dict(entry, header_sha256=importer.sha(corrupt)), 120, "x86_64")
