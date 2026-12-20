"""Offline source/link-receipt controls. ELF table fixtures are not native proof."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_compare_sm_exports import compare_sm, cuda_elf
from test_ling3_decode_package import ROOT, _script, ling, manifest


PIN = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
REV = PIN["revision"]
TREE = PIN["source_tree_sha256"]


def test_explicit_list_and_legacy_isolation(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/build/compare-sm-exports.py")]
    output = tmp_path / "private"
    args = ["--ling3-routed-decode", "--list", "--output-dir", str(output)]
    payloads = json.loads(subprocess.check_output(cmd + args))
    assert len(payloads) == 86
    assert len({p["output"] for p in payloads}) == 86
    assert Counter((i.format, i.role) for i, _, _ in
                   map(ling.validate_worker_payload, payloads)) == {
                       ("exl3-k45-mul1", "spark"): 52, ("exl3-k45-mul1", "rtx"): 4,
                       ("fp8", "spark"): 26, ("fp8", "rtx"): 4}
    for payload in payloads:
        identity, revision, tree = ling.validate_worker_payload(payload)
        assert (revision, tree) == (REV, TREE)
        assert compare_sm.worker_capability(payload) == tuple(identity.compute)
    filtered = json.loads(subprocess.check_output(cmd + args + [
        "--ling-format", "fp8", "--ling-role", "spark", "--ling-world", "3",
        "--ling-width", "384", "--ling-class", "post10-v1"]))
    assert filtered == [p for p in payloads if "/fp8-ling3/spark/tp3-w384-post10-v1" in p["output"]]
    assert not output.exists()
    assert not any("ling3_decode_package.py" == script
                   for _, script, _ in [*compare_sm.jobs("all"), *compare_sm.opt_in_jobs("all")])
    for extra in (["--ling-format", "fp8"], ["--ling3-routed-decode"],
                  args + ["--groups", "legacy"], args + ["--ling-world", "99"]):
        assert subprocess.run(cmd + extra, capture_output=True).returncode == 2
    assert not output.exists()


def test_worker_refuses_wrong_identity_or_unactivated_pin(tmp_path, monkeypatch):
    payload = ling.candidate_worklist(tmp_path / "private", REV, TREE, format="fp8")[0]
    for change in ({"sms": 188}, {"role": "rtx"}, {"program_records": False},
                   {"host_admission": False}, {"selected_objects": []},
                   {"args": payload["args"][:-1] + ["BAD"]},
                   {"output": str(tmp_path / "placement-inputs" / "current")}):
        with pytest.raises(ValueError):
            ling.validate_worker_payload({**payload, **change})
    # Explicit absent-class source fixture so this control stays valid after
    # the future pin activates. Never import or compile from the fixture.
    source_root = tmp_path / "absent-class-source"
    lock = source_root / "third_party/sparkinfer.lock.json"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps(PIN))
    for relative, declaration in (
            ("integration/cuteafd/fp8_moe.py", "def previous_geometry(): pass"),
            ("moe/_shared/kernels/w4a16/mixed_trellis.py", "def compile_mixed_trellis(): pass")):
        native = source_root / "third_party/sparkinfer/b12x" / relative
        native.parent.mkdir(parents=True, exist_ok=True)
        native.write_text(declaration)
    monkeypatch.setattr(compare_sm, "ROOT", source_root)
    monkeypatch.setattr(compare_sm, "ling_decode_source", lambda: ling)
    for fmt in ling.FORMATS:
        candidate = ling.candidate_worklist(tmp_path / "private", REV, TREE, format=fmt)[0]
        identity, _, _ = ling.validate_worker_payload(candidate)
        with pytest.raises(ValueError, match="pin/tree"):
            ling.require_candidate_source(source_root, identity, "1" * 40, TREE)
        with pytest.raises(ValueError, match="native source is not present"):
            ling.require_candidate_source(source_root, identity, REV, TREE)
        with pytest.raises(ValueError, match="native source is not present"):
            compare_sm.worker(candidate)
        assert not Path(candidate["output"]).exists()
    for path in (tmp_path / "placement-inputs" / "key", tmp_path / "current"):
        with pytest.raises(ValueError):
            ling.candidate_worklist(path, REV, TREE)


def test_capture_helper_rejects_a8():
    identity = ling.LingDecodeIdentity("exl3-k45-mul1", "rtx", 2, 640, "once0-v1")
    value = manifest(identity)
    ling.validate_export_descriptor(identity, value)
    ling.validate_export_descriptor(identity, {**value, "activations": "a16"})
    for extra in ({"activations": "a8"}, {"fitq_ws_a8": False}):
        with pytest.raises(ValueError):
            ling.validate_export_descriptor(identity, {**value, **extra})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def capture_fixture(tmp_path, identity, small_prefix):
    # Existing cuda_elf fixture generator with exact target flag; no CUDA code.
    payload = ling.candidate_worklist(tmp_path / "private", REV, TREE, format=identity.format,
        role=identity.role, world=identity.world, width=identity.width, activation_class=identity.activation_class,
        prefill=identity.prefill)[0]
    directory = Path(payload["output"])
    raw = directory / "raw"
    raw.mkdir(parents=True)
    context = dict(exporter=ling.WORKER_EXPORTER, args=payload["args"], capability=identity.compute,
        sms=payload["sms"], sparkinfer_revision=REV, source_tree_sha256=TREE, cuda_initialized=False,
        toolchain={"fixture": "metadata-only"}, environment={"fixture": "metadata-only"},
        build_kind="fixture", exporter_sha256=ling.digest(ROOT / "python/tools/aot/ling3_decode_package.py"),
        comparison_script_sha256=ling.digest(ROOT / "scripts/build/compare-sm-exports.py"),
        export_sources_sha256={str(p.relative_to(ROOT)): ling.digest(p)
                               for p in sorted((ROOT / "python/tools/aot").glob("*.py"))})
    write_json(directory / "comparison-context.json", context)
    record_module, _ = ling._capture_helpers()
    records = {}
    emitted = manifest(identity)
    emitted["sparkinfer_revision"] = REV
    emitted["objects"] = []
    images = {}
    def object_fixture(name, library, *, route=False):
        fixture = bytearray(cuda_elf(name.encode()))
        struct.pack_into("<I", fixture, 48, (identity.compute[0] * 10 + identity.compute[1]) << 8)
        blob = bytes(fixture)
        path = raw / name
        path.write_bytes(blob if route else b"host metadata fixture" + blob)
        sidecar = path.with_suffix(".ptx" if route else ".h")
        sidecar.write_text("fixture " + name)
        sidecar_hash = ling.digest(sidecar)
        abi = None if route else sidecar_hash
        key = dict(ir_sha256=sidecar_hash, target=identity.compute, toolchain=context["toolchain"],
                   environment=context["environment"], abi_sha256=abi, build_kind=context["build_kind"],
                   job_global_inputs=record_module.job_global_inputs(context))
        record = dict(ir_kind="ptx" if route else "mlir", ir_sha256=sidecar_hash, abi_sha256=abi,
                      object_sha256=ling.digest(path), cubin_sha256=[hashlib.sha256(blob).hexdigest()],
                      compile_inputs=key, compile_key=ling._stable_hash(key))
        records["raw/" + name] = record
        images.setdefault(library, []).append(blob)
        if route:
            return dict(stage=path.stem, sha256=record["object_sha256"])
        return dict(label=path.stem, object_sha256=record["object_sha256"], header_sha256=abi)
    if identity.format == ling.FORMATS[0]:
        emitted["objects"] = [object_fixture(f"v41_exl3_{stem}.o", identity.library) for stem in ("core", "sum")]
        (raw / "v41_exl3_bridge.cc").write_text("fixture bridge")
        (raw / "routes").mkdir()
        stages = ["small_prefix", "sort"] if small_prefix else ["count", "prefix", "post_prefix", "sort"]
        route_manifest = raw / "routes/v41_exl3_routes.json"
        write_json(route_manifest, dict(schema="cuteafd.v41-exl3-routes-aot.v1", sparkinfer_revision=REV,
                    compute=identity.compute, capacity=identity.capacity, topk=8, experts=512, block_size=identity.route_block, small_prefix=small_prefix,
                    objects=[object_fixture("routes/" + s + ".cubin", "routes/libv41_exl3_routes.so", route=True)
                             for s in stages]))
        (raw / "routes/v41_exl3_routes.cc").write_text("fixture route bridge")
        lut = raw / "trellis_lut.bin"
        lut.write_bytes(b"LUT metadata fixture")
        emitted.update(requires_route_preparation=True,
                       route_preparation=dict(manifest="routes/v41_exl3_routes.json", sha256=ling.digest(route_manifest)),
                       trellis_lut=dict(file=lut.name, bytes=lut.stat().st_size, sha256=ling.digest(lut)))
        write_json(raw / "v41_exl3.json", emitted)
    else:
        emitted["objects"] = [object_fixture("fp8moe_ling3_decode.o", identity.library)]
        (raw / "fp8moe_bridge.cc").write_text("fixture bridge")
        write_json(raw / "ling-fp8-export.json", emitted)
    write_json(directory / "program-records.json", records)
    return payload, images


def install_linked(plan, images):
    """Stand in for the authorized linker: documents copied, images embedded."""
    directory = Path(plan["destination"])
    directory.mkdir(parents=True)
    for name, path in plan["copy_files"].items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(path).read_bytes())
    for name, objects in images.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"host fixture" + b"".join(objects))
    return directory


@pytest.mark.parametrize("fmt,role,small_prefix", [
    (ling.FORMATS[0], "spark", True), (ling.FORMATS[0], "rtx", False),
    ("fp8", "spark", False), ("fp8", "rtx", False)])
def test_link_plan_binds_every_object_and_seals_distinct_envelope(tmp_path, fmt, role, small_prefix):
    identity = ling.LingDecodeIdentity(fmt, role, 2, 640, "post10-v1")
    payload, images = capture_fixture(tmp_path, identity, small_prefix)
    capture = Path(payload["output"])
    args = SimpleNamespace(cxx="fixture-cxx", cuda_include="/fixture/include",
                           cuda_libdir="/fixture/lib", runtime=Path("/fixture/runtime/libcute_dsl_runtime.so"),
                           cuda_driver="/fixture/lib/libcuda.so")
    root = tmp_path / "linked"
    plan = ling.prepare_link(payload, root, args)
    assert not root.exists()
    assert len(plan["commands"]) == len(images)
    directory = install_linked(plan, images)
    assert len(plan["capture_files"]) >= 4
    for path in capture.rglob("*"):
        if path.suffix not in (".o", ".cubin", ".h", ".ptx", ".cc"):
            continue
        original = path.read_bytes()
        path.write_bytes(original + b"changed")
        with pytest.raises(ValueError):
            ling.seal_link_receipt(payload, root, args, plan)
        path.write_bytes(original)
    # Whole library digest is retained, but all linked embedded images must
    # be exact even if only the epilogue or packed route object is omitted.
    for name in images:
        path = directory / name
        old = path.read_bytes()
        path.write_bytes(b"host fixture" + b"".join(images[name][:-1]))
        with pytest.raises(ValueError):
            ling.seal_link_receipt(payload, root, args, plan)
        path.write_bytes(old)
    extra = capture / "raw" / "extra.o"
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError, match="missing/extra"):
        ling.prepare_link(payload, root, args)
    extra.unlink()
    receipt = ling.seal_link_receipt(payload, root, args, plan)
    assert receipt["native_execution_verified"] is False
    assert receipt["identity"] == identity.identity()
    assert set(receipt["objects"]) == set(json.loads((capture / "program-records.json").read_text()))
    assert receipt["files"] == {p: ling.digest(directory / p) for p in images.keys() | plan["copy_files"].keys()}
    envelope = directory / ling.LINK_RECEIPT_DIR
    assert ling.digest(envelope / "LING-CONTEXT.json") == receipt["context_sha256"]
    assert ling.digest(envelope / "LING-PROGRAMS.json") == receipt["records_sha256"]
    with pytest.raises(FileExistsError):
        ling.seal_link_receipt(payload, root, args, plan)


def test_ling_worker_uses_existing_cpu_lut_scope_and_recorder(monkeypatch, tmp_path):
    from contextlib import contextmanager
    calls = []
    @contextmanager
    def scope():
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")
    monkeypatch.setattr(compare_sm, "exl3_cpu_lut_scope", scope)
    monkeypatch.setattr(compare_sm, "require_routed_mul1_pin", lambda root: calls.append(("pin", root)))
    monkeypatch.setattr(compare_sm, "recorded_construction", lambda fn, *args: calls.append((fn, *args)))
    for fmt in ling.FORMATS:
        calls.clear()
        identity = ling.LingDecodeIdentity(fmt, "spark", 1, 1280, "once0-v1")
        compare_sm.export_ling_decode(ling, identity, tmp_path)
        if fmt == ling.FORMATS[0]:
            assert calls == [("pin", ROOT), "enter", (ling.export_exl3_decode, identity, tmp_path), "exit"]
        else:
            assert calls == [(ling.export_fp8_decode, identity, tmp_path)]
    assert not list(tmp_path.iterdir())


LINK_ARGS = SimpleNamespace(cxx="fixture-cxx", cuda_include="/fixture/include", cuda_libdir="/fixture/lib",
                            runtime=Path("/fixture/runtime/libcute_dsl_runtime.so"),
                            cuda_driver="/fixture/lib/libcuda.so")
SPARK_BANKS = [ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 2, 640, "post10-v1"),
               ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 2, 640, "post10-v1", True),
               ling.LingDecodeIdentity("fp8", "spark", 2, 640, "once0-v1")]


def sealed_banks(tmp_path, identities):
    """Real capture validation, link plan and seal_link_receipt per bank."""
    root = tmp_path / "ling3"
    for index, identity in enumerate(identities):
        payload, images = capture_fixture(tmp_path / f"capture{index}", identity, small_prefix=True)
        plan = ling.prepare_link(payload, root, LINK_ARGS)
        install_linked(plan, images)
        ling.seal_link_receipt(payload, root, LINK_ARGS, plan)
    return root


def test_publish_kit_lists_every_sealed_byte_once_and_never_overwrites(tmp_path):
    root = sealed_banks(tmp_path, SPARK_BANKS)
    kit, kit_sha = ling.publish_kit("spark", root, list(reversed(SPARK_BANKS)))
    path = root / "spark" / ling.KIT_FILE
    assert json.loads(path.read_text()) == kit
    assert ling.kit_digest(json.loads(path.read_text())) == kit_sha
    assert sorted(p.name for p in path.parent.iterdir()) == [ling.KIT_FILE]
    assert (kit["schema"], kit["role"], kit["fork_revision"], kit["source_tree_sha256"]) == (
        ling.KIT_SCHEMA, "spark", REV, TREE)
    assert [b["directory"] for b in kit["banks"]] == sorted(i.artifact_directory for i in SPARK_BANKS)
    for bank, identity in zip(kit["banks"], sorted(SPARK_BANKS, key=lambda i: i.artifact_directory)):
        directory = root / identity.artifact_directory
        assert bank["key"] == dict(format=identity.format, role="spark", world=2, width=640,
                                   activation_class=identity.activation_class)
        assert bank["identity"] == identity.identity() and bank["native_words"] == identity.native_words()
        assert set(bank["files"]) == ling.bank_files(identity)
        assert bank["files"] == {name: ling.digest(directory / name) for name in bank["files"]}
    with pytest.raises(FileExistsError):
        ling.publish_kit("spark", root, SPARK_BANKS)
    assert json.loads(path.read_text()) == kit


@pytest.mark.parametrize("case", ["missing bank", "unlisted bank", "extra file", "missing file",
                                  "substituted dso", "substituted lut", "receipt class", "receipt fork",
                                  "symlink", "wrong role", "duplicate"])
def test_publish_kit_refuses_missing_unlisted_or_substituted_inputs(tmp_path, case):
    exl3, wide, fp8 = SPARK_BANKS
    installed = [exl3, wide] if case == "missing bank" else SPARK_BANKS
    root = sealed_banks(tmp_path, installed)
    listed = list(SPARK_BANKS)
    directory = root / exl3.artifact_directory
    if case == "unlisted bank":
        listed = [exl3]
    elif case == "extra file":
        (directory / "routes" / "extra.cubin").write_bytes(b"unlisted")
    elif case == "missing file":
        (directory / "trellis_lut.bin").unlink()
    elif case == "substituted dso":
        (directory / exl3.library).write_bytes(b"substituted")
    elif case == "substituted lut":
        (directory / "trellis_lut.bin").write_bytes(b"substituted")
    elif case in ("receipt class", "receipt fork"):
        path = directory / ling.ENVELOPE[0]
        receipt = json.loads(path.read_text())
        if case == "receipt class":
            receipt["identity"]["activation_class"] = "once0-v1"
        else:
            receipt["fork_revision"] = "1" * 40
        path.write_text(json.dumps(receipt))
    elif case == "symlink":
        lut = directory / "trellis_lut.bin"
        moved = tmp_path / "lut.bin"
        lut.rename(moved)
        lut.symlink_to(moved)
    elif case == "wrong role":
        listed = [*SPARK_BANKS, ling.LingDecodeIdentity("fp8", "rtx", 1, 1280, "once0-v1")]
    elif case == "duplicate":
        listed = [*SPARK_BANKS, fp8]
    with pytest.raises(ValueError):
        ling.publish_kit("spark", root, listed)
    assert not (root / "spark").exists() or not any((root / "spark").iterdir())

def _fixture_build(identity, work, root, links, revision, tree):
    assert (revision, tree) == (REV, TREE)
    payload, images = capture_fixture(work, identity, small_prefix=True)
    plan = ling.prepare_link(payload, root, links)
    install_linked(plan, images)
    ling.seal_link_receipt(payload, root, links, plan)


def test_rtx_kit_installs_all_rtx_banks_and_the_slot_check_verifies_it(tmp_path, monkeypatch):
    package = _script("scripts/build/package-ling3-spark.py", "_ling_rtx_kit")
    monkeypatch.setattr(package, "build_bank", _fixture_build)
    monkeypatch.setattr(package, "link_args", lambda _: LINK_ARGS)
    path = tmp_path / "PROGRAMS.json"
    manifest = dict(schema=1, capability=[12, 0], sparkinfer_revision=REV,
                    programs=[dict(family="ling3"), dict(family="ling32")])
    write_json(path, manifest)
    scopes = _script("scripts/lib/wip_aot_scopes.py", "_ling_rtx_scopes")
    with pytest.raises(ValueError, match="RTX kit"):
        scopes.check_programs("ling3", path)
    package.package_rtx(path, tmp_path)
    package.package_rtx(path, tmp_path)  # A rebuild replaces the kit.
    kit = package.verify_rtx(path)
    assert json.loads((tmp_path / "ling3/rtx/kit.json").read_text()) == kit
    expected_dirs = sorted(b.artifact_directory for b in package.rtx_banks())
    assert len(expected_dirs) == 8
    assert [(b["directory"], b["key"]["role"]) for b in kit["banks"]] == [(d, "rtx") for d in expected_dirs]
    scopes.check_programs("ling3", path)
    for mismatch, reason in (
        (dict(sparkinfer_revision="1" * 40), "pinned SparkInfer revision"),
        (dict(capability=[12, 1]), "SM120 Ling PROGRAMS"),
        (dict(programs=[]), "at least one ling3 family program"),
        (dict(programs=[dict(family="ling32")]), "at least one ling3 family program"),
    ):
        write_json(path, dict(manifest, **mismatch))
        with pytest.raises(ValueError, match=reason):
            package.verify_rtx(path)
        with pytest.raises(ValueError, match=reason):
            package.package_rtx(path, tmp_path)
    write_json(path, manifest)
    assert package.verify_rtx(path) == kit
    fp8_bank = next(b for b in kit["banks"] if b["key"]["format"] == "fp8")
    (tmp_path / "ling3" / fp8_bank["directory"] / "libcuteafd_fp8moe.so").write_bytes(b"altered")
    with pytest.raises(ValueError, match="differ from"):
        package.verify_rtx(path)


def test_spark_union_installs_and_verifies_all_class_receipts(tmp_path, monkeypatch):
    spark = _script("scripts/build/package-ling3-spark.py", "_ling_spark_union")
    worlds = [2, 3, 4, 6]
    path = tmp_path / "PROGRAMS.json"
    original = dict(schema=1, capability=[12, 1], sparkinfer_revision=REV, programs=[dict(name="existing")])
    write_json(path, original)

    monkeypatch.setattr(spark, "build_bank", _fixture_build)
    monkeypatch.setattr(spark, "link_args", lambda _: LINK_ARGS)
    spark.package(path, worlds, tmp_path)
    union = json.loads(path.read_text())
    kit = spark.verify(path, worlds)
    assert union == dict(original, ling3_spark=kit)
    assert not (tmp_path / "ling3/spark/kit.json").exists()
    assert len(kit["banks"]) == 42
    for world, widths in {2: [640], 3: [384, 512], 4: [256, 384], 6: [128, 256]}.items():
        for width in widths:
            for cls in ling.CLASSES:
                for fmt, capacities in (("exl3-k45-mul1", {80, 2752}), ("fp8", {64})):
                    key = dict(role="spark", format=fmt, world=world, width=width, activation_class=cls)
                    programs = {b["identity"]["capacity"]: b for b in kit["banks"] if b["key"] == key}
                    assert set(programs) == capacities
                    for capacity, bank in programs.items():
                        identity = ling.LingDecodeIdentity(**key, prefill=capacity == 2752)
                        assert bank["native_words"] == identity.native_words()
                        assert bank["identity"] == identity.identity()
                        assert bank["directory"] == identity.artifact_directory
    subprocess.run([sys.executable, str(ROOT / "scripts/build/package-ling3-spark.py"),
                    "--verify", "--manifest", str(path), "--worlds", "2,3,4,6"], check=True)
    scopes = _script("scripts/lib/wip_aot_scopes.py", "_ling_wip_scopes")
    monkeypatch.setenv("CUTEAFD_WIP_LING3_SPARK_WORLDS", "2,3,4,6")
    write_json(path, dict(union, programs=[]))
    scopes.check_programs("ling3", path, role="spark")
    with pytest.raises(ValueError, match="inventory mismatch"):
        spark.verify(path, [2, 3, 4])
    union["ling3_spark"]["banks"].pop()
    write_json(path, union)
    with pytest.raises(ValueError, match="cannot seal Ling Spark slot"):
        scopes.check_programs("ling3", path, role="spark")
    with pytest.raises(ValueError, match="does not match"):
        spark.verify(path, worlds)
    write_json(path, dict(original, ling3_spark=kit))
    (tmp_path / "ling3" / kit["banks"][0]["directory"] / "trellis_lut.bin").write_bytes(b"altered")
    with pytest.raises(ValueError, match="differ from"):
        spark.verify(path, worlds)
