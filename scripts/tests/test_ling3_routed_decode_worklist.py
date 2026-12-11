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
from test_ling3_decode_package import ROOT, ling, manifest


PIN = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
REV = PIN["revision"]
TREE = PIN["source_tree_sha256"]


def test_explicit_list_and_legacy_isolation(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/build/compare-sm-exports.py")]
    output = tmp_path / "private"
    args = ["--ling3-routed-decode", "--list", "--output-dir", str(output)]
    payloads = json.loads(subprocess.check_output(cmd + args))
    assert len(payloads) == 60
    assert len({p["output"] for p in payloads}) == 60
    assert Counter((i.format, i.role) for i, _, _ in
                   map(ling.validate_worker_payload, payloads)) == {
                       (fmt, role): count for fmt in ling.FORMATS
                       for role, count in (("spark", 26), ("rtx", 4))}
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
        role=identity.role, world=identity.world, width=identity.width, activation_class=identity.activation_class)[0]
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
                    compute=identity.compute, capacity=80, topk=8, experts=512, block_size=8, small_prefix=small_prefix,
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
    assert not (directory / ling.RECEIPT_DIR).exists()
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
