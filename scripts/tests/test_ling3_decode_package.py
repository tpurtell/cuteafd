"""CPU source/receipt controls; fixture bytes are not native binaries or fidelity data."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/tools/aot"))
import ling3_decode_package as ling


def test_worklist_class_world_role_and_legacy_isolation():
    work = ling.worklist()
    assert len(work) == 60
    assert len({i.artifact_directory for i in work}) == len(work)
    for i in work:
        assert i.activation_class in i.artifact_directory
        assert f"/tp{i.world}-w{i.width}-" in i.artifact_directory
        if i.format == "exl3-k45-mul1":
            assert i.exl3_options()["activation"] == ("silu" if i.once else "silu_post_clamp")
            assert i.native_words()[3] == int(not i.once)
            assert i.native_words()[7] == 80
        else:
            assert i.fp8_options()["route"] == "decode"
            assert i.fp8_options()["max_rows"] == 64
            assert i.native_words()[0] >> 16 & 255 == (6 if i.once else 2)
            assert i.native_words()[8] == (0 if i.once else 0x41200000)
    for bad in [("fp8", "rtx", 3, 384, "once0-v1"),
                ("fp8", "spark", 3, 640, "once0-v1"),
                ("fp8", "spark", 3, 384, "silu_bf16_product"),
                ("fp8", "spark", 9, 128, "once0-v1")]:
        with pytest.raises(ValueError):
            ling.LingDecodeIdentity(*bad)


def manifest(i):
    descriptor = dict(ling_class=i.identity(), sparkinfer_revision="1" * 40)
    if i.format == "fp8":
        return dict(descriptor, native_words=i.native_words(),
                    arithmetic_routes=[dict(end_rows=64, route_id=1)],
                    weight_read_grouping=dict(contract="exact_grouping",
                                              segments=[dict(end_rows=64, group_rows=64)]))
    return dict(descriptor, hidden=4096, intermediate=i.width, experts=512, top_k=8,
                capacity=80, bits=[4, 5], codebook="mul1", tile=[64, 128, 64, 128],
                compute=i.compute, output_dtype="bf16", direct=False,
                activation=i.activation, swiglu_limit=i.limit, blocks_per_sm=1, sms=32,
                objects=[dict(label=f"v41_exl3_{part}", wrapper=f"wrapper_{part}",
                              parameters=["void *module", "void *weight", "int32_t active_m", "cudaStream_t stream"])
                         for part in ("core", "sum")])


def test_exl3_bridge_additive_symbol_and_legacy_isolation(tmp_path):
    # Load only the real bridge-writer function; the pinned-source import would
    # import B12x/CUDA. This exercises actual emitted C++ without compilation.
    path = ROOT / "python/tools/aot/export_b12x_exl3_aot.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "write_bridge")
    import re
    namespace = {"Path": Path, "re": re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    write = namespace["write_bridge"]
    i = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 3, 384, "once0-v1")
    actual = manifest(i)
    legacy = copy.deepcopy(actual)
    del legacy["ling_class"]
    write(tmp_path, legacy)
    old = (tmp_path / "v41_exl3_bridge.cc").read_text()
    write(tmp_path, actual)
    new = (tmp_path / "v41_exl3_bridge.cc").read_text()
    assert "cuteafd_exl3_class_info_v1" not in old
    assert new.startswith(old)
    assert "cuteafd_exl3_class_info_v1" in new
    assert "const uint32_t info[8] = {1,1,1,0,0,384,1,80}" in new
    for field, bad in [("activation", "silu_post_clamp"), ("swiglu_limit", 10.0),
                       ("intermediate", 512), ("capacity", 128)]:
        with pytest.raises(ValueError):
            write(tmp_path, {**actual, field: bad})


@pytest.mark.parametrize("fmt", ling.FORMATS)
def test_receipt_binds_actual_object_header_and_documents(tmp_path, fmt, monkeypatch):
    i = ling.LingDecodeIdentity(fmt, "spark", 3, 384, "post10-v1")
    label = "v41_exl3_core" if fmt == ling.FORMATS[0] else "fp8moe_ling3_decode"
    core = tmp_path / (label + ".o")
    core.write_bytes(b"object fixture (not native code)")
    header = core.with_suffix(".h")
    header.write_bytes(b"header fixture")
    emitted = manifest(i)
    emitted["objects"] = [dict(label=label, object_sha256=ling.digest(core))]
    export = tmp_path / "export.json"
    export.write_text(json.dumps(emitted))
    inputs = dict(target=i.compute, abi_sha256=ling.digest(header))
    record = dict(object_sha256=ling.digest(core), cubin_sha256=["2"*64],
                  abi_sha256=ling.digest(header), compile_inputs=inputs,
                  compile_key=hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    records = tmp_path / "records.json"
    records.write_text(json.dumps({core.name: record}))
    libdir = tmp_path / "package"
    libdir.mkdir()
    (libdir / i.library).write_bytes(b"library fixture (not native code)")
    args = dict(fork_revision="1"*40, program_records=records, core_object=core,
                record_key=core.name, export_manifest=export)
    bad = {**record, "object_sha256": "3"*64}
    records.write_text(json.dumps({core.name: bad}))
    with pytest.raises(ValueError):
        ling.seal_receipt(i, libdir, **args)
    records.write_text(json.dumps({core.name: record}))
    envelope = libdir / ling.RECEIPT_DIR
    assert not envelope.exists()
    # Stage failure leaves neither complete envelope nor abandoned temporary
    # files; only this finalizer's private temporary directory is cleaned.
    original_write = Path.write_bytes
    def fail_write(path, data):
        if path.name == "LING-PROGRAMS.json":
            raise OSError("injected fixture write failure")
        return original_write(path, data)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_write)
        with pytest.raises(OSError):
            ling.seal_receipt(i, libdir, **args)
    assert sorted(p.name for p in libdir.iterdir()) == [i.library]
    counts = {}
    original_read = Path.read_bytes
    def count_read(path):
        counts[path] = counts.get(path, 0) + 1
        return original_read(path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", count_read)
        receipt = ling.seal_receipt(i, libdir, **args)
    for source in [export, records, core, header, libdir / i.library]:
        assert counts[source] == 1
    assert receipt["library_sha256"] == ling.digest(libdir / i.library)
    assert receipt["export_manifest_sha256"] == ling.digest(envelope / "LING-EXPORT.json")
    assert receipt["records_sha256"] == ling.digest(envelope / "LING-PROGRAMS.json")
    assert receipt["native_words"] == i.native_words()
    with pytest.raises(FileExistsError):
        ling.seal_receipt(i, libdir, **args)


def test_fp8_export_target_uses_offline_descriptor_without_cuda_device_query():
    source = (ROOT / "python/tools/aot/ling3_decode_package.py").read_text()
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "export_fp8_decode")
    calls = [ast.unparse(n.func) for n in ast.walk(function) if isinstance(n, ast.Call)]
    assert "describe_target" in calls
    assert "torch.cuda.get_device_properties" not in calls
    assert "torch.cuda.is_initialized" in calls


@pytest.mark.parametrize("arch,compute,sms", [("sm120", (12, 0), 188), ("sm121", (12, 1), 48)])
def test_pinned_offline_target_attributes_and_export_exception_preservation(tmp_path, monkeypatch, arch, compute, sms):
    """Use actual pinned descriptor class/constants; never import native target machinery."""
    import contextlib
    import dataclasses
    import types
    pinned = ROOT / "third_party/sparkinfer/b12x/_lib/aot_target.py"
    tree = ast.parse(pinned.read_text())
    target_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AotTarget")
    targets = next(n for n in tree.body if isinstance(n, ast.AnnAssign)
                   and isinstance(n.target, ast.Name) and n.target.id == "TARGETS")
    describe = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "describe_target")
    assert ast.unparse(describe.returns) == "AotTarget"
    # Execute only pure dataclass declaration and measured constants; no torch,
    # compiler, ctypes, target configuration, or device query is imported.
    descriptor_module = types.ModuleType("ling_pinned_descriptor_fixture")
    descriptor_module.dataclass = dataclasses.dataclass
    monkeypatch.setitem(sys.modules, descriptor_module.__name__, descriptor_module)
    exec(compile(ast.Module(body=[target_class, targets], type_ignores=[]), str(pinned), "exec"),
         descriptor_module.__dict__)
    props = descriptor_module.TARGETS[arch]
    assert (props.major, props.minor) == compute
    assert props.multi_processor_count == sms
    assert props.shared_memory_per_block_optin == 101376

    # Exercise the real Python exporter up to its compilation boundary. The
    # sentinel exception is raised before any native compilation or export.
    def offline_target(request):
        assert request == compute
        return props

    original = RuntimeError("fixture exporter stopped before compile")
    def stop_before_compile(identity):
        raise original

    def cleanup_failure(path):
        assert path == tmp_path / "export"
        raise OSError("fixture cleanup failed")

    def never_query_device(*args):
        pytest.fail("live CUDA device query forbidden in offline exporter")

    monkeypatch.setattr(sys, "path", list(sys.path))
    for name, module in {
        "_pinned_sparkinfer": types.SimpleNamespace(REVISION="fixture"),
        "b12x._lib.aot_target": types.SimpleNamespace(describe_target=offline_target),
        "b12x.integration.cuteafd": types.SimpleNamespace(
            exportable_compilation=contextlib.nullcontext, validate_exported_header=None),
        "package_fp8_moe_aot": types.SimpleNamespace(bridge_source=None, POINTERS=11),
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_initialized=lambda: False, get_device_properties=never_query_device)),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(ling, "compile_fp8_decode", stop_before_compile)
    monkeypatch.setattr(ling.shutil, "rmtree", cleanup_failure)
    identity = ling.LingDecodeIdentity("fp8", "spark" if compute[1] else "rtx", 1, 1280, "once0-v1")
    with pytest.raises(RuntimeError) as caught:
        ling.export_fp8_decode(identity, tmp_path / "export")
    assert caught.value is original
    assert any("fixture cleanup failed" in note for note in original.__notes__)


def test_b13_fitq_a8_and_ling_a16_validation_are_disjoint(tmp_path):
    """Exercise merged exporter options up to (never through) native setup."""
    import types

    path = ROOT / "python/tools/aot/export_b12x_exl3_aot.py"
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "export")
    called = []

    class BeforeNativeSetup(Exception):
        pass

    class StopAtNativeSetup:
        def __setitem__(self, key, value):
            assert (key, value) == ("B12X_COMPILE_DISK_CACHE", "0")
            raise BeforeNativeSetup

    namespace = {
        "Path": Path,
        "os": types.SimpleNamespace(environ=StopAtNativeSetup()),
        "_pinned_sparkinfer": types.SimpleNamespace(
            require_routed_mul1=lambda: called.append("mul1"),
            require_routed_fitq=lambda: called.append("fitq"),
            require_routed_fitq_ws_a8=lambda: called.append("fitq-a8")),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    export = namespace["export"]
    i = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 3, 384, "once0-v1")
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **i.exl3_options(), ling_identity=i)
    assert called == ["mul1"]
    called.clear()
    with pytest.raises(ValueError, match="Ling FIXED64 decode options"):
        export(tmp_path, **i.exl3_options(), ling_identity=i, activations="a8")
    assert called == []

    # Existing non-Ling A8 is still the FITQ WS packed-route path only;
    # retaining the default A16 must not newly require its A8 pin feature.
    fitq = dict(intermediate=2048, experts=256, capacity=2048, bits=(4, 6),
                routing="packed", route_block=16, warp_specialized=True, codebook="fitq")
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **fitq, activations="a8")
    assert called == ["fitq-a8", "fitq"]
    called.clear()
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **fitq)
    assert called == ["fitq"]
