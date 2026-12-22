"""CPU source/receipt controls; fixture bytes are not native binaries or fidelity data."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/tools/aot"))
import ling3_decode_package as ling


def test_worklist_class_world_role_and_legacy_isolation():
    work = ling.worklist()
    assert len(work) == 86
    assert len({i.artifact_directory for i in work}) == len(work)
    for i in work:
        assert i.activation_class in i.artifact_directory
        assert f"/tp{i.world}-w{i.width}-" in i.artifact_directory
        if i.format == "exl3-k45-mul1":
            assert i.exl3_options()["activation"] == ("silu" if i.once else "silu_post_clamp")
            assert i.native_words()[3] == int(not i.once)
            assert i.native_words()[6:] == ([0, 2752] if i.prefill else [1, 80])
            assert i.artifact_directory == f"{i.directory}/m{i.capacity}"
        else:
            assert i.fp8_options()["route"] == "decode"
            assert i.fp8_options()["max_rows"] == 64
            assert i.native_words()[0] >> 16 & 255 == (6 if i.once else 2)
            assert i.native_words()[8] == (0 if i.once else 0x41200000)
    for bad in [("fp8", "rtx", 3, 384, "once0-v1"),
                ("fp8", "spark", 3, 640, "once0-v1"),
                ("fp8", "spark", 3, 384, "silu_bf16_product"),
                ("fp8", "spark", 9, 128, "once0-v1"),
                ("fp8", "spark", 3, 384, "once0-v1", True),
                ("exl3-k45-mul1", "rtx", 2, 640, "once0-v1", True)]:
        with pytest.raises(ValueError):
            ling.LingDecodeIdentity(*bad)


def manifest(i):
    descriptor = dict(ling_class=i.identity(), sparkinfer_revision="1" * 40)
    if i.format == "fp8":
        return dict(descriptor, native_words=i.native_words(),
                    arithmetic_routes=[dict(end_rows=64, route_id=1)],
                    weight_read_grouping=dict(contract="exact_grouping",
                                              segments=[dict(end_rows=64, group_rows=64)]))
    wide = dict(route_block=64, warp_specialized=True, ws_dynamic_tiles=True) if i.prefill else {}
    return dict(descriptor, **wide, hidden=4096, intermediate=i.width, experts=512, top_k=8,
                capacity=i.capacity, decode_capacity=not i.prefill, bits=[4, 5], codebook="mul1", tile=list(i.tile),
                compute=i.compute, output_dtype="bf16", direct=False,
                activation=i.activation, swiglu_limit=i.limit, blocks_per_sm=1, sms=32,
                objects=[dict(label=f"v41_exl3_{part}", wrapper=f"wrapper_{part}",
                              parameters=["void *module", "void *weight", "int32_t active_m", "cudaStream_t stream"])
                         for part in ("core", "sum")])


def test_prefill_program_sits_beside_its_decode_program():
    decode = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 4, 384, "post10-v1")
    prefill = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 4, 384, "post10-v1", True)
    assert decode.directory == prefill.directory
    assert (decode.capacity, prefill.capacity) == (80, 2752)
    assert [ling.LingDecodeIdentity("exl3-k45-mul1", "spark", world, width, "once0-v1", True).tile[1]
            for world, width in ((4, 256), (4, 384), (2, 640))] == [256, 192, 128]
    for identity, other in ((decode, prefill), (prefill, decode)):
        ling.validate_export_descriptor(identity, manifest(identity))
        # One program's arithmetic or schedule never passes as the other's.
        for field in ("capacity", "decode_capacity", "tile", "ling_class"):
            with pytest.raises(ValueError):
                ling.validate_export_descriptor(identity, {**manifest(identity), field: manifest(other)[field]})
        for field in ("route_block", "warp_specialized", "ws_dynamic_tiles"):
            flipped = {**manifest(identity), field: manifest(other).get(field)}
            with pytest.raises(ValueError):
                ling.validate_export_descriptor(identity, flipped)
    for field, value in (("input_format", "e4m3_k32"), ("row_addresses", True)):
        with pytest.raises(ValueError):
            ling.validate_export_descriptor(prefill, {**manifest(prefill), field: value})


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
    write(tmp_path, manifest(ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 3, 384, "once0-v1", True)))
    assert "const uint32_t info[8] = {1,1,1,0,0,384,0,2752}" in (tmp_path / "v41_exl3_bridge.cc").read_text()


# Pinned identically in rust/crates/cuteafd-loader-ling3/src/families/ling3/kit/tests.rs.
GOLDEN_KIT_SHA256 = "0e0d8aac6af81f7403d76c80545e68b7baf2eb7b1c98a5d716fb7861c48b106c"


def test_kit_document_digest_matches_the_rust_reader_golden():
    entries = []
    for cls in reversed(ling.CLASSES):
        i = ling.LingDecodeIdentity("fp8", "rtx", 1, 1280, cls)
        files = {name: hashlib.sha256(name.encode()).hexdigest() for name in ling.bank_files(i)}
        entries.append(ling.kit_entry(i, files))
    kit = ling.kit_document("rtx", "1" * 40, "2" * 64, entries)
    assert [b["directory"] for b in kit["banks"]] == [
        "fp8-ling3/rtx/tp1-w1280-once0-v1", "fp8-ling3/rtx/tp1-w1280-post10-v1"]
    assert ling.kit_digest(kit) == GOLDEN_KIT_SHA256
    reordered = json.loads(json.dumps(dict(reversed(list(kit.items())))))
    reordered["banks"][0]["identity"] = dict(reversed(list(reordered["banks"][0]["identity"].items())))
    assert ling.kit_digest(reordered) == GOLDEN_KIT_SHA256
    rust = (ROOT / "rust/crates/cuteafd-loader-ling3/src/families/ling3/kit/tests.rs").read_text()
    assert f'const GOLDEN_KIT_SHA256: &str = "{GOLDEN_KIT_SHA256}";' in rust
    kit["banks"].reverse()
    assert ling.kit_digest(kit) != GOLDEN_KIT_SHA256
    for bad in [("spark?", "1" * 40, "2" * 64), ("rtx", "1" * 39, "2" * 64), ("rtx", "1" * 40, "2" * 63)]:
        with pytest.raises(ValueError):
            ling.kit_document(*bad, entries)
    with pytest.raises(ValueError):
        ling.kit_document("rtx", "1" * 40, "2" * 64, entries + entries[:1])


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
        "package_fp8_moe_aot": types.SimpleNamespace(
            bridge_source=None, program_decode_recipe=None, POINTERS=11),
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


def test_b13_fitq_a8_and_ling_a16_validation_are_disjoint(tmp_path, monkeypatch):
    """Exercise merged exporter options up to (never through) native setup."""
    import types

    path = ROOT / "python/tools/aot/export_b12x_exl3_aot.py"
    module = ast.parse(path.read_text()).body
    node = next(n for n in module if isinstance(n, ast.FunctionDef) and n.name == "export")
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    registry = next(n for n in module if isinstance(n, ast.ImportFrom) and n.module == "_fitq_aot")
    constants = [n for n in module if isinstance(n, ast.Assign)
                 and all(isinstance(t, ast.Name) and t.id.startswith(("FITQ_", "MUL1_")) for t in n.targets)]
    called = []

    class BeforeNativeSetup(Exception):
        pass

    class StopAtNativeSetup:
        def __setitem__(self, key, value):
            assert (key, value) == ("B12X_COMPILE_DISK_CACHE", "0")
            raise BeforeNativeSetup

    monkeypatch.setitem(
        sys.modules,
        "_sparkinfer_capabilities",
        types.SimpleNamespace(
            require_routed_mul1=lambda: called.append("mul1"),
            require_routed_mul1_k2p5=lambda: called.append("mul1-k2p5"),
            require_routed_fitq=lambda: called.append("fitq"),
            require_routed_fitq_ws_a8=lambda: called.append("fitq-a8"),
        ),
    )
    namespace = {
        "Path": Path,
        "os": types.SimpleNamespace(environ=StopAtNativeSetup()),
        "_pinned_sparkinfer": types.SimpleNamespace(),
    }
    exec(compile(ast.Module(body=[registry, *constants, node], type_ignores=[]), str(path), "exec"), namespace)
    export = namespace["export"]
    i = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 3, 384, "once0-v1")
    wide = ling.LingDecodeIdentity("exl3-k45-mul1", "spark", 3, 384, "once0-v1", True)
    for identity in (i, wide):
        with pytest.raises(BeforeNativeSetup):
            export(tmp_path, **identity.exl3_options(), ling_identity=identity)
        assert called == ["mul1"]
        called.clear()
    with pytest.raises(ValueError, match="Ling EXL3 options"):
        export(tmp_path, **wide.exl3_options(), ling_identity=i)
    with pytest.raises(ValueError, match="Ling EXL3 options"):
        export(tmp_path, **i.exl3_options(), ling_identity=i, activations="a8")
    assert called == []

    # Existing non-Ling A8 is still the FITQ WS packed-route path only;
    # retaining the default A16 must not newly require its A8 pin feature.
    fitq = dict(intermediate=2048, experts=256, capacity=2048, bits=(4, 1046),
                routing="packed", route_block=16, warp_specialized=True, codebook="fitq")
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **fitq, activations="a8")
    assert called == ["fitq-a8", "fitq"]
    called.clear()
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **fitq)
    assert called == ["fitq"]
    called.clear()

    # MUL1 int8 prefill (#898): packed, warp-specialized prefill capacities only.
    mul1 = dict(intermediate=2304, experts=384, capacity=1024, bits=(3, 4), routing="packed", route_block=64,
                codebook="mul1", activations="a8", warp_specialized=True)
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **mul1)
    assert called == ["mul1"]
    called.clear()
    for options in ({**mul1, "capacity": 128}, {**mul1, "compact_weights": True}, {**mul1, "routing": "direct"},
                    {**mul1, "codebook": "mcg"}, {**mul1, "warp_specialized": False}):
        with pytest.raises(ValueError, match="A8"):
            export(tmp_path, **options)
    called.clear()
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **{**mul1, "bits": (25, 3)})
    assert called == ["mul1", "mul1-k2p5"]
    called.clear()
    # K2.5's warp-specialized A16 is prefill over ordinary weights too.
    ws = {**mul1, "bits": (25, 3), "activations": "a16"}
    with pytest.raises(BeforeNativeSetup):
        export(tmp_path, **ws)
    for options in ({**ws, "capacity": 128}, {**ws, "compact_weights": True}):
        with pytest.raises(ValueError, match="prefill above 128 rows over ordinary weights only"):
            export(tmp_path, **options)


def test_exl3_mul1_a8_form_is_read_from_the_program(monkeypatch):
    """#898: the engine runs the row-leaving form only. A core that sums by itself is refused by the exporter."""
    import types

    path = ROOT / "python/tools/aot/export_b12x_exl3_aot.py"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                and n.name == "mul1_a8_form")
    namespace = {"re": re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    launch = types.SimpleNamespace(fitq_ws_a8_fused_reduce=False)
    buffers = types.SimpleNamespace(ws_a8_contract=None)
    layouts = {"fc2": {"dtype": "torch.float16"}}
    core = {"label": "v41_exl3_core", "parameters": ["cuteafd_Kernel_Module_t *module", "void *topk_weights_ptr",
                                                      "cuteafd_Tensor_fc2_t *fc2", "int32_t active_m"]}
    total = {"label": "v41_exl3_sum", "parameters": ["void *fc2_ptr", "void *output_ptr"]}
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", types.SimpleNamespace(MUL1_A8_FORM="fc2_rows"))
    form = namespace["mul1_a8_form"]
    assert form(launch, buffers, layouts, [core, total]) == "fc2_rows"
    summing = {**core, "parameters": [*core["parameters"], "void *output_ptr", "int32_t accum_shift"]}
    for arguments in ((launch, buffers, layouts, [summing, total]), (launch, buffers, layouts, [core]),
                      (types.SimpleNamespace(fitq_ws_a8_fused_reduce=True), buffers, layouts, [core, total]),
                      (launch, types.SimpleNamespace(ws_a8_contract=object()), layouts, [core, total]),
                      (launch, buffers, {"fc2": {"dtype": "torch.int32"}}, [core, total])):
        with pytest.raises(ValueError, match="not of the fc2_rows form"):
            form(*arguments)


def _script(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spark_kit_builds_every_bank_its_world_can_hold():
    """Spark kits cover every whole-block width of the world in both EXL3 (m80+m2752) and FP8 (m64)
    formats; RTX kits cover both TP1 (w1280) and TP2 (w640) across EXL3 and FP8."""
    kit = _script("scripts/build/package-ling3-spark.py", "_ling3_decode_kit")
    for world, widths in {1: [1280], 2: [640], 3: [384, 512], 4: [256, 384], 5: [256], 6: [128, 256], 8: [128, 256]}.items():
        banks = kit.spark_banks([world])
        expected = [
            (fmt, w, c, rows)
            for fmt in ling.FORMATS
            for w in widths
            for c in ling.CLASSES
            for rows in ((80, 2752) if fmt == "exl3-k45-mul1" else (64,))
        ]
        assert [(b.format, b.width, b.activation_class, b.capacity) for b in banks] == expected
        assert all((b.role, b.world) == ("spark", world) for b in banks)
    with pytest.raises(ValueError):
        kit.spark_banks([2, 9])
    rtx = kit.rtx_banks()
    expected_rtx = [
        (fmt, world, width, cls)
        for fmt in ling.FORMATS
        for world, width in ((1, 1280), (2, 640))
        for cls in ling.CLASSES
    ]
    assert [(b.format, b.world, b.width, b.activation_class) for b in rtx] == expected_rtx
    assert all(b.role == "rtx" for b in rtx)


def test_wip_build_scope_carries_the_spark_world_and_every_stage_keeps_the_kit(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts/lib"))
    import wip_aot_scopes
    card = dict(family="ling3", name="", config=None)
    scopes = lambda sparks: wip_aot_scopes.family_scopes([card], lambda _: dict(SPARK_COUNT=str(sparks), RTX_GPUS="1"))
    assert scopes(4)["CUTEAFD_WIP_LING3_SPARK_WORLDS"] == "4"
    assert "CUTEAFD_WIP_LING3_SPARK_WORLDS" not in scopes(0)
    assert scopes(4)["CUTEAFD_WIP_LING3_AOT"] == scopes(0)["CUTEAFD_WIP_LING3_AOT"] == "ON"
    worlds = lambda *counts: wip_aot_scopes.family_scopes(
        [dict(card, resolved_values=dict(SPARK_COUNT=str(count), RTX_GPUS="1")) for count in counts], None)
    for counts in ((2, 3, 4, 6), (6, 4, 3, 2), (0, 4, 2, 3, 4, 6)):
        assert worlds(*counts)["CUTEAFD_WIP_LING3_SPARK_WORLDS"] == "2,3,4,6"
    with pytest.raises(ValueError, match="invalid Ling Spark TP"):
        worlds(2, 9)
    for counts in ((4, 4), (0, 4), (4, 0)):
        assert worlds(*counts)["CUTEAFD_WIP_LING3_SPARK_WORLDS"] == "4"
    build = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert '[[ "$role" == expert ]] || ling3_spark_worlds=""' in build
    assert 'elif [[ "$role" == coordinator && "$ling3_aot" == ON ]]; then ling3_banks=(--rtx); fi' in build
    assert "native_items+=(ling3)" in build and "find ling3 -type f" in build
    assert build.index("package-ling3-spark.py") < build.index("package-qwen4moe-program-kit.py")
    store = (ROOT / "scripts/build/wip-native-store.sh").read_text()
    assert "dir ling3" in store and "file ling3/rtx/kit.json" in store
    assert 'cp -a "$build_output/ling3" "$incoming/workspace/.cuteafd-wip/ling3"' in (
        ROOT / "scripts/build/finalize-wip-slot.sh").read_text()
    wip = (ROOT / "wip.sh").read_text()
    assert "-e 'CUTEAFD_WIP_LING3_SPARK_WORLDS=$CUTEAFD_WIP_LING3_SPARK_WORLDS'" in wip
    assert "printf 'CUTEAFD_WIP_LING3_SPARK_WORLDS=%s" in wip
    # CMake, release-scope, and coordinator manifest seal require both ling3 (TP1) and ling32 (TP2).
    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    assert 'string(APPEND CUTEAFD_PROGRAM_GEOMETRY ",ling3,ling32")' in cmake
    release_scope = _script("scripts/build/release-scope.py", "_ling3_release_scope")
    matrix = tmp_path / "matrix.json"
    cfg_1x = tmp_path / "ling3-1x.config"
    cfg_2x = tmp_path / "ling3-2x.config"
    cfg_1x.write_text("MODEL_ID=wrldsuksgo2mars/Ling-3.2-flash-EXL3-K4\nRTX_GPUS=1\nSPARK_COUNT=4\n")
    cfg_2x.write_text("MODEL_ID=wrldsuksgo2mars/Ling-3.2-flash-EXL3-K4\nRTX_GPUS=2\nSPARK_COUNT=4\n")
    matrix.write_text(json.dumps({"entries": [
        {"name": "ling3-1x", "family": "ling3", "config": str(cfg_1x), "status": "current"},
        {"name": "ling3-2x", "family": "ling3", "config": str(cfg_2x), "status": "current"},
    ]}))
    reqs = {r["name"]: set(r["programs"]) for r in release_scope.requirements(ROOT, matrix, "all")}
    assert reqs["ling3-1x"] == {"ling3", "native_attention"}
    assert reqs["ling3-2x"] == {"ling3", "ling32", "native_attention"}
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"family": "ling3"}]}))
    with pytest.raises(ValueError, match="ling32"):
        wip_aot_scopes.check_programs("ling3", manifest)
    manifest.write_text(json.dumps({"programs": [{"family": "ling3"}, {"family": "ling32"}]}))
    with pytest.raises(ValueError, match="RTX kit"):
        wip_aot_scopes.check_programs("ling3", manifest)


def test_the_launch_family_table_names_ling():
    """The one table the launcher, the scope helper's --family choices and the slot seal read."""
    table = _script("scripts/lib/checkpoint-family.py", "_checkpoint_family")
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ling3/fixtures/config.json").read_text())
    assert table.describe(config) == ("ling3", "bailing_moe_v3_vl", 4, 71)
    assert table.routed_layers(config) == 68
    config["text_config"]["first_k_dense_replace"] = 72
    with pytest.raises(SystemExit):
        table.describe(config)


def test_spark_index_keeps_one_receipt_per_class_and_capacity():
    key = ("exl3-k45-mul1", "spark", 4, 384, "once0-v1")
    decode = ling.LingDecodeIdentity(*key)
    programs = [decode, ling.LingDecodeIdentity(*key, prefill=True)]
    entries = [ling.kit_entry(i, dict.fromkeys(ling.bank_files(i))) for i in programs]
    kit = ling.kit_document("spark", "1" * 40, "2" * 64, entries)
    assert len(kit["banks"]) == 2
    for entry in kit["banks"]:
        rows = entry["identity"]["capacity"]
        assert entry["key"] == entries[0]["key"]
        assert entry["directory"] == f"{decode.directory}/m{rows}"
        assert entry["native_words"][-2:] == [int(rows == 80), rows]
        assert entry["identity"]["policy"] == ("ling-fixed64-v1" if rows == 80 else "ling-prefill-v1")
    for invalid in (entries[1:], entries + entries[-1:]):
        with pytest.raises(ValueError):
            ling.kit_document("spark", "1" * 40, "2" * 64, invalid)
    with pytest.raises(ValueError):
        ling.LingDecodeIdentity(*key, 128)
    args = ling.worker_args(programs[-1], "1" * 40, "2" * 64)
    assert ling.parse_worker_args(args)[0] == programs[-1]
    args[args.index("--phase") + 1] = "unknown"
    with pytest.raises(ValueError):
        ling.parse_worker_args(args)
