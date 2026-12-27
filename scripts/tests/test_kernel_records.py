"""CPU-only kernel identity and change reporting regressions."""
import importlib.util
import json
from pathlib import Path
import struct

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("kernel_records", ROOT / "scripts/build/kernel-records.py")
records = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(records)


@pytest.mark.parametrize("changed", ["ir", "identity", "option", "pipeline", "signature"])
def test_backend_cache_keys_lowering_inputs_not_export_placement(tmp_path, changed):
    from types import SimpleNamespace
    class Option:
        pass
    option = SimpleNamespace(value="old")
    dsl = SimpleNamespace(compile_options=SimpleNamespace(options={Option: option}))
    def compile(dsl, module, sig="sig", function_name="kernel", func_type="executor",
                pipeline="pipeline", no_jit_engine=True, no_cache=True):
        pass
    cache = records.BackendCache(tmp_path, {"compiler": "old"})
    before = cache.key(dsl, compile, None, (), {}, "ir")
    kwargs, ir = {}, "ir"
    if changed == "ir":
        ir = "new ir"
    elif changed == "identity":
        cache.identity = {"compiler": "new"}
    elif changed == "option":
        option.value = "new"
    elif changed == "pipeline":
        kwargs["pipeline"] = "new"
    else:
        kwargs["sig"] = "new"
    assert before and before != cache.key(dsl, compile, None, (), kwargs, ir)
    assert cache.key(dsl, compile, None, (), {"no_cache": False}, ir) is None


def test_backend_identity_ignores_frontend_and_worker_provenance(tmp_path, compiler_inputs, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    try:
        before = records.backend_identity()
        for name in ("CUDA_VISIBLE_DEVICES", "CUTEAFD_EXPORT_JOBS", "CUTEAFD_EXPORT_SLOT_DIR",
                     "CUTEAFD_DEV_ARTIFACTS", "CUTEAFD_KACHE", "CUTEAFD_EXL3_ROUTE_BLOCKS"):
            monkeypatch.setenv(name, "changed")
        assert records.backend_identity() == before
        monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:changed")
        assert records.backend_identity() != before
    finally:
        sys.path.pop(0)


def test_change_report_classifies_and_flags_exact_groups(tmp_path):
    old = {"programs/glmf_mhc.o": {"group": "programs", "ir_sha256": "a", "object_sha256": "x",
        "source_reads_sha256": {"kernel.py": "old", "unchanged.py": "same"}, "resources": [{"kernels": {"k": {"registers": 32}}}],
        "scratch_bytes_at_capacity": {"64": {"workspace": 16}}},
        "exl3/old.o": {"group": "exl3/old"}}
    new = {"programs/glmf_mhc.o": {**old["programs/glmf_mhc.o"], "object_sha256": "y",
        "source_reads_sha256": {"kernel.py": "new", "unchanged.py": "same"}, "resources": [{"kernels": {"k": {"registers": 40}}}],
        "scratch_bytes_at_capacity": {"64": {"workspace": 32}}},
        "exl3/new.o": {"group": "exl3/new"}}
    report = records.change_report(old, new, ["programs"])
    assert len(report["changed"]) == len(report["added"]) == len(report["removed"]) == 1
    changed = report["changed"][0]
    assert changed["object_changed"] and not changed["ir_changed"]
    assert changed["triggering_sources"] == ["kernel.py"]
    assert changed["resource_deltas"]["[0].kernels.k.registers"]["delta"] == 8
    assert changed["scratch_deltas"]["64.workspace"]["delta"] == 16
    assert report["leaks"] == ["exl3/new.o", "exl3/old.o"]
    records.write_report(tmp_path, report)
    markdown = (tmp_path / "CHANGES.md").read_text()
    assert "UNEXPECTED CHANGES" in markdown
    assert "cumulative" in markdown and "Sources: kernel.py." in markdown
    assert "unchanged.py" not in markdown
    assert json.loads((tmp_path / "CHANGES.json").read_text()) == report


def test_source_reads_include_actual_frames_not_every_import(tmp_path):
    source = tmp_path / "kernel.py"
    source.write_text("SCALE = 3\ndef kernel():\n    return SCALE\n")
    unused = tmp_path / "unused.py"
    unused.write_text("UNUSED = True\n")
    spec = importlib.util.spec_from_file_location("read_test_kernel", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    import sys
    recorder.imported = set(sys.modules)
    previous = sys.getprofile()
    sys.setprofile(recorder._profile)
    try:
        assert module.kernel() == 3
    finally:
        sys.setprofile(previous)
    assert recorder.reads() == {"kernel.py": records.digest(source.read_bytes())}
    assert ("kernel.py", "kernel") in recorder.functions


def cuda_elf():
    names = b"\0.shstrtab\0.strtab\0.symtab\0.text.kernel\0.nv.info\0.nv.info.kernel\0.nv.shared.kernel\0"
    symbol_names = b"\0kernel\0"
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, 0, 0, 4, 0, 0)
    infos = struct.pack("<BBHII", 4, 47, 8, 1, 64)
    thread_info = struct.pack("<BBHIII", 4, 16, 12, 128, 1, 1)
    sections = [("", 0, b"", 0, 0), (".shstrtab", 3, names, 0, 0),
                (".strtab", 3, symbol_names, 0, 0), (".symtab", 2, symbols, 2, 0),
                (".text.kernel", 1, b"code", 0, 1), (".nv.info", 1, infos, 0, 0),
                (".nv.info.kernel", 1, thread_info, 0, 0), (".nv.shared.kernel", 8, bytes(1024), 0, 0)]
    blob = bytearray(64 + 64 * len(sections))
    blob[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", blob, 40, 64)
    struct.pack_into("<HHH", blob, 58, 64, len(sections), 1)
    for index, (name, kind, data, link, info) in enumerate(sections):
        struct.pack_into("<IIQQQQIIQQ", blob, 64 + index * 64,
                         names.index(name.encode() + b"\0") if name else 0, kind, 0, 0,
                         len(blob), len(data), link, info, 1, 0)
        if kind != 8:
            blob += data
    return bytes(blob)


def test_cuda_resources_match_elf_symbol_regcount_and_thread_attributes():
    assert records.elf_resources(cuda_elf()) == {
        "kernel": {"registers": 64, "static_smem_bytes": 1024, "max_threads": 128}}
    with pytest.raises(ValueError, match="ELF64"):
        records.elf_resources(b"not a cubin")


@pytest.mark.parametrize("field", ["abi_sha256", "plan", "planner_metadata"])
def test_metadata_only_changes_are_reported_and_checked(field):
    report = records.change_report({"k": {field: "old"}}, {"k": {field: "new"}}, [])
    assert len(report["changed"]) == 1
    assert report["leaks"] == ["k"]
    assert not report["changed"][0]["ir_changed"]


def test_construct_captures_recipe_and_scratch_callback_sources(tmp_path):
    source = tmp_path / "recipe.py"
    source.write_text("def construct():\n    return 5\n")
    spec = importlib.util.spec_from_file_location("record_recipe", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.start_monitoring()
    try:
        assert recorder.construct(module.construct) == 5
        assert "recipe.py" in recorder.reads()
    finally:
        recorder.stop_monitoring()


def test_local_package_policy_is_a_recorded_input(tmp_path):
    import sys
    import types
    package = types.ModuleType("package_policy")
    package_path = tmp_path / "package_policy.py"
    package_path.write_text("TILE = 64\n")
    package.__file__ = str(package_path)
    recipe = tmp_path / "recipe.py"
    recipe.write_text("def caller(package):\n    import sys\n    return sys._getframe()\n")
    spec = importlib.util.spec_from_file_location("local_recipe", recipe)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.imported = set(sys.modules)
    recorder._profile(module.caller(package), "call", None)
    assert "package_policy.py" in recorder.reads()


def test_package_tuning_and_arguments_change_job_global_identity():
    context = {key: None for key in (
        "exporter", "exporter_sha256", "args", "comparison_script_sha256", "export_sources_sha256",
        "sms", "capability", "toolchain", "environment", "build_kind")}
    context.update(exporter="package_exl3_aot.py", exporter_sha256="old", args=["--bits", "4"])
    before = records.stable_hash(records.job_global_inputs(context))
    assert before != records.stable_hash(records.job_global_inputs({**context, "exporter_sha256": "new"}))
    assert before != records.stable_hash(records.job_global_inputs({**context, "args": ["--bits", "3"]}))


def test_stage0_candidates_require_globals_and_all_recorded_reads(tmp_path):
    source = tmp_path / "package.py"
    source.write_text("TILE = 64\n")
    inputs = {"exporter": "a", "args": ["--bits", "4"]}
    previous = {"stage0_inputs": inputs, "source_reads_sha256": {"package.py": records.digest(source.read_bytes())}}
    assert records.job_candidates(tmp_path, previous, inputs) == []
    source.write_text("TILE = 128\n")
    assert records.job_candidates(tmp_path, previous, inputs) == ["package.py"]
    assert records.job_candidates(tmp_path, previous, {**inputs, "exporter": "b"}) == ["job-global-inputs"]
    assert records.job_candidates(tmp_path, previous, None) == ["job-global-inputs"]
    assert records.job_candidates(tmp_path, {"stage0_inputs": inputs}, inputs) == ["missing-recorded-reads"]


@pytest.mark.parametrize("cached", ["__pycache__/package.cpython-312.pyc", "package.pyc", "__pycache__/cached"])
def test_stage0_ignores_legacy_bytecode_reads_but_keeps_source_changes(tmp_path, cached):
    source = tmp_path / "package.py"
    source.write_text("TILE = 64\n")
    bytecode = tmp_path / cached
    bytecode.parent.mkdir(parents=True, exist_ok=True)
    bytecode.write_bytes(b"old cache")
    inputs = {"exporter": "a"}
    previous = {"stage0_inputs": inputs, "source_reads_sha256": {
        "package.py": records.digest(source.read_bytes()), cached: records.digest(bytecode.read_bytes())}}
    bytecode.write_bytes(b"new cache")
    assert records.job_candidates(tmp_path, previous, inputs) == []
    bytecode.unlink()
    assert records.job_candidates(tmp_path, previous, inputs) == []
    source.write_text("TILE = 128\n")
    assert records.job_candidates(tmp_path, previous, inputs) == ["package.py"]


def test_recorder_import_keeps_source_without_bytecode_reads(tmp_path, monkeypatch, fake_cutlass):
    import py_compile
    import sys
    source = tmp_path / "recorded_import.py"
    source.write_text("TILE = 64\n")
    bytecode = Path(py_compile.compile(str(source), doraise=True))
    recorder = records.Recorder(tmp_path, tmp_path / "output").install()
    try:
        spec = importlib.util.spec_from_file_location("recorded_import", source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "recorded_import", module)
        spec.loader.exec_module(module)
        assert module.TILE == 64
        assert recorder.reads() == {"recorded_import.py": records.digest(source.read_bytes())}
        assert records.source_name(bytecode, tmp_path) is None
        legacy = tmp_path / "recorded_import.pyc"
        legacy.write_bytes(bytecode.read_bytes())
        assert records.source_name(legacy, tmp_path) is None
    finally:
        stop_recorder(recorder)


@pytest.fixture
def compiler_inputs(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    compiler = SimpleNamespace(_runtime_toolchain_key=lambda: "toolchain",
                               _compile_environment_key=lambda: "environment")
    monkeypatch.setitem(sys.modules, "b12x._lib", SimpleNamespace(compiler=compiler))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:test-image")
    ptxas = tmp_path / "ptxas"
    ptxas.write_bytes(b"compiler")
    monkeypatch.setattr(records.shutil, "which", lambda _: str(ptxas))
    monkeypatch.setattr(records.subprocess, "check_output", lambda *args, **kwargs: "ptxas test")
    build = tmp_path / "scripts/build"
    build.mkdir(parents=True)
    (build / "kernel-input-rules.json").write_bytes((ROOT / "scripts/build/kernel-input-rules.json").read_bytes())
    for script in ("kernel-records.py", "compare-sm-exports.py", "export-placement-inputs.py"):
        (build / script).write_text("def report():\n    return 'old'\n")
    exporter = tmp_path / "python/tools/aot/export.py"
    exporter.parent.mkdir(parents=True)
    exporter.write_text("TILE = 64\n")
    payload = {"exporter": "export.py", "args": ["--geometry", "glmf"], "sms": 188}
    return payload, exporter


def test_orchestration_edits_keep_all_publication_jobs_reusable(tmp_path, compiler_inputs, monkeypatch):
    payload, exporter = compiler_inputs
    spec = importlib.util.spec_from_file_location(
        "identity_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    # Job enumeration is tested separately against installed metadata; replay
    # identity must not need retired checkpoints in this synthetic source tree.
    monkeypatch.setattr(publisher, "live_configs", lambda: [])
    jobs = publisher.export_jobs()
    for kind in ("all", "v4"):
        assert {"scripts/build/import-pmul-aot.py", "scripts/build/package-pmul-programs.py"} <= set(
            publisher.placement_sources()["compiled"][kind])
    for _, name, _ in jobs:
        (exporter.parent / name).write_bytes(exporter.read_bytes())
    previous = []
    for _, name, args in jobs:
        job = {**payload, "exporter": name, "args": args}
        previous.append((job, {"stage0_inputs": records.stage0_inputs(tmp_path, job, (12, 0)),
            "source_reads_sha256": {str(exporter.relative_to(tmp_path)): records.digest(exporter.read_bytes())}}))
    for script in ("kernel-records.py", "compare-sm-exports.py", "export-placement-inputs.py",
                   "build-wip-artifacts.sh", "wip-native-store.sh", "import-pmul-aot.py", "package-pmul-programs.py"):
        (tmp_path / "scripts/build" / script).write_text("def report():\n    return 'new rsync/reporting'\n")
        for job, prior in previous:
            assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, job, (12, 0))) == []
    for job, prior in previous:
        changed = {**job, "args": [*job["args"], "--changed-exporter-arg"]}
        assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, changed, (12, 0))) == ["job-global-inputs"]


def test_orchestration_paths_do_not_key_replay_but_executed_helpers_do(tmp_path, compiler_inputs, monkeypatch):
    payload, exporter = compiler_inputs
    helper = tmp_path / "scripts/build/build-wip-artifacts.sh"
    helper.write_text("old assembly")
    inputs = records.stage0_inputs(tmp_path, payload, (12, 0))
    prior = {"stage0_inputs": inputs, "source_reads_sha256": {
        str(exporter.relative_to(tmp_path)): records.digest(exporter.read_bytes())}}
    for name in (*records.PROVENANCE_ENVIRONMENT_NAMES, "CUTEAFD_DEV_ARTIFACTS", "CUTEAFD_KACHE",
                 "CUTEAFD_KACHE_MODE", "CUTEAFD_KACHE_CACHE_DIR", "CUTEAFD_KACHE_SHIM_DIR"):
        monkeypatch.setenv(name, "/changed/" + name)
    helper.write_text("new assembly")
    assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, payload, (12, 0))) == []
    prior["source_reads_sha256"][str(helper.relative_to(tmp_path))] = records.digest(b"old assembly")
    assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, payload, (12, 0))) == [
        "scripts/build/build-wip-artifacts.sh"]


@pytest.mark.parametrize("changed", ["exporter", "args", "global", "helper", "environment", "toolchain"])
def test_compile_inputs_still_invalidate_stage0(tmp_path, monkeypatch, compiler_inputs, changed):
    payload, exporter = compiler_inputs
    inputs = records.stage0_inputs(tmp_path, payload, (12, 0))
    prior = {"stage0_inputs": inputs, "source_reads_sha256": {
        str(exporter.relative_to(tmp_path)): records.digest(exporter.read_bytes())}}
    assert records.job_candidates(tmp_path, prior, inputs) == []
    if changed == "exporter":
        exporter.write_text("TILE = 128\n")
    elif changed == "args":
        payload = {**payload, "args": ["--geometry", "glm"]}
    elif changed == "global":
        (tmp_path / "scripts/build/mxfp4-layouts.json").write_text('{"tile": 128}')
    elif changed == "helper":
        lib = tmp_path / "python/tools/lib"
        lib.mkdir(parents=True, exist_ok=True)
        (lib / "_pinned_sparkinfer.py").write_text("PIN = 'changed'\n")
    elif changed == "environment":
        monkeypatch.setenv("CUTEAFD_EXL3_ROUTE_BLOCKS", "changed")
    else:
        monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:new-toolchain")
    assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, payload, (12, 0))) == ["job-global-inputs"]


def test_unrelated_scripts_docker_and_placement_jobs_do_not_invalidate_stage0(tmp_path, compiler_inputs):
    payload, exporter = compiler_inputs
    inputs = records.stage0_inputs(tmp_path, payload, (12, 0))
    prior = {"stage0_inputs": inputs, "source_reads_sha256": {
        str(exporter.relative_to(tmp_path)): records.digest(exporter.read_bytes())}}
    # Adding/editing placement-jobs.json, unrelated build scripts, docker files,
    # or non-codegen python/tools/lib files must never bust Stage-0 replay.
    for rel, content in (
        ("scripts/build/placement-jobs.json", '{"all": [["new_expert", "package_fp8_moe_aot.py", []]]}\n'),
        ("scripts/build/placement-sources.json", '{"schema": 1}\n'),
        ("scripts/build/stage-release-source.sh", "echo edited\n"),
        ("docker/Dockerfile.release", "FROM scratch\n"),
        ("python/tools/lib/deepseek_v4_benchmark.py", "BENCH = 2\n"),
        ("python/tools/lib/_export_cache.py", "SCHEMA = 99\n"),
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        assert records.job_candidates(tmp_path, prior, records.stage0_inputs(tmp_path, payload, (12, 0))) == []


@pytest.fixture
def fake_cutlass(monkeypatch):
    import sys
    import types
    class JitCompiledFunction:
        def export_to_c(self, file_path, file_name, function_prefix=""):
            (Path(file_path) / (file_name + ".o")).write_bytes(cuda_elf())
    class BaseDSL:
        def generate_original_ir(*args, **kwargs):
            return ("same IR",)
        def compile_and_cache(*args, **kwargs):
            return JitCompiledFunction()
    for name in ("cutlass", "cutlass.base_dsl", "cutlass.base_dsl.dsl", "cutlass.base_dsl.jit_executor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["cutlass.base_dsl.dsl"].BaseDSL = BaseDSL
    sys.modules["cutlass.base_dsl.jit_executor"].JitCompiledFunction = JitCompiledFunction
    return BaseDSL


def load_recipe(path, text):
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stop_recorder(recorder):
    recorder.stop_monitoring()
    recorder.active = False
    for cls, method, original in reversed(recorder.restores):
        setattr(cls, method, original)


@pytest.mark.parametrize("binding", ["local", "global", "cell"])
def test_each_program_rescans_recipe_tuning_modules(tmp_path, monkeypatch, fake_cutlass, binding):
    import sys
    import types
    bodies = {
        "local": "def recipe(policy, compile):\n    return compile(None)\n",
        "global": "def recipe(unused, compile):\n    return compile(policy)\n",
        "cell": "def recipe(value, compile):\n    policy = value\n    def closure():\n        return policy\n    return compile(None)\n",
    }
    recipe_module = load_recipe(tmp_path / "recipe.py", bodies[binding])
    policies = []
    for name in ("tuning_a", "tuning_b"):
        path = tmp_path / (name + ".py")
        path.write_text("TILE = 64\n")
        policy = types.ModuleType(name)
        policy.__file__ = str(path)
        monkeypatch.setitem(sys.modules, name, policy)
        policies.append(policy)
    del policy
    recorder = records.Recorder(tmp_path, tmp_path / "output").install()
    try:
        recipe_module.policy = policies[0]
        recipe_module.recipe(policies[0], fake_cutlass.generate_original_ir)
        first = next(iter(recorder.modules.values()))["source_reads_sha256"]
        assert "tuning_a.py" in first and "tuning_b.py" not in first
        recipe_module.policy = policies[1]
        recipe_module.recipe(policies[1], fake_cutlass.generate_original_ir)
        second = next(iter(recorder.modules.values()))["source_reads_sha256"]
        assert "tuning_b.py" in second
        assert "tuning_a.py" in second  # Program records are conservative cumulative observations.
        assert {"tuning_a.py", "tuning_b.py"} <= recorder.reads().keys()
    finally:
        stop_recorder(recorder)


def test_monitoring_restart_observes_same_code_in_later_recorder(tmp_path):
    module = load_recipe(tmp_path / "recipe.py", "def recipe():\n    return 5\n")
    for _ in range(2):
        recorder = records.Recorder(tmp_path, tmp_path / "output")
        recorder.start_monitoring()
        try:
            assert recorder.monitoring_id in (3, 4)
            assert module.recipe() == 5
            assert "recipe.py" in recorder.reads()
        finally:
            recorder.stop_monitoring()


def test_monitoring_disables_repeated_code_entry_and_releases_tool(tmp_path):
    source = tmp_path / "recipe.py"
    source.write_text("def recipe():\n    return 5\n")
    spec = importlib.util.spec_from_file_location("one_shot_recipe", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.start_monitoring()
    tool_id = recorder.monitoring_id
    try:
        assert module.recipe() == 5
        recorder.frames.clear()
        assert module.recipe() == 5
        assert "recipe.py" not in recorder.frames
    finally:
        recorder.stop_monitoring()
    import sys
    assert sys.monitoring.get_tool(tool_id) is None


def isolate_export_cache(root, monkeypatch, source=ROOT / "python/tools/lib/_export_cache.py"):
    """Serve _export_cache from root/python/tools/lib (None: absent) to the next import only."""
    import sys
    lib = root / "python/tools/lib"
    lib.mkdir(parents=True, exist_ok=True)
    if source is not None:
        (lib / "_export_cache.py").write_bytes(Path(source).read_bytes())
    # Restored after the test; the setitem leaves a module imported here nowhere else.
    monkeypatch.setitem(sys.modules, "_export_cache", None)
    monkeypatch.delitem(sys.modules, "_export_cache")


@pytest.fixture
def fake_worker(tmp_path, monkeypatch, fake_cutlass):
    import importlib.metadata
    import sys
    import types
    build = tmp_path / "scripts/build"
    build.mkdir(parents=True)
    for name in ("compare-sm-exports.py", "kernel-records.py"):
        (build / name).write_bytes((ROOT / "scripts/build" / name).read_bytes())
    monkeypatch.setenv("CUTEAFD_SOURCE_ROOT", str(ROOT))
    spec = importlib.util.spec_from_file_location("installed_worker", build / "compare-sm-exports.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    spec = importlib.util.spec_from_file_location("installed_records", build / "kernel-records.py")
    worker_records = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_records)
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    # worker() imports _export_cache from ROOT/python/tools/lib and fails closed without it
    # (#803). Install it under this ROOT, so a module leaked into the job's reads shows up.
    isolate_export_cache(tmp_path, monkeypatch)
    for name in ("b12x", "b12x._lib", "b12x._lib.compile_pool", "b12x._lib.compiler",
                 "b12x.integration", "b12x.integration.cuteafd", "_pinned_sparkinfer", "torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["b12x._lib.compile_pool"]._initialize_worker = lambda *args: None
    sys.modules["b12x._lib.compiler"].b12x_package_fingerprint = lambda: None
    class AotProgram:
        def export_to_c(*args, **kwargs):
            pass
    sys.modules["b12x.integration.cuteafd"].AotProgram = AotProgram
    sys.modules["_pinned_sparkinfer"].REVISION = "pin"
    sys.modules["_pinned_sparkinfer"].LOCK_DATA = {"source_tree_sha256": "tree"}
    sys.modules["torch"].cuda = types.SimpleNamespace(
        get_device_properties=lambda ordinal: types.SimpleNamespace(multi_processor_count=188),
        is_initialized=lambda: False)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fake")
    monkeypatch.setattr(worker_records, "stage0_inputs", lambda *args: {"fake": True})
    monkeypatch.setattr(worker_records, "install_backend_cache", lambda *args: None)
    monkeypatch.setattr(worker, "load_file", lambda name, path:
                        worker_records if name == "placement_kernel_records" else types.SimpleNamespace(
                            cuda_images=lambda blob: [(0, blob)]))
    exporter = tmp_path / "python/tools/aot/x.py"
    exporter.parent.mkdir(parents=True)
    exporter.write_text("# Fake backend; real worker and recorder install.\n")
    recipe = load_recipe(tmp_path / "recipe.py", "def recipe(compile, output):\n    ir = compile.generate_original_ir(None)[0]\n    result = compile.compile_and_cache(None, ir)\n    result.export_to_c(output, 'kernel')\n")
    after = load_recipe(tmp_path / "after.py", "def validate():\n    return 7\n")
    def run_path(*args, **kwargs):
        assert worker.PROGRAM_RECORDER.monitoring_id in (3, 4)
        recipe.recipe(fake_cutlass, worker.PROGRAM_RECORDER.output)
        assert after.validate() == 7
    monkeypatch.setattr(worker.runpy, "run_path", run_path)
    def run(payload):
        try:
            worker.worker(payload)
        finally:
            if worker.PROGRAM_RECORDER is not None:
                stop_recorder(worker.PROGRAM_RECORDER)
                worker.PROGRAM_RECORDER = None
    return run


def test_job_reads_include_helpers_after_last_program(tmp_path, fake_worker):
    output = tmp_path / "output"
    output.mkdir()
    fake_worker({"sms": 188, "exporter": "x.py", "args": [],
                 "output": str(output), "program_records": True})
    summary = json.loads((output / "comparison-context.json").read_text())
    assert {"recipe.py", "after.py", "scripts/build/compare-sm-exports.py",
            "scripts/build/kernel-records.py"} <= summary["source_reads_sha256"].keys()
    for script, policy in (("compare-sm-exports.py", 'os.environ["CUTEAFD_EXPORT_NARROW_AOT"] = "1"'),
                           ("kernel-records.py", '"ir_kind": "original_mlir"')):
        path = tmp_path / "scripts/build" / script
        original = path.read_text()
        assert policy in original
        path.write_text(original.replace(policy, policy[:-1] + '-changed"', 1))
        assert records.job_candidates(tmp_path, summary, summary["stage0_inputs"]) == [f"scripts/build/{script}"]
        path.write_text(original)


def test_other_exporters_are_provenance_not_recorded_job_reads(tmp_path, fake_worker):
    """#2885: hashing every python/tools/aot/*.py under the recorder made each job
    depend on every exporter, so one exporter edit reran all 26 placement jobs."""
    output = tmp_path / "output"
    output.mkdir()
    other = tmp_path / "python/tools/aot/export_unrelated_aot.py"
    other.write_text("TILE = 64\n")
    fake_worker({"sms": 188, "exporter": "x.py", "args": [], "output": str(output), "program_records": True})
    summary = json.loads((output / "comparison-context.json").read_text())
    assert "python/tools/aot/export_unrelated_aot.py" in summary["export_sources_sha256"]  # still provenance
    assert "python/tools/aot/export_unrelated_aot.py" not in summary["source_reads_sha256"]
    records_by_object = json.loads((output / "program-records.json").read_text())
    assert all("python/tools/aot/export_unrelated_aot.py" not in record["source_reads_sha256"]
               for record in records_by_object.values())
    other.write_text("TILE = 128\n")
    assert records.job_candidates(tmp_path, summary, summary["stage0_inputs"]) == []
    (tmp_path / "recipe.py").write_text((tmp_path / "recipe.py").read_text() + "\n# changed recipe\n")
    assert records.job_candidates(tmp_path, summary, summary["stage0_inputs"]) == ["recipe.py"]


def test_standalone_guard_is_not_a_recorded_job_read(tmp_path, fake_worker):
    """#803 review #2915: worker() must hold no _export_cache module in its frame, or
    kernel_records records python/tools/lib/_export_cache.py as a read of every job."""
    output = tmp_path / "output"
    output.mkdir()
    fake_worker({"sms": 188, "exporter": "x.py", "args": [], "output": str(output), "program_records": True})
    assert (tmp_path / "python/tools/lib/_export_cache.py").is_file()
    summary = json.loads((output / "comparison-context.json").read_text())
    assert "python/tools/lib/_export_cache.py" not in summary["source_reads_sha256"]
    records_by_object = json.loads((output / "program-records.json").read_text())
    assert records_by_object
    assert all("python/tools/lib/_export_cache.py" not in record["source_reads_sha256"]
               for record in records_by_object.values())


@pytest.fixture
def standalone_guard(tmp_path, monkeypatch):
    """compare-sm-exports.py's guard, importing _export_cache from tmp_path/python/tools/lib."""
    import sys
    monkeypatch.setenv("CUTEAFD_SOURCE_ROOT", str(ROOT))
    monkeypatch.delenv("CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS", raising=False)
    spec = importlib.util.spec_from_file_location("guard_compare", ROOT / "scripts/build/compare-sm-exports.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    # Only tmp_path's lib may serve _export_cache (earlier tests can leave the repo's on sys.path).
    monkeypatch.setattr(sys, "path", [str(tmp_path / "python/tools/lib"),
                                      *(entry for entry in sys.path if not (Path(entry or ".") / "_export_cache.py").exists())])
    return compare.standalone_program_cache_guard


CURRENT = {"sms": 188, "exporter": "x.py", "args": []}
BASELINE = {**CURRENT, "baseline_source": True}
RECORDED_BASELINE = {**BASELINE, "program_records": True}


def test_standalone_guard_fails_closed_without_export_cache(tmp_path, monkeypatch, standalone_guard):
    """A current-checkout or recorded worker refuses to run without _export_cache; only a
    --baseline-source checkout that predates it runs unguarded."""
    import contextlib
    isolate_export_cache(tmp_path, monkeypatch, source=None)
    for payload in (CURRENT, RECORDED_BASELINE):
        with pytest.raises(ImportError):
            standalone_guard(payload)
    assert isinstance(standalone_guard(BASELINE), contextlib.nullcontext)


def test_standalone_guard_accepts_pre_803_baseline_only(tmp_path, monkeypatch, standalone_guard):
    """A pre-#803 _export_cache.py (no standalone_program_cache_disabled) is accepted for an
    unrecorded --baseline-source worker with no active export-cache recorder, else refused."""
    import contextlib
    import sys
    old = tmp_path / "old_export_cache.py"
    old.write_text("class _Recorder:\n    active = True\n\nACTIVE = None\n")
    isolate_export_cache(tmp_path, monkeypatch, source=old)
    for payload in (CURRENT, RECORDED_BASELINE):
        with pytest.raises(RuntimeError, match="standalone_program_cache_disabled"):
            standalone_guard(payload)
    assert isinstance(standalone_guard(BASELINE), contextlib.nullcontext)
    module = sys.modules["_export_cache"]
    monkeypatch.setattr(module, "ACTIVE", module._Recorder())
    with pytest.raises(RuntimeError, match="standalone_program_cache_disabled"):
        standalone_guard(BASELINE)


def test_standalone_guard_uses_current_export_cache(tmp_path, monkeypatch, standalone_guard):
    """With the guard present every worker, baseline or not, disables standalone ProgramCache."""
    import os
    import sys
    isolate_export_cache(tmp_path, monkeypatch)
    for payload in (CURRENT, BASELINE, RECORDED_BASELINE):
        guard = standalone_guard(payload)
        assert type(guard).__name__ == "standalone_program_cache_disabled"
        with guard:
            assert os.environ["CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS"] == "1"
            assert sys.modules["_export_cache"].standalone_program_cache(tmp_path / "out") is None
        assert "CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS" not in os.environ


@pytest.mark.parametrize("changed", ["args", "environment"])
def test_changed_identity_runs_traced_with_unchanged_reads_and_ir(tmp_path, monkeypatch, changed, fake_worker):
    spec = importlib.util.spec_from_file_location("traced_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    source = tmp_path / "recipe.py"
    previous = tmp_path / "previous"
    directory = previous / ".workers/programs"
    directory.mkdir(parents=True)
    inputs = {"args": ["old"], "environment": {"MODE": "old"}}
    seed = tmp_path / "seed"
    seed.mkdir()
    fake_worker({"sms": 188, "exporter": "x.py", "args": [],
                 "output": str(seed), "program_records": True})
    before = json.loads((seed / "program-records.json").read_text())["kernel.o"]
    context = {"stage0_inputs": inputs, "source_reads_sha256": {
        "recipe.py": records.digest(source.read_bytes())}}
    (directory / "comparison-context.json").write_text(json.dumps(context))
    (directory / "program-records.json").write_text(json.dumps({"kernel.o": before}))
    files = {str(path.relative_to(previous)): records.digest(path.read_bytes()) for path in directory.iterdir()}
    (previous / "INPUTS.json").write_text(json.dumps({"files": files}))
    current = {**inputs, changed: ["new"] if changed == "args" else {"MODE": "new"}}
    monkeypatch.setattr(publisher.kernel_records, "stage0_inputs", lambda *args: current)
    monkeypatch.setattr(publisher, "ROOT", tmp_path)
    monkeypatch.setattr(publisher, "check_job_sm170", lambda *args, **kwargs: {})
    observed = []
    def compile_worker(command, **kwargs):
        request = Path(command[-1])
        payload = {**json.loads(request.read_bytes()), "output": str(request.parent)}
        assert payload["program_records"] is True
        assert "prior_source_records" not in payload
        output = Path(payload["output"])
        fake_worker(payload)
        worker_context = json.loads((output / "comparison-context.json").read_text())
        after = json.loads((output / "program-records.json").read_text())["kernel.o"]
        assert after["ir_sha256"] == before["ir_sha256"]
        observed.append("recipe.py" in worker_context["source_reads_sha256"])
    monkeypatch.setattr(publisher.WorkerRuns, "run", lambda self, command, **kwargs: compile_worker(command, **kwargs))
    summary = publisher.compile_job(("programs", "x.py", current["args"]),
                                    tmp_path / "staging", previous, {}, 1)
    assert observed == [True]
    assert summary["execution_stats"]["stage0_skipped"] is False


def test_job_replay_checksums_and_verify_skips_reject_ir_drift(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("replay_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    previous = tmp_path / "previous"
    directory = previous / ".workers/programs"
    directory.mkdir(parents=True)
    context = {"stage0_inputs": {"global": "same"}, "source_reads_sha256": {"kernel.py": "unused"}}
    (directory / "comparison-context.json").write_text(json.dumps(context))
    (directory / "program-records.json").write_text(json.dumps({"kernel.o": {"ir_sha256": "old"}}))
    files = {str(path.relative_to(previous)): records.digest(path.read_bytes()) for path in directory.iterdir()}
    (previous / "INPUTS.json").write_text(json.dumps({"files": files}))
    assert publisher.verified_job_files(previous, "programs")[0] == directory
    monkeypatch.setattr(publisher.kernel_records, "stage0_inputs", lambda *args: context["stage0_inputs"])
    monkeypatch.setattr(publisher.kernel_records, "job_candidates", lambda *args: [])
    def compile_worker(command, **kwargs):
        output = Path(command[-1]).parent
        (output / "program-records.json").write_text(json.dumps({"kernel.o": {"ir_sha256": "changed"}}))
    monkeypatch.setattr(publisher.WorkerRuns, "run", lambda self, command, **kwargs: compile_worker(command, **kwargs))
    with pytest.raises(ValueError, match="--verify-skips changed IR"):
        publisher.compile_job(("programs", "x.py", []), tmp_path / "staging", previous, {}, 1, verify_skips=True)
    (directory / "program-records.json").write_text("{}")
    with pytest.raises(ValueError, match="corrupt replay"):
        publisher.verified_job_files(previous, "programs")


@pytest.mark.parametrize("supplied", ["CUTEAFD_PMUL_AOT_ROOT", "CUTEAFD_PMUL_SPARK_PROGRAMS"])
def test_pmul_requires_complete_selection_before_opening_packets(monkeypatch, supplied):
    publisher = _publisher("pmul_selection")
    for key in ("CUTEAFD_PMUL_AOT_ROOT", "CUTEAFD_PMUL_SPARK_PROGRAMS"):
        monkeypatch.delenv(key, raising=False)
    assert publisher.pmul_inputs() == {}
    monkeypatch.setenv(supplied, "does-not-exist")
    with pytest.raises(ValueError, match="requires both"):
        publisher.pmul_inputs()


def test_export_policy_environment_changes_invalidate_identity(monkeypatch):
    monkeypatch.delenv("CUTEAFD_BUILD_KIND", raising=False)
    monkeypatch.delenv("CUTEAFD_EXL3_ROUTE_BLOCKS", raising=False)
    before = records.export_environment()
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", "release")
    assert records.export_environment() != before
    monkeypatch.delenv("CUTEAFD_BUILD_KIND")
    monkeypatch.setenv("CUTEAFD_EXL3_ROUTE_BLOCKS", "glmf=16")
    assert records.export_environment() != before


def test_export_environment_covers_every_source_read(monkeypatch, tmp_path):
    import ast
    # _export_cache.py is cache tooling like kernel-records.py: it reads only its
    # own control variables and replays recorded names, never export semantics.
    paths = [*sorted((ROOT / "python/tools/aot").glob("*.py")),
             *sorted(path for path in (ROOT / "python/tools/lib").glob("*.py") if path.name != "_export_cache.py"),
             ROOT / "scripts/build/compare-sm-exports.py",
             ROOT / "scripts/build/export-placement-inputs.py"]
    names = set()
    assembly = set()
    admission = set()
    for path in paths:
        tree = ast.parse(path.read_text())
        # The final publisher independently fingerprints the supplied bundles by
        # file contents. Those paths do not enter the generic CUDA compiler.
        assembly_nodes = {child for f in tree.body if isinstance(f, ast.FunctionDef)
                          and path.name == "export-placement-inputs.py"
                          and f.name in {"pmul_inputs", "verified_pmul"} for child in ast.walk(f)}
        # The host grant receipt is parent-only, removed from compiler children.
        admission_nodes = {child for f in tree.body if isinstance(f, ast.FunctionDef)
                           and path.name == "export-placement-inputs.py"
                           and f.name == "admitted_placement_workers" for child in ast.walk(f)}
        for node in ast.walk(tree):
            reads = assembly if node in assembly_nodes else admission if node in admission_nodes else names
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = ast.unparse(node.func.value)
                if ((owner == "os.environ" and node.func.attr in ("get", "setdefault"))
                        or (owner == "os" and node.func.attr == "getenv")
                        or (owner == "env" and node.func.attr == "get")):
                    assert node.args and isinstance(node.args[0], ast.Constant), (path, node.lineno)
                    reads.add(node.args[0].value)
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                if ast.unparse(node.value) in ("os.environ", "env"):
                    if isinstance(node.slice, ast.Constant):
                        reads.add(node.slice.value)
                    else:
                        # The comparison context uses this fixed two-name loop.
                        assert (path.name == "compare-sm-exports.py"
                                and ast.unparse(node.slice) == "key"), (path, node.lineno)
    assert assembly == {"CUTEAFD_PMUL_AOT_ROOT", "CUTEAFD_PMUL_SPARK_PROGRAMS"}
    assert admission == {"PEERSWARM_PLACEMENT_ADMISSION", "CUDA_VISIBLE_DEVICES", "CUTEAFD_PLACEMENT_PROGRAM_WORKERS"}
    spec = importlib.util.spec_from_file_location("assembly_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    inputs = {"worker_union": tmp_path / "worker.json"}
    for target in ("sm120", "sm121"):
        (tmp_path / target).mkdir()
        inputs[target] = tmp_path / target / "manifest.json"
    for name, file in inputs.items():
        file.write_text(name)
    monkeypatch.setenv("CUTEAFD_PMUL_AOT_ROOT", str(tmp_path))
    monkeypatch.setenv("CUTEAFD_PMUL_SPARK_PROGRAMS", str(inputs["worker_union"]))
    expected = {name: records.digest(file.read_bytes()) for name, file in inputs.items()}
    assert publisher.pmul_inputs() == expected
    for name, file in inputs.items():
        file.write_text(name + " changed")
        expected[name] = records.digest(file.read_bytes())
        assert publisher.pmul_inputs() == expected
    assert names <= records.EXPORT_ENVIRONMENT_NAMES
    assert names <= records.export_environment().keys()
    for name in names - records.PROVENANCE_ENVIRONMENT_NAMES - {"CUTEAFD_SOURCE_ROOT", "CUTEAFD_SPARKINFER_SOURCE_DIR",
                          "CUTEAFD_SPARKINFER_LOCK_FILE", "TRITON_CACHE_DIR",
                          "CUDA_VISIBLE_DEVICES", "B12X_COMPILE_DISK_CACHE",
                          "B12X_COMPILE_MEMORY_CACHE", "CUTEAFD_EXPORT_NARROW_AOT",
                          "CUTEAFD_EXPORT_HC_LAGGED", "TRITON_DISABLE_LINE_INFO", "CUTEAFD_EXPORT_CACHE"}:
        before = records.export_environment()
        with monkeypatch.context() as patch:
            patch.setenv(name, "environment-coverage-sentinel")
            assert records.export_environment() != before, name


@pytest.mark.parametrize("filename", ["comparison-plans.json", "program-records.json", "manifest.json"])
def test_verify_skips_rejects_same_ir_metadata_drift(tmp_path, filename):
    spec = importlib.util.spec_from_file_location("metadata_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    previous, current = tmp_path / "previous", tmp_path / "current"
    previous.mkdir()
    current.mkdir()
    metadata = {"ir_sha256": "same", "scratch_bytes": 64, "abi": ["ptr", "i32"],
                "geometry": {"rows": 80}, "params": {"tile": 128}}
    def document(record):
        return {"kernel.o": record} if filename == "program-records.json" else record
    (previous / filename).write_text(json.dumps(document(metadata)))
    (current / filename).write_text(json.dumps(document(metadata)))
    publisher.verify_job_metadata(previous, current, {}, "test")
    (current / filename).write_text(json.dumps(document({**metadata, "scratch_bytes": 128})))
    with pytest.raises(ValueError, match="placement metadata"):
        publisher.verify_job_metadata(previous, current, {}, "test")


def test_sm170_mismatch_is_reported_as_hard_failure(tmp_path):
    report = records.change_report({}, {"programs/kernel.o": {
        "object_sha256": "188", "sm170_object_sha256": "170"}})
    assert report["sm170_mismatches"] == ["programs/kernel.o"]
    records.write_report(tmp_path, report)
    assert "HARD FAILURE" in (tmp_path / "CHANGES.md").read_text()


def test_sm170_recompiles_only_changed_routed_objects(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("sm170_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    job = ("fp8/test", "package_fp8_moe_aot.py", [])
    previous, staging = tmp_path / "previous", tmp_path / "staging"
    directory = staging / job[0]
    directory.mkdir(parents=True)
    programs = {"same.o": {"object_sha256": "same"}, "changed.o": {"object_sha256": "new"}}
    (directory / "program-records.json").write_text(json.dumps(programs))
    previous.mkdir()
    prior = {job[0] + "/" + name: {**record, "object_sha256": "old" if name == "changed.o"
                                   else record["object_sha256"]} for name, record in programs.items()}
    (previous / "INPUTS.json").write_text(json.dumps({"program_records": prior}))
    def publication(path, jobs):
        assert path == staging, "previous records must come from INPUTS, not historical worker schemas"
        return {job[0] + "/" + name: record for name, record in programs.items()}
    monkeypatch.setattr(publisher, "publication_records", publication)
    calls = []
    def worker(command, **kwargs):
        request = Path(command[-1])
        payload = {**json.loads(request.read_bytes()), "output": str(request.parent)}
        calls.append(payload)
        (Path(payload["output"]) / "program-records.json").write_text(json.dumps({"changed.o": {"object_sha256": "new"}}))
    monkeypatch.setattr(publisher.WorkerRuns, "run", lambda self, command, **kwargs: worker(command, **kwargs))
    result = publisher.check_job_sm170(job, staging, previous, 1, {})
    assert result["sm170_programs"] == 1
    assert calls[0]["sms"] == 170 and calls[0]["selected_objects"] == ["changed"]
    output = json.loads((directory / "program-records.json").read_text())
    assert output["changed.o"]["sm170_object_sha256"] == "new"
    assert "sm170_object_sha256" not in output["same.o"]


def test_verify_metadata_normalizes_only_pin_and_route_checksum(tmp_path):
    spec = importlib.util.spec_from_file_location("pin_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    old, new = tmp_path / "old", tmp_path / "new"
    lock = {"revision": "new-pin", "source_tree_sha256": "new-tree"}
    for directory, revision in ((old, "old-pin"), (new, "new-pin")):
        directory.mkdir()
        route = {"sparkinfer_revision": revision, "source_tree_sha256": revision + "-tree", "scratch": 64}
        (directory / "routes.json").write_text(json.dumps(route))
        manifest = {"sparkinfer_revision": revision,
                    "route_preparation": {"manifest": "routes.json", "sha256": records.digest(json.dumps(route).encode())}}
        (directory / "v41_exl3.json").write_text(json.dumps(manifest))
    publisher.verify_job_metadata(old, new, lock, "exl3")
    (new / "routes.json").write_text(json.dumps({"sparkinfer_revision": "new-pin", "scratch": 128}))
    with pytest.raises(ValueError, match="routes.json"):
        publisher.verify_job_metadata(old, new, lock, "exl3")


@pytest.mark.parametrize("case", ["sm170", "leak", "pass", "source_mutation", "file_mutation", "fsync_failure"])
def test_publisher_writes_report_before_sealing(tmp_path, monkeypatch, case):
    spec = importlib.util.spec_from_file_location("mismatch_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    job = ("programs", "export_b12x_dsv4_aot.py", [])
    monkeypatch.setattr(publisher, "export_jobs", lambda: [job])
    monkeypatch.setattr(publisher, "source_hashes", lambda kind="all": {"engine_sources_sha256": {},
                                                                        "selection_sources_sha256": {}})
    monkeypatch.setattr(publisher, "require_job_specs", lambda: None)
    monkeypatch.setattr(publisher, "admitted_placement_workers", lambda requested: requested)
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    monkeypatch.setattr(publisher, "verified_generic", lambda *args: ({"programs": []}, "test-receipt"))
    monkeypatch.delenv("CUTEAFD_PMUL_AOT_ROOT", raising=False)
    monkeypatch.delenv("CUTEAFD_PMUL_SPARK_PROGRAMS", raising=False)
    def worker(job, staging, *args, runs):
        directory = staging / "programs"
        directory.mkdir()
        (directory / "dsv4_programs.json").write_text('{"programs": []}')
        (directory / "program-records.json").write_text(json.dumps({"kernel.o": {
            "object_sha256": "188", "sm170_object_sha256": "170" if case == "sm170" else "188"}}))
        return {"sparkinfer_revision": lock["revision"], "source_tree_sha256": lock["source_tree_sha256"],
                "cuda_initialized": False}
    monkeypatch.setattr(publisher, "compile_job", worker)
    original_load = publisher.compare.load_file
    def load(name, path):
        if name == "placement_filesystem":
            import types
            return types.SimpleNamespace(check_path=lambda path: None)
        return original_load(name, path)
    monkeypatch.setattr(publisher.compare, "load_file", load)
    destination = tmp_path / "output"
    if case == "sm170":
        with pytest.raises(ValueError, match="SM 170 / 188 OBJECT MISMATCH"):
            publisher.publish(destination, tmp_path / "staging", 1, 1)
        assert json.loads((destination / "CHANGES.json").read_text())["sm170_mismatches"] == ["programs/kernel.o"]
        assert "HARD FAILURE" in (destination / "CHANGES.md").read_text()
    elif case == "leak":
        previous = tmp_path / "previous"
        previous.mkdir()
        (previous / "INPUTS.json").write_text(json.dumps({"program_records": {}}))
        expect = tmp_path / "expect.json"
        expect.write_text("[]")
        with pytest.raises(ValueError, match="UNEXPECTED KERNEL CHANGES"):
            publisher.publish(destination, tmp_path / "staging", 1, 1, previous, expect)
        assert (destination / "CHANGES.json").is_file()
    elif case in ("source_mutation", "file_mutation"):
        initial = publisher.source_hashes()
        calls = 0
        def changes(kind="all"):
            nonlocal calls
            calls += 1
            if calls == 3:
                if case == "source_mutation":
                    return {**initial, "engine_sources_sha256": {"changed.py": "different"}}
                (destination / "share/PROGRAMS.json").write_text("tampered")
            return initial
        monkeypatch.setattr(publisher, "source_hashes", changes)
        with pytest.raises(ValueError, match="sources changed before publication" if case == "source_mutation"
                           else "file changed before publication"):
            publisher.publish(destination, tmp_path / "staging", 1, 1)
        assert calls == 3
    elif case == "fsync_failure":
        def fail(fd):
            assert (destination / ".INPUTS.json.tmp").is_file()
            assert not (destination / "INPUTS.json").exists()
            raise OSError("fixture write failure")
        monkeypatch.setattr(publisher.os, "fsync", fail)
        with pytest.raises(OSError, match="fixture write failure"):
            publisher.publish(destination, tmp_path / "staging", 1, 1)
    else:
        publisher.publish(destination, tmp_path / "staging", 1, 1)
        marker = json.loads((destination / "INPUTS.json").read_text())
        assert marker["program_records"]["programs/kernel.o"]["object_sha256"] == "188"
        assert all(publisher.compare.sha((destination / name).read_bytes()) == digest
                   for name, digest in marker["files"].items())
    assert (destination / "INPUTS.json").exists() == (case == "pass")
    assert not (destination / ".INPUTS.json.tmp").exists()



@pytest.mark.parametrize("content_changed", [False, True])
def test_publication_route_content_identity_is_pin_independent(tmp_path, content_changed):
    spec = importlib.util.spec_from_file_location("route_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    sides = []
    raw_hashes = []
    for name, revision, scratch in (("old", "old-pin", 64), ("new", "new-pin", 128 if content_changed else 64)):
        staging = tmp_path / name
        directory = staging / "exl3" / "m1"
        directory.mkdir(parents=True)
        route = directory / "routes.json"
        route.write_text(json.dumps({"sparkinfer_revision": revision,
                                    "source_tree_sha256": revision + "-tree", "scratch": scratch}))
        raw = records.digest(route.read_bytes())
        raw_hashes.append(raw)
        (directory / "v41_exl3.json").write_text(json.dumps({
            "sparkinfer_revision": revision, "capacity": 1, "unique_execution_buffer_bytes": 64,
            "objects": [], "route_preparation": {"manifest": "routes.json", "sha256": raw}}))
        (staging / "exl3" / "program-records.json").write_text(json.dumps({"m1/core.o": {"object_sha256": "same"}}))
        sides.append(publisher.publication_records(staging, [("exl3", "package_exl3_aot.py", [])]))
    assert raw_hashes[0] != raw_hashes[1]
    for side, raw in zip(sides, raw_hashes):
        assert side["exl3/m1/core.o"]["planner_metadata"]["route_preparation"]["sha256"] == raw
    report = records.change_report(*sides, expected=[])
    assert bool(report["changed"]) == content_changed
    assert report["leaks"] == (["exl3/m1/core.o"] if content_changed else [])
    if content_changed:
        assert report["changed"][0]["planner_metadata_changed"]


@pytest.mark.parametrize("digests", [(None, None), (None, "same"), ("same", None), ("", "same")])
def test_legacy_route_records_keep_raw_checksum_strict(digests):
    sides = []
    for raw, content in zip(("old", "new"), digests):
        route = {"manifest": "routes.json", "sha256": raw}
        if content is not None:
            route["content_sha256"] = content
        sides.append({"core.o": {"planner_metadata": {"route_preparation": route}}})
    report = records.change_report(*sides, expected=[])
    assert report["leaks"] == ["core.o"]
    assert report["changed"][0]["planner_metadata_changed"]


def test_identity_and_reports_are_deterministic():
    assert records.stable_hash({"ir": "a", "target": [12, 0]}) == records.stable_hash({"target": [12, 0], "ir": "a"})
    assert records.stable_hash({"ir": "a"}) != records.stable_hash({"ir": "b"})
    assert records.change_report({"k": {}}, {"k": {}})["changed"] == []


def test_recorded_hash_snapshot_rejects_mutation_before_publication(tmp_path):
    source = tmp_path / "recipe.py"
    source.write_text("TILE = 64\n")
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.frames.add("recipe.py")
    before = recorder.reads()
    assert recorder.reads() == before
    source.write_text("TILE = 128\n")
    assert recorder.reads() == before
    with pytest.raises(ValueError, match="recorded source changed.*recipe.py"):
        recorder.validate_sources()


def test_profile_cache_keeps_changing_module_bindings(tmp_path):
    import types
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    module = types.ModuleType("policy")
    first, second = tmp_path / "first.py", tmp_path / "second.py"
    first.write_text("TILE = 64\n")
    second.write_text("TILE = 128\n")
    module.__file__ = str(first)
    recorder._record_dependencies([module])
    module.__file__ = str(second)
    recorder._record_dependencies([module])
    assert recorder.frames == {"first.py", "second.py"}


def test_exported_record_is_owned_by_each_name(tmp_path, fake_cutlass):
    output = tmp_path / "output"
    output.mkdir()
    recorder = records.Recorder(tmp_path, output).install()
    try:
        ir = fake_cutlass.generate_original_ir(None)[0]
        executor = fake_cutlass.compile_and_cache(None, ir)
        executor.export_to_c(output, "first", "prefix_first")
        executor.export_to_c(output, "second", "prefix_second")
        assert recorder.exports["first.o"]["export_prefix"] == "prefix_first"
        assert recorder.exports["second.o"]["export_prefix"] == "prefix_second"
        recorder.exports["second.o"]["source_reads_sha256"]["only_second"] = "hash"
        assert "only_second" not in recorder.exports["first.o"]["source_reads_sha256"]
    finally:
        stop_recorder(recorder)


def test_scoped_recorder_rearms_code_and_excludes_previous_program(tmp_path):
    first = load_recipe(tmp_path / "first.py", "def recipe():\n    return 1\n")
    second = load_recipe(tmp_path / "second.py", "def recipe():\n    return 2\n")
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.scoped = True
    recorder.start_monitoring()
    try:
        recorder.construct(first.recipe)
        assert "first.py" in recorder.reads()
        recorder.construct(second.recipe)
        assert "second.py" in recorder.reads()
        assert "first.py" not in recorder.reads()
        recorder.construct(first.recipe)
        assert "first.py" in recorder.reads()
        assert "second.py" not in recorder.reads()
    finally:
        recorder.stop_monitoring()


def test_program_shards_keep_card_plans_together_and_reject_duplicates():
    spec = importlib.util.spec_from_file_location("shards_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    catalog = {"programs": [{"name": "a", "labels": ["a_sm170", "a_sm188"]},
                            {"name": "b", "labels": ["b"]}, {"name": "c", "labels": ["c"]}]}
    assert publisher.program_shards(catalog, 2) == [["a_sm170", "a_sm188", "c"], ["b"]]
    five = {"programs": [*catalog["programs"], {"name": "d", "labels": ["d"]}, {"name": "e", "labels": ["e"]}]}
    assert publisher.program_shards(five, 2) == [["a_sm170", "a_sm188", "d"], ["b", "e"], ["c"]]
    assert publisher.program_shards(five, 10) == [["a_sm170", "a_sm188", "b", "c", "d", "e"]]
    catalog["programs"].append(catalog["programs"][0])
    with pytest.raises(ValueError, match="duplicate"):
        publisher.program_shards(catalog, 2)
    assert publisher.label_batches([], 2) == []
    assert publisher.label_batches(["e.o", "b.o", "a.o", "d.o", "c.o"], 2) == [
        ["a.o", "d.o"], ["b.o", "e.o"], ["c.o"]]
    with pytest.raises(ValueError, match="duplicate"):
        publisher.label_batches(["a.o", "a.o"], 2)
    with pytest.raises(ValueError, match="positive"):
        publisher.label_batches(["a.o"], 0)


def test_shared_executor_keeps_kernel_inputs_for_every_family(tmp_path, fake_cutlass):
    kernel = tmp_path / "kernel.py"
    kernel.write_text("TILE = 64\n")
    family_a = load_recipe(tmp_path / "family_a.py", "def recipe(fn):\n    return fn()\n")
    family_b = load_recipe(tmp_path / "family_b.py", "def recipe(fn):\n    return fn()\n")
    snapshots = []
    for version in ("TILE = 64\n", "TILE = 128\n"):
        kernel.write_text(version)
        output = tmp_path / str(len(snapshots))
        output.mkdir()
        recorder = records.Recorder(tmp_path, output).install()
        recorder.scoped = True
        executor = None
        def cached():
            nonlocal executor
            if executor is None:
                ir = fake_cutlass.generate_original_ir(None)[0]
                # Model the immutable source set produced by frontend tracing.
                recorder.modules[id(ir)]["source_reads_sha256"]["kernel.py"] = records.digest(kernel.read_bytes())
                executor = fake_cutlass.compile_and_cache(None, ir)
            return executor
        try:
            for name, family in (("a", family_a), ("b", family_b)):
                program = recorder.construct(family.recipe, cached)
                program.export_to_c(output, name)
            snapshots.append({name: recorder.exports[name + ".o"]["source_reads_sha256"] for name in ("a", "b")})
            assert "family_a.py" not in snapshots[-1]["b"]
        finally:
            stop_recorder(recorder)
    assert all(snapshots[0][name]["kernel.py"] != snapshots[1][name]["kernel.py"] for name in ("a", "b"))


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
@pytest.mark.parametrize("layout", ["contiguous", "stride"])
def test_program_merge_matches_serial_bytes_and_checksums(tmp_path, order, layout):
    spec = importlib.util.spec_from_file_location("merge_publisher", ROOT / "scripts/build/export-placement-inputs.py")
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    manifest = {"schema": 1, "families": {"x": {}}, "capability": [12, 0], "programs": []}
    catalog = {"manifest": manifest, "programs": [
        {"name": "a", "labels": ["a_sm170", "a_sm188"]}, {"name": "b", "labels": ["b"]},
        {"name": "c", "labels": ["c"]}, {"name": "d", "labels": ["d"]},
        {"name": "e", "labels": ["e"]}]}
    def write_part(directory, groups):
        directory.mkdir()
        labels = [label for group in groups for label in group["labels"]]
        programs = [{"name": group["name"],
                     **({"card_plans": [{"label": label} for label in group["labels"]]}
                        if len(group["labels"]) > 1 else {})} for group in groups]
        (directory / "dsv4_programs.json").write_text(json.dumps({**manifest, "programs": programs}, indent=2) + "\n")
        (directory / "program-records.json").write_text(json.dumps(
            {label + ".o": {"object_sha256": records.digest(label.encode()),
                            "source_reads_sha256": {label + ".py": "digest-" + label},
                            "ir_sha256": "ir-" + label} for label in labels}, indent=2, sort_keys=True) + "\n")
        (directory / "comparison-plans.json").write_text(json.dumps({label: {"geometry": {}} for label in labels}, indent=2) + "\n")
        (directory / "comparison-context.json").write_text(json.dumps({"seconds": 1, "source_reads_sha256": {"x": "hash", **{label + ".py": "digest-" + label for label in labels}}}))
        for label in labels:
            (directory / (label + ".o")).write_bytes(label.encode())
            (directory / (label + ".h")).write_text("header " + label)
    serial, merged = tmp_path / "serial", tmp_path / "merged"
    write_part(serial, catalog["programs"])
    contiguous_groups = [catalog["programs"][:2], catalog["programs"][2:4], catalog["programs"][4:]]
    parts = [tmp_path / str(index) for index in range(3)]
    for index, part in enumerate(parts):
        groups = (catalog["programs"][index::3] if layout == "stride" else contiguous_groups[index])
        write_part(part, groups)
    merged.mkdir()
    requested = (publisher.program_shards(catalog, 2) if layout == "stride"
                 else [[label for group in groups for label in group["labels"]] for groups in contiguous_groups])
    assert len(requested) == 3
    merged_context = publisher.merge_program_shards(catalog, [parts[index] for index in order], merged,
                                                     [requested[index] for index in order])
    serial_context = json.loads((serial / "comparison-context.json").read_text())
    assert merged_context["source_reads_sha256"] == serial_context["source_reads_sha256"]
    for path in serial.iterdir():
        if path.name != "comparison-context.json":
            assert path.read_bytes() == (merged / path.name).read_bytes()
            assert records.digest(path.read_bytes()) == records.digest((merged / path.name).read_bytes())
    with pytest.raises(ValueError, match="cover catalog"):
        missing = tmp_path / "missing"
        missing.mkdir()
        publisher.merge_program_shards(catalog, parts[:2], missing)
    with pytest.raises(ValueError, match="missing requested shard"):
        short_dirs = tmp_path / "short-dirs"
        short_dirs.mkdir()
        publisher.merge_program_shards(catalog, parts[:2], short_dirs, requested)
    with pytest.raises(ValueError, match="requested shards do not cover catalog"):
        dup_expected = tmp_path / "dup-expected"
        dup_expected.mkdir()
        publisher.merge_program_shards(catalog, parts, dup_expected, [requested[0], requested[0], requested[2]])
    with pytest.raises(ValueError, match="splits a catalog plan group"):
        split_group = tmp_path / "split-group"
        split_group.mkdir()
        publisher.merge_program_shards(catalog, parts, split_group,
                                       [["a_sm170", "b"], ["a_sm188", "c"], ["d", "e"]])
    # The release / --verify-skips consumer compares raw record attribution
    # after existing metadata normalization, not just IR/artifact identities.
    publisher.verify_job_metadata(serial, merged, {}, "programs")
    merged_records = merged / "program-records.json"
    raw = merged_records.read_bytes()
    drift = json.loads(raw)
    drift["a_sm170.o"]["source_reads_sha256"]["extra.py"] = "attribution-only"
    merged_records.write_text(json.dumps(drift))
    with pytest.raises(ValueError, match="program-records.json"):
        publisher.verify_job_metadata(serial, merged, {}, "programs")
    merged_records.write_bytes(raw)
    mismatch = tmp_path / "wrong-labels"
    mismatch.mkdir()
    with pytest.raises(ValueError, match="requested labels"):
        publisher.merge_program_shards(catalog, parts, mismatch, list(reversed(requested)))
    # Reject swapped dsv4_programs.json entries even when artifacts stay per-shard.
    json0 = parts[0] / "dsv4_programs.json"
    json1 = parts[1] / "dsv4_programs.json"
    orig_json0, orig_json1 = json0.read_text(), json1.read_text()
    json0.write_text(orig_json1)
    json1.write_text(orig_json0)
    swapped = tmp_path / "swapped-programs"
    swapped.mkdir()
    with pytest.raises(ValueError, match="shard programs differ from requested labels"):
        publisher.merge_program_shards(catalog, parts, swapped, requested)
    json0.write_text(orig_json0)
    json1.write_text(orig_json1)
    assert not (merged / "dsv4_programs.h").exists()
    reordered = json.loads(orig_json0)
    reordered["programs"][0]["card_plans"].reverse()
    json0.write_text(json.dumps(reordered))
    out = tmp_path / "reordered-plans"
    out.mkdir()
    with pytest.raises(ValueError, match="catalog plan order"):
        publisher.merge_program_shards(catalog, parts, out, requested)
    json0.write_text(orig_json0)
    duplicate = tmp_path / "duplicate-json"
    duplicate.mkdir()
    json0.write_text(orig_json0.replace('"schema": 1', '"schema": 1, "schema": 1'))
    with pytest.raises(ValueError, match="duplicate JSON key"):
        publisher.merge_program_shards(catalog, parts, duplicate, requested)
    json0.write_text(orig_json0)
    individual = parts[0] / "a_sm170.h"
    individual.unlink()
    out = tmp_path / "missing-header"
    out.mkdir()
    with pytest.raises(ValueError, match="artifacts differ"):
        publisher.merge_program_shards(catalog, parts, out, requested)
    individual.write_text("header a_sm170")
    bad_context = parts[1] / "comparison-context.json"
    corrupt = json.loads(bad_context.read_text())
    corrupt["source_reads_sha256"]["x"] = "conflicting"
    bad_context.write_text(json.dumps(corrupt))
    conflict = tmp_path / "conflict"
    conflict.mkdir()
    with pytest.raises(ValueError, match="conflicting shard source read"):
        publisher.merge_program_shards(catalog, parts, conflict)


def test_collect_sm170_batches_validates_exact_union_and_rejects_defects(tmp_path):
    publisher = _publisher("sm170_collect")
    selected = {"a_sm170.o", "b.o", "c.o", "d.o", "e.o"}
    batches = publisher.label_batches(selected, 2)
    assert len(batches) == 3
    dirs = []
    for index, batch in enumerate(batches):
        d = tmp_path / str(index)
        d.mkdir()
        (d / "program-records.json").write_text(json.dumps(
            {path: {"object_sha256": "sha-" + path} for path in batch}, indent=2, sort_keys=True))
        dirs.append(d)
    # Out-of-order paired batch/directory lists still produce the exact union.
    order = (2, 0, 1)
    collected = publisher.collect_sm170_batches(
        [batches[i] for i in order], [dirs[i] for i in order], selected)
    assert collected == {path: "sha-" + path for path in selected}
    # Missing directory
    with pytest.raises(ValueError, match="missing SM170 batch"):
        publisher.collect_sm170_batches(batches, dirs[:2], selected)
    # Incomplete union
    with pytest.raises(ValueError, match="do not cover selected labels"):
        publisher.collect_sm170_batches(batches[:2], dirs[:2], selected)
    # Duplicate across batches
    with pytest.raises(ValueError, match="duplicate SM170 batch record"):
        publisher.collect_sm170_batches([batches[0], batches[0]], [dirs[0], dirs[0]], selected)
    # Extra unexpected record in a batch
    orig = (dirs[0] / "program-records.json").read_text()
    extra = {**json.loads(orig), "stray.o": {"object_sha256": "sha-stray"}}
    (dirs[0] / "program-records.json").write_text(json.dumps(extra))
    with pytest.raises(ValueError, match="differ from requested labels"):
        publisher.collect_sm170_batches(batches, dirs, selected)
    # Missing record in a batch
    (dirs[0] / "program-records.json").write_text(json.dumps({batches[0][0]: {"object_sha256": "sha"}}))
    with pytest.raises(ValueError, match="differ from requested labels"):
        publisher.collect_sm170_batches(batches, dirs, selected)
    # Empty object_sha256
    bad_sha = {path: {"object_sha256": ""} for path in batches[0]}
    (dirs[0] / "program-records.json").write_text(json.dumps(bad_sha))
    with pytest.raises(ValueError, match="missing object_sha256"):
        publisher.collect_sm170_batches(batches, dirs, selected)
    (dirs[0] / "program-records.json").write_text(orig)


def test_static_import_closure_is_independent_of_import_execution(tmp_path):
    package = tmp_path / "third_party/sparkinfer/b12x"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "kernel.py").write_text("from .helper import TILE\n")
    (package / "helper.py").write_text("TILE = 64\n")
    recorder = records.Recorder(tmp_path, tmp_path / "output")
    recorder.scoped = True
    recorder.frames.add("third_party/sparkinfer/b12x/kernel.py")
    reads = recorder.reads()
    helper = "third_party/sparkinfer/b12x/helper.py"
    assert reads[helper] == records.digest(b"TILE = 64\n")
    (package / "helper.py").write_text("TILE = 128\n")
    with pytest.raises(ValueError, match="recorded source changed"):
        recorder.validate_sources()


def _publisher(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/build/export-placement-inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw(index):
    return {"ir_sha256": f"ir{index}", "object_sha256": f"o{index}", "source_reads_sha256": {"k.py": "h"}}


def _publication(root, layout):
    """A previous publication in the old (worker program-records copied) or deduplicated layout."""
    publisher = _publisher(f"layout_{layout}")
    directory = root / ".workers/programs"
    directory.mkdir(parents=True)
    raw = {"a.o": _raw(1), "b.o": _raw(2)}
    (directory / "comparison-context.json").write_text(json.dumps({"stage0_inputs": {"g": 1}}))
    if layout == "old":
        (directory / "program-records.json").write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    files = {str(path.relative_to(root)): records.digest(path.read_bytes()) for path in directory.iterdir()}
    program_records = {f"programs/{key}": {**value, "group": "programs", "family": "glm",
                                           "planner_metadata": {"x": 1}, "scratch_bytes_at_capacity": {"1": 2}}
                       for key, value in raw.items()}
    program_records["fp8/other/c.o"] = {**_raw(3), "group": "fp8/other"}
    (root / "INPUTS.json").write_text(json.dumps({"files": files, "program_records": program_records}))
    return publisher, raw


@pytest.mark.parametrize("layout", ["old", "deduplicated"])
def test_replay_rebuilds_worker_records_identically_from_either_layout(tmp_path, layout):
    publisher, raw = _publication(tmp_path, layout)
    directory, files, rebuilt = publisher.verified_job_files(tmp_path, "programs")
    if layout == "old":
        assert rebuilt is None and "program-records.json" in files
        replayed = (directory / "program-records.json").read_bytes()
    else:
        assert "program-records.json" not in files
        replayed = rebuilt
    assert json.loads(replayed) == raw
    assert replayed == (json.dumps(raw, indent=2, sort_keys=True) + "\n").encode()
    assert publisher.worker_records(json.loads((tmp_path / "INPUTS.json").read_text())["program_records"],
                                    "programs") == raw


def test_publication_keeps_program_records_once(tmp_path):
    publisher = _publisher("dedup_copy")
    staging, destination = tmp_path / "staging", tmp_path / "out"
    for job in ("programs", "exl3/x"):
        (staging / job / "nested").mkdir(parents=True)
        (staging / job / "program-records.json").write_text("{}")
        (staging / job / "comparison-context.json").write_text("{}")
        (staging / job / "nested/program-records.json").write_text("{}")  # not the job's own record file
        (staging / job / "program-timings.json").write_text("{}")
    publisher.copy_replay_metadata(staging, destination, [("programs", "", []), ("exl3/x", "", [])])
    copied = sorted(str(path.relative_to(destination)) for path in destination.rglob("*.json"))
    assert copied == [".workers/exl3/x/comparison-context.json", ".workers/exl3/x/nested/program-records.json",
                      ".workers/programs/comparison-context.json", ".workers/programs/nested/program-records.json"]


@pytest.fixture
def generic_job(tmp_path, monkeypatch):
    """Record a paired-card job without a compiler or archived placement inputs."""
    from types import SimpleNamespace

    publisher = _publisher("generic_publisher")
    monkeypatch.delenv("CUTEAFD_PMUL_AOT_ROOT", raising=False)
    monkeypatch.delenv("CUTEAFD_PMUL_SPARK_PROGRAMS", raising=False)
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_bytes())
    job = ("programs", "export_b12x_dsv4_aot.py", ["--geometry", "flash"])
    source = "python/tools/aot/" + job[1]
    reads = {source: records.digest((ROOT / source).read_bytes())}
    summary = dict(exporter=job[1], args=job[2], exporter_sha256=reads[source], export_sources_sha256=reads,
                   comparison_script_sha256=records.digest((ROOT / "scripts/build/compare-sm-exports.py").read_bytes()),
                   build_kind="development", capability=[12, 0], sms=188, toolchain={}, environment={},
                   sparkinfer_revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"],
                   cuda_initialized=False, source_reads_sha256=reads, stage0_inputs={"global_sources": reads},
                   execution_stats=dict(stage0_skipped=False, verified_skip=False))
    directory = tmp_path / "stage/programs"
    directory.mkdir(parents=True)
    recorder = records.Recorder(ROOT, directory)
    cards, plans, blob = [], {}, cuda_elf()
    program = dict(name="paired", family="flash", capacity_rows=64, card_plans=cards,
                   pointers=[], scalars=[], scratch_bytes_at_capacity={"workspace": 188})
    for sms in (170, 188):
        label = f"paired_sm{sms}"
        symbol = f"_mlir_cuteafd_{label}_kernel"
        (directory / (label + ".o")).write_bytes(blob)
        (directory / (label + ".h")).write_text(f"void {symbol}(void);\n")
        geometry = {"sm_count": sms}
        plans[label] = dict(geometry=geometry, abi=dict(pointers=[], scalars=[]))
        cards.append(dict(label=label, sm_count=sms, entry=symbol, geometry=geometry,
                          object_sha256=records.digest(blob), scratch_bytes_at_capacity={"workspace": sms}))
        recorder.exports[label + ".o"] = dict(export_prefix="cuteafd_" + label,
                                              ir_sha256=records.stable_hash(plans[label]))
    raw = recorder.finish(SimpleNamespace(cuda_images=lambda blob: [(0, blob)]), summary, plans)
    for record in raw.values():
        record["sm170_object_sha256"] = record["object_sha256"]
    (directory / publisher.WORKER_RECORDS).write_bytes(publisher.worker_records_bytes(raw))
    (directory / "comparison-plans.json").write_text(json.dumps(plans))
    (directory / "comparison-context.json").write_text(json.dumps(summary))
    manifest = dict(schema=1, sparkinfer_revision=lock["revision"], capability=[12, 0], programs=[program])
    (directory / "dsv4_programs.json").write_text(json.dumps(manifest))
    return publisher, job, summary, lock


def _seal_generic(tmp_path, generic_job):
    publisher, job, summary, lock = generic_job
    seed = tmp_path / "seed"
    seed.mkdir()
    publisher.publish_compiled(seed, tmp_path / "stage", [job], [summary], publisher.source_hashes(), lock,
                               "test", publisher.pmul_inputs(), None, None, publisher.time.monotonic())
    return seed


def test_generic_replay_checks_receipt_and_producer_pin(tmp_path, monkeypatch, generic_job):
    publisher, job, summary, lock = generic_job
    seed = _seal_generic(tmp_path, generic_job)
    prior = publisher.previous_publication(seed)
    monkeypatch.setattr(publisher.kernel_records, "stage0_inputs", lambda *_: summary["stage0_inputs"])
    monkeypatch.setattr(publisher, "run_worker", lambda *_: pytest.fail("unexpected compile"))
    stage = tmp_path / "replay"
    replay = publisher.compile_job(job, stage, prior, lock, 1)
    assert replay["execution_stats"]["stage0_skipped"]
    assert not list(stage.rglob("*.h")) and not list(stage.rglob("*.o"))
    current = publisher.publication_records(stage, [job])
    args = (stage / "programs", job, replay, current, lock["revision"])
    _, receipt = publisher.verified_generic(*args, prior.metadata)
    assert receipt == prior.metadata["generic_replay_sha256"]
    del prior.metadata["generic_replay_sha256"]
    with pytest.raises(ValueError, match="sealed placement records"):
        publisher.verified_generic(*args, prior.metadata)
    prior.metadata["generic_replay_sha256"] = receipt
    prior.metadata["program_records"]["programs/paired_sm170.o"]["planner_metadata"]["capacity_rows"] = 64.0
    with pytest.raises(ValueError, match="sealed placement records"):
        publisher.verified_generic(*args, prior.metadata)
    for filename in ("comparison-context.json", "dsv4_programs.json"):
        rel = ".workers/programs/" + filename
        path = seed / rel
        original = path.read_bytes()
        path.write_text(json.dumps({**json.loads(original), "sparkinfer_revision": "changed"}))
        prior.metadata["files"][rel] = records.digest(path.read_bytes())
        with pytest.raises(ValueError, match="producer pin differs: " + filename):
            publisher.verified_job_files(prior, "programs")
        path.write_bytes(original)
        prior.metadata["files"][rel] = records.digest(original)


@pytest.mark.parametrize("case,reason", [
    ("name", "reserved PMUL"), ("companion", "reserved PMUL"), ("reverse", "program order"),
    ("split", "split or reordered"), ("scratch", "scratch differs"), ("object", "measured export"),
    ("header", "measured export"), ("sm170", "SM 170 / 188 OBJECT MISMATCH"),
    ("geometry", "measured export"),
])
def test_generic_rejects_drift(tmp_path, generic_job, case, reason):
    publisher, *_ = generic_job
    directory = tmp_path / "stage/programs"
    manifest = directory / "dsv4_programs.json"
    generic = json.loads(manifest.read_bytes())
    program = generic["programs"][0]
    if case == "name":
        program["name"] = publisher.pmul_package.PREFIX + "reserved"
    elif case == "companion":
        (directory / "PROGRAMS.spark.json").touch()
    elif case == "reverse":
        program["card_plans"].reverse()
    elif case == "split":
        program["card_plans"].pop()
        for filename, key in (("comparison-plans.json", "paired_sm188"), (publisher.WORKER_RECORDS, "paired_sm188.o")):
            path = directory / filename
            payload = json.loads(path.read_bytes())
            del payload[key]
            path.write_text(json.dumps(payload))
    elif case == "geometry":
        program["card_plans"][0]["geometry"]["sm_count"] = 170.0
    elif case == "scratch":
        program["scratch_bytes_at_capacity"]["workspace"] += 1
    elif case in ("object", "header"):
        (directory / ("paired_sm170.o" if case == "object" else "paired_sm170.h")).write_bytes(b"changed")
    elif case == "sm170":
        path = directory / publisher.WORKER_RECORDS
        raw = json.loads(path.read_bytes())
        raw["paired_sm170.o"]["sm170_object_sha256"] = records.digest(b"changed")
        path.write_bytes(publisher.worker_records_bytes(raw))
    manifest.write_text(json.dumps(generic))
    with pytest.raises(ValueError, match=reason):
        _seal_generic(tmp_path, generic_job)
    assert not (tmp_path / "seed/INPUTS.json").exists()


@pytest.mark.parametrize("location", ["primary", "records"])
def test_reattest_rejects_boolean_pmul_stack(tmp_path, monkeypatch, generic_job, location):
    from types import SimpleNamespace

    publisher, *_ = generic_job
    name = publisher.pmul_package.PREFIX + "kernel"
    key = f"pmul/{name}.o"
    entry = dict(name=name, resources=[{"stack": 0}])
    monkeypatch.setattr(publisher.compare, "load_file", lambda *_: SimpleNamespace(check_path=lambda _: None))
    monkeypatch.setattr(publisher, "pmul_inputs", lambda: {"worker_union": records.digest(b"{}")})
    monkeypatch.setattr(publisher, "verified_pmul", lambda generic, _: (
        {**generic, "programs": generic["programs"] + [entry]}, b"{}", {key: entry}))
    seed = _seal_generic(tmp_path, generic_job)
    publisher.reattest(tmp_path / "ok", seed)
    metadata = json.loads((seed / "INPUTS.json").read_bytes())
    if location == "primary":
        primary = seed / "share/PROGRAMS.json"
        merged = json.loads(primary.read_bytes())
        merged["programs"][-1]["resources"][0]["stack"] = False
        primary.write_text(json.dumps(merged))
        metadata["files"]["share/PROGRAMS.json"] = records.digest(primary.read_bytes())
    else:
        metadata["program_records"][key]["resources"][0]["stack"] = False
    (seed / "INPUTS.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="PMUL reattestation differs"):
        publisher.reattest(tmp_path / "rejected", seed)
    assert not (tmp_path / "rejected/INPUTS.json").exists()


def test_pmul_replays_verified_generic_without_original_staging(tmp_path, monkeypatch):
    """Use a real recorded CPU export and its source checkout, with no AOT subprocesses."""
    import os
    import time

    paths = [os.getenv(key) for key in ("CUTEAFD_PMUL_TEST_GENERIC_DIR", "CUTEAFD_PMUL_TEST_RTX_PROGRAMS",
                                        "CUTEAFD_PMUL_SPARK_PROGRAMS", "CUTEAFD_PMUL_AOT_ROOT")]
    if not all(paths):
        pytest.skip("requires recorded generic AOT, integrated coordinator, linked worker and both PMUL packets")
    directory, native, worker, _ = map(Path, paths)
    publisher = _publisher("pmul_replay")
    context = json.loads((directory / "comparison-context.json").read_bytes())
    job = ("programs", context["exporter"], context["args"])
    context["execution_stats"] = {"stage0_skipped": False, "verified_skip": False}
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_bytes())
    previous = tmp_path / "seed"
    previous.mkdir()
    original_open = Path.open

    def audited_open(path, *args, **kwargs):
        assert path.name != "dsv4_programs.h"
        if sealed:
            assert not path.is_relative_to(directory)
        return original_open(path, *args, **kwargs)

    sealed = False
    monkeypatch.setattr(Path, "open", audited_open)
    publisher.publish_compiled(previous, directory.parent, [job], [context], publisher.source_hashes(), lock,
                               "test", publisher.pmul_inputs(), None, None, time.monotonic())
    sealed = True
    assert (previous / "share/PROGRAMS.json").read_bytes() == native.read_bytes()
    assert (previous / "share/PROGRAMS.spark.json").read_bytes() == worker.read_bytes()
    assert not list(previous.rglob("*.h")) and not list(previous.rglob("*.o"))

    # The export may predate these changes. Evaluate the recorded compiler
    # identity and all source queries against its own exact checkout.
    snapshot = Path(os.getenv("CUTEAFD_PMUL_TEST_GENERIC_SOURCE", ROOT))
    recorder = publisher.kernel_records
    stage0, candidates = recorder.stage0_inputs, recorder.job_candidates
    monkeypatch.setattr(recorder, "compiler_identity", lambda *_: context["stage0_inputs"]["identity"])
    monkeypatch.setattr(recorder, "stage0_inputs", lambda root, *args: stage0(snapshot, *args))
    monkeypatch.setattr(recorder, "job_candidates", lambda root, *args: candidates(snapshot, *args))
    monkeypatch.setattr(publisher, "admitted_placement_workers", lambda workers: workers)
    monkeypatch.setattr(publisher, "require_job_specs", lambda: None)
    monkeypatch.setattr(publisher, "export_jobs", lambda: [job])
    monkeypatch.setattr(publisher, "run_worker", lambda *a, **kw: pytest.fail("unexpected generic compile"))
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(worker.read_bytes() + b"\n")
    monkeypatch.setenv("CUTEAFD_PMUL_SPARK_PROGRAMS", str(replacement))
    for workers in (1, 2):
        output, stage = tmp_path / f"out{workers}", tmp_path / f"stage{workers}"
        publisher.publish(output, stage, 30, workers, previous=previous)
        assert (output / "share/PROGRAMS.json").read_bytes() == native.read_bytes()
        assert (output / "share/PROGRAMS.spark.json").read_bytes() == replacement.read_bytes()
        assert not list(stage.rglob("*.h")) and not list(stage.rglob("*.o"))
        report = json.loads((output / "CHANGES.json").read_text())
        assert all(not report[field] for field in ("changed", "added", "removed", "sm170_mismatches"))
        receipt = json.loads((output / "INPUTS.json").read_bytes())
        assert receipt["exports"][0]["execution_stats"]["stage0_skipped"] is True
        assert receipt["pmul_aot_inputs"] == publisher.pmul_inputs()
        assert sum(v["group"] == "pmul" for v in receipt["program_records"].values()) == 6
        del receipt

    copied = tmp_path / "reattested"
    publisher.reattest(copied, output)
    assert (copied / "share/PROGRAMS.spark.json").read_bytes() == replacement.read_bytes()

    # Changing an auxiliary record leaves the worker manifest and plans untouched.
    # It must still fail, even if the mutated row advertises matching cubin IDs.
    meta = json.loads((previous / "INPUTS.json").read_bytes())
    record = next(v for v in meta["program_records"].values() if v["group"] == "programs")
    first = next(iter(record["resources"][0]["kernels"].values()))
    first["registers"] += 1
    (previous / "INPUTS.json").write_text(json.dumps(meta))
    del meta
    with pytest.raises(ValueError, match="generic replay differs"):
        publisher.publish(tmp_path / "bad", tmp_path / "bad-stage", 30, 1, previous=previous)
    assert not (tmp_path / "bad/INPUTS.json").exists()


@pytest.mark.parametrize("exporter_name", [
    "export_b12x_v41_fp8_aot.py",
    "export_b12x_audio_aot.py",
    "export_b12x_vision_aot.py",
])
def test_compare_sm_worker_disables_standalone_program_cache_under_non_main_load(
    tmp_path, monkeypatch, fake_cutlass, exporter_name, export_source_root,
):
    """#803: compare-sm-exports.py loaded as placement_compare (not __main__) running
    runpy exporters with a warm ProgramCache must disable standalone_program_cache() so
    kernel_records.Recorder captures complete IR identity, while standalone runs still hit."""
    import importlib.metadata
    import os
    import runpy
    import sys
    import types

    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        monkeypatch.setattr(sys, "path", [lib_dir, *sys.path])
    import _export_cache as ec

    build = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_out = build / "seed"
    worker_out = build / "worker"
    standalone_out = build / "standalone"
    for directory in (seed_out, worker_out, standalone_out):
        directory.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    # Match production CMake/placement builds (and prevent worker() env writes from leaking across tests).
    for key, val in (
        ("TRITON_DISABLE_LINE_INFO", "1"),
        ("CUDA_VISIBLE_DEVICES", ""),
        ("B12X_COMPILE_DISK_CACHE", "0"),
        ("B12X_COMPILE_MEMORY_CACHE", "0"),
        ("CUTEAFD_EXPORT_NARROW_AOT", "1"),
        ("CUTEAFD_EXPORT_HC_LAGGED", "1"),
        ("TRITON_CACHE_DIR", str(build / ".triton-cache")),
    ):
        monkeypatch.setenv(key, val)

    ec_recorder = ec.Recorder(ec.Roots(export_source_root, tmp_path))
    ec_recorder.active = True
    monkeypatch.setattr(ec, "ACTIVE", ec_recorder)
    monkeypatch.setitem(sys.modules, "_export_cache", ec)

    # Seed a warm ProgramCache entry for the exact object that the exporter will look up.
    identity = {"exporter": exporter_name, "label": "v41_engram_fp8_m1024"}
    seed_pc = ec.ProgramCache(seed_out)
    try:
        seed_pc.start()
        assert seed_pc.enabled
        (seed_out / "v41_engram_fp8_m1024_gemm.o").write_bytes(cuda_elf())
        seed_pc.store_program(identity, ec.Scope(), ["v41_engram_fp8_m1024_gemm.o"], {"cached": True})
    finally:
        seed_pc.close()

    # Load compare-sm-exports.py under a non-__main__ name NOT registered in sys.modules,
    # matching scripts/build/export-placement-inputs.py:load("placement_compare", ...).
    scripts_build = tmp_path / "scripts/build"
    scripts_build.mkdir(parents=True)
    for name in ("compare-sm-exports.py", "kernel-records.py"):
        (scripts_build / name).write_bytes((ROOT / "scripts/build" / name).read_bytes())
    monkeypatch.setenv("CUTEAFD_SOURCE_ROOT", str(ROOT))
    compare_spec = importlib.util.spec_from_file_location("placement_compare", scripts_build / "compare-sm-exports.py")
    placement_compare = importlib.util.module_from_spec(compare_spec)
    compare_spec.loader.exec_module(placement_compare)
    assert "placement_compare" not in sys.modules
    records_spec = importlib.util.spec_from_file_location("placement_kernel_records", scripts_build / "kernel-records.py")
    worker_records = importlib.util.module_from_spec(records_spec)
    records_spec.loader.exec_module(worker_records)

    monkeypatch.setattr(placement_compare, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    for name in ("b12x", "b12x._lib", "b12x._lib.compile_pool", "b12x._lib.compiler",
                 "b12x.integration", "b12x.integration.cuteafd", "_pinned_sparkinfer", "torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["b12x._lib.compile_pool"]._initialize_worker = lambda *args: None
    sys.modules["b12x._lib.compiler"].b12x_package_fingerprint = lambda: None
    class AotProgram:
        def export_to_c(*args, **kwargs):
            pass
    sys.modules["b12x.integration.cuteafd"].AotProgram = AotProgram
    sys.modules["_pinned_sparkinfer"].REVISION = "pin"
    sys.modules["_pinned_sparkinfer"].LOCK_DATA = {"source_tree_sha256": "tree"}
    sys.modules["torch"].cuda = types.SimpleNamespace(
        get_device_properties=lambda ordinal: types.SimpleNamespace(multi_processor_count=188),
        is_initialized=lambda: False,
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fake")
    monkeypatch.setattr(worker_records, "stage0_inputs", lambda *args: {"fake": True})
    monkeypatch.setattr(worker_records, "install_backend_cache", lambda *args: None)
    monkeypatch.setattr(
        placement_compare,
        "load_file",
        lambda name, path: worker_records if name == "placement_kernel_records" else types.SimpleNamespace(
            cuda_images=lambda blob: [(0, blob)]
        ),
    )

    # Real exporter script executed via real runpy.run_path(..., run_name="__main__").
    # If standalone_program_cache() leaks a live cache, lookup() hits and skips BaseDSL,
    # causing recorder.finish() to raise "missing IR identity; refusing incomplete publication".
    exporter_path = tmp_path / "python/tools/aot" / exporter_name
    exporter_path.parent.mkdir(parents=True, exist_ok=True)
    exporter_path.write_text(
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"output = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        f"_ec = sys.modules.get('_export_cache')\n"
        f"pc = _ec.standalone_program_cache(output) if _ec else None\n"
        f"identity = {{'exporter': {exporter_name!r}, 'label': 'v41_engram_fp8_m1024'}}\n"
        f"reused = pc.lookup(identity) if pc is not None else None\n"
        f"compiled = False\n"
        f"if reused is None:\n"
        f"    from cutlass.base_dsl.dsl import BaseDSL\n"
        f"    ir = BaseDSL.generate_original_ir(None)[0]\n"
        f"    executor = BaseDSL.compile_and_cache(None, ir)\n"
        f"    executor.export_to_c(str(output), 'v41_engram_fp8_m1024_gemm')\n"
        f"    compiled = True\n"
        f"hits = pc.hits if pc is not None else 0\n"
        f"if pc is not None:\n"
        f"    pc.close()\n"
        f"(output / 'probe.json').write_text(json.dumps({{'pc_is_none': pc is None, 'compiled': compiled, 'hits': hits}}))\n"
    )

    placement_compare.worker(
        {"sms": 188, "exporter": exporter_name, "args": [], "output": str(worker_out), "program_records": True},
        placement_mode=True,
    )

    probe = json.loads((worker_out / "probe.json").read_text())
    assert probe == {"pc_is_none": True, "compiled": True, "hits": 0}
    program_records = json.loads((worker_out / "program-records.json").read_text())
    assert "v41_engram_fp8_m1024_gemm.o" in program_records
    assert program_records["v41_engram_fp8_m1024_gemm.o"]["ir_kind"] == "original_mlir"
    assert placement_compare.PROGRAM_RECORDER is None
    assert placement_compare.PROGRAM_PLANS is None
    assert ec.DISABLE_STANDALONE_PROGRAM_CACHE_ENV not in os.environ

    # Standalone invocation OUTSIDE compare-sm-exports.py must still get a live ProgramCache with a hit!
    monkeypatch.setattr(sys, "argv", [str(exporter_path), "--output-dir", str(standalone_out)])
    runpy.run_path(str(exporter_path), run_name="__main__")
    standalone_probe = json.loads((standalone_out / "probe.json").read_text())
    assert standalone_probe == {"pc_is_none": False, "compiled": False, "hits": 1}
    assert (standalone_out / "v41_engram_fp8_m1024_gemm.o").read_bytes() == cuda_elf()


def test_direct_program_cache_disabled_while_kernel_records_recorder_active(
    tmp_path, monkeypatch, fake_cutlass, export_source_root,
):
    """While kernel_records.Recorder is installed, both ProgramCache and standalone_program_cache()
    stay disabled even without compare-sm-exports.py, then re-enable once recording stops."""
    import sys

    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        monkeypatch.setattr(sys, "path", [lib_dir, *sys.path])
    import _export_cache as ec

    build = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_out = build / "seed"
    target_out = build / "target"
    seed_out.mkdir(parents=True)
    target_out.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    # Match production CMake/placement builds (and prevent worker() env writes from leaking across tests).
    for key, val in (
        ("TRITON_DISABLE_LINE_INFO", "1"),
        ("CUDA_VISIBLE_DEVICES", ""),
        ("B12X_COMPILE_DISK_CACHE", "0"),
        ("B12X_COMPILE_MEMORY_CACHE", "0"),
        ("CUTEAFD_EXPORT_NARROW_AOT", "1"),
        ("CUTEAFD_EXPORT_HC_LAGGED", "1"),
        ("TRITON_CACHE_DIR", str(build / ".triton-cache")),
    ):
        monkeypatch.setenv(key, val)
    ec_recorder = ec.Recorder(ec.Roots(export_source_root, tmp_path))
    ec_recorder.active = True
    monkeypatch.setattr(ec, "ACTIVE", ec_recorder)

    identity = {"exporter": "direct_check", "label": "k0"}
    seed_pc = ec.ProgramCache(seed_out)
    try:
        seed_pc.start()
        (seed_out / "k0.o").write_bytes(cuda_elf())
        seed_pc.store_program(identity, ec.Scope(), ["k0.o"], {"ok": True})
    finally:
        seed_pc.close()

    kr_recorder = records.Recorder(tmp_path, target_out).install()
    try:
        assert ec.standalone_program_cache(target_out) is None
        direct_pc = ec.ProgramCache(target_out)
        assert not direct_pc.enabled
        direct_pc.start()
        assert direct_pc.lookup(identity) is None
        direct_pc.close()
    finally:
        stop_recorder(kr_recorder)

    # Once kernel_records.Recorder stops, standalone_program_cache() hits normally again.
    live_pc = ec.standalone_program_cache(target_out)
    assert live_pc is not None
    try:
        assert live_pc.lookup(identity) == {"ok": True}
        assert live_pc.hits == 1
    finally:
        live_pc.close()


def test_backend_cache_keys_and_stage0_env_unaffected_by_standalone_suppression(
    tmp_path, compiler_inputs, monkeypatch,
):
    """Enabling standalone_program_cache_disabled() must not change BackendCache keys or stage0 export_environment."""
    import sys
    from types import SimpleNamespace

    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        monkeypatch.setattr(sys, "path", [lib_dir, *sys.path])
    import _export_cache as ec

    class Option:
        pass

    dsl = SimpleNamespace(compile_options=SimpleNamespace(options={Option: SimpleNamespace(value="sm120")}))

    def compile_fn(dsl, module, sig="sig", function_name="kernel", func_type="executor",
                   pipeline="pipeline", no_jit_engine=True, no_cache=True):
        pass

    before_identity = records.backend_identity()
    before_env = records.export_environment()
    before_key = records.BackendCache(tmp_path / "bc1", before_identity).key(
        dsl, compile_fn, None, (), {}, "ir-digest",
    )
    assert before_identity is not None and before_key is not None

    with ec.standalone_program_cache_disabled():
        during_identity = records.backend_identity()
        during_env = records.export_environment()
        during_key = records.BackendCache(tmp_path / "bc2", during_identity).key(
            dsl, compile_fn, None, (), {}, "ir-digest",
        )
        assert during_identity == before_identity
        assert during_env == before_env
        assert during_key == before_key

    assert records.backend_identity() == before_identity
    assert records.export_environment() == before_env
