"""Regression tests for pre-Torch /export-slots reservation and worker pool error
handling in python/tools/aot/package_exl3_aot.py (#1719 PR 0b):

1. Direct compile_variant() enters export_slot() strictly before importing
   SparkInfer/b12x/torch.
2. Spawned workers in compile_variants() block in export_slot() before importing
   torch, hold one slot per active worker lifetime, and shut down blocked
   waiters cleanly on completion.
3. Worker failures (normal exceptions AND unpicklable exceptions) transmit
   variant identity, exception type, message, and full worker traceback strictly
   as text so the parent raises RuntimeError with the exact worker cause instead
   of losing tracebacks or crashing the Queue feeder thread.
4. Lifetime-slot TimeoutError from export_slot() on a waiting sibling worker
   exits cleanly without killing the target while another worker holds a slot
   and completes all variants; when zero workers ever acquire a slot, the target
   raises TimeoutError with the worker traceback.
5. A TimeoutError raised inside compile_variant() itself (after acquiring a
   slot) is reported as a variant failure RuntimeError, not treated as a
   sibling slot timeout.
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_EXL3 = ROOT / "python/tools/aot/package_exl3_aot.py"


def _pool_stderr_without_resource_tracker_warnings(stderr: str) -> str:
    """Drop CPython spawn-pool resource_tracker shutdown UserWarnings.

    compile_variants() uses multiprocessing spawn Queues/Events, which register
    POSIX semaphores with a resource_tracker child. On variant failure the
    parent SIGTERM/SIGKILLs worker process groups, so those workers never
    unregister. At helper shutdown CPython 3.12 then warns about leaked
    semaphores and /mp-* names that were already unlinked. Keep every other
    stderr line visible.
    """
    kept: list[str] = []
    skipping_warning_body = False
    for line in stderr.splitlines(keepends=True):
        if skipping_warning_body:
            if line.startswith((" ", "\t")):
                continue
            skipping_warning_body = False
        if _is_resource_tracker_shutdown_warning(line):
            skipping_warning_body = True
            continue
        kept.append(line)
    return "".join(kept)


def _is_resource_tracker_shutdown_warning(line: str) -> bool:
    if "multiprocessing/resource_tracker.py:" not in line:
        return False
    if "UserWarning: resource_tracker:" not in line:
        return False
    if "leaked semaphore objects to clean up at shutdown" in line:
        return True
    return "'/mp-" in line and "No such file or directory" in line


def _write_fake_exl3_toolchain(
    tmp_path: Path,
    *,
    export_py: str,
    sitecustomize_py: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Create minimal fake SparkInfer/torch/cxx modules for spawned worker tests."""
    fake_site = tmp_path / "fake_site"
    (fake_site / "b12x/_lib").mkdir(parents=True)
    torch_log = tmp_path / "torch_imports.log"
    slot_dir = tmp_path / "export-slots"
    slot_dir.mkdir()

    (fake_site / "torch.py").write_text(
        'import os, pathlib\n'
        'with pathlib.Path(os.environ["EXL3_TEST_TORCH_LOG"]).open("a", encoding="utf-8") as fh:\n'
        '    fh.write(f"{os.getpid()}\\n")\n'
        'class _Cuda:\n'
        '    @staticmethod\n'
        '    def get_device_capability(_idx=0): return (12, 1)\n'
        '    @staticmethod\n'
        '    def is_initialized(): return False\n'
        'cuda = _Cuda()\n',
        encoding="utf-8",
    )
    (fake_site / "_pinned_sparkinfer.py").write_text('REVISION = "deadbeef"\n', encoding="utf-8")
    (fake_site / "b12x/__init__.py").write_text("", encoding="utf-8")
    (fake_site / "b12x/_lib/__init__.py").write_text("", encoding="utf-8")
    (fake_site / "b12x/_lib/aot_target.py").write_text(
        'def describe_target(_cap):\n    import torch\n    return _cap\n',
        encoding="utf-8",
    )
    (fake_site / "export_b12x_exl3_aot.py").write_text(export_py, encoding="utf-8")
    if sitecustomize_py is not None:
        (fake_site / "sitecustomize.py").write_text(sitecustomize_py, encoding="utf-8")

    fake_cxx = tmp_path / "fake-cxx"
    fake_cxx.write_text(
        '#!/usr/bin/env python3\n'
        'import pathlib, struct, sys\n'
        'out = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])\n'
        'buf = bytearray(64)\n'
        'buf[0:6] = b"\\x7fELF\\x02\\x01"\n'
        'struct.pack_into("<H", buf, 18, 190)\n'
        'struct.pack_into("<I", buf, 48, 121 << 8)\n'
        'out.write_bytes(bytes(buf))\n',
        encoding="utf-8",
    )
    fake_cxx.chmod(0o755)
    return fake_site, fake_cxx, torch_log, slot_dir


_DEFAULT_EXPORT_PY = (
    'import json, pathlib, struct, time\n'
    'def _fake_cuda_elf():\n'
    '    buf = bytearray(64)\n'
    '    buf[0:6] = b"\\x7fELF\\x02\\x01"\n'
    '    struct.pack_into("<H", buf, 18, 190)\n'
    '    struct.pack_into("<I", buf, 48, 121 << 8)\n'
    '    return bytes(buf)\n'
    'def export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts):\n'
    '    time.sleep(0.05)\n'
    '    raw = pathlib.Path(raw)\n'
    '    raw.mkdir(parents=True, exist_ok=True)\n'
    '    elf = _fake_cuda_elf()\n'
    '    for label in ("v41_exl3_core", "v41_exl3_sum"):\n'
    '        (raw / f"{label}.o").write_bytes(elf)\n'
    '    (raw / "trellis_lut.bin").write_bytes(b"lut")\n'
    '    meta = {"compute": [12, 1], "objects": [{"label": "v41_exl3_core"}, {"label": "v41_exl3_sum"}], "requires_route_preparation": False, "capacity": capacity}\n'
    '    (raw / "v41_exl3.json").write_text(json.dumps(meta))\n'
    '    return meta\n'
)


def _write_pool_runner(
    tmp_path: Path,
    fake_site: Path,
    fake_cxx: Path,
    *,
    jobs: int,
    capacities: list[int],
) -> Path:
    runner = tmp_path / "run_pool.py"
    runner.write_text(
        'import argparse, json, pathlib, sys\n'
        f'sys.path.insert(0, {str(ROOT / "python/tools/aot")!r})\n'
        f'sys.path.insert(1, {str(ROOT / "python/tools/lib")!r})\n'
        'import package_exl3_aot as pkg\n'
        f'sys.path.insert(0, {str(fake_site)!r})\n'
        'if __name__ == "__main__":\n'
        '    args = argparse.Namespace(\n'
        f'        build_dir=pathlib.Path({str(tmp_path / "bdir")!r}),\n'
        '        bits=[4, 5],\n'
        f'        cxx={str(fake_cxx)!r},\n'
        '        cuda_include="/none",\n'
        '        cuda_libdir="/none",\n'
        '        cuda_driver="/none",\n'
        f'        runtime=pathlib.Path({str(tmp_path / "libcute_dsl_runtime.so")!r}),\n'
        '    )\n'
        f'    caps = {capacities!r}\n'
        '    payloads = [\n'
        f'        (args, (12, 1), pathlib.Path({str(tmp_path / "out")!r}) / f"v{{i}}", 2048, 256, cap, 8, "bf16", {{}})\n'
        '        for i, cap in enumerate(caps)\n'
        '    ]\n'
        '    try:\n'
        f'        results = pkg.compile_variants(payloads, jobs={jobs})\n'
        '    except BaseException as exc:\n'
        '        print(json.dumps({"ok": False, "exc_type": type(exc).__name__, "exc_message": str(exc)}))\n'
        '        raise SystemExit(2)\n'
        '    print(json.dumps({"ok": True, "capacities": [r[0]["capacity"] for r in results], "files": [r[1] for r in results]}))\n',
        encoding="utf-8",
    )
    return runner


def _pool_env(fake_site: Path, torch_log: Path, slot_dir: Path, *, jobs: int = 1, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        **minimal_env(),
        "PYTHONPATH": f"{fake_site}:{ROOT / 'python/tools/aot'}:{ROOT / 'python/tools/lib'}",
        "EXL3_TEST_TORCH_LOG": str(torch_log),
        "CUTEAFD_EXPORT_SLOT_DIR": str(slot_dir),
        "CUTEAFD_EXPORT_HOST_SLOT_DIR": str(slot_dir),
        "CUTEAFD_EXPORT_JOBS": str(jobs),
        "CUTEAFD_EXPORT_HOST_WORKERS": str(jobs),
    }
    if extra:
        env.update(extra)
    return env


def test_package_exl3_compile_variant_acquires_export_slot_before_importing_torch(tmp_path):
    """Direct compile_variant() MUST enter export_slot() strictly before importing
    _pinned_sparkinfer, b12x._lib.aot_target, or torch."""
    spec = importlib.util.spec_from_file_location("exl3_slot_pkg", PACKAGE_EXL3)
    assert spec and spec.loader
    pkg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pkg)

    events: list[str] = []

    @contextmanager
    def fake_export_slot():
        events.append("export_slot:enter")
        try:
            yield
        finally:
            events.append("export_slot:exit")

    fake_jobs = ModuleType("_export_jobs")
    fake_jobs.export_slot = fake_export_slot

    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        get_device_capability=lambda _idx: (12, 1),
        is_initialized=lambda: False,
    )

    fake_aot_target = ModuleType("b12x._lib.aot_target")

    def fake_describe_target(cap):
        events.append(f"describe_target:{cap}")

    fake_aot_target.describe_target = fake_describe_target

    real_import = builtins.__import__

    def tracked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch":
            events.append("import:torch")
            return fake_torch
        if name == "b12x._lib.aot_target":
            events.append("import:b12x._lib.aot_target")
            return fake_aot_target
        return real_import(name, globals, locals, fromlist, level)

    def fake_pinned():
        events.append("pinned_sparkinfer")
        return SimpleNamespace(REVISION="deadbeef")

    def fake_compile(_args, _compute, _raw, *_rest):
        events.append("compile_exl3_variant")
        return {"requires_route_preparation": False}, ["v41_exl3.json"]

    args = SimpleNamespace(build_dir=tmp_path)
    payload = (args, (12, 1), tmp_path / "raw", 2048, 256, 16, 8, "bf16", {})

    with patch.dict(sys.modules, {"_export_jobs": fake_jobs}), \
            patch.object(pkg, "_pinned_sparkinfer_module", side_effect=fake_pinned), \
            patch.object(pkg, "_compile_exl3_variant", side_effect=fake_compile), \
            patch.object(builtins, "__import__", side_effect=tracked_import):
        sys.modules.pop("torch", None)
        sys.modules.pop("b12x._lib.aot_target", None)
        meta, runtime_files = pkg.compile_variant(payload)

    assert meta == {"requires_route_preparation": False}
    assert runtime_files == ["v41_exl3.json"]
    assert events[0] == "export_slot:enter", events
    assert events[-1] == "export_slot:exit", events
    assert events.index("export_slot:enter") < events.index("pinned_sparkinfer"), events
    assert events.index("export_slot:enter") < events.index("import:b12x._lib.aot_target"), events
    assert events.index("export_slot:enter") < events.index("import:torch"), events
    assert events.index("export_slot:enter") < events.index("describe_target:(12, 1)"), events
    assert events.index("compile_exl3_variant") < events.index("export_slot:exit"), events


def test_package_exl3_spawned_workers_block_on_export_slot_before_importing_torch(tmp_path):
    """Spawned worker processes in compile_variants():
    1. While the single host /export-slots lock is held externally, spawned workers stay
       blocked in export_slot() and NEVER import torch.
    2. With 2 spawned workers competing for 1 slot across 3 payloads, only 1 worker ever
       imports torch (reused across all 3 payloads) while the blocked second worker NEVER
       imports torch and is terminated cleanly on pool completion without stalling.
    """
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path, export_py=_DEFAULT_EXPORT_PY
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 32, 64])
    env = _pool_env(fake_site, torch_log, slot_dir, jobs=1)

    with (slot_dir / "0.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.Popen(
            [sys.executable, str(runner)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(0.4)
        assert proc.poll() is None, proc.stderr.read()
        assert not torch_log.exists(), f"blocked worker imported torch before export_slot: {torch_log.read_text()}"
        fcntl.flock(held, fcntl.LOCK_UN)

    out, err = proc.communicate(timeout=20)
    assert proc.returncode == 0, (out, err)
    parsed = json.loads(out.strip())
    assert parsed["ok"] is True
    assert parsed["capacities"] == [16, 32, 64]
    torch_pids = torch_log.read_text(encoding="utf-8").splitlines()
    assert len(set(torch_pids)) == 1, f"expected 1 worker importing torch, saw PIDs: {torch_pids}"


def test_package_exl3_worker_normal_exception_preserves_traceback_and_variant(tmp_path):
    """A failing variant must raise RuntimeError in the parent with the variant
    identity, exception type, message, and full worker traceback (including the
    exact failing function and source file in the worker)."""
    failing_export = (
        _DEFAULT_EXPORT_PY
        + '\ndef _explode_variant(capacity):\n'
        '    raise ValueError(f"variant capacity={capacity} failed")\n'
        '_orig_export = export\n'
        'def export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts):\n'
        '    if capacity == 32:\n'
        '        _explode_variant(capacity)\n'
        '    return _orig_export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts)\n'
    )
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path, export_py=failing_export
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 32, 64])
    env = _pool_env(fake_site, torch_log, slot_dir, jobs=2)

    proc = subprocess.run(
        [sys.executable, str(runner)],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is False
    assert parsed["exc_type"] == "RuntimeError"
    msg = parsed["exc_message"]
    assert "variant[1]" in msg, msg
    assert "capacity=32" in msg, msg
    assert "ValueError: variant capacity=32 failed" in msg, msg
    assert "Worker traceback:" in msg, msg
    assert "Traceback (most recent call last):" in msg, msg
    assert "_explode_variant" in msg, msg
    assert "export_b12x_exl3_aot.py" in msg, msg
    assert "exited before completing all variants" not in msg, msg
    assert _pool_stderr_without_resource_tracker_warnings(proc.stderr) == "", proc.stderr


def test_package_exl3_worker_unpicklable_exception_preserves_traceback_and_variant(tmp_path):
    """An unpicklable exception (local class + threading.Lock + lambda) raised
    inside a worker MUST still transmit its type, message, and full worker
    traceback as text without failing the multiprocessing Queue feeder thread
    or degrading to 'EXL3 worker pool exited before completing all variants'."""
    unpicklable_export = (
        _DEFAULT_EXPORT_PY
        + '\nimport pickle, threading\n'
        'def _raise_unpicklable_error(capacity):\n'
        '    class LocalUnpicklableError(Exception):\n'
        '        def __init__(self, msg):\n'
        '            super().__init__(msg)\n'
        '            self.lock = threading.Lock()\n'
        '            self.fn = lambda x: x\n'
        '    exc = LocalUnpicklableError(f"cannot pickle variant capacity={capacity}")\n'
        '    try:\n'
        '        pickle.dumps(exc)\n'
        '    except Exception:\n'
        '        pass\n'
        '    else:\n'
        '        raise AssertionError("test bug: expected LocalUnpicklableError to be unpicklable")\n'
        '    raise exc\n'
        '_orig_export = export\n'
        'def export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts):\n'
        '    if capacity == 64:\n'
        '        _raise_unpicklable_error(capacity)\n'
        '    return _orig_export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts)\n'
    )
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path, export_py=unpicklable_export
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 64])
    env = _pool_env(fake_site, torch_log, slot_dir, jobs=2)

    proc = subprocess.run(
        [sys.executable, str(runner)],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is False
    assert parsed["exc_type"] == "RuntimeError"
    msg = parsed["exc_message"]
    assert "variant[1]" in msg, msg
    assert "capacity=64" in msg, msg
    assert "LocalUnpicklableError" in msg, msg
    assert "cannot pickle variant capacity=64" in msg, msg
    assert "Worker traceback:" in msg, msg
    assert "Traceback (most recent call last):" in msg, msg
    assert "_raise_unpicklable_error" in msg, msg
    assert "export_b12x_exl3_aot.py" in msg, msg
    assert "exited before completing all variants" not in msg, msg
    assert "PicklingError" not in proc.stderr, proc.stderr
    assert "Can't pickle" not in proc.stderr, proc.stderr
    assert _pool_stderr_without_resource_tracker_warnings(proc.stderr) == "", proc.stderr


_FAST_TIMEOUT_SITECUSTOMIZE = (
    'from contextlib import contextmanager\n'
    'import fcntl, os, pathlib, sys, time\n'
    'from types import ModuleType\n'
    '\n'
    'timeout_raw = os.environ.get("EXL3_TEST_SLOT_TIMEOUT_S")\n'
    'if timeout_raw:\n'
    '    timeout_s = float(timeout_raw)\n'
    '    log_path = os.environ.get("EXL3_TEST_SLOT_TIMEOUT_LOG")\n'
    '    mod = ModuleType("_export_jobs")\n'
    '    @contextmanager\n'
    '    def _fast_slot(root, count):\n'
    '        root = pathlib.Path(root)\n'
    '        root.mkdir(parents=True, exist_ok=True)\n'
    '        deadline = time.monotonic() + timeout_s\n'
    '        while True:\n'
    '            for slot in range(count):\n'
    '                handle = (root / f"{slot}.lock").open("a")\n'
    '                try:\n'
    '                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
    '                except BlockingIOError:\n'
    '                    handle.close()\n'
    '                    continue\n'
    '                try:\n'
    '                    yield\n'
    '                finally:\n'
    '                    handle.close()\n'
    '                return\n'
    '            if time.monotonic() >= deadline:\n'
    '                if log_path:\n'
    '                    with pathlib.Path(log_path).open("a", encoding="utf-8") as fh:\n'
    '                        fh.write(f"{os.getpid()}\\n")\n'
    '                raise TimeoutError("AOT variant waited 7200s for an export slot")\n'
    '            time.sleep(0.01)\n'
    '    @contextmanager\n'
    '    def export_slot():\n'
    '        root = os.environ["CUTEAFD_EXPORT_SLOT_DIR"]\n'
    '        count = int(os.environ.get("CUTEAFD_EXPORT_JOBS", "1"))\n'
    '        with _fast_slot(root, count):\n'
    '            yield\n'
    '    mod.export_slot = export_slot\n'
    '    sys.modules["_export_jobs"] = mod\n'
)


def test_package_exl3_sibling_slot_timeout_tolerated_while_active_worker_finishes(tmp_path):
    """When one worker acquires a lifetime slot and works through all variants,
    a sibling worker that hits export_slot() TimeoutError exits cleanly without
    taking down the target."""
    # Hold the active worker inside the first variant until the blocked sibling
    # has deterministically recorded its slot TimeoutError, eliminating any
    # timing race under host CPU load.
    barrier_export = (
        _DEFAULT_EXPORT_PY
        + '\nimport os\n'
        '_orig_export = export\n'
        'def export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts):\n'
        '    if capacity == 16:\n'
        '        log = pathlib.Path(os.environ["EXL3_TEST_SLOT_TIMEOUT_LOG"])\n'
        '        deadline = time.monotonic() + 10.0\n'
        '        while not log.exists() and time.monotonic() < deadline:\n'
        '            time.sleep(0.01)\n'
        '        assert log.exists(), "sibling worker did not record slot timeout in time"\n'
        '    return _orig_export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts)\n'
    )
    timeout_log = tmp_path / "slot_timeouts.log"
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path,
        export_py=barrier_export,
        sitecustomize_py=_FAST_TIMEOUT_SITECUSTOMIZE,
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 32, 64])
    env = _pool_env(
        fake_site,
        torch_log,
        slot_dir,
        jobs=1,
        extra={
            "EXL3_TEST_SLOT_TIMEOUT_S": "0.05",
            "EXL3_TEST_SLOT_TIMEOUT_LOG": str(timeout_log),
        },
    )

    proc = subprocess.run(
        [sys.executable, str(runner)],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is True
    assert parsed["capacities"] == [16, 32, 64]

    # Verify worker 2 actually hit TimeoutError while worker 1 held the slot,
    # and only worker 1 ever imported torch.
    assert timeout_log.exists(), "expected blocked sibling worker to hit slot TimeoutError"
    timed_out_pids = set(timeout_log.read_text(encoding="utf-8").splitlines())
    torch_pids = set(torch_log.read_text(encoding="utf-8").splitlines())
    assert len(timed_out_pids) == 1, timed_out_pids
    assert len(torch_pids) == 1, torch_pids
    assert timed_out_pids.isdisjoint(torch_pids), (timed_out_pids, torch_pids)


def test_package_exl3_all_workers_slot_timeout_raises_timeout_error(tmp_path):
    """When ALL workers hit export_slot() TimeoutError and zero workers ever
    acquired a slot, compile_variants() raises TimeoutError cleanly with the
    worker traceback and zero Torch imports."""
    timeout_log = tmp_path / "slot_timeouts.log"
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path,
        export_py=_DEFAULT_EXPORT_PY,
        sitecustomize_py=_FAST_TIMEOUT_SITECUSTOMIZE,
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 32])
    env = _pool_env(
        fake_site,
        torch_log,
        slot_dir,
        jobs=1,
        extra={
            "EXL3_TEST_SLOT_TIMEOUT_S": "0.08",
            "EXL3_TEST_SLOT_TIMEOUT_LOG": str(timeout_log),
        },
    )

    with (slot_dir / "0.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.run(
            [sys.executable, str(runner)],
            env=env, capture_output=True, text=True, timeout=20,
        )

    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is False
    assert parsed["exc_type"] == "TimeoutError", parsed
    msg = parsed["exc_message"]
    assert "0 workers acquired a slot" in msg, msg
    assert "AOT variant waited 7200s for an export slot" in msg, msg
    assert "Worker traceback:" in msg, msg
    assert not torch_log.exists(), f"timed-out workers must never import torch: {torch_log.read_text()}"
    timed_out_pids = set(timeout_log.read_text(encoding="utf-8").splitlines())
    assert len(timed_out_pids) == 2, timed_out_pids


def test_package_exl3_variant_timeout_error_inside_compile_is_reported_as_variant_failure(tmp_path):
    """A TimeoutError raised inside compile_variant() AFTER acquiring a slot
    must fail the target immediately as a variant RuntimeError with traceback,
    not be misclassified as a benign sibling slot timeout."""
    timeout_inside_compile = (
        _DEFAULT_EXPORT_PY
        + '\ndef _compiler_timeout():\n'
        '    raise TimeoutError("nvcc step timed out")\n'
        '_orig_export = export\n'
        'def export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts):\n'
        '    if capacity == 16:\n'
        '        _compiler_timeout()\n'
        '    return _orig_export(raw, width, experts, capacity, bits, routing, topk, dtype, **_opts)\n'
    )
    fake_site, fake_cxx, torch_log, slot_dir = _write_fake_exl3_toolchain(
        tmp_path, export_py=timeout_inside_compile
    )
    runner = _write_pool_runner(tmp_path, fake_site, fake_cxx, jobs=2, capacities=[16, 32])
    env = _pool_env(fake_site, torch_log, slot_dir, jobs=2)

    proc = subprocess.run(
        [sys.executable, str(runner)],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is False
    assert parsed["exc_type"] == "RuntimeError", parsed
    msg = parsed["exc_message"]
    assert "variant[0]" in msg, msg
    assert "TimeoutError: nvcc step timed out" in msg, msg
    assert "_compiler_timeout" in msg, msg
    assert "Worker traceback:" in msg, msg
