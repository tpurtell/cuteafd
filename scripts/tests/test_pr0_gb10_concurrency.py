"""PR 0 (#1719) regression tests for GB10 concurrency fixes:
1. scripts/build/host-isa.sh: cuteafd_build_parallelism clamps explicit caller jobs to [1, cores].
2. scripts/build/build-cache-plan.py: omits CUTEAFD_EXPORT_HOST_WORKERS by default so
   _export_jobs.host_worker_cap() governs dynamically, while forwarding explicit overrides.
3. python/tools/aot/package_exl3_aot.py: reserves /export-slots strictly BEFORE importing
   torch/cutlass/b12x (both in direct compile_variant and in spawned worker pools).
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOST_ISA = ROOT / "scripts/build/host-isa.sh"
CACHE_PLAN = ROOT / "scripts/build/build-cache-plan.py"
PACKAGE_EXL3 = ROOT / "python/tools/aot/package_exl3_aot.py"


def _run_host_isa(body: str, *, arch: str = "aarch64", env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    script = (
        "set -euo pipefail\n"
        f'uname() {{ printf "%s\\n" {arch}; }}\n'
        f'source {str(HOST_ISA)!r}\n'
        "cuteafd_performance_cores() { echo 10; }\n"
        f"{body}\n"
    )
    return subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), **(env or {})},
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "cmake_in,cargo_in,expected",
    [
        (None, None, "10 10"),
        ("", "", "10 10"),
        ("1", "2", "1 2"),
        ("1", None, "1 10"),
        (None, "4", "10 4"),
        ("10", "10", "10 10"),
        ("16", "999", "10 10"),
        ("0", "0", "1 1"),
        ("08", "03", "8 3"),
    ],
)
def test_host_isa_build_parallelism_clamps_explicit_values_and_defaults_to_cores(cmake_in, cargo_in, expected):
    env: dict[str, str] = {}
    unset_parts = []
    if cmake_in is None:
        unset_parts.append("CMAKE_BUILD_PARALLEL_LEVEL")
    else:
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = cmake_in
    if cargo_in is None:
        unset_parts.append("CARGO_BUILD_JOBS")
    else:
        env["CARGO_BUILD_JOBS"] = cargo_in
    unset_cmd = f"unset {' '.join(unset_parts)}; " if unset_parts else ""
    res = _run_host_isa(
        f'{unset_cmd}cuteafd_build_parallelism; echo "$CMAKE_BUILD_PARALLEL_LEVEL $CARGO_BUILD_JOBS"',
        arch="aarch64",
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == expected


def test_host_isa_build_parallelism_leaves_x86_64_unchanged():
    res = _run_host_isa(
        'cuteafd_build_parallelism; echo "$CMAKE_BUILD_PARALLEL_LEVEL $CARGO_BUILD_JOBS"',
        arch="x86_64",
        env={"CMAKE_BUILD_PARALLEL_LEVEL": "32", "CARGO_BUILD_JOBS": "24"},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "32 24"


def _load_cache_plan():
    spec = importlib.util.spec_from_file_location("pr0_cache_plan", CACHE_PLAN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_cache_plan_omits_export_host_workers_by_default_and_forwards_explicit_override(
    tmp_path, monkeypatch, capsys
):
    plan = _load_cache_plan()
    monkeypatch.setattr(plan, "nvme_cache", lambda path: None)
    monkeypatch.setattr(plan.filesystem, "check_path", lambda path: None)
    monkeypatch.setenv("CUTEAFD_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("CUTEAFD_BUILD_CACHES", "off")

    def render_env() -> dict[str, str]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build-cache-plan.py",
                "--build-root", str(tmp_path / "build"),
                "--container-home", "/wip/home",
                "--toolchain", "deadbeef",
                "--arch", "aarch64",
            ],
        )
        assert plan.main() == 0
        args = capsys.readouterr().out.splitlines()
        return dict(args[i + 1].split("=", 1) for i, tok in enumerate(args) if tok == "-e")

    # 1. Unset -> omitted so _export_jobs.host_worker_cap() computes dynamically from RAM & cores.
    monkeypatch.delenv("CUTEAFD_EXPORT_HOST_WORKERS", raising=False)
    env_unset = render_env()
    assert env_unset["CUTEAFD_EXPORT_HOST_SLOT_DIR"] == "/export-slots"
    assert "CUTEAFD_EXPORT_HOST_WORKERS" not in env_unset

    # 2. Empty/whitespace -> also omitted.
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", "   ")
    env_empty = render_env()
    assert "CUTEAFD_EXPORT_HOST_WORKERS" not in env_empty

    # 3. Explicit positive caller override -> forwarded cleanly.
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", "6")
    env_explicit = render_env()
    assert env_explicit["CUTEAFD_EXPORT_HOST_WORKERS"] == "6"

    # 4. Invalid explicit values -> fail closed with ValueError.
    for bad in ("0", "-2", "abc"):
        monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", bad)
        with pytest.raises(ValueError, match="CUTEAFD_EXPORT_HOST_WORKERS"):
            render_env()


def test_package_exl3_compile_variant_acquires_export_slot_before_importing_torch(tmp_path):
    """Direct compile_variant() MUST enter export_slot() strictly before importing
    _pinned_sparkinfer, b12x._lib.aot_target, or torch."""
    spec = importlib.util.spec_from_file_location("pr0_pkg_exl3", PACKAGE_EXL3)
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
       blocked in export_slot() and NEVER import torch (~1.5-2.2 GiB saved per waiting worker).
    2. With 2 spawned workers competing for 1 slot across 3 payloads, only 1 worker ever
       imports torch (reused across all 3 payloads) while the blocked second worker NEVER
       imports torch and is terminated cleanly on pool completion without stalling.
    """
    fake_site = tmp_path / "fake_site"
    (fake_site / "b12x/_lib").mkdir(parents=True)
    torch_log = tmp_path / "torch_imports.log"
    slot_dir = tmp_path / "export-slots"
    slot_dir.mkdir()

    # Fake torch records PID on import (proving whether a worker ever ran `import torch`).
    (fake_site / "torch.py").write_text(
        'import os, pathlib\n'
        'with pathlib.Path(os.environ["PR0_TORCH_LOG"]).open("a", encoding="utf-8") as fh:\n'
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
    (fake_site / "export_b12x_exl3_aot.py").write_text(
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
        '    meta = {"compute": [12, 1], "objects": [{"label": "v41_exl3_core"}, {"label": "v41_exl3_sum"}], "requires_route_preparation": False}\n'
        '    (raw / "v41_exl3.json").write_text(json.dumps(meta))\n'
        '    return meta\n',
        encoding="utf-8",
    )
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

    runner = tmp_path / "run_pool.py"
    runner.write_text(
        'import argparse, json, pathlib, sys\n'
        f'sys.path.insert(0, {str(ROOT / "python/tools/aot")!r})\n'
        f'sys.path.insert(1, {str(ROOT / "python/tools/lib")!r})\n'
        'import package_exl3_aot as pkg\n'
        # Insert fake_site at index 0 AFTER importing package_exl3_aot (which prepends python/tools/lib).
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
        '    payloads = [\n'
        f'        (args, (12, 1), pathlib.Path({str(tmp_path / "out")!r}) / f"v{{i}}", 2048, 256, 16, 8, "bf16", {{}})\n'
        '        for i in range(3)\n'
        '    ]\n'
        '    results = pkg.compile_variants(payloads, jobs=2)\n'
        '    print(json.dumps([r[1] for r in results]))\n',
        encoding="utf-8",
    )

    env = {
        **minimal_env(),
        "PYTHONPATH": f"{fake_site}:{ROOT / 'python/tools/aot'}:{ROOT / 'python/tools/lib'}",
        "PR0_TORCH_LOG": str(torch_log),
        "CUTEAFD_EXPORT_SLOT_DIR": str(slot_dir),
        "CUTEAFD_EXPORT_HOST_SLOT_DIR": str(slot_dir),
        "CUTEAFD_EXPORT_JOBS": "1",
        "CUTEAFD_EXPORT_HOST_WORKERS": "1",
    }

    # Hold the single export slot 0.lock externally before launching the 2-worker pool.
    with (slot_dir / "0.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.Popen(
            [sys.executable, str(runner)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        # Wait long enough for both spawned workers to start and block on export_slot().
        time.sleep(0.5)
        assert proc.poll() is None, proc.stderr.read()
        assert not torch_log.exists(), f"blocked worker imported torch before export_slot: {torch_log.read_text()}"
        # Release the external slot -> exactly ONE worker acquires it, imports torch once,
        # finishes all 3 variants, and terminates the still-blocked second worker cleanly!
        fcntl.flock(held, fcntl.LOCK_UN)

    out, err = proc.communicate(timeout=20)
    assert proc.returncode == 0, (out, err)
    parsed = json.loads(out.strip())
    assert len(parsed) == 3
    torch_pids = torch_log.read_text(encoding="utf-8").splitlines()
    # Exactly 1 worker process ever imported torch (the blocked 2nd worker NEVER imported torch!).
    assert len(set(torch_pids)) == 1, f"expected 1 worker importing torch, saw PIDs: {torch_pids}"
