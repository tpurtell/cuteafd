#!/usr/bin/env python3
"""Multi-threaded PyTorch/MKL VML fresh-process stability regression test (#825).

Reproduces the NGC 26.05 amd64 `mkl==2021.1.1` race in `mkl_vml_serv_LoadFunctions`
(`libmkl_gnu_thread.so.1`), where concurrent ATen OpenMP threads on the first
multi-threaded `torch.exp`/`torch.cos` dereference NULL VML pointers (`SIGSEGV`)
in ~50% of fresh processes, and verifies `mkl==2021.4.0` eliminates it completely.

Runs in three modes:
- Host `gate-venv` (no `torch`): pure-Python helper tests pass; live VML stress skips.
- Pre-v10 unpatched container (`mkl==2021.1.1`):
  * skips cleanly under pytest unless `CUTEAFD_REQUIRE_MKL_VML_FIX=1` (fails) or
    `MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1` is active (verifies workaround).
- Patched container (`mkl==2021.4.0`) or standalone CLI:
  `python3 scripts/tests/test_mkl_vml_stability.py --require-fixed --runs 40`
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import re
import signal
import subprocess
import sys

import pytest

MIN_FIXED_MKL_VERSION = (2021, 4, 0)
MAX_ABI_EXCLUSIVE_MKL_VERSION = (2022, 0, 0)
LOCKSTEP_MKL_PACKAGES = ("mkl", "mkl-devel", "mkl-include")

# Fresh-process body exercising the exact multi-threaded VML ops from #825.
_CHILD_BODY = r"""
import math, sys, torch
threads = int(sys.argv[1])
torch.set_num_threads(threads)
x = torch.linspace(-2.0, 2.0, 1750 * 8192, dtype=torch.float32).reshape(1750, 8192)
y_exp = x.exp()
y_cos = x.double().cos()
y_sig = x.sigmoid()
y_sp = torch.nn.functional.softplus(x)
if not (torch.isfinite(y_exp).all() and torch.isfinite(y_cos).all()
        and torch.isfinite(y_sig).all() and torch.isfinite(y_sp).all()):
    raise RuntimeError("non-finite VML output")
if abs(float(y_exp[0, 0]) - math.exp(-2.0)) > 1e-5:
    raise RuntimeError(f"unexpected exp(-2.0): {float(y_exp[0, 0])}")
if abs(float(y_cos[0, 0]) - math.cos(-2.0)) > 1e-12:
    raise RuntimeError(f"unexpected cos(-2.0): {float(y_cos[0, 0])}")
print("ok", flush=True)
"""


def parse_version_tuple(version: str) -> tuple[int, ...]:
    parts = [int(part) for part in re.findall(r"\d+", version)]
    if not parts:
        raise ValueError(f"cannot parse version: {version!r}")
    return tuple(parts)


def installed_distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def vml_workaround_active(env: dict[str, str]) -> bool:
    """True when ambient MKL env vars disable multi-threaded VML or MKL threading."""
    if env.get("MKL_THREADING_LAYER", "").strip().upper() == "SEQUENTIAL":
        return True
    domains = env.get("MKL_DOMAIN_NUM_THREADS", "")
    for item in re.split(r"[\s,;]+", domains.strip()):
        if not item:
            continue
        key, sep, val = item.partition("=")
        if sep and key.strip().upper() == "MKL_DOMAIN_VML" and val.strip() == "1":
            return True
    return False


def _format_returncode(rc: int) -> str:
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
        except ValueError:
            name = f"SIG{-rc}"
        return f"{rc} ({name})"
    return str(rc)


def default_stress_threads() -> int:
    cpus = os.cpu_count() or 8
    return min(cpus, 24)


def run_vml_stress(
    *,
    runs: int = 20,
    threads: int | None = None,
    scrub_workaround: bool = True,
    timeout: int = 60,
) -> list[dict[str, object]]:
    """Run `runs` fresh child Python processes executing multi-threaded VML ops."""
    if runs <= 0:
        raise ValueError("runs must be positive")
    nthreads = default_stress_threads() if threads is None else threads
    if nthreads <= 0:
        raise ValueError("threads must be positive")

    child_env = dict(os.environ)
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    if scrub_workaround:
        for key in ("MKL_DOMAIN_NUM_THREADS", "MKL_THREADING_LAYER", "OMP_NUM_THREADS"):
            child_env.pop(key, None)

    failures: list[dict[str, object]] = []
    for idx in range(runs):
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_BODY, str(nthreads)],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout_tail = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode != 0 or stdout_tail != "ok":
            failures.append(
                {
                    "run": idx,
                    "returncode": proc.returncode,
                    "status": _format_returncode(proc.returncode),
                    "stdout": proc.stdout[-300:],
                    "stderr": proc.stderr[-300:],
                }
            )
    return failures


def test_mkl_vml_version_and_workaround_helpers():
    assert parse_version_tuple("2021.1.1") < MIN_FIXED_MKL_VERSION
    assert MIN_FIXED_MKL_VERSION <= parse_version_tuple("2021.4.0") < MAX_ABI_EXCLUSIVE_MKL_VERSION
    assert parse_version_tuple("2022.0.0") >= MAX_ABI_EXCLUSIVE_MKL_VERSION

    assert not vml_workaround_active({})
    assert not vml_workaround_active({"MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_VML=2"})
    assert not vml_workaround_active({"MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_BLAS=1"})
    assert vml_workaround_active({"MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_VML=1"})
    assert vml_workaround_active({"MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_BLAS=8,MKL_DOMAIN_VML=1"})
    assert vml_workaround_active({"MKL_THREADING_LAYER": "SEQUENTIAL"})


def test_mkl_vml_fresh_process_multithread_stability():
    pytest.importorskip("torch")
    arch = platform.machine()
    mkl_ver = installed_distribution_version("mkl")

    if arch == "x86_64" and mkl_ver is not None:
        parsed = parse_version_tuple(mkl_ver)
        assert parsed < MAX_ABI_EXCLUSIVE_MKL_VERSION, (
            f"mkl=={mkl_ver} breaks NGC PyTorch .so.1 SONAME ABI (must stay < 2022)"
        )
        if parsed < MIN_FIXED_MKL_VERSION:
            if os.environ.get("CUTEAFD_REQUIRE_MKL_VML_FIX") == "1":
                pytest.fail(
                    f"mkl=={mkl_ver} has unsynchronized mkl_vml_serv_LoadFunctions race (#825); "
                    "expected mkl==2021.4.0"
                )
            if vml_workaround_active(os.environ):
                failures = run_vml_stress(runs=12, scrub_workaround=False)
                assert not failures, f"VML stress failed under MKL workaround: {failures[:3]}"
                return
            pytest.skip(
                f"unpatched mkl=={mkl_ver} in pre-v10 dev image (#825); "
                "rebuild with Dockerfile.dev mkl==2021.4.0 or set MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1"
            )

        for pkg in LOCKSTEP_MKL_PACKAGES:
            ver = installed_distribution_version(pkg)
            if ver is not None:
                assert ver == mkl_ver, f"{pkg}=={ver} out of lockstep with mkl=={mkl_ver}"

        failures = run_vml_stress(runs=20, scrub_workaround=True)
        assert not failures, (
            f"{len(failures)}/20 fresh multi-threaded VML runs crashed on mkl=={mkl_ver}: {failures[:3]}"
        )
        return

    # Non-x86_64 (arm64/Spark) or non-MKL PyTorch build: run a short smoke check.
    failures = run_vml_stress(runs=4, scrub_workaround=False)
    assert not failures, f"multi-threaded VML smoke failed on {arch}: {failures[:3]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40, help="number of fresh child processes (default: 40)")
    parser.add_argument("--threads", type=int, default=None, help="ATen thread count (default: min(cpus, 24))")
    parser.add_argument(
        "--require-fixed",
        action="store_true",
        help="fail if x86_64 mkl version is < 2021.4.0 or >= 2022.0.0",
    )
    parser.add_argument(
        "--keep-env",
        action="store_true",
        help="preserve ambient MKL_DOMAIN_NUM_THREADS / MKL_THREADING_LAYER instead of scrubbing",
    )
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        print(f"ERROR: torch is required to run VML stress test: {exc}", file=sys.stderr)
        return 2

    arch = platform.machine()
    mkl_ver = installed_distribution_version("mkl")
    if args.require_fixed and arch == "x86_64":
        if mkl_ver is None:
            print("ERROR: expected mkl==2021.4.0 on x86_64, but mkl is not installed", file=sys.stderr)
            return 1
        parsed = parse_version_tuple(mkl_ver)
        if not (MIN_FIXED_MKL_VERSION <= parsed < MAX_ABI_EXCLUSIVE_MKL_VERSION):
            print(
                f"ERROR: mkl=={mkl_ver} does not satisfy >=2021.4.0,<2022.0.0 (#825)",
                file=sys.stderr,
            )
            return 1
        for pkg in LOCKSTEP_MKL_PACKAGES:
            ver = installed_distribution_version(pkg)
            if ver is not None and ver != mkl_ver:
                print(f"ERROR: {pkg}=={ver} out of lockstep with mkl=={mkl_ver}", file=sys.stderr)
                return 1

    threads = default_stress_threads() if args.threads is None else args.threads
    failures = run_vml_stress(runs=args.runs, threads=threads, scrub_workaround=not args.keep_env)
    passed = args.runs - len(failures)
    print(
        f"arch={arch} mkl={mkl_ver or 'none'} threads={threads} "
        f"scrub_workaround={not args.keep_env} passed={passed}/{args.runs}",
        flush=True,
    )
    if failures:
        for item in failures[:5]:
            print(f"  FAIL run={item['run']} status={item['status']} stderr={item['stderr']!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
