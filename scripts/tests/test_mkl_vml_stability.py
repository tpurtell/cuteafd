#!/usr/bin/env python3
"""Multi-threaded PyTorch/MKL VML fresh-process stability regression test (#825).

Exercise first-use VML dispatch in fresh processes. On NGC 26.05 amd64 with
mkl==2021.1.1, concurrent ATen threads can crash in mkl_vml_serv_LoadFunctions.

Ordinary pytest runs only test the gate logic. Inside the candidate amd64
image, set CUTEAFD_REQUIRE_MKL_VML_FIX=1 for pytest or run directly with

    python3 scripts/tests/test_mkl_vml_stability.py --require-fixed --runs 40

For a diagnostic baseline, omit --require-fixed. Add --keep-env to measure
the MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1 workaround.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import signal
import subprocess
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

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


def installed_distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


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
    return max(2, min(cpus, 24))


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
        for key in ("MKL_DOMAIN_NUM_THREADS", "MKL_THREADING_LAYER", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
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


def require_fixed_stack() -> None:
    """The strict amd64 gate requires all image pins and an importable Torch."""
    if platform.machine() != "x86_64":
        raise ValueError("strict MKL qualification requires an amd64 image")
    for package in ("torch", *LOCKSTEP_MKL_PACKAGES):
        version = installed_distribution_version(package)
        if not version:
            raise ValueError(f"missing {package} distribution metadata")
        if package != "torch" and version != "2021.4.0":
            raise ValueError(f"expected {package}==2021.4.0, found {version}")
    import torch  # noqa: F401


class TestMklVml(TestCase):
    @patch("platform.machine", return_value="x86_64")
    def test_strict_gate_rejects_missing_metadata(self, _machine):
        for missing in ("torch", *LOCKSTEP_MKL_PACKAGES):
            with self.subTest(missing=missing):
                def version(name):
                    if name == missing:
                        raise importlib.metadata.PackageNotFoundError(name)
                    return "2021.4.0"

                with patch("importlib.metadata.version", side_effect=version):
                    with self.assertRaisesRegex(ValueError, f"missing {missing} distribution metadata"):
                        require_fixed_stack()

    @patch("platform.machine", return_value="x86_64")
    def test_strict_gate_rejects_mismatched_pins(self, _machine):
        for package in LOCKSTEP_MKL_PACKAGES:
            with self.subTest(package=package):
                def version(name):
                    return "2021.1.1" if name == package else "2021.4.0"

                with patch("importlib.metadata.version", side_effect=version):
                    with self.assertRaisesRegex(ValueError, f"expected {package}==2021.4.0"):
                        require_fixed_stack()

    @skipUnless(installed_distribution_version("mkl") == "2021.1.1", "only the image with the affected MKL")
    def test_the_affected_image_starts_python_with_the_setting(self):
        """#1249: in the environment this process started with, so before any import of torch.
        A container started without scripts/build/cuteafd-dev.sh or sparkinfer-suite needs it too."""
        with open("/proc/self/environ", "rb") as start:
            self.assertIn(b"MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1", start.read().split(b"\0"))

    @skipUnless(os.environ.get("CUTEAFD_REQUIRE_MKL_VML_FIX") == "1", "opt-in image qualification")
    def test_mkl_vml_fresh_process_multithread_stability(self):
        require_fixed_stack()
        failures = run_vml_stress(runs=20)
        self.assertFalse(failures, f"{len(failures)}/20 VML runs failed: {failures[:3]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=40, help="number of fresh child processes (default: 40)")
    parser.add_argument("--threads", type=int, default=None, help="ATen thread count (default: CPU count clamped to 2-24)")
    parser.add_argument(
        "--require-fixed",
        action="store_true",
        help="require the x86_64 image MKL pins and Torch metadata",
    )
    parser.add_argument(
        "--keep-env",
        action="store_true",
        help="preserve ambient MKL_DOMAIN_NUM_THREADS / MKL_THREADING_LAYER instead of scrubbing",
    )
    args = parser.parse_args()
    if args.runs < 1 or (args.threads is not None and args.threads < 1):
        parser.error("--runs and --threads must be positive")
    if args.require_fixed and (args.keep_env or (args.threads or default_stress_threads()) < 2):
        parser.error("--require-fixed needs multiple threads and a scrubbed environment")

    arch = platform.machine()
    try:
        if args.require_fixed:
            require_fixed_stack()
        else:
            import torch  # noqa: F401
    except (ImportError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    mkl_ver = installed_distribution_version("mkl")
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
