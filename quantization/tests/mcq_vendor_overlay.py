"""A test module of the Qwen4 MoE adapter, run in its own process on the vendor Transformers 5.26.0.

The adapter runs the vendor Transformers 5.26.0, which the pinned fork that the rest of the MCQ suite imports does not
carry. Collected with the suite, such a module holds one test that re-runs the module with the overlay first on
``PYTHONPATH`` and the fork's ``third_party/transformers/src`` removed; in that run (``inner()``) the module's own tests
are collected. The overlay is the directory ``quantization/mcq/adapters/qwen4_moe_vendor.sh DIR`` installs (from
``qwen4_moe.requirements.txt``), named by ``MCQ_QWEN4_MOE_OVERLAY``; without it the test skips.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

OVERLAY, INNER = "MCQ_QWEN4_MOE_OVERLAY", "MCQ_QWEN4_MOE_INNER"


def inner():
    """Whether this process is the re-run on the overlay, where a module's own tests are collected."""
    return os.environ.get(INNER) == "1"


def run_on_overlay(module, tmp_path):
    """Run the test module ``module`` (its ``__file__``) on the overlay; skip without one."""
    overlay = os.environ.get(OVERLAY)
    if not overlay or not (Path(overlay) / "transformers/models/qwen4_moe/modeling_qwen4_moe.py").is_file():
        pytest.skip(f"the Transformers 5.26.0 overlay is not materialized: run "
                    f"quantization/mcq/adapters/qwen4_moe_vendor.sh DIR and set {OVERLAY}=DIR")
    path = [overlay, *(entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                       if entry and not entry.rstrip("/").endswith("third_party/transformers/src"))]
    thread_env = {
        key: os.environ.get(key, "1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-p", "no:randomly",
         "-o", "addopts=", "--basetemp", str(tmp_path / "inner"), module],
        # The checkpoint tokenizer is remote code: Transformers copies it into a writable module cache.
        env=dict(minimal_env(), **thread_env, PYTHONPATH=os.pathsep.join(path),
                 HF_MODULES_CACHE=str(tmp_path / "modules"), **{INNER: "1"}),
        stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-12000:] + result.stderr[-4000:]
