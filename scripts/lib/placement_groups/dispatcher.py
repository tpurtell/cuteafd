"""Dispatch one admitted CPU process per group and target, then bind reviewed declarations."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
import sys

from . import queries, sources
from .native_trace import Trace

ROOT = sources.ROOT


def bootstrap():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("CUTEAFD_BUILD_KIND") != "development":
        raise ValueError("native placement discovery requires an admitted CPU build kind")
    if "scripts.lib.placement_groups.compiler" in sys.modules:
        raise ValueError("placement compiler requires a fresh process")
    sys.path[:0] = [str(ROOT / "python/tools/lib"), str(ROOT / "python/tools/aot")]
    import _pinned_sparkinfer as pin
    if not pin.SOURCE.samefile(ROOT / sources.FORK) or not pin.LOCK.samefile(ROOT / sources.LOCK):
        raise ValueError("native placement requires the selected checkout")
    # Warm only the backend cache key before recipe tracing. The pinned
    # bootstrap verifies this entire fork, including all fingerprint inputs.
    from b12x._lib.compiler import b12x_package_fingerprint
    b12x_package_fingerprint()
    return pin


@contextmanager
def _worker_trace(expected):
    # The grouped worker owns every export and must see each IR generation.
    # Import inside the trace so both phases declare the selected guard.
    with Trace(expected) as trace:
        from _export_cache import standalone_program_cache_disabled
        with standalone_program_cache_disabled():
            yield trace


def _probe_loaded_paths(trace):
    # CuTe inspects source paths lazily during lowering. Probe symlinks only
    # for Python files this actual recipe already opened. No tree-wide scans.
    for query in trace.result():
        if query[0] == "file" and query[2].endswith(".py"):
            root = ROOT / sources.FORK if query[1] == "fork" else ROOT
            (root / query[2]).lstat()


def inspect_job(request, sms, output, expected=None):
    with _worker_trace(expected) as trace:
        from . import compiler
        summary = compiler.discover(request, sms, output)
        _probe_loaded_paths(trace)
    if (summary["sms"] != sms or summary["cuda_initialized"] is not False
            or summary["build_kind"] != os.environ["CUTEAFD_BUILD_KIND"]
            or any(path.suffix in (".o", ".h", ".cubin") for path in output.rglob("*"))):
        raise ValueError("discovery constructed artifacts or initialized CUDA")
    return trace.result()


def source_hashes(rows):
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in queries.read_names(rows)}


def execute_checked(request, sms, output, phases):
    """Fresh CPU worker entry. Caller checks the toolchain and source snapshot."""
    bootstrap()
    if sms not in (170, 188) or phases["sm170"] != phases["sm188"]:
        raise ValueError("inconsistent target declarations")
    expected = phases[f"sm{sms}"]
    with _worker_trace(expected) as trace:
        from . import compiler
        summary, records, fragments = compiler.execute(request, sms, output)
    observed = trace.result()
    # A preloaded module may also be opened explicitly by a recipe. Require
    # that second observation even when both map to the same source hash.
    opened = [q for q in observed if q[0] == "file"]
    if not opened or opened != [q for q in expected if q[0] == "file"]:
        raise ValueError("missing declared native file reads")
    files = source_hashes(observed)
    for row in [summary, *records.values()]:
        if not row.get("source_reads_sha256", {}).items() <= files.items():
            raise ValueError("compiler reported an unobserved source")
        row["source_reads_sha256"] = files
    return summary, records, fragments
