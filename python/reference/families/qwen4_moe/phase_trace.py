"""Small durable diagnostic phase records. No model arithmetic or cache eviction."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import time


class PhaseTrace:
    """An optional, append-only JSONL trace; each boundary survives process stop."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.checkpoint = None
        self.next_id = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("xb"):
                pass

    @staticmethod
    def _fields(path):
        return {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                for line in Path(path).read_text().splitlines() if ":" in line}

    @staticmethod
    def _optional_kib(fields, key):
        value = fields.get(key)
        return int(value.split()[0]) * 1024 if value is not None else None

    @staticmethod
    def _psi(path):
        try:
            lines = Path(path).read_text().splitlines()
        except (FileNotFoundError, PermissionError):
            # Diagnostic availability only. The independent launcher still
            # requires a real pressure reading before admitting hardware.
            return None
        return {parts[0]: {k: float(v) if k != "total" else int(v)
                           for k, v in (item.split("=") for item in parts[1:])}
                for parts in (line.split() for line in lines) if parts} or None

    def emit(self, event, phase, span_id, **fields):
        if self.path is None:
            return
        status = self._fields("/proc/self/status")
        mem = self._fields("/proc/meminfo")
        io = self._fields("/proc/self/io")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        row = {"schema": "cuteafd.qwen4_moe.phase/1", "event": event, "phase": phase,
               "span_id": span_id, "unix_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
               "rss_bytes": int(status["VmRSS"].split()[0]) * 1024,
               "peak_rss_bytes": usage.ru_maxrss * 1024,
               "mem_available_bytes": int(mem["MemAvailable"].split()[0]) * 1024,
               "rss_anon_bytes": self._optional_kib(status, "RssAnon"),
               "rss_file_bytes": self._optional_kib(status, "RssFile"),
               "rss_shmem_bytes": self._optional_kib(status, "RssShmem"),
               "host_file_cache_bytes": {k: self._optional_kib(mem, k) for k in
                                         ("Cached", "Active(file)", "Inactive(file)", "Mapped", "Shmem")},
               "memory_psi": self._psi("/proc/pressure/memory"),
               "minor_faults": usage.ru_minflt, "major_faults": usage.ru_majflt,
               "process_read_bytes": int(io["read_bytes"]), "process_rchar": int(io["rchar"]),
               **fields}
        if self.checkpoint is not None:
            row.update(checkpoint_read_bytes=self.checkpoint.read_bytes,
                       checkpoint_read_seconds=self.checkpoint.read_seconds,
                       demand_reads=getattr(self.checkpoint, "qwen4_demand_reads", {}))
        data = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with self.path.open("ab") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    @contextmanager
    def span(self, phase, **fields):
        if self.path is None:
            yield
            return
        span_id, started = self.next_id, time.monotonic_ns()
        self.next_id += 1
        self.emit("begin", phase, span_id, **fields)
        try:
            yield
        except BaseException as error:
            self.emit("error", phase, span_id, elapsed_ns=time.monotonic_ns()-started,
                      error_type=type(error).__name__, **fields)
            raise
        else:
            self.emit("end", phase, span_id, elapsed_ns=time.monotonic_ns()-started, **fields)
