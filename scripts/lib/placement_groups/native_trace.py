"""Observe native Python workers in a pinned, read-only CPU image.

The recipe bootstrap in _trace.py deliberately has no third-party modules.
This observer instead surrounds the native exporter in its own process. The
compiler-image lock covers installed packages. Only the two source trees
are addressed by worker selectors.
"""
from __future__ import annotations

import importlib._bootstrap_external as imports
import os
from pathlib import Path
import sys
from types import ModuleType

from . import queries, sources
from .identity import canonical


class Trace:
    def __init__(self, expected=None):
        self.allowed = None if expected is None else set(map(canonical, expected))
        self.expected_bootstrap = None if expected is None else [q for q in expected if q[0] == "bootstrap"]
        self.active = False
        self.failure = None
        self.rows = {}
        roots = [sources.ROOT, Path(os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR", sources.ROOT / sources.FORK)).parents[1]]
        self.roots = [(str(base / folder) + "/", repo) for base in roots
                      for folder, repo in ((sources.FORK, "fork"), ("", "engine"))]

    def address(self, path):
        if isinstance(path, int):
            return None
        absolute = os.path.abspath(os.fsdecode(path))
        for prefix, repo in self.roots:
            if absolute.startswith(prefix):
                name = absolute[len(prefix):]
                if name and not sources._ignored(name):
                    return repo, name
                break
        return None

    def record(self, *query):
        row = list(query)
        encoded = canonical(row)
        if self.allowed is not None and encoded not in self.allowed:
            self.failure = f"undeclared native placement dependency {row}"
            raise ValueError(self.failure)
        self.rows[encoded] = row

    def audit(self, event, args):
        if not self.active or event not in ("open", "os.listdir", "os.scandir"):
            return
        source = self.address(args[0] or ".")
        if not source:
            return
        if event == "open":
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT):
                self.failure = "placement worker write to source"
                raise ValueError(self.failure)
            self.record("file", *source)
        else:
            self.record("glob", *source, "*")

    def _bootstrap(self):
        # A cached import does not reopen its source. Capture all modules from
        # the selected trees, including the verifier loaded outside sys.modules.
        loaded = set()
        for module in (*sys.modules.copy().values(), sources._verifier):
            if isinstance(module, ModuleType) and (path := vars(module).get("__file__")):
                if source := self.address(path):
                    loaded.add(source)
        if "_pinned_sparkinfer" in sys.modules:
            # The pin reads the package version directly, outside importlib.
            loaded.add(("fork", "pyproject.toml"))
        return [["bootstrap", *source] for source in loaded]

    def __enter__(self):
        bootstrap = sorted(self._bootstrap(), key=canonical)
        if self.expected_bootstrap is not None and bootstrap != self.expected_bootstrap:
            raise ValueError("native bootstrap differs from declared dependencies")
        for query in bootstrap:
            self.record(*query)
        self.record("env", "CUTEAFD_BUILD_KIND")
        self.originals = []
        def wrap(module, name, op):
            original = getattr(module, name)
            self.originals.append((module, name, original))
            def observe(path, *args, **kwargs):
                if self.active and (source := self.address(path)):
                    self.record("stat", *source, op if kwargs.get("follow_symlinks", True) else "lstat")
                return original(path, *args, **kwargs)
            setattr(module, name, observe)
        sys.addaudithook(self.audit)
        for op in ("stat", "lstat", "readlink"):
            wrap(os, op, op)
        wrap(imports, "_path_stat", "stat")
        self.active = True
        return self

    def __exit__(self, *_):
        self.active = False
        for module, name, original in reversed(self.originals):
            setattr(module, name, original)
        if self.failure:
            raise ValueError(self.failure)

    def result(self):
        return queries.specification(list(self.rows.values()))
