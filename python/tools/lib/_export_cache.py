"""Content-addressed reuse of AOT export products, keyed by what the export read.

Two layers share one store (``CUTEAFD_EXPORT_CACHE``):

* invocation: one CMake export command (scripts/build/export-cache.py run). A
  hit restores every file the command wrote, without starting the exporter.
* program: one exported object inside an exporter (export_b12x_dsv4_aot.py).
  A hit restores its object, header and launch metadata without running the
  program's frontend or backend.

A key is a static identity (the command line or program description with build
and source paths replaced by placeholders, the compiler image and device) plus
checks: the content of every file the export read, the names in every source
directory it listed or probed for imports, every stat it made of a source path,
and every identity environment variable it read. The recorder is an audit hook
installed in the export process and in every Python child (sitecustomize), so
lookups follow ccache direct mode: an identity holds candidate check sets and
an entry hits only when every check evaluates now as it did when recorded.

Recording fails closed. A read of a file outside the source, build, toolchain
and scratch roots, a child program that is not a known compiler, a Python child
that left no record, or a write into the source tree makes the export
uncacheable, so it is exported again next time rather than ever restored wrong.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import tempfile
import threading

SCHEMA = 3
READ_ONLY_ENV = "CUTEAFD_EXPORT_CACHE_READ_ONLY"
READS_ENV = "CUTEAFD_EXPORT_CACHE_READS"
ROOT_ENV = "CUTEAFD_EXPORT_CACHE_SOURCE_ROOT"
BUILD_ENV = "CUTEAFD_EXPORT_CACHE_BUILD_DIR"
DISABLE_STANDALONE_PROGRAM_CACHE_ENV = "CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS"
# Compilers and linkers whose inputs and outputs are named on their command
# line (scanned below); every other program makes the read set unknown.
COMPILERS = frozenset({"c++", "g++", "gcc", "cc", "clang", "clang++", "nvcc", "ptxas",
                       "fatbinary", "nvlink", "ld", "ar"})
# Programs that read no export input and write nothing the build consumes.
QUERIES = frozenset({"nvidia-smi", "git", "uname", "ldconfig", "nproc"})
# Where and how many exports run, never what they compile; and paths that name
# the verified source or disposable compiler storage rather than its content.
PLACEMENT_ENV = frozenset("""
CUTEAFD_AOT_OFFLINE
CUTEAFD_EXPORT_HOST_CLASS CUTEAFD_EXPORT_HOST_CONTEXTS CUTEAFD_EXPORT_HOST_WORKERS
CUTEAFD_EXPORT_JOBS CUTEAFD_EXPORT_SLOT_DIR CUTEAFD_EXPORT_HOST_SLOT_DIR
CUTEAFD_EXPORT_GPU_SLOT_DIR CUTEAFD_EXPORT_GPU_BUDGET_MIB CUTEAFD_EXPORT_WORKER_GPU_MIB
CUTEAFD_EXPORT_WORKER_RAM_MIB CUTEAFD_EXPORT_CONTEXT_SPACING_S CUTEAFD_EXPORT_GPU
CUTEAFD_EXPORT_CACHE CUTEAFD_EXPORT_CACHE_READ_ONLY CUTEAFD_EXPORT_CACHE_READS CUTEAFD_EXPORT_CACHE_SOURCE_ROOT
CUTEAFD_EXPORT_CACHE_BUILD_DIR CUTEAFD_EXPORT_CACHE_STATS CUTEAFD_EXPORT_CACHE_REQUIRE_HIT CUTEAFD_EXPORT_CACHE_OUTPUTS CUTEAFD_EXPORT_CACHE_TRACE
CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS
CUTEAFD_EXPORT_IMAGE_ID CUTEAFD_SOURCE_ROOT CUTEAFD_SPARKINFER_SOURCE_DIR CUTEAFD_SPARKINFER_LOCK_FILE
CUTEAFD_BUILD_CACHES CUTEAFD_BUILD_COMMIT CUTEAFD_BUILD_DIRTY CUTEAFD_BUILD_ROOT CUTEAFD_CACHE_ROOT
CUTEAFD_MODEL_ID CUTEAFD_MODEL_REVISION
B12X_COMPILE_DISK_CACHE B12X_COMPILE_MEMORY_CACHE B12X_COMPILE_CACHE_DIR B12X_LOG_CUTE_COMPILES
B12X_PRINT_COMPILE_PROGRESS B12X_ROCE_CACHE_DIR TRITON_CACHE_DIR CUTE_DSL_CACHE_DIR
""".split())
# Driver scope/root switches, dev container paths and compiler-cache plumbing
# never change AOT kernel codegen.
NEUTRAL_ENV_PREFIXES = (
    "CUTEAFD_WIP_", "CUTEAFD_RELEASE_", "CUTEAFD_KACHE", "CUTEAFD_SCCACHE",
    "CUTEAFD_DEV_", "CUTEAFD_ROLE_",
)
RECORDED_ENV_PREFIXES = ("CUTEAFD_", "B12X_", "CUTE_", "CUTLASS_", "TRITON_", "NVCC_", "PTXAS_")
# Read in C by the toolchain, never through os.environ: part of every identity.
STATIC_ENV_PREFIXES = ("CUTE_DSL_", "CUTLASS_", "NVCC_", "PTXAS_", "TRITON_", "CUDA_")
STATIC_ENV_NEUTRAL = frozenset({"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_PATH",
                                "TRITON_CACHE_DIR", "CUTE_DSL_CACHE_DIR", "CUDA_MODULE_LOADING"})


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable(value) -> str:
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def file_digest(path) -> str | None:
    try:
        with open(path, "rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError):
        return None


def stat_kind(path) -> str:
    try:
        mode = os.stat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "absent"
    return "file" if stat.S_ISREG(mode) else "dir" if stat.S_ISDIR(mode) else "other"


def _is_bytecode_path(resolved: str) -> bool:
    return (
        "/__pycache__/" in resolved
        or resolved.endswith("/__pycache__")
        or resolved.endswith((".pyc", ".pyo"))
    )


def listing(path) -> str | None:
    try:
        # Metadata discovery lists sys.path entries, including interpreter debris
        # that differs between otherwise identical source checkouts.
        return stable(sorted(name for name in os.listdir(path)
                             if name != "__pycache__" and not name.endswith((".pyc", ".pyo"))))
    except OSError:
        return None


def dist_listing(path) -> str | None:
    """Only installed-package metadata entries in a sys.path directory (importlib.metadata)."""
    try:
        return stable(sorted(name for name in os.listdir(path)
                             if name.endswith((".dist-info", ".egg-info", ".egg"))))
    except OSError:
        return None


def import_probe(directory, tail) -> str | None:
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    return stable(sorted(
        name for name in names
        if (name == tail or name.startswith(tail + "."))
        and name != "__pycache__" and not name.endswith((".pyc", ".pyo"))
    ))


def static_environment(environ=os.environ) -> dict:
    return {name: value for name, value in sorted(environ.items())
            if name.startswith(STATIC_ENV_PREFIXES) and name not in STATIC_ENV_NEUTRAL
            and name not in PLACEMENT_ENV}


def resolve_compiler_shim(path: str) -> str | None:
    """If path is a kache compiler shim (compiler-cache.sh), return its wrapped compiler path."""
    if not path:
        return None
    with paused():
        shim_dir = os.environ.get("CUTEAFD_KACHE_SHIM_DIR")
        if not shim_dir:
            return None
        try:
            resolved = os.path.realpath(path)
            shim_root = os.path.realpath(shim_dir)
        except (TypeError, ValueError, OSError):
            return None
        if os.path.dirname(resolved) != shim_root or os.path.basename(resolved) not in ("cc", "c++"):
            return None
        try:
            lines = Path(resolved).read_text().splitlines()
            if len(lines) == 2 and lines[0] == "#!/bin/sh" and lines[1].startswith("exec ") and lines[1].endswith(' "$@"'):
                parts = shlex.split(lines[1])
                if (
                    len(parts) == 4
                    and parts[0] == "exec"
                    and os.path.isabs(parts[1])
                    and os.path.basename(parts[1]) == "compiler-cache.sh"
                    and os.path.isfile(parts[1])
                    and os.path.isabs(parts[2])
                    and os.path.isfile(parts[2])
                    and parts[3] == "$@"
                ):
                    target = os.path.realpath(parts[2])
                    if os.path.dirname(target) != shim_root:
                        return target
        except (OSError, ValueError):
            return None
    return None


def toolchain_identity() -> dict | None:
    """The compiler image fixes CUDA, CuTe DSL, Triton and torch; no image, no cache."""
    image = os.environ.get("CUTEAFD_EXPORT_IMAGE_ID", "")
    if not image.startswith("sha256:"):
        return None
    import platform
    return {"image": image, "machine": platform.machine(), "python": list(sys.version_info[:3]),
            "static_environment": static_environment()}


class Roots:
    """Canonical names for every location an export touches."""

    def __init__(self, source_root, build_dir=None):
        self.source = Path(source_root).resolve()
        sparkinfer = os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR")
        self.sparkinfer = Path(sparkinfer).resolve() if sparkinfer else self.source / "third_party/sparkinfer"
        self.build = Path(build_dir).resolve() if build_dir else None
        self.outputs = tuple(os.path.realpath(path) for path in
                             json.loads(os.environ.get("CUTEAFD_EXPORT_CACHE_OUTPUTS", "[]")))
        prefixes = {sys.prefix, sys.base_prefix, sys.exec_prefix, "/usr", "/lib", "/lib64", "/opt",
                    "/etc", "/proc", "/sys", "/dev", "/run", "/bin", "/sbin"}
        self.toolchain = tuple(sorted({str(Path(prefix).resolve()) for prefix in prefixes}))
        # Tool-keyed caches and coordination files: their contents are keyed by
        # the tools that own them (Triton's cache by its own source and knobs).
        caches = {os.environ.get("TRITON_CACHE_DIR", ""), os.environ.get(READS_ENV, ""),
                  os.environ.get("CUTEAFD_EXPORT_CACHE", ""), os.environ.get("CUTEAFD_EXPORT_HOST_SLOT_DIR", ""),
                  os.environ.get("CUTEAFD_EXPORT_SLOT_DIR", ""), os.environ.get("CUTEAFD_EXPORT_GPU_SLOT_DIR", "")}
        self.scratch = tuple(sorted({str(Path(path).resolve()) for path in caches if path}))
        # Temporary directories: a file there is an input unless this export made it.
        temporary = {tempfile.gettempdir(), os.environ.get("TMPDIR", ""), "/tmp", "/var/tmp", "/dev/shm"}
        self.temporary = tuple(sorted({str(Path(path).resolve()) for path in temporary if path}))
        self._triton_cached: tuple[str | None, str | None] = (None, None)

    @staticmethod
    def _under(path: str, roots) -> bool:
        return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)

    def tool_cache(self, resolved: str) -> bool:
        """A tool-keyed cache, including one an exporter points Triton at after start (#1531)."""
        if self._under(resolved, self.scratch):
            return True
        triton = os.environ.get("TRITON_CACHE_DIR")
        if not triton:
            return False
        cached_raw, cached_real = self._triton_cached
        if triton != cached_raw:
            cached_real = os.path.realpath(triton)
            self._triton_cached = (triton, cached_real)
        return resolved == cached_real or resolved.startswith(cached_real.rstrip("/") + "/")

    def aliases(self):
        """Other mount points of the source tree (the dev shell's /workspace/cuteafd)."""
        if not hasattr(self, "_aliases"):
            aliases = []
            for candidate in ("/workspace/cuteafd",):
                try:
                    if os.path.samefile(candidate, self.source) and os.path.realpath(candidate) != str(self.source):
                        aliases.append(os.path.realpath(candidate))
                except OSError:
                    pass
            self._aliases = aliases
        return self._aliases

    def _name_resolved(self, resolved: str) -> str | None:
        if _is_bytecode_path(resolved) or self.tool_cache(resolved):
            return None  # bytecode debris or a tool-keyed cache, even inside source/build trees
        for alias in self.aliases():
            if resolved == alias or resolved.startswith(alias + "/"):
                resolved = str(self.source) + resolved[len(alias):]
                break
        for prefix, root in (("src:third_party/sparkinfer/", self.sparkinfer), ("src:", self.source),
                             ("build:", self.build)):
            if root is None:
                continue
            root = str(root)
            if resolved == root:
                return prefix.rstrip("/") if prefix.endswith("/") else prefix + "."
            if resolved.startswith(root + "/"):
                return prefix + resolved[len(root) + 1:]
        return None

    def name(self, path) -> str | None:
        """'src:<rel>' or 'build:<rel>'; None outside both (and for bytecode/tool caches inside them)."""
        try:
            resolved = os.path.realpath(os.fsdecode(path))
        except (TypeError, ValueError):
            return None
        return self._name_resolved(resolved)

    def external_module(self, filename: str) -> bool:
        # Installed exporters and SparkInfer live below /opt too. Source
        # roots take precedence over toolchain prefixes, as in classify().
        resolved = os.path.realpath(filename)
        if self._name_resolved(resolved) is not None:
            return False
        return ("/site-packages/" in resolved or "/dist-packages/" in resolved
                or self._under(resolved, self.toolchain))

    def classify(self, path) -> tuple[str, str | None]:
        """('src'|'build', name), ('toolchain'|'scratch', None) or ('foreign', resolved)."""
        resolved = os.path.realpath(os.fsdecode(path))
        if _is_bytecode_path(resolved) or self.tool_cache(resolved):
            return "scratch", None
        name = self._name_resolved(resolved)
        if name is not None:
            return name.partition(":")[0], name
        if self._under(resolved, self.temporary):
            return "temp", resolved
        if self._under(resolved, self.toolchain) or "/site-packages/" in resolved or "/dist-packages/" in resolved:
            return "toolchain", None
        return "foreign", resolved

    def path(self, name: str) -> Path:
        kind, _, relative = name.partition(":")
        if relative == ".":
            relative = ""
        if kind == "src":
            if relative == "third_party/sparkinfer" or relative.startswith("third_party/sparkinfer/"):
                return self.sparkinfer / relative.removeprefix("third_party/sparkinfer").lstrip("/")
            return self.source / relative
        if kind == "build" and self.build is not None:
            return self.build / relative
        raise ValueError(f"unknown recorded location {name}")


def is_path(value) -> bool:
    return isinstance(value, (str, bytes, os.PathLike))


def user_magic_present():
    return any(os.path.lexists(os.path.expanduser(name)) for name in ("~/.magic", "~/.magic.mgc"))


_AST_CACHE: dict[str, object] = {}


def _parse_ast_cached(path: Path):
    """Parse a Python source file, cached by its content SHA-256."""
    import ast
    digest_val = file_digest(path)
    if digest_val is None:
        return None
    cached = _AST_CACHE.get(digest_val)
    if cached is not None:
        return cached
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return None
    if len(_AST_CACHE) > 256:
        _AST_CACHE.clear()
    _AST_CACHE[digest_val] = tree
    return tree


def _assign_target_names(node) -> set[str]:
    import ast
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.update(_assign_target_names(elt))
    elif isinstance(node, ast.Starred):
        names.update(_assign_target_names(node.value))
    return names


def _root_target_names(node) -> set[str]:
    """Return all root Name.id symbols mutated by a target (including nested destructuring)."""
    import ast
    names: set[str] = set()
    if isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.update(_root_target_names(elt))
        return names
    if isinstance(node, ast.Starred):
        return _root_target_names(node.value)
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    if isinstance(cur, ast.Name):
        names.add(cur.id)
    return names


def _body_writes_name(nodes, name: str) -> bool:
    """True when any statement nested under control flow binds or mutates ``name``."""
    import ast

    def walk_stmt(node) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
            # Only explicit ``global name`` inside a nested def can rebind module-level ``name``.
            for child in ast.walk(node):
                if isinstance(child, ast.Global) and name in child.names:
                    return True
            return False
        if isinstance(node, ast.Assign):
            if any(name in _assign_target_names(t) or name in _root_target_names(t) for t in node.targets):
                return True
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if name in _assign_target_names(node.target) or name in _root_target_names(node.target):
                return True
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            if name in _assign_target_names(node.target) or name in _root_target_names(node.target):
                return True
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None and (
                    name in _assign_target_names(item.optional_vars)
                    or name in _root_target_names(item.optional_vars)
                ):
                    return True
        elif isinstance(node, ast.Delete):
            if any(name in _assign_target_names(t) or name in _root_target_names(t) for t in node.targets):
                return True
        elif isinstance(node, ast.Import):
            if any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" or (alias.asname or alias.name) == name for alias in node.names):
                return True
        elif isinstance(node, ast.NamedExpr):
            if name in _assign_target_names(node.target):
                return True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if name in _root_target_names(node.func.value):
                return True
        for child in ast.iter_child_nodes(node):
            if walk_stmt(child):
                return True
        return False

    return any(walk_stmt(node) for node in nodes)


def _top_level_symbol_nodes(tree, name: str):
    """Return the exact top-level AST statements defining/assigning ``name``, or None if ambiguous."""
    import ast
    matched = []
    control = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name == name:
                matched.append(stmt)
        elif isinstance(stmt, ast.Assign):
            if any(name in _assign_target_names(t) or name in _root_target_names(t) for t in stmt.targets):
                matched.append(stmt)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            if name in _assign_target_names(stmt.target) or name in _root_target_names(stmt.target):
                matched.append(stmt)
        elif isinstance(stmt, ast.Delete):
            if any(name in _assign_target_names(t) or name in _root_target_names(t) for t in stmt.targets):
                matched.append(stmt)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            if isinstance(fn, ast.Attribute) and name in _root_target_names(fn.value):
                matched.append(stmt)
        elif isinstance(stmt, ast.Import):
            matching = [alias for alias in stmt.names if (alias.asname or alias.name.split(".")[0]) == name]
            if matching:
                matched.append(ast.Import(names=matching))
        elif isinstance(stmt, ast.ImportFrom):
            if any(alias.name == "*" for alias in stmt.names):
                return None
            matching = [alias for alias in stmt.names if (alias.asname or alias.name) == name]
            if matching:
                matched.append(ast.ImportFrom(module=stmt.module, names=matching, level=stmt.level))
        else:
            control.append(stmt)
    if not matched or _body_writes_name(control, name):
        return None
    return matched


def _promote_driver_symbol(tree, qualname: str) -> str:
    """Promote nested locals and class methods to their enclosing class/def symbol."""
    import ast
    if "<locals>" in qualname:
        return qualname.split(".", 1)[0]
    parts = [part for part in qualname.split(".") if part]
    if len(parts) > 1:
        top = _top_level_symbol_nodes(tree, parts[0])
        if top is not None and any(isinstance(node, ast.ClassDef) for node in top):
            return parts[0]
    return qualname


def _find_nested_def(parent, name: str):
    """Find a unique FunctionDef/AsyncFunctionDef/ClassDef named ``name`` inside ``parent``."""
    import ast
    found = []

    def walk(stmts):
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name == name:
                    found.append(stmt)
                continue
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    walk(sub)
            for handler in getattr(stmt, "handlers", ()) or ():
                walk(handler.body)
            for case in getattr(stmt, "cases", ()) or ():
                walk(case.body)

    walk(parent.body)
    return found[0] if len(found) == 1 else None


def _resolve_pydef_nodes(tree, qualname: str):
    """Resolve ``qualname`` inside ``tree`` to its AST node(s), or None if missing/ambiguous."""
    import ast
    parts = [part for part in qualname.split(".") if part and part != "<locals>"]
    if not parts:
        return None
    top = _top_level_symbol_nodes(tree, parts[0])
    if top is None:
        return None
    if len(parts) == 1:
        return top
    if len(top) != 1 or not isinstance(top[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None
    current = top[0]
    for part in parts[1:]:
        current = _find_nested_def(current, part)
        if current is None:
            return None
    return [current]


def pydef_digest(path: Path, qualname: str) -> str | None:
    """Line-number-independent AST digest of one Python definition or top-level binding."""
    import ast
    tree = _parse_ast_cached(path)
    if tree is None:
        return None
    nodes = _resolve_pydef_nodes(tree, qualname)
    if nodes is None:
        return None
    return digest("\n".join(ast.dump(node, include_attributes=False) for node in nodes).encode())


def evaluate(roots: Roots, check: str):
    """The current value of one recorded check."""
    kind, _, rest = check.partition("|")
    if kind == "file":
        return file_digest(roots.path(rest))
    if kind == "stat":
        return stat_kind(roots.path(rest))
    if kind == "list":
        return listing(roots.path(rest))
    if kind == "dist":
        return dist_listing(roots.path(rest))
    if kind == "import":
        directory, _, tail = rest.rpartition("|")
        return import_probe(roots.path(directory), tail)
    if kind == "pydef":
        location, _, qualname = rest.rpartition("|")
        return pydef_digest(roots.path(location), qualname)
    if kind == "env":
        return os.environ.get(rest)
    if kind == "file-user-magic":
        return user_magic_present()
    raise ValueError(f"unknown check {check}")


class Scope:
    """The observations made while one program compiled (see Recorder.scope)."""

    def __init__(self):
        self.checks: set[str] = set()
        self.unknown: set[str] = set()
        self.written: set[str] = set()


class _Unknown(set):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def add(self, item):
        with self.recorder.lock:
            super().add(item)
            for scope in self.recorder.scopes:
                scope.unknown.add(item)


def _env_get(environment, name: str):
    """Look up an environment variable in str- or bytes-keyed mappings (including os.environ / os.environb)."""
    try:
        value = environment.get(name)
    except TypeError:
        value = None
    if value is None:
        try:
            value = environment.get(name.encode("utf-8"))
        except TypeError:
            value = None
    return value


class Recorder:
    """Every input observation of this process, plus what it wrote and spawned.

    Values are taken at first observation, so a file the export overwrites
    later is keyed by the content it found. Reads of files this process tree
    wrote earlier are intermediates, not inputs.
    """

    def __init__(self, roots: Roots):
        self.roots = roots
        self.checks: dict[str, object] = {}
        self.written: set[str] = set()
        self.deleted: set[str] = set()
        self.scopes: list[Scope] = []
        self.unknown: set[str] = _Unknown(self)
        self.env_written: set[str] = set()
        self.made_dirs: set[str] = set()
        self.temp_read: set[str] = set()
        self.temp_written: set[str] = set()
        self.module_checks: dict[str, set[str]] = {}
        self.import_checks: dict[str, set[str]] = {}
        self.toplevel_checks: set[str] = set()
        self._noted_module_files: set[str] = set()
        self.lock = threading.RLock()
        self.local = threading.local()
        self.active = False

    @property
    def paused(self) -> int:
        return getattr(self.local, "paused", 0)

    @paused.setter
    def paused(self, value: int) -> None:
        self.local.paused = int(value)

    # Observations -----------------------------------------------------------------
    def _observe(self, check, value_fn, *, import_fullname: str | None = None):
        with self.lock:
            if check not in self.checks:
                self.checks[check] = value_fn()
            for scope in self.scopes:
                scope.checks.add(check)
            importing = getattr(self.local, "importing", 0)
            imp_name = import_fullname or (getattr(self.local, "importing_name", None) if importing else None)
            if imp_name:
                self.import_checks.setdefault(imp_name, set()).add(check)
            exec_stack = getattr(self.local, "exec_stack", None)
            if exec_stack:
                if not importing or import_fullname is not None:
                    self.module_checks.setdefault(exec_stack[-1], set()).add(check)
            elif not self.scopes and not importing and import_fullname is None:
                self.toplevel_checks.add(check)

    def scope(self, closing=None):
        """Context collecting every observation (repeated or first) until it closes.

        `closing(scope)` runs before it closes (ProgramCache adds the sources of
        the code the program executed); by default every loaded module counts.
        """
        recorder = self

        class _Context:
            def __enter__(self):
                self.value = Scope()
                with recorder.lock:
                    recorder.scopes.append(self.value)
                return self.value

            def __exit__(self, *exc):
                recorder.guarded(closing or (lambda scope: recorder.modules()), self.value)
                with recorder.lock:
                    recorder.scopes.remove(self.value)
        return _Context()

    def recording(self) -> bool:
        return self.active and not getattr(self.local, "paused", 0) and not getattr(self.local, "busy", False)

    def guarded(self, method, *args, **kwargs) -> None:
        """Run one observation with recording off for its own filesystem calls."""
        previous = getattr(self.local, "busy", False)
        self.local.busy = True
        try:
            method(*args, **kwargs)
        except Exception as error:
            self.unknown.add(f"recorder-error:{method.__name__}:{type(error).__name__}")
        finally:
            self.local.busy = previous

    def note_read(self, path) -> None:
        kind, name = self.roots.classify(path)
        if kind == "foreign":
            self.unknown.add("read:" + name)
            return
        if kind == "temp":
            if not self._temp_made_here(name) and os.path.isfile(name):
                with self.lock:
                    self.temp_read.add(name)
                    for scope in self.scopes:  # a program cannot wait for the merge
                        scope.unknown.add("read-temporary:" + name)
            return
        if name is None:
            return
        resolved = os.path.realpath(os.fsdecode(path))
        if resolved in self.written or not os.path.isfile(resolved):
            return
        self._observe("file|" + name, lambda: file_digest(resolved))

    def _temp_made_here(self, path: str) -> bool:
        """A temporary file this process wrote, or one inside a directory it created
        (a compiler writing its object into our mkdtemp directory from C)."""
        if path in self.temp_written:
            return True
        parent = os.path.dirname(path)
        while parent and parent not in self.roots.temporary and parent != "/":
            if parent in self.temp_written:
                return True
            parent = os.path.dirname(parent)
        return False

    def note_write(self, path) -> None:
        kind, name = self.roots.classify(path)
        if kind == "src":
            self.unknown.add("write-source:" + name)
            return
        if kind == "temp":
            with self.lock:
                self.temp_written.add(name)
            return
        if kind == "build":
            resolved = os.path.realpath(os.fsdecode(path))
            with self.lock:
                self.written.add(resolved)
                for scope in self.scopes:
                    scope.written.add(resolved)

    def note_move(self, source, destination) -> None:
        """A staged file or directory renamed into place: its writes now live there."""
        old = os.path.realpath(os.fsdecode(source))
        new = os.path.realpath(os.fsdecode(destination)) if not os.path.isdir(os.fsdecode(destination)) \
            or os.path.isdir(old) else os.path.join(os.path.realpath(os.fsdecode(destination)), os.path.basename(old))
        with self.lock:
            moved = {path for path in self.written if path == old or path.startswith(old + "/")}
            for path in moved:
                self.written.discard(path)
                target = new + path[len(old):]
                self.written.add(target)
                for scope in self.scopes:
                    scope.written.discard(path)
                    scope.written.add(target)
        self.note_write(destination)

    def note_delete(self, path) -> None:
        kind, name = self.roots.classify(path)
        if kind == "src":
            self.unknown.add("delete-source:" + name)
        elif kind == "build":
            resolved = os.path.realpath(os.fsdecode(path))
            with self.lock:
                self.written.discard(resolved)
                self.deleted.add(resolved)

    def owned(self, resolved: str) -> bool:
        """Under an output directory the command names: it owns those trees.

        Exporters remove and recreate what they produce there, so which names
        exist beforehand is not an input (a file read there still is).
        """
        if any(resolved == root or resolved.startswith(root + "/") for root in self.roots.outputs):
            return True
        # ...or under a directory this process created (a staging directory).
        parent = resolved
        while parent and parent != "/":
            if parent in self.made_dirs:
                return True
            parent = os.path.dirname(parent)
        return False

    def note_listing(self, path) -> None:
        kind, name = self.roots.classify(path)
        if kind == "foreign":
            self.unknown.add("list:" + name)
        elif name is not None:
            resolved = os.path.realpath(os.fsdecode(path))
            if not self.owned(resolved):
                self._observe("list|" + name, lambda: listing(resolved))

    def note_dist_listing(self, path) -> None:
        kind, name = self.roots.classify(path)
        if kind == "foreign":
            self.unknown.add("list:" + name)
        elif name is not None:
            resolved = os.path.realpath(os.fsdecode(path))
            if not self.owned(resolved):
                self._observe("dist|" + name, lambda: dist_listing(resolved))

    def note_stat(self, path, kind_value) -> None:
        kind, name = self.roots.classify(path)
        if name is None or kind not in ("src", "build"):
            return
        resolved = os.path.realpath(os.fsdecode(path))
        if resolved in self.written or self.owned(resolved):
            return
        self._observe("stat|" + name, lambda: kind_value)

    def note_import(self, directory, tail, *, fullname: str | None = None) -> None:
        kind, name = self.roots.classify(directory)
        if kind == "foreign":
            self.unknown.add("import-dir:" + name)
        elif name is not None:
            self._observe("import|" + name + "|" + tail, lambda: import_probe(directory, tail),
                          import_fullname=fullname)

    def note_pydef(self, path, qualname: str) -> str | None:
        """Record a pydef| check for ``qualname`` in ``path``; return the check key or None."""
        kind, name = self.roots.classify(path)
        if kind != "src" or name is None:
            return None
        resolved = Path(os.path.realpath(os.fsdecode(path)))
        value = pydef_digest(resolved, qualname)
        if value is None:
            return None
        check = f"pydef|{name}|{qualname}"
        self._observe(check, lambda: value)
        return check

    def note_env(self, name, value) -> None:
        if name in self.env_written:
            return  # this process set it: an effect of the export, not an input
        if (name.startswith(RECORDED_ENV_PREFIXES) and name not in PLACEMENT_ENV
                and not name.startswith(NEUTRAL_ENV_PREFIXES)):
            self._observe("env|" + name, lambda: value)

    def note_child(self, executable, argv, environment=None) -> None:
        argv = [os.fsdecode(item) for item in (argv or [])]
        program = os.path.basename(os.fsdecode(executable)) if executable else (os.path.basename(argv[0]) if argv else "")
        if program.startswith("python"):
            if any(flag in ("-I", "-E", "-s", "-S") for flag in argv[1:3]):
                self.unknown.add("python-child-without-site")
            if environment is not None and environment.get(READS_ENV) != os.environ.get(READS_ENV):
                self.unknown.add("python-child-without-recorder")
            return
        if program == "file":
            # Only plain read-only probes; alternate magic databases and indirect
            # file lists need their own input scanner.
            self.note_read(shutil.which(os.fsdecode(executable)) or os.fsdecode(executable))
            for name in ("MAGIC", "HOME", "POSIXLY_CORRECT", "LC_ALL", "LC_CTYPE", "LANG"):
                value = os.environ.get(name)
                if environment is not None and environment.get(name) != value:
                    self.unknown.add("file-environment:" + name)
                    return
                self._observe("env|" + name, lambda value=value: value)
            # Only the image's default database is known; user databases are
            # refused, including one created between this run and a lookup.
            self._observe("file-user-magic|", user_magic_present)
            if os.environ.get("MAGIC") or user_magic_present():
                self.unknown.add("file-user-magic")
                return
            positional = False
            for path in argv[1:]:
                if path == "--" and not positional:
                    positional = True
                elif path.startswith("-") and not positional:
                    if path not in ("-b", "--brief", "-L", "--dereference"):
                        self.unknown.add("file-option:" + path)
                        return
                else:
                    self.note_read(path)
                    self.note_stat(path, stat_kind(path))
            return
        if program in QUERIES:
            return
        if program not in COMPILERS:
            self.unknown.add("spawn:" + program)
            return
        self._note_compiler_executable(executable, argv, environment)
        self._scan_compiler(program, argv[1:])

    def _note_compiler_executable(self, executable, argv, environment=None) -> None:
        raw = os.fsdecode(executable) if executable else (argv[0] if argv else "")
        if not raw:
            return
        if os.sep in raw or (os.altsep and os.altsep in raw):
            resolved = raw
        else:
            if environment is not None:
                raw_path = _env_get(environment, "PATH")
                search_path = os.fsdecode(raw_path) if raw_path is not None else os.defpath
            else:
                search_path = None
            resolved = shutil.which(raw, path=search_path)
        if not resolved or not os.path.exists(resolved):
            return
        target = resolve_compiler_shim(resolved)
        self.note_read(target or resolved)

    def _scan_compiler(self, program, argv) -> None:
        index = 0
        positional = []
        while index < len(argv):
            token = argv[index]
            for flag in ("-o", "-I", "-L", "-isystem", "-include", "-MF", "-iquote"):
                if token == flag and index + 1 < len(argv):
                    value = argv[index + 1]
                    index += 1
                    break
                if token.startswith(flag) and len(token) > len(flag) and flag in ("-o", "-I", "-L"):
                    value = token[len(flag):]
                    break
            else:
                flag, value = None, None
            if flag == "-o" or flag == "-MF":
                self.note_write(value)
            elif flag is not None:
                kind, name = self.roots.classify(value)
                resolved = os.path.realpath(value)
                generated = any(item.startswith(resolved + "/") for item in self.written)
                if (kind == "src" or kind == "foreign"
                        or (kind == "build" and not generated)
                        or (kind == "temp" and not self._temp_made_here(resolved))):
                    self.unknown.add(f"{program}-search-path:{name or value}")
            elif not token.startswith("-"):
                positional.append(token)
            index += 1
        if program == "ar" and positional:
            # ar OPERATIONS ARCHIVE MEMBER...
            positional = positional[1:]
            if positional:
                self.note_write(positional[0])
                positional = positional[1:]
        for token in positional:
            if os.path.isfile(token):
                self.note_read(token)

    # Hooks ------------------------------------------------------------------------
    def hook(self, event, args):
        if not self.recording():
            return
        self.local.busy = True
        try:
            self._dispatch(event, args)
        except Exception as error:  # never disturb the export; an unexplained event is unknown
            self.unknown.add(f"recorder-error:{event}:{type(error).__name__}")
        finally:
            self.local.busy = False

    def _dispatch(self, event, args):
        if event == "open":
            path, mode, flags = (list(args) + [None, None, None])[:3]
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            reads = not isinstance(mode, str) or "r" in mode or "+" in mode
            if reads and not (isinstance(mode, str) and any(c in mode for c in "wax")):
                self.note_read(path)
            if writes:
                self.note_write(path)
        elif event in ("os.listdir", "os.scandir"):
            target = args[0] if args and args[0] is not None else "."
            if is_path(target) and not getattr(self.local, "importing", 0):
                self.note_listing(target)
        elif event in ("os.rename", "os.replace"):
            if len(args) >= 2 and is_path(args[0]) and is_path(args[1]) and not self._fd_relative(event, args):
                self.note_move(args[0], args[1])
        elif event in ("shutil.copyfile", "shutil.copytree", "os.link", "os.symlink"):
            if len(args) >= 2 and is_path(args[1]) and not self._fd_relative(event, args):
                self.note_write(args[1])
        elif event in ("os.remove", "os.rmdir", "shutil.rmtree"):
            if args and is_path(args[0]) and not self._fd_relative(event, args):
                self.note_delete(args[0])
        elif event == "os.mkdir":
            if args and is_path(args[0]) and not self._fd_relative(event, args):
                target = os.path.realpath(os.fsdecode(args[0]))
                if not os.path.exists(target):  # the audit event precedes the call
                    with self.lock:
                        self.made_dirs.add(target)
                self.note_write(args[0])
        elif event == "subprocess.Popen":
            executable, argv, _, environment = (list(args) + [None] * 4)[:4]
            self.note_child(executable, argv, environment)
        elif event == "os.posix_spawn":
            self.note_child(args[0], args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else None)
        elif event in ("os.exec", "os.system", "os.fork_exec", "ctypes.dlopen_source"):
            self.unknown.add(event)

    @staticmethod
    def _fd_relative(event, args) -> bool:
        """A name relative to a directory descriptor (shutil.rmtree's fd walk)."""
        fds = [item for item in args[1:] if isinstance(item, int) and not isinstance(item, bool) and item != -1]
        return bool(fds) and not os.path.isabs(os.fsdecode(args[0]))

    def install(self):
        global ACTIVE
        ACTIVE = self
        sys.addaudithook(self.hook)
        self._patch_environment()
        self._patch_stat()
        self._patch_imports()
        self.active = True
        return self

    def _patch_environment(self):
        recorder = self
        environ_type = type(os.environ)
        original_getitem = environ_type.__getitem__
        original_contains = environ_type.__contains__

        def getitem(self, key):
            try:
                value = original_getitem(self, key)
            except KeyError:
                if recorder.recording() and isinstance(key, str):
                    recorder.guarded(recorder.note_env, key, None)
                raise
            if recorder.recording() and isinstance(key, str):
                recorder.guarded(recorder.note_env, key, value)
            return value

        def value_of(key):
            try:
                return original_getitem(os.environ, key)
            except KeyError:
                return None

        def contains(self, key):
            result = original_contains(self, key)
            if recorder.recording() and isinstance(key, str):
                recorder.guarded(recorder.note_env, key, value_of(key) if result else None)
            return result
        original_setitem = environ_type.__setitem__
        original_delitem = environ_type.__delitem__

        def setitem(self, key, value):
            if isinstance(key, str):
                recorder.env_written.add(key)
            return original_setitem(self, key, value)

        def delitem(self, key):
            if isinstance(key, str):
                recorder.env_written.add(key)
            return original_delitem(self, key)
        environ_type.__getitem__ = getitem
        environ_type.__contains__ = contains
        environ_type.__setitem__ = setitem
        environ_type.__delitem__ = delitem

    def _patch_stat(self):
        recorder = self
        for function in ("stat", "lstat"):
            original = getattr(os, function)

            def patched(path, *args, _original=original, **kwargs):
                try:
                    result = _original(path, *args, **kwargs)
                except (FileNotFoundError, NotADirectoryError):
                    if recorder.recording() and isinstance(path, (str, bytes, os.PathLike)):
                        recorder.guarded(recorder.note_stat, path, "absent")
                    raise
                if recorder.recording() and isinstance(path, (str, bytes, os.PathLike)):
                    mode = result.st_mode
                    recorder.guarded(recorder.note_stat, path, "file" if stat.S_ISREG(mode) else "dir" if stat.S_ISDIR(mode) else "other")
                return result
            setattr(os, function, patched)

    def _patch_imports(self):
        from importlib.machinery import FileFinder, SourceFileLoader
        recorder = self
        original = FileFinder.find_spec

        def find_spec(self, fullname, target=None):
            local = recorder.local
            previous = getattr(local, "importing_name", None)
            local.importing = getattr(local, "importing", 0) + 1
            local.importing_name = fullname
            try:
                spec = original(self, fullname, target)
            finally:
                local.importing -= 1
                local.importing_name = previous
            if recorder.recording():
                recorder.guarded(recorder.note_import, self.path, fullname.rpartition(".")[2], fullname=fullname)
            return spec
        FileFinder.find_spec = find_spec

        original_exec = SourceFileLoader.exec_module

        def exec_module(self, module):
            path = getattr(self, "path", None)
            resolved = os.path.realpath(path) if isinstance(path, str) else None
            stack = getattr(recorder.local, "exec_stack", None)
            if stack is None:
                stack = []
                recorder.local.exec_stack = stack
            pushed = resolved is not None and recorder.roots.name(resolved) is not None
            if pushed:
                stack.append(resolved)
            try:
                return original_exec(self, module)
            finally:
                if pushed:
                    stack.pop()
        SourceFileLoader.exec_module = exec_module

    # Results ----------------------------------------------------------------------
    def modules(self):
        for module in list(sys.modules.values()):
            filename = getattr(module, "__file__", None)
            if isinstance(filename, str) and filename not in self._noted_module_files:
                self._noted_module_files.add(filename)
                if self.roots.external_module(filename):
                    continue
                self.note_read(filename)

    def snapshot(self) -> dict:
        was = self.active
        self.active = False
        try:
            self.paused += 0
            self.active = True
            self.local.busy = False
            self.modules()
        finally:
            self.active = was
        with self.lock:
            return {"checks": dict(self.checks), "written": sorted(self.written),
                    "deleted": sorted(self.deleted), "unknown": sorted(set(self.unknown)),
                    "temp_read": sorted(self.temp_read), "temp_written": sorted(self.temp_written)}


ACTIVE: Recorder | None = None


class paused:
    """Suspend recording on the current thread around work that verifies, rather than consumes, its inputs."""

    def __init__(self):
        self._recorders: list[Recorder | None] = []

    def __enter__(self):
        recorder = ACTIVE
        self._recorders.append(recorder)
        if recorder is not None:
            recorder.local.paused = getattr(recorder.local, "paused", 0) + 1

    def __exit__(self, *exc):
        recorder = self._recorders.pop() if self._recorders else None
        if recorder is not None:
            recorder.local.paused = max(0, getattr(recorder.local, "paused", 0) - 1)


def note_read(path) -> None:
    """Record an input explicitly (one read while recording was paused)."""
    if ACTIVE is not None and ACTIVE.active:
        ACTIVE.note_read(path)


# Functions that read sources only to key b12x's own (disabled) compile caches:
# their reads say nothing about what an export compiles.
BOOKKEEPING = {"b12x._lib.compiler": ("_compute_b12x_package_fingerprint",)}


def _wrap_importlib_metadata(module) -> None:
    fast_path = getattr(module, "FastPath", None)
    if fast_path is None or getattr(fast_path.children, "_export_cache_wrapped", False):
        return
    original = fast_path.children

    def children(self):
        with paused():
            result = original(self)
        if ACTIVE is not None and ACTIVE.recording():
            ACTIVE.guarded(ACTIVE.note_dist_listing, self.root or ".")
        return result

    children._export_cache_wrapped = True
    fast_path.children = children


def install_bookkeeping_pauses() -> None:
    import importlib.abc
    import importlib.util

    def wrap(module):
        if module.__name__ == "importlib.metadata":
            _wrap_importlib_metadata(module)
            return
        for name in BOOKKEEPING.get(module.__name__, ()):
            original = getattr(module, name, None)
            if original is None or getattr(original, "_export_cache_paused", False):
                continue

            def paused_call(*args, _original=original, **kwargs):
                with paused():
                    return _original(*args, **kwargs)
            paused_call._export_cache_paused = True
            setattr(module, name, paused_call)

    watched = set(BOOKKEEPING) | {"importlib.metadata"}

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in watched:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader
            original_exec = loader.exec_module

            def exec_module(module, _exec=original_exec):
                _exec(module)
                wrap(module)
            loader.exec_module = exec_module
            return spec
    for name in watched:
        if name in sys.modules:
            wrap(sys.modules[name])
    sys.meta_path.insert(0, Finder())


# caller file -> files of modules it imported through importlib.import_module
DYNAMIC_IMPORTS: dict[str, set[str]] = {}


def install_dynamic_import_record() -> None:
    import importlib
    original = importlib.import_module
    if getattr(original, "_export_cache_recorded", False):
        return

    def import_module(name, package=None):
        module = original(name, package)
        caller = sys._getframe(1).f_code.co_filename
        filename = getattr(module, "__file__", None)
        if isinstance(filename, str):
            DYNAMIC_IMPORTS.setdefault(caller, set()).add(filename)
        return module
    import_module._export_cache_recorded = True
    importlib.import_module = import_module


def child_bootstrap() -> None:
    """sitecustomize: record this process's observations into READS_ENV/<pid>.json."""
    directory = os.environ.get(READS_ENV)
    root = os.environ.get(ROOT_ENV)
    if not directory or not root:
        return
    if "resource_tracker" in " ".join(getattr(sys, "orig_argv", [])):
        return  # multiprocessing's tracker only unlinks semaphores
    import atexit
    recorder = Recorder(Roots(Path(root), os.environ.get(BUILD_ENV) or None)).install()
    install_dynamic_import_record()
    pid = [os.getpid()]
    Path(directory, f"{pid[0]}.started").write_text("")

    def flush():
        recorder.active = False
        record = recorder.snapshot()
        temporary = Path(directory) / f".{os.getpid()}.tmp"
        temporary.write_text(json.dumps(record))
        os.replace(temporary, Path(directory) / f"{os.getpid()}.json")
    atexit.register(flush)

    def forked():
        # A forked child inherits the recorder; multiprocessing ends it with
        # os._exit, which skips atexit, so flush first.
        Path(directory, f"{os.getpid()}.started").write_text("")
        real_exit = os._exit

        def exit_after_flush(code):
            try:
                flush()
            finally:
                real_exit(code)
        os._exit = exit_after_flush
    os.register_at_fork(after_in_child=forked)


def merge_records(directory: Path) -> dict | None:
    """Union of every process's record; None when a started process left none or two disagree."""
    merged = {"checks": {}, "written": set(), "deleted": set(), "unknown": set()}
    temp_read, temp_written = set(), set()
    for started in directory.glob("*.started"):
        record = started.with_suffix(".json")
        if not record.is_file():
            return None
        data = json.loads(record.read_text())
        temp_read.update(data.get("temp_read", ()))
        temp_written.update(data.get("temp_written", ()))
        merged["written"].update(data["written"])
        merged["deleted"].update(data["deleted"])
        merged["unknown"].update(data["unknown"])
        for check, value in data["checks"].items():
            if check in merged["checks"] and merged["checks"][check] != value:
                merged["unknown"].add("conflicting-observation:" + check)
            merged["checks"].setdefault(check, value)
    # A temporary file is an intermediate only if some process of this export
    # wrote it; one that was already there is an input nothing recorded.
    def made(path):
        while path and path != "/":
            if path in temp_written:
                return True
            path = os.path.dirname(path)
        return False
    for path in sorted(temp_read):
        if not made(path):
            merged["unknown"].add("read-temporary:" + path)
    return {key: sorted(value) if isinstance(value, set) else value for key, value in merged.items()}


class Store:
    """Blobs by content; identities hold candidate check sets; entries describe outputs."""

    def __init__(self, root, *, read_only=False):
        self.root = Path(root)
        self.read_only = read_only
        for sub in ("blobs", "identities", "entries"):
            if read_only:
                if not (self.root / sub).is_dir():
                    raise ValueError(f"missing export cache directory: {self.root / sub}")
            else:
                (self.root / sub).mkdir(parents=True, exist_ok=True)

    def check_output(self, output: Path) -> None:
        """Do not let a cross-release export use the baseline as a workspace."""
        if self.read_only:
            with paused():
                root, path = self.root.resolve(), output.resolve()
                if path.is_relative_to(root) or root.is_relative_to(path):
                    raise ValueError("export output overlaps the read-only cache")

    def _blob(self, checksum: str) -> Path:
        return self.root / "blobs" / checksum[:2] / checksum

    def put_blob(self, source) -> str:
        if self.read_only:
            raise RuntimeError("read-only export cache")
        checksum = file_digest(source)
        target = self._blob(checksum)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=target.parent)
            os.close(fd)
            shutil.copyfile(source, temporary)
            os.chmod(temporary, 0o444)
            os.replace(temporary, target)
        return checksum

    def valid_blob(self, checksum: str) -> bool:
        source = self._blob(checksum)
        return source.is_file() and file_digest(source) == checksum

    def get_blob(self, checksum: str, destination: Path, mode: int) -> bool:
        if not self.valid_blob(checksum):
            return False
        source = self._blob(checksum)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.restore")
        shutil.copyfile(source, temporary)
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
        return True

    def _write_json(self, path: Path, value) -> None:
        # Insertion order kept: restored metadata (geometry dicts) re-enters
        # manifests, which must come out byte-identical to a fresh export.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(value))
        os.replace(temporary, path)

    def lookup_with_reason(self, identity_key: str, roots: Roots):
        """Return ((entry, checks), None) on hit, or (None, reason_dict) on miss."""
        index = self.root / "identities" / identity_key[:2] / identity_key
        if not index.is_dir():
            return None, {"miss_reason": "no-entry"}
        candidates = sorted(index.glob("*.json"), key=lambda path: (path.stat().st_mtime_ns, path.name),
                            reverse=True)
        if not candidates:
            return None, {"miss_reason": "no-entry"}
        values: dict[str, object] = {}
        first_reason = None
        for candidate in candidates:
            try:
                recorded = json.loads(candidate.read_text())
            except (OSError, ValueError):
                if first_reason is None:
                    first_reason = {"miss_reason": "corrupt-entry"}
                continue
            # Older records preserve the writer's randomized set order.
            if self.read_only:
                checks = recorded.get("checks") if isinstance(recorded, dict) else None
                expected_key = stable({"identity": identity_key, "checks": checks})
                if (not isinstance(checks, dict) or not checks or recorded.get("entry") != expected_key
                        or candidate.stem != expected_key):
                    if first_reason is None:
                        first_reason = {"miss_reason": "corrupt-entry"}
                    continue
            checks = recorded["checks"]
            for check in sorted(checks):
                expected = checks[check]
                if check not in values:
                    try:
                        values[check] = evaluate(roots, check)
                    except ValueError:
                        if first_reason is None:
                            first_reason = {"miss_reason": "unsupported-check", "first_diff": check}
                        values[check] = object()
                if values[check] != expected:
                    if first_reason is None:
                        first_reason = {"miss_reason": "check-changed", "first_diff": check}
                    break
            else:
                entry = self.root / "entries" / recorded["entry"][:2] / (recorded["entry"] + ".json")
                try:
                    value = json.loads(entry.read_text())
                except (OSError, ValueError):
                    if first_reason is None:
                        first_reason = {"miss_reason": "corrupt-entry"}
                    continue
                if not self.read_only:
                    os.utime(candidate)
                return (value, recorded["checks"]), None
        return None, (first_reason or {"miss_reason": "no-entry"})

    def lookup(self, identity_key: str, roots: Roots):
        """(entry, checks) of the newest candidate whose checks all hold now, else None."""
        found, _ = self.lookup_with_reason(identity_key, roots)
        return found

    def record(self, identity_key: str, checks: dict, entry: dict) -> str:
        if self.read_only:
            raise RuntimeError("read-only export cache")
        entry_key = stable({"identity": identity_key, "checks": checks})
        self._write_json(self.root / "entries" / entry_key[:2] / (entry_key + ".json"), entry)
        self._write_json(self.root / "identities" / identity_key[:2] / identity_key / (entry_key + ".json"),
                         {"checks": checks, "entry": entry_key})
        return entry_key


def still_valid(roots: Roots, checks: dict) -> bool:
    """Source observations must not have changed while the export ran."""
    for check, expected in checks.items():
        if check.startswith(("file|src:", "list|src:", "dist|src:", "import|src:", "stat|src:", "pydef|src:")):
            actual = evaluate(roots, check)
            if actual != expected:
                stats("source-check-changed", check=check, expected=expected, actual=actual)
                return False
    return True


def store_from_environment() -> Store | None:
    root = os.environ.get("CUTEAFD_EXPORT_CACHE", "")
    if not root or root == "off":
        return None
    return Store(Path(root), read_only=os.environ.get(READ_ONLY_ENV) == "1")


def stats(event: str, **fields) -> None:
    print(f"export cache {event}: " + " ".join(f"{key}={value}" for key, value in fields.items()), flush=True)
    _write_stats(event, **fields)


def _write_stats(event: str, **fields) -> None:
    with paused():
        path = os.environ.get("CUTEAFD_EXPORT_CACHE_STATS")
        if path:
            line = (json.dumps({"event": event, **fields}) + "\n").encode("utf-8")
            with open(path, "ab") as handle:
                # Concurrent exporters share the log. Close releases the lock after flush.
                fcntl.flock(handle, fcntl.LOCK_EX)
                handle.write(line)
                handle.flush()


FORK_MODULE = "file|src:third_party/sparkinfer/b12x/"
# Cache/verification/scheduling plumbing never changes how an individual kernel compiles.
CACHE_PLUMBING = frozenset({
    "src:python/tools/lib/_export_cache.py",
    "src:python/tools/lib/export_cache_site/sitecustomize.py",
    "src:python/tools/lib/_export_jobs.py",
    "src:python/tools/lib/_pinned_sparkinfer.py",
    "src:python/tools/lib/_sparkinfer_capabilities.py",
    "src:scripts/build/verify-sparkinfer-source.py",
    "src:scripts/build/kernel-records.py",
})


def is_fork_module(check: str) -> bool:
    return check.startswith(FORK_MODULE) and check.endswith(".py")


def _is_compiler_prelude_name(name: str) -> bool:
    return (
        name == "src:third_party/sparkinfer/b12x/__init__.py"
        or (name.startswith("src:third_party/sparkinfer/b12x/_lib/") and name.endswith(".py"))
    )


def _is_aot_driver_name(name: str) -> bool:
    return name.startswith("src:python/tools/aot/") and name.endswith(".py")


def _collect_code_globals(code) -> set[str]:
    """All global names loaded by ``code`` or any nested code object it contains."""
    import dis
    import types
    names: set[str] = set()
    pending = [code]
    while pending:
        current = pending.pop()
        for instr in dis.get_instructions(current):
            if instr.opname in ("LOAD_GLOBAL", "LOAD_NAME") and isinstance(instr.argval, str):
                names.add(instr.argval)
        for const in current.co_consts:
            if isinstance(const, types.CodeType):
                pending.append(const)
    return names


def _collect_scope_bindings(nodes) -> tuple[set[str], set[str], set[str], bool]:
    """Collect (local_bound, explicit_globals, explicit_nonlocals, dynamic) for one lexical scope."""
    import ast
    local_bound: set[str] = set()
    explicit_globals: set[str] = set()
    explicit_nonlocals: set[str] = set()
    dynamic = False

    def collect_walrus_in_comp(expr) -> None:
        if expr is None or isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(expr, ast.NamedExpr):
            local_bound.update(_assign_target_names(expr.target))
            collect_walrus_in_comp(expr.value)
            return
        for child in ast.iter_child_nodes(expr):
            collect_walrus_in_comp(child)

    def scan(n) -> None:
        nonlocal dynamic
        if n is None:
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_bound.add(n.name)
            for dec in n.decorator_list:
                scan(dec)
            for d in n.args.defaults:
                scan(d)
            for d in n.args.kw_defaults:
                if d is not None:
                    scan(d)
            for arg in (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs):
                if arg.annotation is not None:
                    scan(arg.annotation)
            if n.args.vararg and n.args.vararg.annotation is not None:
                scan(n.args.vararg.annotation)
            if n.args.kwarg and n.args.kwarg.annotation is not None:
                scan(n.args.kwarg.annotation)
            if n.returns is not None:
                scan(n.returns)
            return
        if isinstance(n, ast.ClassDef):
            local_bound.add(n.name)
            for dec in n.decorator_list:
                scan(dec)
            for base in n.bases:
                scan(base)
            for kw in n.keywords:
                scan(kw.value)
            return
        if isinstance(n, ast.Lambda):
            for d in n.args.defaults:
                scan(d)
            for d in n.args.kw_defaults:
                if d is not None:
                    scan(d)
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if n.generators:
                scan(n.generators[0].iter)
            collect_walrus_in_comp(n)
            return
        if isinstance(n, ast.Global):
            explicit_globals.update(n.names)
            return
        if isinstance(n, ast.Nonlocal):
            explicit_nonlocals.update(n.names)
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                local_bound.add(n.id)
            return
        if isinstance(n, ast.NamedExpr):
            local_bound.update(_assign_target_names(n.target))
            scan(n.value)
            return
        if isinstance(n, ast.ExceptHandler):
            if n.name:
                local_bound.add(n.name)
            if n.type is not None:
                scan(n.type)
            for stmt in n.body:
                scan(stmt)
            return
        if isinstance(n, ast.Import):
            for alias in n.names:
                local_bound.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(n, ast.ImportFrom):
            for alias in n.names:
                if alias.name == "*":
                    dynamic = True
                else:
                    local_bound.add(alias.asname or alias.name)
            return
        if hasattr(ast, "TypeAlias") and isinstance(n, ast.TypeAlias):
            if isinstance(n.name, ast.Name):
                local_bound.add(n.name.id)
            return
        if hasattr(ast, "MatchAs") and isinstance(n, ast.MatchAs):
            if n.name:
                local_bound.add(n.name)
            if n.pattern is not None:
                scan(n.pattern)
            return
        if hasattr(ast, "MatchStar") and isinstance(n, ast.MatchStar):
            if n.name:
                local_bound.add(n.name)
            return
        if hasattr(ast, "MatchMapping") and isinstance(n, ast.MatchMapping):
            if n.rest:
                local_bound.add(n.rest)
            for k in n.keys:
                scan(k)
            for p in n.patterns:
                scan(p)
            return
        for child in ast.iter_child_nodes(n):
            scan(child)

    for item in nodes:
        scan(item)
    return local_bound, explicit_globals, explicit_nonlocals, dynamic


def _node_free_globals(node) -> tuple[set[str], bool]:
    """Return (free_global_names, dynamic_or_unsafe) using Python lexical scopes."""
    import ast
    nodes = node if isinstance(node, list) else [node]
    free_globals: set[str] = set()
    dynamic = False

    def arg_names(args: ast.arguments) -> set[str]:
        names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
        return names

    def visit_type_params(type_params, local_env, enclosing_env, enclosing_for_nested, explicit_globals):
        tp_names: set[str] = set()
        for tp in type_params or ():
            name = getattr(tp, "name", None)
            if isinstance(name, str):
                tp_names.add(name)
        tp_local = local_env | tp_names
        tp_nested = enclosing_for_nested | tp_names
        for tp in type_params or ():
            for attr in ("bound", "default_value"):
                sub = getattr(tp, attr, None)
                if sub is not None:
                    visit(sub, tp_local, enclosing_env, tp_nested, explicit_globals)
        return tp_names

    def visit(n, local_env, enclosing_env: frozenset[str],
              enclosing_for_nested: frozenset[str], explicit_globals: frozenset[str]) -> None:
        nonlocal dynamic
        if n is None:
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                if n.id in explicit_globals or (n.id not in local_env and n.id not in enclosing_env):
                    free_globals.add(n.id)
            elif isinstance(n.ctx, (ast.Store, ast.Del)) and n.id in explicit_globals:
                free_globals.add(n.id)
            return
        if isinstance(n, ast.Call):
            fn = n.func
            if isinstance(fn, ast.Name) and fn.id in ("exec", "eval", "globals", "locals", "__import__"):
                dynamic = True
            elif isinstance(fn, ast.Name) and fn.id == "vars" and not n.args and not n.keywords:
                dynamic = True
            elif isinstance(fn, ast.Attribute) and fn.attr in ("spec_from_file_location", "import_module"):
                dynamic = True
            visit(n.func, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            for arg in n.args:
                visit(arg, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            for kw in n.keywords:
                visit(kw.value, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            return
        if isinstance(n, ast.ImportFrom):
            if any(alias.name == "*" for alias in n.names):
                dynamic = True
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in n.decorator_list:
                visit(dec, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            for d in n.args.defaults:
                visit(d, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            for d in n.args.kw_defaults:
                if d is not None:
                    visit(d, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            tp_names = visit_type_params(
                getattr(n, "type_params", ()), local_env, enclosing_env, enclosing_for_nested, explicit_globals
            )
            ann_local = local_env | tp_names
            ann_nested = enclosing_for_nested | tp_names
            for arg in (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs):
                if arg.annotation is not None:
                    visit(arg.annotation, ann_local, enclosing_env, ann_nested, explicit_globals)
            if n.args.vararg and n.args.vararg.annotation is not None:
                visit(n.args.vararg.annotation, ann_local, enclosing_env, ann_nested, explicit_globals)
            if n.args.kwarg and n.args.kwarg.annotation is not None:
                visit(n.args.kwarg.annotation, ann_local, enclosing_env, ann_nested, explicit_globals)
            if n.returns is not None:
                visit(n.returns, ann_local, enclosing_env, ann_nested, explicit_globals)

            body_bound, fn_globals, fn_nonlocals, body_dyn = _collect_scope_bindings(n.body)
            if body_dyn:
                dynamic = True
            # CuTe JIT factories may declare ``global cute, ...`` solely to publish their own
            # unconditional local import statements for deferred annotation evaluation.
            self_imported_globals: set[str] = set()
            if fn_globals:
                seen_before_import: set[str] = set()
                for stmt in n.body:
                    if isinstance(stmt, ast.Import):
                        for alias in stmt.names:
                            bname = alias.asname or alias.name.split(".")[0]
                            if bname in fn_globals and bname not in seen_before_import:
                                self_imported_globals.add(bname)
                    elif isinstance(stmt, ast.ImportFrom):
                        for alias in stmt.names:
                            if alias.name != "*":
                                bname = alias.asname or alias.name
                                if bname in fn_globals and bname not in seen_before_import:
                                    self_imported_globals.add(bname)
                    elif not isinstance(stmt, ast.Global):
                        for child in ast.walk(stmt):
                            if isinstance(child, ast.Name):
                                seen_before_import.add(child.id)
            effective_fn_globals = fn_globals - self_imported_globals
            fn_enclosing = enclosing_for_nested | tp_names
            fn_locals = (arg_names(n.args) | body_bound | self_imported_globals) - effective_fn_globals - fn_nonlocals
            free_globals.update(effective_fn_globals)
            for nl in fn_nonlocals:
                if nl not in fn_enclosing:
                    free_globals.add(nl)
            fn_for_nested = fn_enclosing | fn_locals
            fn_explicit_globals = frozenset(effective_fn_globals)
            for stmt in n.body:
                visit(stmt, fn_locals, fn_enclosing, fn_for_nested, fn_explicit_globals)
            return
        if isinstance(n, ast.Lambda):
            for d in n.args.defaults:
                visit(d, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            for d in n.args.kw_defaults:
                if d is not None:
                    visit(d, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            body_bound, lam_globals, lam_nonlocals, body_dyn = _collect_scope_bindings([n.body])
            if body_dyn:
                dynamic = True
            lam_locals = (arg_names(n.args) | body_bound) - lam_globals - lam_nonlocals
            lam_for_nested = enclosing_for_nested | lam_locals
            visit(n.body, lam_locals, enclosing_for_nested, lam_for_nested, frozenset())
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_bound: set[str] = set()
            for idx, gen in enumerate(n.generators):
                if idx == 0:
                    visit(gen.iter, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
                else:
                    visit(gen.iter, comp_bound, enclosing_for_nested, enclosing_for_nested | comp_bound, frozenset())
                comp_bound.update(_assign_target_names(gen.target))
                visit(gen.target, comp_bound, enclosing_for_nested, enclosing_for_nested | comp_bound, frozenset())
                for cond in gen.ifs:
                    visit(cond, comp_bound, enclosing_for_nested, enclosing_for_nested | comp_bound, frozenset())
            comp_nested = enclosing_for_nested | comp_bound
            if isinstance(n, ast.DictComp):
                visit(n.key, comp_bound, enclosing_for_nested, comp_nested, frozenset())
                visit(n.value, comp_bound, enclosing_for_nested, comp_nested, frozenset())
            else:
                visit(n.elt, comp_bound, enclosing_for_nested, comp_nested, frozenset())
            return
        if isinstance(n, ast.ClassDef):
            for dec in n.decorator_list:
                visit(dec, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            tp_names = visit_type_params(
                getattr(n, "type_params", ()), local_env, enclosing_env, enclosing_for_nested, explicit_globals
            )
            cls_enclosing = enclosing_for_nested | tp_names
            for base in n.bases:
                visit(base, local_env | tp_names, enclosing_env, cls_enclosing, explicit_globals)
            for kw in n.keywords:
                visit(kw.value, local_env | tp_names, enclosing_env, cls_enclosing, explicit_globals)

            _, cls_globals, cls_nonlocals, cls_dyn = _collect_scope_bindings(n.body)
            if cls_dyn:
                dynamic = True
            free_globals.update(cls_globals)
            for nl in cls_nonlocals:
                if nl not in cls_enclosing:
                    free_globals.add(nl)
            cls_explicit_globals = frozenset(cls_globals)
            cls_bound: set[str] = set()
            for stmt in n.body:
                if isinstance(stmt, ast.Assign):
                    visit(stmt.value, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    for target in stmt.targets:
                        visit(target, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                        for bname in _assign_target_names(target):
                            if bname not in cls_explicit_globals and bname not in cls_nonlocals:
                                cls_bound.add(bname)
                elif isinstance(stmt, ast.AnnAssign):
                    visit(stmt.annotation, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    if stmt.value is not None:
                        visit(stmt.value, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    visit(stmt.target, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    if stmt.value is not None:
                        for bname in _assign_target_names(stmt.target):
                            if bname not in cls_explicit_globals and bname not in cls_nonlocals:
                                cls_bound.add(bname)
                elif isinstance(stmt, ast.AugAssign):
                    if isinstance(stmt.target, ast.Name):
                        tid = stmt.target.id
                        if tid in cls_explicit_globals or (tid not in cls_bound and tid not in cls_enclosing):
                            free_globals.add(tid)
                    else:
                        visit(stmt.target, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    visit(stmt.value, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    if isinstance(stmt.target, ast.Name):
                        if stmt.target.id not in cls_explicit_globals and stmt.target.id not in cls_nonlocals:
                            cls_bound.add(stmt.target.id)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    visit(stmt, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                    if stmt.name not in cls_explicit_globals and stmt.name not in cls_nonlocals:
                        cls_bound.add(stmt.name)
                elif isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        bname = alias.asname or alias.name.split(".")[0]
                        if bname not in cls_explicit_globals and bname not in cls_nonlocals:
                            cls_bound.add(bname)
                elif isinstance(stmt, ast.ImportFrom):
                    if any(alias.name == "*" for alias in stmt.names):
                        dynamic = True
                    else:
                        for alias in stmt.names:
                            bname = alias.asname or alias.name
                            if bname not in cls_explicit_globals and bname not in cls_nonlocals:
                                cls_bound.add(bname)
                elif isinstance(stmt, ast.Delete):
                    for target in stmt.targets:
                        visit(target, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
                        for bname in _assign_target_names(target):
                            cls_bound.discard(bname)
                else:
                    visit(stmt, cls_bound, cls_enclosing, cls_enclosing, cls_explicit_globals)
            return
        if isinstance(n, ast.AugAssign):
            if isinstance(n.target, ast.Name):
                tid = n.target.id
                if tid in explicit_globals or (tid not in local_env and tid not in enclosing_env):
                    free_globals.add(tid)
            else:
                visit(n.target, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            visit(n.value, local_env, enclosing_env, enclosing_for_nested, explicit_globals)
            return
        if hasattr(ast, "TypeAlias") and isinstance(n, ast.TypeAlias):
            tp_names = visit_type_params(
                getattr(n, "type_params", ()), local_env, enclosing_env, enclosing_for_nested, explicit_globals
            )
            visit(n.value, local_env | tp_names, enclosing_env, enclosing_for_nested | tp_names, explicit_globals)
            return
        for child in ast.iter_child_nodes(n):
            visit(child, local_env, enclosing_env, enclosing_for_nested, explicit_globals)

    for root_node in nodes:
        visit(root_node, frozenset(), frozenset(), frozenset(), frozenset())
    return free_globals, dynamic


def _top_level_import_map(tree) -> dict[str, list[tuple[int, str, str]]]:
    """Map top-level imported local names to [(level, module, attr_or_empty), ...]."""
    import ast
    mapping: dict[str, list[tuple[int, str, str]]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".")[0]
                mapping.setdefault(local, []).append((0, alias.name, ""))
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                mapping.setdefault(local, []).append((stmt.level or 0, mod, alias.name))
    return mapping


class Executed:
    """The repo sources one program's compilation depended on.

    Every repo file whose code ran while it compiled (sys.monitoring PY_START,
    re-armed per program), every module first imported meanwhile, every module
    referenced by the program recipe (including pre-instantiated dataclasses,
    classes and enums), and each file's transitive static + dynamic import
    closure. Monolithic AOT driver scripts (python/tools/aot/*.py) are narrowed
    to their actually-executed definitions via line-independent ``pydef|``
    checks, failing closed to whole-file checks whenever anything is dynamic
    or ambiguous.
    """

    TOOL_NAME = "cuteafd-export-cache"

    def __init__(self, roots: Roots):
        self.roots = roots
        self.fork = str(roots.sparkinfer / "b12x")
        self.tool = None
        for tool in (4, 3):
            if sys.monitoring.get_tool(tool) is None:
                sys.monitoring.use_tool_id(tool, self.TOOL_NAME)
                self.tool = tool
                break
        self._file_names: dict[str, str | None] = {}
        self._cached_sys_path: tuple[str, ...] | None = None
        self._cached_search_roots: tuple[Path, ...] = ()
        self._cached_top_names: set[str] = set()
        self._module_file_cache: dict[tuple[str, tuple[Path, ...]], str | None] = {}
        self.codes: set[tuple[str, str, str]] = set()
        self.files: set[str] = set()
        self.last_files: set[str] = set()
        self.closures: dict[str, frozenset] = {}
        self.unparsed: set[str] = set()
        self.loaded: set[str] = set()

    @property
    def available(self) -> bool:
        return self.tool is not None

    def _source_info(self, filename: str) -> tuple[str | None, str | None]:
        """Return (realpath, src_name) for a trackable repo source file, else (None, None)."""
        if not filename or filename.startswith("<"):
            return None, None
        cached = self._file_names.get(filename)
        if cached is not None or filename in self._file_names:
            return cached if cached is not None else (None, None)
        resolved = os.path.realpath(filename)
        name = self.roots.name(resolved)
        if name is None or not name.startswith("src:") or name in CACHE_PLUMBING:
            self._file_names[filename] = None
            return None, None
        info = (resolved, name)
        self._file_names[filename] = info
        return info

    def note_code(self, code) -> None:
        resolved, _ = self._source_info(code.co_filename)
        if resolved is not None:
            self.files.add(resolved)
            self.codes.add((resolved, code.co_qualname, code.co_name))

    def _start(self, code, offset):
        self.note_code(code)
        return sys.monitoring.DISABLE

    def begin(self) -> None:
        self.files = set()
        self.codes = set()
        self.loaded = {name for name, module in sys.modules.items() if getattr(module, "__file__", None)}
        if self.tool is not None:
            sys.monitoring.register_callback(self.tool, sys.monitoring.events.PY_START, self._start)
            sys.monitoring.set_events(self.tool, sys.monitoring.events.PY_START)
            sys.monitoring.restart_events()

    def pause(self) -> None:
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, 0)

    def resume(self) -> None:
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, sys.monitoring.events.PY_START)
            sys.monitoring.restart_events()

    def close(self) -> None:
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, 0)
            sys.monitoring.free_tool_id(self.tool)
            self.tool = None

    def end(self, recipe=None) -> tuple[set[str], set[tuple[str, str]], set[str]]:
        """Return (whole_files, driver_pydefs, driver_files_touched)."""
        if self.tool is None:
            # No monitoring slot: every loaded repo module counts (coarse, sound).
            whole = set()
            for module in list(sys.modules.values()):
                filename = getattr(module, "__file__", None)
                if isinstance(filename, str):
                    resolved, _ = self._source_info(filename)
                    if resolved is not None:
                        whole.add(resolved)
            return whole, set(), set()
        sys.monitoring.set_events(self.tool, 0)
        self.last_files = set(self.files)
        whole_files: set[str] = set()
        driver_codes: dict[str, set[tuple[str, str]]] = {}
        newly_imported: set[str] = set()

        for name, module in list(sys.modules.items()):
            filename = getattr(module, "__file__", None)
            if name not in self.loaded and isinstance(filename, str):
                resolved, _ = self._source_info(filename)
                if resolved is not None:
                    newly_imported.add(resolved)
                    whole_files.add(resolved)

        recipe_whole, recipe_driver_fns, recipe_driver_syms = recipe_sources(recipe, self.roots)
        whole_files.update(recipe_whole)
        recipe_lambda_codes = {
            (os.path.realpath(fn.__code__.co_filename), fn.__code__.co_qualname): fn
            for fn in recipe_driver_fns if fn.__code__.co_name == "<lambda>"
        }
        for fn in recipe_driver_fns:
            resolved, src_name = self._source_info(fn.__code__.co_filename)
            if resolved is not None and _is_aot_driver_name(src_name):
                driver_codes.setdefault(resolved, set()).add((fn.__code__.co_qualname, fn.__code__.co_name))
        for resolved, qualname in recipe_driver_syms:
            driver_codes.setdefault(resolved, set()).add((qualname, qualname.rsplit(".", 1)[-1]))

        for resolved, qualname, co_name in self.codes:
            _, src_name = self._source_info(resolved)
            if src_name is not None and _is_aot_driver_name(src_name) and resolved not in newly_imported:
                driver_codes.setdefault(resolved, set()).add((qualname, co_name))
            else:
                whole_files.add(resolved)

        driver_pydefs: set[tuple[str, str]] = set()
        driver_files_touched: set[str] = set()
        executed_by_file: dict[str, set[str]] = {}
        for resolved, qualname, co_name in self.codes:
            if co_name != "<module>":
                executed_by_file.setdefault(resolved, set()).add(qualname)

        for driver_path, code_entries in driver_codes.items():
            if driver_path in whole_files:
                continue
            resolved_defs, imported_files = self._resolve_driver_defs(
                driver_path, code_entries, recipe_lambda_codes
            )
            if resolved_defs is None:
                whole_files.add(driver_path)
            else:
                driver_files_touched.add(driver_path)
                for sym in resolved_defs:
                    driver_pydefs.add((driver_path, sym))
                whole_files.update(imported_files)

        pending = list(whole_files)
        while pending:
            path = pending.pop()
            deps = set(self.closure(path))
            # Also include function-local imports inside functions that actually executed in `path`.
            exec_quals = executed_by_file.get(path)
            if exec_quals:
                deps.update(self._executed_func_imports(path, exec_quals))
            for dependency in deps:
                if dependency not in whole_files:
                    whole_files.add(dependency)
                    pending.append(dependency)
        return whole_files, driver_pydefs, driver_files_touched

    def _resolve_driver_defs(self, driver_path: str, code_entries: set[tuple[str, str]],
                             recipe_lambda_codes: dict) -> tuple[set[str] | None, set[str]]:
        """Resolve executed defs in a python/tools/aot driver into pydef symbols + imported repo files.

        Returns (None, empty) to fail closed to whole-file hashing whenever any
        executed definition is dynamic, top-level, missing or ambiguous.
        """
        import builtins
        import types
        tree = _parse_ast_cached(Path(driver_path))
        if tree is None:
            return None, set()
        import_map = _top_level_import_map(tree)
        builtin_names = set(dir(builtins))
        pending_syms: list[str] = []
        seen_syms: set[str] = set()
        imported_files: set[str] = set()

        def resolve_import_entries(entries):
            for level, mod, attr in entries:
                for dep in self._resolve_import(driver_path, level, mod, (attr,) if attr else ()):
                    imported_files.add(dep)

        for qualname, co_name in code_entries:
            if co_name == "<module>":
                return None, set()
            if co_name == "<lambda>":
                fn = recipe_lambda_codes.get((driver_path, qualname))
                if fn is not None:
                    # The lambda's own bytecode is in recipe_identity; key its globals
                    # AND their top-level binding statements (including re-aliased imports).
                    for gname in _collect_code_globals(fn.__code__):
                        if gname in ("exec", "eval", "globals", "locals", "__import__", "vars"):
                            return None, set()
                        in_import_map = gname in import_map
                        top_nodes = _top_level_symbol_nodes(tree, gname)
                        if gname in builtin_names and not in_import_map and top_nodes is None:
                            continue
                        if top_nodes is None:
                            return None, set()
                        pending_syms.append(gname)
                        if in_import_map:
                            resolve_import_entries(import_map[gname])
                        if gname in fn.__globals__:
                            val = fn.__globals__[gname]
                            if isinstance(val, types.ModuleType):
                                mod_file = getattr(val, "__file__", None)
                                if isinstance(mod_file, str):
                                    dep, _ = self._source_info(mod_file)
                                    if dep is not None:
                                        imported_files.add(dep)
                            elif isinstance(val, type):
                                for cls in val.__mro__:
                                    mod = sys.modules.get(getattr(cls, "__module__", ""))
                                    mod_file = getattr(mod, "__file__", None) if mod else None
                                    dep, _ = self._source_info(mod_file) if isinstance(mod_file, str) else (None, None)
                                    if dep == driver_path:
                                        cls_qual = getattr(cls, "__qualname__", "")
                                        if not cls_qual:
                                            return None, set()
                                        pending_syms.append(cls_qual)
                                    elif dep is not None:
                                        imported_files.add(dep)
                            elif isinstance(val, types.FunctionType):
                                mod = sys.modules.get(getattr(val, "__module__", ""))
                                mod_file = getattr(mod, "__file__", None) if mod else None
                                dep, _ = self._source_info(mod_file) if isinstance(mod_file, str) else (None, None)
                                if dep == driver_path:
                                    pending_syms.append(val.__qualname__)
                                elif dep is not None:
                                    imported_files.add(dep)
                else:
                    top = qualname.split(".")[0]
                    if not top or top == "<lambda>":
                        return None, set()
                    pending_syms.append(top)
            else:
                pending_syms.append(qualname)

        while pending_syms:
            sym = _promote_driver_symbol(tree, pending_syms.pop())
            if sym in seen_syms:
                continue
            nodes = _resolve_pydef_nodes(tree, sym)
            if nodes is None:
                return None, set()
            free_names, dynamic = _node_free_globals(nodes)
            if dynamic:
                return None, set()
            for gname in free_names:
                in_import_map = gname in import_map
                top_nodes = _top_level_symbol_nodes(tree, gname)
                if gname in builtin_names and not in_import_map and top_nodes is None:
                    continue
                if top_nodes is None:
                    return None, set()
                if in_import_map:
                    resolve_import_entries(import_map[gname])
                if gname not in seen_syms:
                    pending_syms.append(gname)
            seen_syms.add(sym)
            for node in nodes:
                imported_files.update(self._imports_from_node(driver_path, node))
        return seen_syms, imported_files

    def closure(self, path: str) -> frozenset:
        # The parsed imports never change; dynamic imports keep accruing.
        if path not in self.closures:
            self.closures[path] = frozenset(self._imports(path))
        dynamic = set()
        for target in DYNAMIC_IMPORTS.get(path, ()):
            resolved, _ = self._source_info(target)
            if resolved is not None:
                dynamic.add(resolved)
        result = self.closures[path] | frozenset(dynamic)
        if path in self.unparsed:
            result |= frozenset(self._package_modules(path))  # loaded by now, not when parsed
        return result

    def _base_roots_and_top_names(self) -> tuple[tuple[Path, ...], set[str]]:
        current_path = tuple(sys.path)
        if self._cached_sys_path == current_path:
            return self._cached_search_roots, self._cached_top_names
        roots = [self.roots.sparkinfer, self.roots.source / "python/tools/aot",
                 self.roots.source / "python/tools/lib", self.roots.source / "scripts/build"]
        for entry in current_path:
            if not entry:
                continue
            resolved = os.path.realpath(entry)
            name = self.roots._name_resolved(resolved)
            if name is not None and name.startswith("src:"):
                roots.append(Path(resolved))
        seen: set[str] = set()
        ordered: list[Path] = []
        top_names: set[str] = set()
        for root in roots:
            key = str(root)
            if key not in seen and root.is_dir():
                seen.add(key)
                ordered.append(root)
                try:
                    for item in os.listdir(root):
                        if item == "__pycache__" or item.startswith("."):
                            continue
                        top_names.add(item[:-3] if item.endswith(".py") else item)
                except OSError:
                    pass
        self._cached_sys_path = current_path
        self._cached_search_roots = tuple(ordered)
        self._cached_top_names = top_names
        self._module_file_cache.clear()
        return self._cached_search_roots, self._cached_top_names

    def _module_file(self, name: str) -> str | None:
        if not name:
            return None
        base_roots, top_names = self._base_roots_and_top_names()
        head = name.split(".", 1)[0]
        if head not in top_names:
            return None
        cache_key = (name, base_roots)
        if cache_key in self._module_file_cache:
            return self._module_file_cache[cache_key]
        parts = name.split(".")
        result = None
        for root in base_roots:
            base = root.joinpath(*parts)
            for candidate in (base / "__init__.py", base.with_suffix(".py")):
                if candidate.is_file():
                    resolved, _ = self._source_info(str(candidate))
                    if resolved is not None:
                        result = resolved
                        break
            if result is not None:
                break
        self._module_file_cache[cache_key] = result
        return result

    def _package_parts(self, path: str, search_roots: tuple[Path, ...]) -> list[str]:
        p = Path(path)
        for root in search_roots:
            try:
                relative = p.relative_to(root).with_suffix("")
            except ValueError:
                continue
            parts = list(relative.parts)
            return parts[:-1]
        return []

    def _resolve_import(self, origin_path: str, level: int, module: str, names) -> set[str]:
        base_roots, _ = self._base_roots_and_top_names()
        found: set[str] = set()

        def add(dotted: str):
            pieces = [piece for piece in dotted.split(".") if piece]
            for index in range(1, len(pieces) + 1):
                file = self._module_file(".".join(pieces[:index]))
                if file:
                    found.add(file)

        if level:
            package = self._package_parts(origin_path, base_roots)
            base = package[:len(package) - (level - 1)] if level > 1 else package
            target_mod = ".".join(base + ([module] if module else []))
            rel_dir = Path(origin_path).parent
            for _ in range(level - 1):
                rel_dir = rel_dir.parent
            if module:
                rel_base = rel_dir.joinpath(*module.split("."))
                for candidate in (rel_base / "__init__.py", rel_base.with_suffix(".py")):
                    if candidate.is_file():
                        dep, _ = self._source_info(str(candidate))
                        if dep is not None:
                            found.add(dep)
            for alias_name in names:
                if alias_name and alias_name != "*":
                    sub_base = (rel_dir.joinpath(*module.split(".")) if module else rel_dir) / alias_name
                    for candidate in (sub_base / "__init__.py", sub_base.with_suffix(".py")):
                        if candidate.is_file():
                            dep, _ = self._source_info(str(candidate))
                            if dep is not None:
                                found.add(dep)
        else:
            target_mod = module
        add(target_mod)
        for alias_name in names:
            if alias_name and alias_name != "*":
                add((target_mod + "." if target_mod else "") + alias_name)
        return found

    def _imports_from_node(self, path: str, node) -> set[str]:
        import ast
        found: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                for alias in child.names:
                    found.update(self._resolve_import(path, 0, alias.name, ()))
            elif isinstance(child, ast.ImportFrom):
                found.update(self._resolve_import(
                    path, child.level or 0, child.module or "",
                    tuple(alias.name for alias in child.names),
                ))
        return found

    @staticmethod
    def _is_cached_decorator(decorator) -> bool:
        import ast
        if isinstance(decorator, ast.Call):
            decorator = decorator.func
        if isinstance(decorator, ast.Name):
            return decorator.id in ("lru_cache", "cache", "cached_property")
        if isinstance(decorator, ast.Attribute):
            return decorator.attr in ("lru_cache", "cache", "cached_property")
        return False

    def _module_level_imports(self, path: str, tree) -> set[str]:
        """Walk module-level, class-body, and @*cache-decorated function imports (never unrelated unexecuted functions)."""
        import ast
        found: set[str] = set()

        def walk_scope(stmts):
            for stmt in stmts:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        found.update(self._resolve_import(path, 0, alias.name, ()))
                elif isinstance(stmt, ast.ImportFrom):
                    found.update(self._resolve_import(
                        path, stmt.level or 0, stmt.module or "",
                        tuple(alias.name for alias in stmt.names),
                    ))
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(self._is_cached_decorator(d) for d in stmt.decorator_list):
                        found.update(self._imports_from_node(path, stmt))
                elif isinstance(stmt, ast.ClassDef):
                    walk_scope(stmt.body)
                else:
                    for attr in ("body", "orelse", "finalbody"):
                        sub = getattr(stmt, attr, None)
                        if isinstance(sub, list):
                            walk_scope(sub)
                    for handler in getattr(stmt, "handlers", ()) or ():
                        walk_scope(handler.body)
                    for case in getattr(stmt, "cases", ()) or ():
                        walk_scope(case.body)

        walk_scope(tree.body)
        return found

    def _executed_func_imports(self, path: str, qualnames: set[str]) -> set[str]:
        """Function-local imports inside functions that actually executed in ``path``."""
        tree = _parse_ast_cached(Path(path))
        if tree is None:
            return set()
        found: set[str] = set()
        for qualname in qualnames:
            nodes = _resolve_pydef_nodes(tree, qualname)
            if nodes is None and "<locals>" in qualname:
                nodes = _resolve_pydef_nodes(tree, qualname.split(".")[0])
            if nodes is None:
                continue
            for node in nodes:
                found.update(self._imports_from_node(path, node))
        return found

    def _imports(self, path: str):
        try:
            text = Path(path).read_text()
            tree = _parse_ast_cached(Path(path))
            if tree is None:
                raise ValueError("unparseable")
        except (OSError, SyntaxError, ValueError):
            self.unparsed.add(path)  # unreadable: everything loaded near it counts
            return set()
        found = self._module_level_imports(path, tree)
        # Imports by computed name: every module this file's code ever imported
        # through importlib.import_module (prelude or program; recorded by the
        # wrapper installed at bootstrap). Lazy package __getattr__ resolves
        # through it. Other dynamic loaders key the file's whole loaded package.
        if "__import__(" in text or "spec_from_file_location" in text or "exec(" in text:
            self.unparsed.add(path)
        return found

    def _package_modules(self, path: str):
        directory = os.path.dirname(path)
        result = set()
        for module in list(sys.modules.values()):
            filename = getattr(module, "__file__", None)
            if isinstance(filename, str):
                resolved = os.path.realpath(filename)
                if resolved.startswith(directory + "/"):
                    dep, _ = self._source_info(resolved)
                    if dep is not None:
                        result.add(dep)
        return result


# A fork pin bump rewrites the lock and pyproject.toml, which manifests embed, so
# whole-command entries key them. An exported program does not embed them: the
# fork files it compiled from are keyed by content (and lock verification proves
# the tree is the locked one), so one kernel edit re-exports only the programs
# that read it. CUTEAFD_BUILD_KIND selects which programs an invocation exports,
# never how any single program compiles, so WIP and release share entries.
PROGRAM_NEUTRAL_CHECKS = frozenset({
    "file|src:third_party/sparkinfer.lock.json",
    "file|src:third_party/sparkinfer/pyproject.toml",
    "env|CUTEAFD_BUILD_KIND",
})


class SingleProcessRecorder(Recorder):
    """The lazy worker has no sitecustomize or child-record merge."""

    def _dispatch(self, event, args):
        if event in ("os.fork", "os.forkpty"):
            self.unknown.add("unrecorded fork")
        super()._dispatch(event, args)

    def note_child(self, executable, argv, environment=None) -> None:
        if os.path.basename(os.fsdecode(executable or (argv or [""])[0])).startswith("python"):
            self.unknown.add("unrecorded Python child")
            return
        super().note_child(executable, argv, environment)


class ProgramCache:
    """Per-program reuse inside one recorded export (dsv4, vision, audio, fp8_moe, exl3, v41_fp8).

    A program's key is its static identity plus ONLY the minimal compiler-runtime
    prelude (``b12x/_lib`` bootstrap + top-level compile env/data reads) and the
    exact repo sources, import-time checks, shadow-import probes and observations
    that compiling this single program depended on. Available only under a live
    recorder: without one nothing is reused or stored.
    """

    def __init__(self, output_dir, *, record_only=False):
        self.recorder = ACTIVE if ACTIVE is not None and ACTIVE.active else None
        # Freeze knobs read directly by native code before importing the compiler.
        with paused():
            self.static_env = static_environment() if record_only else None
        self.store = store_from_environment() if self.recorder and not record_only else None
        self.toolchain = toolchain_identity() if self.store else None
        self.enabled = bool(
            self.recorder and (record_only or (self.store and self.toolchain))
            and not _kernel_records_active()
        )
        self.output = Path(output_dir).resolve()
        if self.store is not None:
            self.store.check_output(self.output)
        self.prelude: set[str] = set()
        self.hits = self.misses = self.uncacheable = 0
        self.unidentified: list[str] = []
        self.miss_reasons: dict[str, int] = {}
        self.first_diffs: dict[str, int] = {}
        self._file_to_modules: dict[str, set[str]] = {}
        self._indexed_modules: set[str] = set()
        self._sys_path_snapshot: tuple[str, ...] | None = None
        self._src_sys_path: list[tuple[str, str]] = []
        self._shadow_probes_cache: dict[str, set[str]] = {}

    def _refresh_module_index(self) -> None:
        roots = self.recorder.roots
        for modname, module in list(sys.modules.items()):
            if modname in self._indexed_modules:
                continue
            filename = getattr(module, "__file__", None)
            if not isinstance(filename, str):
                continue
            self._indexed_modules.add(modname)
            if roots.external_module(filename):
                continue
            resolved = os.path.realpath(filename)
            if roots._name_resolved(resolved) is not None:
                self._file_to_modules.setdefault(resolved, set()).add(modname)

    def _source_sys_path(self) -> list[tuple[str, str]]:
        current = tuple(sys.path)
        if self._sys_path_snapshot == current:
            return self._src_sys_path
        roots = self.recorder.roots
        entries: list[tuple[str, str]] = []
        for entry in current:
            if not entry:
                continue
            dir_resolved = os.path.realpath(entry)
            name = roots._name_resolved(dir_resolved)
            if name is not None and name.startswith("src:"):
                entries.append((dir_resolved, name))
        self._sys_path_snapshot = current
        self._src_sys_path = entries
        self._shadow_probes_cache.clear()
        return entries

    def _import_checks_for_file(self, resolved: str) -> set[str]:
        checks: set[str] = set()
        modnames = self._file_to_modules.get(resolved, ())
        with self.recorder.lock:
            for modname in modnames:
                parts = modname.split(".")
                for i in range(1, len(parts) + 1):
                    checks.update(self.recorder.import_checks.get(".".join(parts[:i]), ()))
        # Also synthesize shadow-import probes for source sys.path entries preceding this file's root.
        src_paths = self._source_sys_path()
        for modname in modnames:
            top_pkg = modname.split(".")[0]
            if not top_pkg or top_pkg == "__main__":
                continue
            cached_probes = self._shadow_probes_cache.get(top_pkg)
            if cached_probes is not None:
                checks.update(cached_probes)
                continue
            probes: set[str] = set()
            for dir_resolved, name in src_paths:
                self.recorder.guarded(self.recorder.note_import, dir_resolved, top_pkg)
                probes.add(f"import|{name}|{top_pkg}")
                if resolved.startswith(dir_resolved + "/"):
                    break
            self._shadow_probes_cache[top_pkg] = probes
            checks.update(probes)
        return checks

    def start(self) -> None:
        if self.enabled:
            self.recorder.modules()
            self._refresh_module_index()
            with self.recorder.lock:
                if set(self.recorder.unknown):
                    self.enabled = False  # the prelude itself escaped the record
                    return
                prelude: set[str] = set()
                # Minimal compiler-runtime prelude: b12x/_lib bootstrap modules + their import-time checks.
                for check in list(self.recorder.checks):
                    if check.startswith("file|") and _is_compiler_prelude_name(check[5:]):
                        prelude.add(check)
                        resolved = str(self.recorder.roots.path(check[5:]).resolve())
                        prelude.update(self.recorder.module_checks.get(resolved, ()))
                        for modname in self._file_to_modules.get(resolved, ()):
                            parts = modname.split(".")
                            for i in range(1, len(parts) + 1):
                                prelude.update(self.recorder.import_checks.get(".".join(parts[:i]), ()))
                # Top-level env vars and non-.py data files (e.g. LUT JSON / capacity constants)
                # read directly before start() so cached startup reads never escape per-program keys.
                for check in self.recorder.toplevel_checks:
                    if check.startswith(("env|", "file-user-magic|")):
                        prelude.add(check)
                    elif check.startswith("file|src:") and not check.endswith(".py"):
                        prelude.add(check)
                self.prelude = prelude - PROGRAM_NEUTRAL_CHECKS
            self.executed = Executed(self.recorder.roots)

    def close(self) -> None:
        executed = getattr(self, "executed", None)
        if executed is not None:
            executed.close()

    def pause_execution_tracking(self):
        """Suspend execution tracking and recording around post-compile validators."""
        from contextlib import contextmanager

        @contextmanager
        def _pause():
            if not self.enabled:
                yield
                return
            self.executed.pause()
            with paused():
                try:
                    yield
                finally:
                    self.executed.resume()
        return _pause()

    def key(self, identity: dict) -> str:
        return stable({"schema": SCHEMA, "layer": "program", "toolchain": self.toolchain, **identity})

    def _record_miss(self, identity, key, miss_reason, first_diff=None):
        self.miss_reasons[miss_reason] = self.miss_reasons.get(miss_reason, 0) + 1
        if first_diff:
            self.first_diffs[first_diff] = self.first_diffs.get(first_diff, 0) + 1
        self._lookup_event("program-miss", identity, key, miss_reason=miss_reason, first_diff=first_diff)

    def _lookup_event(self, event, identity, key, **detail):
        # Keep high-volume details in JSONL. Never log the recipe, metadata
        # or observed values (especially environment variables).
        label = identity.get("label") or identity.get("stem")
        if not label and identity.get("exporter") == "exl3_variant":
            label = f"exl3_w{identity.get('width')}_m{identity.get('capacity')}_k{identity.get('topk')}"
        _write_stats(event, layer="program", identity_key=key,
                     exporter=identity.get("exporter"), label=label, **detail)

    def _baseline_error(self, entry, target_dir: Path) -> str | None:
        """Validate every member before restoring any file from the frozen baseline."""
        if (not isinstance(entry, dict) or not isinstance(entry.get("metadata"), dict)
                or not isinstance(entry.get("files"), dict) or not entry["files"]):
            return "corrupt-entry"
        for name, item in entry["files"].items():
            if (not isinstance(item, dict) or not isinstance(item.get("blob"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", item["blob"])
                    or type(item.get("mode")) is not int or not 0 <= item["mode"] <= 0o777):
                return "corrupt-entry"
            relative = Path(name)
            if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                    or relative.as_posix() != name or "\x00" in name):
                return "corrupt-entry"
            path = target_dir / relative
            try:
                if path.resolve() != path or path.is_dir():
                    return "corrupt-entry"
            except (OSError, RuntimeError):
                return "corrupt-entry"
        if not all(self.store.valid_blob(item["blob"]) for item in entry["files"].values()):
            return "missing-blob"
        return None

    def lookup(self, identity: dict, *, validate_metadata=None, output_dir=None):
        """Restore a hit's files into the output directory; return its metadata, else None.

        When ``validate_metadata`` is supplied, it runs on the cached metadata
        before any blob is restored into ``output_dir``: raising aborts the
        lookup fail-closed with zero files written; returning ``False`` treats
        the entry as a cache miss without restoring files.
        """
        if self.store is not None and self.store.read_only:
            self.store.check_output(Path(output_dir) if output_dir is not None else self.output)
        if not self.enabled:
            return None
        target_dir = Path(output_dir).resolve() if output_dir is not None else self.output
        key = self.key(identity)
        with paused():
            found, miss_info = self.store.lookup_with_reason(key, self.recorder.roots)
        if found is None:
            self._record_miss(identity, key, **(miss_info or {"miss_reason": "no-entry"}))
            return None
        entry, checks = found
        if self.store.read_only:
            with paused():
                problem = self._baseline_error(entry, target_dir)
            if problem:
                self._record_miss(identity, key, problem)
                return None
        metadata = entry["metadata"]
        if validate_metadata is not None and validate_metadata(metadata) is False:
            self._record_miss(identity, key, "metadata-rejected")
            return None
        with paused():
            for name, item in entry["files"].items():
                if not self.store.get_blob(item["blob"], target_dir / name, item["mode"]):
                    self._record_miss(identity, key, "missing-blob")
                    return None
        # Restored files are this export's outputs exactly as if it had written them.
        for name in entry["files"]:
            self.recorder.guarded(self.recorder.note_write, target_dir / name)
        # Keep the reused program's inputs in the invocation's record.
        with self.recorder.lock:
            for check, value in checks.items():
                self.recorder.checks.setdefault(check, value)
        self.hits += 1
        if self.store.read_only:
            self._lookup_event("program-hit", identity, key)
        return metadata

    def scope(self, recipe=None):
        """Track one program's compilation sources.

        ``recipe`` should name the callable encapsulating the program's construction
        and compile arguments (or a tuple containing it alongside pre-instantiated
        inputs). When ``recipe`` is omitted or carries no callable function, the
        already-running caller frame is recorded automatically so inline compile
        literals in the caller cannot escape the cache key.
        """
        if not self.enabled:
            from contextlib import nullcontext
            return nullcontext(None)
        self.executed.begin()
        if not _has_callable_recipe(recipe):
            try:
                caller_code = sys._getframe(1).f_code
            except ValueError:
                caller_code = None
            if caller_code is not None:
                self.executed.note_code(caller_code)

        def closing(scope):
            whole_files, driver_pydefs, driver_files = self.executed.end(recipe=recipe)
            self._refresh_module_index()
            for path in whole_files:
                self.recorder.note_read(path)
                with self.recorder.lock:
                    mod_checks = set(self.recorder.module_checks.get(path, ()))
                scope.checks.update(mod_checks)
                scope.checks.update(self._import_checks_for_file(path))
            for path, sym in driver_pydefs:
                if self.recorder.note_pydef(path, sym) is None:
                    self.recorder.note_read(path)
            for path in driver_files:
                with self.recorder.lock:
                    mod_checks = {
                        c for c in self.recorder.module_checks.get(path, ())
                        if not (c.startswith("file|src:") and c.endswith(".py"))
                    }
                scope.checks.update(mod_checks)
                scope.checks.update(self._import_checks_for_file(path))
        return self.recorder.scope(closing)

    def program_checks(self, scope) -> dict:
        with self.recorder.lock:
            names = (self.prelude | scope.checks) - PROGRAM_NEUTRAL_CHECKS
            return {
                name: self.recorder.checks[name]
                for name in sorted(names)
                if name in self.recorder.checks
                and not (name.startswith("file|") and name[5:] in CACHE_PLUMBING)
            }

    def input_receipt(self, identity: dict, scope, object_sha256: str) -> dict:
        """Seal a single process's inputs without consulting the build cache."""
        if self.recorder is None or not self.recorder.active:
            raise RuntimeError("missing AOT recorder")
        if not isinstance(object_sha256, str) or not re.fullmatch("[0-9a-f]{64}", object_sha256):
            raise RuntimeError("invalid recorded object digest")
        with self.recorder.lock, paused():
            unknown = self.recorder.unknown | self.recorder.temp_read
            if scope is not None:
                unknown.update(scope.unknown)
            if unknown:
                raise RuntimeError(f"unrecorded AOT inputs: {sorted(unknown)[:5]}")
            if (self.static_env is None or not self.enabled or scope is None
                    or not self.executed.available or identity["recipe"] is None):
                raise RuntimeError("incomplete AOT program recording")
            if (self.prelude | scope.checks) - self.recorder.checks.keys():
                raise RuntimeError("missing AOT dependency value")
            checks = self.program_checks(scope)
            if not any(is_fork_module(key) for key in scope.checks):
                raise RuntimeError("missing SparkInfer program dependencies")
            if not still_valid(self.recorder.roots, checks):
                raise RuntimeError("AOT source changed during compilation")
            return {"schema": 1, "identity": dict(identity, static_environment=self.static_env),
                    "checks": checks, "object_sha256": object_sha256}

    def store_program(self, identity: dict, scope, files, metadata, *, output_dir=None) -> None:
        if not self.enabled or scope is None:
            return
        target_dir = Path(output_dir).resolve() if output_dir is not None else self.output
        if self.store.read_only:
            self.misses += 1
            return
        trace = os.environ.get("CUTEAFD_EXPORT_CACHE_TRACE")
        if trace:  # diagnostics: which sources key each program
            with open(trace, "a") as handle:
                handle.write(json.dumps({
                    "label": identity.get("label") or identity.get("stem"),
                    "executed": sorted(self.executed.last_files),
                    "keyed": sorted(name for name in scope.checks if name.startswith(("file|src:", "pydef|src:"))),
                }) + "\n")
        if scope.unknown:
            self.uncacheable += 1
            return
        checks = self.program_checks(scope)
        stored = {}
        with paused():
            for name in files:
                path = target_dir / name
                stored[name] = {"blob": self.store.put_blob(path), "mode": path.stat().st_mode & 0o777}
            self.store.record(self.key(identity), checks, {"files": stored, "metadata": metadata})
        self.misses += 1

    def report(self) -> None:
        if self.enabled:
            extra = {}
            if self.unidentified:
                extra["example"] = self.unidentified[0].replace(" ", "_")
            if self.miss_reasons:
                extra["miss_reasons"] = ",".join(f"{k}:{v}" for k, v in sorted(self.miss_reasons.items()))
            if self.first_diffs:
                top_check, top_count = max(self.first_diffs.items(), key=lambda item: (item[1], item[0]))
                extra["top_diff"] = f"{top_check}({top_count})"
            stats("programs", layer="program", hits=self.hits, misses=self.misses, uncacheable=self.uncacheable,
                  unidentified=len(self.unidentified), **extra)


_STANDALONE_PROGRAM_CACHE_LOCK = threading.Lock()
_STANDALONE_PROGRAM_CACHE_DISABLED = 0
_STANDALONE_PROGRAM_CACHE_PREV_ENV: str | None = None


def _kernel_records_active() -> bool:
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        return False
    return any(monitoring.get_tool(tool_id) == "cuteafd-kernel-records" for tool_id in range(6))


def _standalone_program_cache_suppressed() -> bool:
    """standalone_program_cache_disabled() (counter, and its env var for spawned children)
    or an installed kernel-records recorder; no module-name scans."""
    if _STANDALONE_PROGRAM_CACHE_DISABLED > 0 or _kernel_records_active():
        return True
    with paused():
        return os.environ.get(DISABLE_STANDALONE_PROGRAM_CACHE_ENV) == "1"


class standalone_program_cache_disabled:
    """Disable standalone_program_cache() in this process and any spawned children."""

    def __enter__(self):
        global _STANDALONE_PROGRAM_CACHE_DISABLED, _STANDALONE_PROGRAM_CACHE_PREV_ENV
        with _STANDALONE_PROGRAM_CACHE_LOCK:
            if _STANDALONE_PROGRAM_CACHE_DISABLED == 0:
                with paused():
                    _STANDALONE_PROGRAM_CACHE_PREV_ENV = os.environ.get(DISABLE_STANDALONE_PROGRAM_CACHE_ENV)
                    os.environ[DISABLE_STANDALONE_PROGRAM_CACHE_ENV] = "1"
            _STANDALONE_PROGRAM_CACHE_DISABLED += 1
        return self

    def __exit__(self, *exc):
        global _STANDALONE_PROGRAM_CACHE_DISABLED, _STANDALONE_PROGRAM_CACHE_PREV_ENV
        with _STANDALONE_PROGRAM_CACHE_LOCK:
            _STANDALONE_PROGRAM_CACHE_DISABLED -= 1
            if _STANDALONE_PROGRAM_CACHE_DISABLED == 0:
                with paused():
                    if _STANDALONE_PROGRAM_CACHE_PREV_ENV is None:
                        os.environ.pop(DISABLE_STANDALONE_PROGRAM_CACHE_ENV, None)
                    else:
                        os.environ[DISABLE_STANDALONE_PROGRAM_CACHE_ENV] = _STANDALONE_PROGRAM_CACHE_PREV_ENV
                _STANDALONE_PROGRAM_CACHE_PREV_ENV = None


def standalone_program_cache(output_dir) -> ProgramCache | None:
    """Return a started ProgramCache for standalone exporters outside compare-sm-exports.py."""
    if _standalone_program_cache_suppressed():
        return None
    cache = ProgramCache(output_dir)
    if not cache.enabled:
        return None
    cache.start()
    return cache if cache.enabled else None


class Unidentifiable(Exception):
    """A recipe captured a value the cache cannot name; that program is never reused."""


def _const_fingerprint(value, depth=0):
    import types
    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return [type(value).__name__, value]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    if value is Ellipsis:
        return ["ellipsis"]
    if isinstance(value, (tuple, frozenset)):
        items = [_const_fingerprint(item, depth + 1) for item in value]
        return [type(value).__name__, sorted(items, key=stable) if isinstance(value, frozenset) else items]
    if isinstance(value, types.CodeType):
        return _code_fingerprint(value, depth + 1)
    return ["repr", type(value).__name__, repr(value)]


def _code_fingerprint(code, depth=0) -> list:
    """Line-number-independent identity of a Python code object."""
    return [
        code.co_code.hex(),
        [_const_fingerprint(c, depth) for c in code.co_consts],
        list(code.co_names),
        list(code.co_varnames),
        list(code.co_freevars),
        list(code.co_cellvars),
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_exceptiontable.hex(),
    ]


def _has_callable_recipe(value, depth: int = 0) -> bool:
    """True when ``value`` contains a function/method/partial encapsulating program construction."""
    import functools
    import types
    if depth > 8 or value is None:
        return False
    if isinstance(value, (types.FunctionType, types.MethodType, functools.partial)):
        return True
    if isinstance(value, (tuple, list)):
        return any(_has_callable_recipe(item, depth + 1) for item in value)
    return False


def recipe_sources(value, roots: Roots, depth=0) -> tuple[set[str], list, list[tuple[str, str]]]:
    """Return (whole_source_files, aot_driver_functions, aot_driver_class_syms) referenced by a recipe."""
    import dataclasses
    import enum
    import functools
    import types
    whole: set[str] = set()
    driver_fns: list = []
    driver_syms: list[tuple[str, str]] = []

    def add_class(cls: type) -> None:
        modname = getattr(cls, "__module__", None)
        if not modname:
            return
        mod = sys.modules.get(modname)
        filename = getattr(mod, "__file__", None) if mod is not None else None
        if not isinstance(filename, str):
            return
        resolved = os.path.realpath(filename)
        name = roots.name(resolved)
        if name is None or not name.startswith("src:") or name in CACHE_PLUMBING:
            return
        if not _is_aot_driver_name(name):
            whole.add(resolved)
            return
        qualname = getattr(cls, "__qualname__", "")
        if qualname:
            driver_syms.append((resolved, qualname))
        else:
            whole.add(resolved)

    def walk(item, level: int) -> None:
        if level > 12 or item is None or isinstance(item, (bool, int, float, str, bytes)):
            return
        if isinstance(item, (list, tuple, frozenset, set)):
            for elem in item:
                walk(elem, level + 1)
            return
        if isinstance(item, dict):
            for k, v in item.items():
                walk(k, level + 1)
                walk(v, level + 1)
            return
        if isinstance(item, functools.partial):
            walk(item.func, level + 1)
            walk(item.args, level + 1)
            walk(item.keywords, level + 1)
            return
        if isinstance(item, types.MethodType):
            walk(item.__func__, level + 1)
            walk(item.__self__, level + 1)
            return
        if isinstance(item, types.FunctionType):
            co_file = item.__code__.co_filename
            if isinstance(co_file, str) and not co_file.startswith("<"):
                resolved = os.path.realpath(co_file)
                name = roots.name(resolved)
                if name is not None and name.startswith("src:") and name not in CACHE_PLUMBING:
                    if _is_aot_driver_name(name):
                        driver_fns.append(item)
                    else:
                        whole.add(resolved)
            for cell in (item.__closure__ or ()):
                walk(cell.cell_contents, level + 1)
            walk(item.__defaults__, level + 1)
            walk(item.__kwdefaults__, level + 1)
            return
        if isinstance(item, types.ModuleType):
            filename = getattr(item, "__file__", None)
            if isinstance(filename, str):
                resolved = os.path.realpath(filename)
                name = roots.name(resolved)
                if name is not None and name.startswith("src:") and name not in CACHE_PLUMBING:
                    whole.add(resolved)
            return
        if isinstance(item, type):
            for cls in item.__mro__:
                add_class(cls)
            return
        if isinstance(item, enum.Enum):
            for cls in type(item).__mro__:
                add_class(cls)
            return
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            for cls in type(item).__mro__:
                add_class(cls)
            for field in dataclasses.fields(item):
                walk(getattr(item, field.name), level + 1)
            return
        for cls in type(item).__mro__:
            add_class(cls)

    walk(value, depth)
    return whole, driver_fns, driver_syms


def recipe_identity(value, depth=0):
    """A stable description of what a program recipe (a closure) captured.

    Functions carry their line-independent bytecode fingerprint plus captured
    closure and default values. Classes and modules are named; plain data,
    dataclasses, enums, dtypes and partials are described by value. Anything
    else (an object whose repr is an address) is unidentifiable.
    """
    import dataclasses
    import enum
    import functools
    import types
    if depth > 12:
        raise Unidentifiable("recipe nesting too deep")
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return [type(value).__name__, value if not isinstance(value, bytes) else value.hex()]
    if isinstance(value, (list, tuple, frozenset, set)):
        items = [recipe_identity(item, depth + 1) for item in value]
        return [type(value).__name__, sorted(items, key=stable) if isinstance(value, (set, frozenset)) else items]
    if isinstance(value, dict):
        return ["dict", sorted(([recipe_identity(k, depth + 1), recipe_identity(v, depth + 1)]
                                for k, v in value.items()), key=stable)]
    if isinstance(value, enum.Enum):
        return ["enum", type(value).__module__ + "." + type(value).__qualname__, value.name]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ["dataclass", type(value).__module__ + "." + type(value).__qualname__,
                [[field.name, recipe_identity(getattr(value, field.name), depth + 1)]
                 for field in dataclasses.fields(value)]]
    if isinstance(value, functools.partial):
        return ["partial", recipe_identity(value.func, depth + 1), recipe_identity(value.args, depth + 1),
                recipe_identity(value.keywords, depth + 1)]
    if isinstance(value, types.MethodType):
        return ["method", recipe_identity(value.__func__, depth + 1), recipe_identity(value.__self__, depth + 1)]
    if isinstance(value, types.FunctionType):
        closure = [recipe_identity(cell.cell_contents, depth + 1) for cell in (value.__closure__ or ())]
        return ["function", value.__module__, value.__qualname__, _code_fingerprint(value.__code__), closure,
                recipe_identity(value.__defaults__, depth + 1), recipe_identity(value.__kwdefaults__, depth + 1)]
    if isinstance(value, (type, types.ModuleType, types.BuiltinFunctionType)):
        return ["named", getattr(value, "__module__", None) or "", getattr(value, "__qualname__", None) or value.__name__]
    text = repr(value)
    if " at 0x" in text or text.startswith("<"):
        # torch dtypes and similar print by name; anything address-like is not a value.
        module = type(value).__module__
        if module.startswith("torch") and text.startswith("torch."):
            return ["repr", text]
        raise Unidentifiable(f"recipe captured an unnamed {type(value).__qualname__}")
    return ["repr", type(value).__module__ + "." + type(value).__qualname__, text]
