"""Canonical placement selectors shared by Git, checkout and projected source trees."""
from __future__ import annotations

from fnmatch import fnmatchcase
import re
from pathlib import Path

from . import recipes
from .identity import canonical, key, relative, xxh128
from .sources import FORK, _ignored
from .toolchain import environment


def specification(rows):
    ordered = sorted(rows, key=canonical)
    if not ordered or any(a == b for a, b in zip(ordered, ordered[1:])):
        raise ValueError("empty or duplicate placement queries")
    return ordered


def _path(name):
    if _ignored(relative(name)):
        raise ValueError(f"bytecode cannot be a source dependency: {name}")
    return name


def evaluate(trees, queries, build_kind="development"):
    """Return both the observed values for the job key and the minimal projection."""
    if not isinstance(queries, list) or queries != specification(queries):
        raise ValueError("noncanonical query order")
    env = environment(build_kind)
    selected = {"engine": set(), "fork": set()}
    def resolve(repo, path, *, follow=True, content=False):
        if repo not in selected:
            raise ValueError(f"unknown source repository {repo}")
        tree = trees[repo]
        final, kind, chain = tree.resolve(_path(path), follow=follow)
        selected[repo].update(p for p, _ in chain)
        if kind != "absent" and final:
            selected[repo].add(final)
        value = [kind, final, chain]
        if content and kind == "file":
            source = tree.files[final]
            value.extend([source.mode, source.xxh128])
        return value

    def observe(query):
        match query:
            case ["env", name] if re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", name):
                return env.get(name)
            case ["file" | "bootstrap", repo, path]:
                result = resolve(repo, path, content=True)
                if result[0] != "file":
                    raise ValueError(f"missing declared file {repo}:{path}")
                return result
            case ["stat", repo, path, op] if op in ("stat", "lstat", "readlink"):
                result = resolve(repo, path, follow=op == "stat")
                if op == "readlink" and result[0] == "symlink":
                    result.append(trees[repo].files[result[1]].data.decode())
                return result
            case ["glob", repo, directory, pattern]:
                if (not re.fullmatch(r"[A-Za-z0-9_.*?+-]+", pattern) or "**" in pattern or pattern in (".", "..")):
                    raise ValueError("unsupported directory glob")
                result = resolve(repo, directory)
                children = []
                if result[0] == "directory":
                    prefix = result[1] + "/" if result[1] else ""
                    tree = trees[repo]
                    for path in sorted(set(tree.files).union(tree.directories)):
                        if not path.startswith(prefix):
                            continue
                        name = path[len(prefix):]
                        if name and "/" not in name and fnmatchcase(name, pattern):
                            children.append([name, resolve(repo, path, follow=False)[0]])
                return [result, children]
            case ["import", module, candidates]:
                if (not all(part.isidentifier() for part in module.split(".")) or not candidates
                        or len({canonical(c) for c in candidates}) != len(candidates)):
                    raise ValueError("invalid import probe")
                result = []
                for repo, path in candidates:
                    entry = resolve(repo, path, content=True)
                    result.append(entry)
                    if entry[0] == "file" and path.endswith(".py"):
                        break
                return result
            case _:
                raise ValueError(f"unknown dependency selector {query!r}")

    values = [observe(q) for q in queries]
    return {"queries": queries, "results": values, "build_kind": build_kind}, selected


def from_reads(reads):
    """Map measured source files to selectors. These are only the file portion of a declaration."""
    prefix = FORK + "/"
    return specification([["file", "fork", _path(name[len(prefix):])] if name.startswith(prefix)
                          else ["file", "engine", _path(name)] for name in reads])


def read_names(selectors):
    """Union preloaded sources and recorded opens in the worker's read namespace."""
    names = {}
    for row in selectors:
        if row[0] in ("bootstrap", "file"):
            _, repo, path = row
            name = FORK + "/" + path if repo == "fork" else path
            if repo not in ("engine", "fork") or names.setdefault(name, (repo, path)) != (repo, path):
                raise ValueError(f"ambiguous source address {name}")
    return names


def _implementation():
    base = Path(__file__).parent
    return {name: xxh128((base / name).read_bytes()) for name in
            ("_trace.py", "discovery.py", "queries.py", "sources.py", "toolchain.py",
             "native_trace.py", "dispatcher.py", "native_discovery.py")}


def closure(trees, phases, build_kind="development"):
    if set(phases) != {"catalog", "sm170", "sm188"} or phases["sm170"] != phases["sm188"]:
        raise ValueError("incomplete or inconsistent placement phase declarations")
    orchestration = ("scripts/build/compare-sm-exports.py", "scripts/build/export-placement-inputs.py", recipes.JOBS)
    for declarations in phases.values():
        for query in declarations:
            if (query == ["file", "engine", "scripts/build/kernel-records.py"]
                    or query[:2] in (["file", "engine"], ["bootstrap", "engine"]) and query[2] in orchestration):
                raise ValueError("worker closure includes placement orchestration")
    observed = {phase: evaluate(trees, queries, build_kind)[0] for phase, queries in phases.items()}
    if ["file", "engine", "scripts/lib/placement_groups/compiler.py"] in phases["sm188"]:
        # Both fresh worker modes use the same bootstrap. Reject legacy
        # declarations that omitted it, even on a pinned-receipt cache hit.
        bootstrap = [q for q in phases["sm188"] if q[0] == "bootstrap"]
        if (not bootstrap or bootstrap != [q for q in phases["catalog"] if q[0] == "bootstrap"]):
            raise ValueError("missing or inconsistent native bootstrap declarations")
    observed["implementation_xxh128"] = _implementation()
    return observed


def _job_closure(trees, phases, name, build_kind):
    observed = closure(trees, phases, build_kind)
    if "/programs/" in name:
        # Re-evaluate the orchestrator input at sealing, independently of the
        # worker's file reads and the invocation reported by the worker.
        observed["invocation"] = recipes.invocation(trees, name.split("/", 1)[0])
        observed["implementation_xxh128"]["recipes.py"] = xxh128(Path(recipes.__file__).read_bytes())
    return observed


def bind_job(trees, phases, request, toolchain, build_kind="development"):
    """Build a store request from the reviewed declarations before dispatch."""
    from .store import Job
    observed = _job_closure(trees, phases, request["name"], build_kind)
    if "invocation" in observed:
        recipe = request["recipe"]
        checked = recipes.request(request["name"], recipe)
        if (any(recipe[k] != v for k, v in observed["invocation"].items())
                or request != checked):
            raise ValueError("generic request differs from checked-in invocation or catalog labels")
    elif "labels" in request:
        raise ValueError("package requests cannot contain measured labels")
    reads = {}
    for q, value in zip(observed["sm188"]["queries"], observed["sm188"]["results"], strict=True):
        if q[0] in ("file", "bootstrap"):
            _, repo, path = q
            name = FORK + "/" + path if repo == "fork" else path
            reads[name] = trees[repo].files[value[1]].sha256
    if not reads:
        raise ValueError("missing worker source reads")
    return Job.request(request["owner"], request["name"], request["recipe"], observed, reads,
                       toolchain, build_kind, request.get("labels"))


def require_same(trees, phases, job, build_kind):
    if key("closure", _job_closure(trees, phases, job.name, build_kind)) != job.closure_xxh128:
        raise ValueError("placement dependencies changed during the job")
