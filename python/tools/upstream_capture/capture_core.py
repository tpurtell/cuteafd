"""Family-agnostic capture mechanics: shard selection, the tap recorder, module hooks and function taps.

Runs inside the capture container next to the upstream backend, and in host unit tests against stub
modules. Nothing here imports an upstream package; ``torch`` and ``safetensors`` are imported lazily.

Tap names: ``<module path>:out`` (``:out.<i>`` for tuple outputs), ``<module path>:in.<i>`` /
``:in.<kwarg>`` for module inputs, and ``<scope>/<function>:in.<arg>`` / ``:out.<i>`` for function taps,
where ``<scope>`` is the innermost scoped module (a decoder layer) running when the function is called.
A second call under the same name in one armed forward gets ``#1``, ``#2``, ...
"""
from __future__ import annotations

import fnmatch
import functools
import hashlib
import json
import os
from pathlib import Path
import re

SCHEMA = "cuteafd.upstream-capture.v1"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, path)


def matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def select_shards(weight_map: dict, patterns) -> list[str]:
    """Shard files holding at least one tensor whose checkpoint name matches a pattern."""
    shards = {shard for name, shard in weight_map.items() if matches(name, patterns)}
    if not shards:
        raise ValueError(f"no checkpoint tensor matches {list(patterns)}")
    return sorted(shards)


def derive_model_dir(snapshot, destination, patterns, *, index_name="model.safetensors.index.json") -> dict:
    """A model directory of symlinks into ``snapshot`` holding only the shards ``patterns`` need.

    Every non-weight file is linked as is; the index is rewritten to the linked shards so a loader that
    filters by the index sees a consistent directory. Returns {"shards": [...], "tensors": n}."""
    snapshot, destination = Path(snapshot), Path(destination)
    index = json.loads((snapshot / index_name).read_text())
    shards = select_shards(index["weight_map"], patterns)
    if destination.exists():     # never mix two windows' links: a reused work directory is an error
        raise FileExistsError(f"derived model directory {destination} already exists; use a fresh work directory")
    destination.mkdir(parents=True)
    for entry in sorted(snapshot.iterdir()):
        if entry.name == index_name or (entry.name.endswith(".safetensors") and entry.name not in shards):
            continue
        (destination / entry.name).symlink_to(entry)
    kept = {name: shard for name, shard in index["weight_map"].items() if shard in shards}
    (destination / index_name).write_text(json.dumps({"metadata": index.get("metadata", {}), "weight_map": kept}))
    return {"shards": shards, "tensors": len(kept)}


def layer_patterns(layers, *, extra=(), template="model.layers.{}.*") -> list[str]:
    return [template.format(index) for index in layers] + list(extra)


class Recorder:
    """Collects named tensors while armed; everything is detached, cloned and moved to the CPU in its
    stored dtype at capture time (upstream kernels update several of these buffers in place)."""

    def __init__(self, *, max_bytes: int = 1 << 30):
        self.armed = False
        self.max_bytes = max_bytes
        self.tensors: dict = {}
        self.meta: dict = {}
        self.skipped: dict = {}
        self.scopes: list[str] = []
        self.forwards = 0

    def arm(self) -> None:
        # scopes too: a forward that raised inside a layer never ran the hook that pops its scope, and a
        # stale scope would drop every other layer's taps in the next armed forward (review #1491 I4)
        self.tensors, self.meta, self.skipped, self.scopes, self.forwards = {}, {}, {}, [], 0
        self.armed = True

    def disarm(self) -> None:
        self.armed = False
        self.scopes = []

    @property
    def scope(self) -> str:
        return self.scopes[-1] if self.scopes else ""

    def _unique(self, name: str) -> str:
        if name not in self.tensors and name not in self.meta and name not in self.skipped:
            return name
        count = 1
        while f"{name}#{count}" in self.tensors or f"{name}#{count}" in self.meta or f"{name}#{count}" in self.skipped:
            count += 1
        return f"{name}#{count}"

    def record(self, name: str, value) -> None:
        """Record a tensor, or each tensor of a tuple/list/dict; other values go to ``meta`` as repr."""
        if not self.armed:
            return
        import torch
        if isinstance(value, torch.Tensor):
            name = self._unique(name)
            size = value.numel() * value.element_size()
            if size > self.max_bytes:
                self.skipped[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": size}
                return
            self.tensors[name] = value.detach().to("cpu", copy=True).contiguous()
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                self.record(f"{name}.{index}", item)
        elif isinstance(value, dict):
            for key, item in value.items():
                self.record(f"{name}.{key}", item)
        elif value is not None:
            self.meta[self._unique(name)] = repr(value)[:200]

    def flush(self, path, *, extra_meta=None) -> dict:
        """Write the armed forward's tensors as one safetensors file plus a JSON description."""
        from safetensors.torch import save_file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        save_file(self.tensors, str(temporary))
        os.replace(temporary, path)
        description = {
            "schema": SCHEMA,
            "file": path.name,
            "sha256": sha256_file(path),
            "forwards": self.forwards,
            "tensors": {name: {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}
                        for name, t in sorted(self.tensors.items())},
            "meta": dict(sorted(self.meta.items())),
            "skipped": dict(sorted(self.skipped.items())),
            **(extra_meta or {}),
        }
        atomic_json(path.with_suffix(".json"), description)
        return description


def path_matches(name: str, patterns) -> bool:
    """Module paths are matched by full regular expressions (``fnmatch`` cannot stop at a dot)."""
    return any(re.fullmatch(pattern, name) for pattern in patterns)


def hook_modules(root, recorder: Recorder, *, outputs, inputs=(), scopes=(), prefix: str = "") -> dict:
    """Forward hooks on every named module of ``root`` whose path fully matches a regex in ``outputs``
    (record outputs) or ``inputs`` (record inputs). Modules matching ``scopes`` name the scope of
    function taps.

    Returns {"hooked": {path: class name}, "handles": [...]} so the caller can report the module tree
    it actually found and remove the hooks."""
    import torch
    hooked, handles = {}, []
    # remove_duplicate=False: a module reachable under several paths (vLLM shares one rotary embedding
    # between all layers that use the same parameters) is hooked once per path and records only under
    # the path inside the scope that is running, never under every path at once.
    for path, module in root.named_modules(remove_duplicate=False):
        name = prefix + path
        want_in, want_out, is_scope = (path_matches(name, group) for group in (inputs, outputs, scopes))
        if not (want_in or want_out or is_scope):
            continue
        hooked[name] = type(module).__name__

        def outside(name=name):
            scope = recorder.scope
            return bool(scope) and name != scope and not name.startswith(scope + ".")

        def before(module, args, kwargs, *, name=name, want_in=want_in, is_scope=is_scope, outside=outside):
            if not recorder.armed or outside():
                return
            if is_scope:
                recorder.scopes.append(name)
            if want_in:
                recorder.record(name + ":in", list(args))
                recorder.record(name + ":in", kwargs)

        def after(module, args, kwargs, output, *, name=name, want_out=want_out, is_scope=is_scope, outside=outside):
            if not recorder.armed or outside():
                return
            if want_out:
                recorder.record(name + ":out", output)
            if is_scope and recorder.scopes and recorder.scopes[-1] == name:
                recorder.scopes.pop()

        if type(module).__call__ is not torch.nn.Module.__call__:
            # A class with its own __call__ (vLLM's torch.compile support calls forward directly when it
            # does not compile) never runs forward hooks: wrap this instance's forward instead.
            handles.append(_ForwardWrap(module, before, after))
            continue
        handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(module.register_forward_hook(after, with_kwargs=True))
    return {"hooked": hooked, "handles": handles}


class _ForwardWrap:
    """Instance-level forward wrapper with a hook handle's ``remove``."""

    def __init__(self, module, before, after):
        self.module, inner = module, module.forward

        def forward(*args, **kwargs):
            before(module, args, kwargs)
            output = inner(*args, **kwargs)
            after(module, args, kwargs, output)
            return output
        module.forward = forward

    def remove(self):
        self.module.__dict__.pop("forward", None)


def joined(tensors, name: str):
    """A tap recorded once per forward, as one tensor over all rows: ``name``, ``name#1``, ... along the
    row axis (a chunked prefill records one piece per chunk)."""
    import torch
    pieces = [tensors[name]]
    while f"{name}#{len(pieces)}" in tensors:
        pieces.append(tensors[f"{name}#{len(pieces)}"])
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def tap_function(namespace, attribute: str, recorder: Recorder, *, label: str | None = None, argnames=(),
                 skip=()):
    """Replace ``namespace.attribute`` with a wrapper recording tensor arguments and results while armed.

    The original is returned so the caller can restore it. Positional arguments are named from
    ``argnames`` (else by index); arguments named in ``skip`` (shared caches) are not recorded; the call
    itself is unchanged."""
    original = getattr(namespace, attribute)
    label = label or attribute

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if not recorder.armed:
            return original(*args, **kwargs)
        name = f"{recorder.scope}/{label}"
        named = {(argnames[i] if i < len(argnames) else str(i)): a for i, a in enumerate(args)}
        recorder.record(name + ":in", {key: value for key, value in {**named, **kwargs}.items() if key not in skip})
        result = original(*args, **kwargs)
        recorder.record(name + ":out", result)
        return result

    setattr(namespace, attribute, wrapper)
    return original


def file_digests(root, relative_paths) -> dict:
    """sha256 of upstream source files under ``root`` (missing files are reported as None)."""
    root = Path(root)
    return {path: (sha256_file(root / path) if (root / path).is_file() else None) for path in relative_paths}


def check_digests(actual: dict, expected: dict) -> list[str]:
    """Human-readable mismatches between found and expected upstream file digests."""
    return [f"{path}: found {actual.get(path)}, expected {digest}"
            for path, digest in sorted(expected.items()) if actual.get(path) != digest]
