"""Derive the planner selection from the same verified snapshot as discovery."""
from __future__ import annotations

import hashlib

from .identity import key, parse, relative

SPEC = "scripts/build/placement-sources.json"
MATRIX = "benchmarks/current-matrix.json"
CONFIGS = "examples/configs/"
MEMORY = "rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json"


def _file(tree, name):
    item = tree.files.get(relative(name))
    if item is None or item.mode == "120000":
        raise ValueError(f"missing or linked selection source {name}")
    return item


def _config(name):
    return (name.startswith(CONFIGS) and "/" not in name[len(CONFIGS):]
            and name.endswith(".config") and name != CONFIGS + ".config")


def hashes(tree):
    """Preserve selection_source_hashes in loader/plan/inputs.rs, including SHA-256 evidence."""
    doc = parse(_file(tree, SPEC).data)
    specs = doc["selection"]
    if type(doc["schema"]) is not int or doc["schema"] != 1 or set(specs) != {"all", "v4"}:
        raise ValueError("invalid placement selection schema")
    result = {}
    for kind, spec in specs.items():
        paths = spec["files"]
        if (set(spec) != {"files", "live_configs"} or type(spec["live_configs"]) is not bool
                or not isinstance(paths, list) or len(set(paths)) != len(paths)
                or "installed_live_configs" in paths):
            raise ValueError(f"invalid {kind} selection sources")
        if kind == "all" and (not spec["live_configs"] or MEMORY not in paths):
            raise ValueError("missing live configs or measured memory selection")
        files = {path: _file(tree, path).sha256 for path in paths}
        if spec["live_configs"]:
            retired = parse(_file(tree, MATRIX).data)["retired"]
            if not isinstance(retired, list) or any(not _config(relative(row["config"])) for row in retired):
                raise ValueError("invalid retired config list")
            excluded = {row["config"] for row in retired}
            live = sorted(name for name in tree.files if _config(name) and name not in excluded)
            if not live:
                raise ValueError("empty live config inventory")
            files.update({name: _file(tree, name).sha256 for name in live})
            files["installed_live_configs"] = hashlib.sha256("\n".join(live).encode()).hexdigest()
        result[kind] = files
    return result


def digest(tree):
    return key("selection", hashes(tree))
