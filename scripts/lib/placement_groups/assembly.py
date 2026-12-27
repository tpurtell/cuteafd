"""Assemble planner views from verified owner-local fragments."""
from __future__ import annotations

from collections import defaultdict
import hashlib

from .catalog import CONTEXTS, PRO_PACKAGE, V41, _job
from .identity import parse, relative
from .normalizer import _labels, _route, payload

from . import ASSEMBLY_HELPERS


def join(scope, layout, fragments, selection):
    jobs, positions = {}, defaultdict(int)
    entries, names, labels = [], set(), set()
    for name, count in layout["runs"]:
        if type(count) is not int or count < 1:
            raise ValueError("invalid program run")
        if name not in jobs:
            part = fragments.pop(name)
            if set(part) != {"catalog.json"}:
                raise ValueError("unexpected catalog fragments")
            jobs[name] = parse(part["catalog.json"])
        start = positions[name]
        positions[name] += count
        batch = jobs[name]["programs"][start:positions[name]]
        if len(batch) != count:
            raise ValueError("short program run")
        for entry in batch:
            if _job(entry, scope) != name or entry["name"] in names:
                raise ValueError("misassigned or duplicate program")
            names.add(entry["name"])
            for label, _ in _labels(entry):
                if label in labels:
                    raise ValueError(f"duplicate generic label {label}")
                labels.add(label)
        entries.extend(batch)
    if any(positions[n] != len(j["programs"]) for n, j in jobs.items()):
        raise ValueError("unconsumed program labels")
    def ordered(field):
        items = [(k, v) for job in jobs.values() for k, v in job[field].items()]
        mapping = dict(items)
        if len(mapping) != len(items) or set(mapping) != set(layout[field]):
            raise ValueError(f"conflicting {field} inventory")
        return {k: mapping[k] for k in layout[field]}
    families = ordered("families")
    if "kimi_bms_candidate" in families:
        candidate = families["kimi_bms_candidate"]
        if candidate["source_tree_sha256"] is not None:
            raise ValueError("missing Kimi provenance slot")
        candidate["source_tree_sha256"] = selection.source_tree_sha256
    # Plan JSON sorts object keys. Emit the native worklist's field order
    # regardless of how the caller serialized the same set inputs.
    capacities = layout["capacities"]
    order = ("decode_rows", "prefill_rows", "max_context")
    if not isinstance(capacities, dict) or capacities.keys() - set(order):
        raise ValueError("unexpected placement capacities")
    return dict(schema=1, families=families, family_capacities=ordered("family_capacities"),
                capacities={k: capacities[k] for k in order if k in capacities}, sparkinfer_revision=selection.revision,
                capability=[12, 0], programs=entries)


def _restore_package(files, selection):
    docs = {name: parse(data) for name, data in files.items()}
    for name, doc in docs.items():
        if name != "manifest.json":
            if doc["sparkinfer_revision"] is not None:
                raise ValueError("missing package provenance slot")
            doc["sparkinfer_revision"] = selection.revision
    consumed = set()
    for name, doc in docs.items():
        route = _route(name, doc)
        if route:
            if doc["route_preparation"]["sha256"] is not None:
                raise ValueError("missing route checksum slot")
            doc["route_preparation"]["sha256"] = hashlib.sha256(payload(docs[route])).hexdigest()
            consumed.add(route)
    return {name: payload(doc) for name, doc in docs.items() if name not in consumed}


def assemble(selection, fragments, checkout=None):
    """Reduce verified local jobs to both planner views."""
    del checkout
    layout = selection.layout
    remaining = dict(fragments)
    generic = join("all", layout["all"], remaining, selection)
    files, empty = {}, []
    files["all/share/PROGRAMS.json"] = payload(generic)
    for context in CONTEXTS:
        data = payload(join(context, layout[context], remaining, selection))
        for model in ("flash", "pro"):
            for tp in (1, 2):
                files[f"v4/{model}-{tp}-{context}/PROGRAMS.json"] = data
    for group in layout["packages"]:
        scope, name = group.split("/", 1)
        package = _restore_package(remaining.pop(group), selection)
        if scope == "v4" and name == "exl3":
            roots = [f"v4/pro-{tp}-{context}/{PRO_PACKAGE}" for tp in (1, 2) for context in CONTEXTS]
        elif scope == "all" and name.startswith("exl3/"):
            roots = ["all/share/" + name]
        elif scope == "all" and name.startswith("fp8/"):
            roots = ["all/lib/" + name]
            if set(package) != {"manifest.json"}:
                raise ValueError("unexpected FP8 layout")
            for part in parse(package["manifest.json"])["layouts"]:
                if part not in ("tp1", "tp2"):
                    raise ValueError(f"unexpected FP8 rank {part}")
                empty.append(roots[0] + "/" + part)
        elif scope == "all" and name in V41 and set(package) == {V41[name]}:
            roots = ["all/share"]
        else:
            raise ValueError(f"unexpected package {group}")
        for root in roots:
            for path, data in package.items():
                target = relative(root + "/" + path)
                if target in files or (name.startswith("exl3") and not path.endswith("/v41_exl3.json")):
                    raise ValueError(f"unexpected or overlapping package entry {path}")
                files[target] = data
    if remaining:
        raise ValueError(f"unexpected placement inputs {sorted(remaining)}")
    return files, empty
