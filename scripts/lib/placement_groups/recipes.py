"""Pre-dispatch catalog inputs. Never invoke an AOT factory to construct a lookup key."""
from __future__ import annotations

from .catalog import CONTEXTS, local_owner
from .identity import parse, relative

from . import JOBS


def _invocation(exporter, args):
    if ("/" in relative(exporter) or not isinstance(args, list)
            or not all(isinstance(arg, str) and "\0" not in arg for arg in args)):
        raise ValueError("invalid generic exporter or arguments")
    return dict(exporter=exporter, args=list(args))


def invocation(trees, scope):
    """Read only the selected generic invocation from the verified engine snapshot.

    The orchestrator owns this file. No worker opens it, and package-only
    changes or changes to another scope must not invalidate this job.
    """
    if scope not in ("all", *CONTEXTS):
        raise ValueError(f"unknown generic scope {scope}")
    source = trees["engine"].files.get(JOBS)
    if source is None or source.mode != "100644":
        raise ValueError("missing or invalid placement job specification")
    section, target = ("all", "programs") if scope == "all" else ("v4", scope)
    jobs = parse(source.data)
    rows = jobs.get(section) if isinstance(jobs, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != 3 for row in rows):
        raise ValueError("invalid placement job list")
    matches = [row for row in rows if row[0] == target]
    if len(matches) != 1:
        raise ValueError(f"missing or duplicate generic job {section}/{target}")
    return _invocation(*matches[0][1:])


def catalog_only(exporter, args, props):
    """Keep family and operation from the worklist even when the public stem is shared.

    The native catalog contains just names and labels. For example, MiniMax
    uses a shared dense MXFP8 stem so a prefix cannot assign owners.
    """
    if (props.major, props.minor) != (12, 0) or args.only:
        raise ValueError("placement requires the complete SM120 catalog")
    manifest, work = exporter.build_worklist(args, props)
    if manifest["programs"] or manifest["capability"] != [12, 0]:
        raise ValueError("unexpected pre-dispatch manifest")
    programs, names, labels = [], set(), set()
    for family, suffix, op, params, _factory in work:
        stem = relative(exporter.program_stem(family, suffix, op))
        paired = op == "sparse_mla" and params.get("route") == "decode"
        plans = [stem + "_sm170", stem + "_sm188"] if paired else [stem]
        if "/" in stem or stem in names or labels.intersection(plans):
            raise ValueError(f"invalid or duplicate catalog stem {stem}")
        names.add(stem)
        labels.update(plans)
        programs.append(dict(name=stem, labels=plans, family=family, op=op))
    if not programs:
        raise ValueError("empty placement catalog")
    return {**manifest, "programs": programs}


def legacy_projection(catalog):
    """Compare pre-dispatch names and labels to the original catalog pass."""
    return {"manifest": {**catalog, "programs": []},
            "programs": [{"name": p["name"], "labels": p["labels"]} for p in catalog["programs"]]}


def request(name, recipe):
    """Accept the normalizer's invocation and owner-local projection before dispatch."""
    parts = relative(name).split("/")
    if (len(parts) < 3 or parts[1] != "programs" or parts[0] not in ("all", *CONTEXTS)
            or not isinstance(recipe, dict) or set(recipe) != {"exporter", "args", "projection"}):
        raise ValueError("expected a generic recipe with exporter and arguments")
    _invocation(recipe["exporter"], recipe["args"])
    projected = recipe["projection"]
    if not isinstance(projected, dict) or set(projected) != {"families", "family_capacities", "programs"}:
        raise ValueError("expected a generic owner-local recipe")
    labels = []
    names = set()
    for row in projected["programs"]:
        stem = relative(row["name"])
        if (set(row) != {"name", "labels"} or stem in names or "/" in stem
                or row["labels"] not in ([stem], [stem + "_sm170", stem + "_sm188"])):
            raise ValueError("invalid labels or measured fields in catalog request")
        names.add(stem)
        labels.extend(label + ".o" for label in row["labels"])
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("empty or duplicate label inventory")
    return dict(name=name, owner=local_owner(name), recipe=recipe, labels=labels)
