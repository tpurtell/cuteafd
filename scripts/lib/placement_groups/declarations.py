"""Generate deterministic requests from reviewed catalog-only and discovery data."""
from __future__ import annotations

from . import catalog, normalizer, queries, recipes, sources
from .identity import canonical, hexdigest, key, parse, relative


def catalog_digest(manifest):
    """Commit to native catalog order before normalizer.split partitions the worklist."""
    return key("catalog-order", dict(
        capacities=manifest["capacities"], families=list(manifest["families"]),
        family_capacities=list(manifest["family_capacities"]),
        programs=[[item["name"], item["labels"]] for item in manifest["programs"]]))


def _option(args, name):
    if args.count(name) != 1:
        raise ValueError(f"missing or repeated catalog option {name}")
    return args[args.index(name) + 1]


def a8_decode_families(args):
    """The families whose core has INT8 decode programs in this catalog."""
    if "--fitq-a8-decode" not in args:
        return ()
    return tuple(_option(args, "--fitq-a8-decode-families").split(","))


def fitq_dense_codes(args):
    """The FITQ codes besides fq6 and plain8 that this catalog has dense core programs of."""
    return tuple(_option(args, "--fitq-dense-codes").split(",")) if "--fitq-dense-codes" in args else ()


def _generic(trees, scope, manifest, dense):
    command = recipes.invocation(trees, scope)
    args = command["args"]
    capacities = {field: int(_option(args, "--" + field.replace("_", "-")))
                  for field in ("decode_rows", "prefill_rows", "max_context")}
    if canonical(manifest["capacities"]) != canonical(capacities):
        raise ValueError(f"catalog capacities differ from {scope} invocation")
    if "dense_trellis_k6" in manifest["families"]:
        if (not isinstance(dense, dict) or not {"architectures", "row_policies"} <= set(dense)
                or set(dense) - {"architectures", "row_policies", "static_row_policies", "v41_programs", "mul1_programs",
                                "a8_decode_stacks"}
                or ("a8_decode_stacks" in dense) != bool(a8_decode_families(args))
                or dense["architectures"] != _option(args, "--dense-trellis-families").split(",")):
            raise ValueError("missing or inconsistent shared dense recipe")
    elif dense is not None:
        raise ValueError("unexpected shared dense recipe")
    for item in manifest["programs"]:
        if set(item) != {"name", "labels", "family", "op"}:
            raise ValueError("expected a pre-dispatch catalog without measured outputs")
    lock = parse(trees["engine"].files[sources.LOCK].data)
    layout, parts = normalizer.split(scope, manifest, lock["revision"], lock["source_tree_sha256"], dense)
    requests = [recipes.request(name, normalizer.recipe(parse(data), **command)) for name, data in parts.items()]
    return layout, requests


def requests(trees, catalogs, dense):
    """Use checked-in invocation order, then first occurrence within each generic catalog."""
    if set(catalogs) != {"all", *catalog.CONTEXTS}:
        raise ValueError("invalid pre-dispatch inventory")
    jobs = parse(trees["engine"].files[recipes.JOBS].data)
    layout, rows = {"packages": []}, []
    for kind in ("all", "v4"):
        for row in jobs[kind]:
            local, exporter, args = row
            if local in (("programs",) if kind == "all" else catalog.CONTEXTS):
                scope = "all" if kind == "all" else local
                layout[scope], generic = _generic(trees, scope, catalogs[scope], dense if scope == "all" else None)
                rows.extend(generic)
            else:
                name = kind + "/" + relative(local)
                layout["packages"].append(name)
                rows.append(dict(name=name, owner=catalog.package_owner(row),
                                 recipe=[exporter, args, local]))
    if (set(layout) != {"packages", *catalogs}
            or len(rows) != len({row["name"] for row in rows})):
        raise ValueError("unexpected or duplicate placement inventory")
    return layout, rows


def generate(trees, inputs):
    if (set(inputs) != {"schema", "toolchain", "catalogs", "dense", "jobs_xxh128", "dependencies"}
            or canonical(inputs["schema"]) != b"1"):
        raise ValueError("invalid declaration inputs")
    if trees["engine"].files[recipes.JOBS].xxh128 != hexdigest(inputs["jobs_xxh128"]):
        raise ValueError("placement invocations changed after review")
    compiler = inputs["toolchain"]
    catalogs = inputs["catalogs"]
    layout, rows = requests(trees, catalogs, inputs["dense"])
    dependencies = inputs["dependencies"]
    if not isinstance(dependencies, dict) or set(dependencies) != {row["name"] for row in rows}:
        raise ValueError("discovery inventory differs from pre-dispatch requests")
    groups = []
    for request in rows:
        name = request["name"]
        evidence = dependencies[name]
        if set(evidence) != {"phases", "closure_xxh128"}:
            raise ValueError(f"invalid discovery inputs for {name}")
        phases = evidence["phases"]
        job = queries.bind_job(trees, phases, request, compiler, compiler["build_kind"])
        if job.closure_xxh128 != hexdigest(evidence["closure_xxh128"]):
            raise ValueError(f"discovery inputs changed after review for {name}")
        groups.append(dict(request=request, phases=phases, job_xxh128=job.identity()))
    return dict(schema=1, layout=layout, groups=groups, toolchain=compiler,
                catalogs_xxh128={scope: catalog_digest(doc) for scope, doc in catalogs.items()})
