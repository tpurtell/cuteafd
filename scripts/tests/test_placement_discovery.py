"""CPU-only discovery, pinned Git snapshots and installed toolchain contracts."""
import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.lib.placement_groups import discovery, identity, queries, recipes, selection, sources, toolchain
from scripts.tests.test_placement_groups import generic_job, pair

ROOT = Path(__file__).resolve().parents[2]
B19 = "ea4934d9671e8fb1b22f49f8bfc56db1735b8c37"
CONTRACT = "b12x/integration/cuteafd/pmul_contract.py"
ENTRY = ["engine", "recipes/job.py", "recipe", []]
SEARCH = [["engine", "local"], ["fork", "lib"]]
RECIPE = b"""
import os
from pathlib import Path
import helper
try:
    import missing
except ModuleNotFoundError:
    pass

def recipe():
    root = Path(__file__).parent
    return [helper.value, os.getenv("CUTEAFD_BUILD_KIND"), os.getenv("CUTEAFD_EXL3_ROUTE_BLOCKS"),
            [p.name for p in root.glob("*.cfg")], (root / "absent.py").exists(),
            (root / "inputs").read_text()]
"""


def _trees(code=RECIPE):
    def tree(files):
        return sources.Tree({n: sources.File("100644", b) for n, b in files.items()})
    return {"engine": tree({"recipes/job.py": code, "recipes/z.cfg": b"z", "recipes/a.cfg": b"a",
                            "recipes/inputs": b"recorded", "recipes/other": b"unrelated",
                            "local/sitecustomize.py": b"raise RuntimeError()"}),
            "fork": tree({"lib/helper/__init__.py": b"from .inner import value",
                          "lib/helper/inner.py": b"value = 11"})}


def test_clean_startup_sorted_imports_and_scrubbed_env(tmp_path, monkeypatch):
    trees = _trees()
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", "release")
    monkeypatch.setenv("CUTEAFD_EXL3_ROUTE_BLOCKS", "123")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "sitecustomize.py").write_text('raise RuntimeError("unexpected startup")')
    result, declaration = discovery.run(trees, tmp_path, ENTRY, SEARCH)
    assert result == [11, "development", None, ["a.cfg", "z.cfg"], False, "recorded"]
    assert ["file", "fork", "lib/helper/inner.py"] in declaration["queries"]
    assert ["env", "CUTEAFD_EXL3_ROUTE_BLOCKS"] in declaration["queries"]
    assert any(q[:2] == ["import", "missing"] for q in declaration["queries"])
    assert discovery.run(trees, tmp_path, ENTRY, SEARCH, expected=declaration) == (result, declaration)
    observed, _ = discovery.run(trees, tmp_path, ENTRY, SEARCH, expected=declaration, build_kind="release")
    assert observed[1] == "release"
    subset = deepcopy(declaration)
    subset["queries"].remove(["stat", "engine", "recipes/absent.py", "stat"])
    with pytest.raises(ValueError, match="undeclared"):
        discovery.run(trees, tmp_path, ENTRY, SEARCH, expected=subset)


@pytest.mark.parametrize("mutation", [
    "shadow", "winner", "miss", "absent", "glob", "mode", "kind", "unrelated", "environment",
])
def test_lookup_invalidates_observable_inputs(tmp_path, mutation):
    trees = _trees()
    _, declaration = discovery.run(trees, tmp_path, ENTRY, SEARCH)
    rows = declaration["queries"]
    before, selected = queries.evaluate(trees, rows)
    assert "recipes/other" not in selected["engine"]  # Non-matching siblings stay out of the projection.
    files = dict(trees["engine"].files)
    changes = {"shadow": "local/helper.py", "miss": "local/missing.py", "absent": "recipes/absent.py",
               "glob": "recipes/c.cfg", "unrelated": "recipes/other"}
    if mutation in changes:
        files[changes[mutation]] = sources.File("100644", b"value = 18")
        if mutation == "unrelated":
            files["recipes/additional.txt"] = sources.File("100644", b"not a matching name")
    elif mutation == "mode":
        files["recipes/job.py"] = sources.File("100755", RECIPE)
    elif mutation == "kind":
        del files["recipes/inputs"]
        files["recipes/inputs/member"] = sources.File("100644", b"")
    elif mutation == "winner":
        trees["fork"] = sources.Tree({**trees["fork"].files, "lib/helper/inner.py": sources.File("100644", b"value=5")})
    trees["engine"] = sources.Tree(files)
    if mutation == "kind":
        with pytest.raises(ValueError, match="missing declared file"):
            queries.evaluate(trees, rows)
        return
    after, _ = queries.evaluate(trees, rows, "release" if mutation == "environment" else "development")
    assert (after == before) == (mutation == "unrelated")


@pytest.mark.parametrize("body", [
    'open("/etc/hostname").read()', 'os.uname()', 'os.system("true")',
    'os.stat(__file__).st_mtime', 'os.environ.get("HOME") and open(__file__, "w")',
    'open(__file__ + "c", "rb")',
])
def test_untraceable_reads_fail_even_when_caught(tmp_path, body):
    code = f"import os\ndef recipe():\n    try:\n        {body}\n    except Exception:\n        return 1\n"
    with pytest.raises(ValueError, match="discovery failed"):
        discovery.run(_trees(code.encode()), tmp_path, ENTRY, SEARCH)


def test_internal_link_targets_and_rejection():
    entry = sources.File("100644", b"body")
    symlink = sources.File("120000", b"../src/file")
    trees = {"engine": sources.Tree({"src/file": entry, "linked/data": symlink})}
    result, projection = queries.evaluate(trees, [["file", "engine", "linked/data"]])
    assert result["results"] == [["file", "src/file", [["linked/data", "../src/file"]], "100644", entry.xxh128]]
    assert projection["engine"] == {"linked/data", "src/file"}
    for target in (b"../../escape", b"/tmp", b"data"):
        with pytest.raises(ValueError, match="symlink"):
            sources.Tree({"linked/data": sources.File("120000", target)})
    for row in (["env", "A/B"], ["file", "engine", "a/../b"], ["stat", "engine", "foo", "mtime"],
                ["glob", "engine", "src", "**"], ["file", "engine", "foo.pyc"], ["unknown"]):
        with pytest.raises(ValueError):
            queries.evaluate(trees, [row])
    with pytest.raises(ValueError, match="duplicate"):
        queries.evaluate(trees, [["env", "USER"]] * 2)


def _with_jobs(trees, jobs=None):
    data = (ROOT / recipes.JOBS).read_bytes() if jobs is None else identity.canonical(jobs)
    files = {**trees["engine"].files, recipes.JOBS: sources.File("100644", data)}
    return {**trees, "engine": sources.Tree(files)}


def _paired_request(trees, name):
    command = recipes.invocation(trees, name.split("/", 1)[0])
    projection = dict(families={"dsv4f": {}}, family_capacities={},
                      programs=[dict(name="paired", labels=["paired_sm170", "paired_sm188"])])
    return recipes.request(name, dict(**command, projection=projection))


def test_job_requires_complete_phases_and_rechecks_before_sealing():
    trees = _with_jobs(_trees())
    rows = [["file", "engine", "recipes/job.py"]]
    phases = dict(catalog=rows, sm170=rows, sm188=rows)
    request = _paired_request(trees, "all/programs/v4")
    job = queries.bind_job(trees, phases, request, {})
    queries.require_same(trees, phases, job, "development")
    with pytest.raises(ValueError, match="catalog labels"):
        queries.bind_job(trees, phases, dict(request, labels=request["labels"][::-1]), {})
    with pytest.raises(ValueError, match="inconsistent"):
        queries.bind_job(trees, {**phases, "sm170": [["env", "HOME"]]}, request, {})
    with pytest.raises(ValueError, match="changed"):
        queries.require_same(_with_jobs(_trees(b"changed")), phases, job, "development")


@pytest.mark.parametrize("mutation", ["exporter", "argument", "order", "package", "other_scope"])
def test_worker_command_invalidation_is_local_to_the_checked_in_slice(mutation):
    trees = _with_jobs(_trees())
    rows = [["file", "engine", "recipes/job.py"]]
    phases = dict(catalog=rows, sm170=rows, sm188=rows)
    name = "131072/programs/v4"
    request = _paired_request(trees, name)
    before = queries.bind_job(trees, phases, request, {})
    jobs = identity.parse(trees["engine"].files[recipes.JOBS].data)
    commands = {row[0]: row for row in jobs["v4"]}
    selected = commands["131072"]
    if mutation == "exporter":
        selected[1] = "alternate.py"
    elif mutation == "argument":
        args = selected[2]
        args[args.index("--prefill-rows") + 1] = "8192"
    elif mutation == "order":
        selected[2] = selected[2][2:] + selected[2][:2]
    else:
        commands["exl3" if mutation == "package" else "1048576"][2].append("--changed")
    changed = _with_jobs(trees, jobs)
    after = queries.bind_job(changed, phases, _paired_request(changed, name), {})
    assert before.reads_xxh128 == after.reads_xxh128 and before.labels_xxh128 == after.labels_xxh128
    if mutation in ("package", "other_scope"):
        assert before == after
        queries.require_same(changed, phases, before, "development")
    else:
        assert before.recipe_xxh128 != after.recipe_xxh128 and before.identity() != after.identity()
        with pytest.raises(ValueError, match="checked-in invocation"):
            queries.bind_job(changed, phases, request, {})
        with pytest.raises(ValueError, match="changed"):
            queries.require_same(changed, phases, before, "development")


def test_generic_invocation_requires_one_valid_command():
    trees = _trees()
    with pytest.raises(ValueError, match="job specification"):
        recipes.invocation(trees, "all")
    jobs = identity.parse((ROOT / recipes.JOBS).read_bytes())
    row = next(row for row in jobs["all"] if row[0] == "programs")
    for rows in ([], [row, row], [[row[0], "../outside.py", row[2]]],
                 [[row[0], row[1], [False]]], [[row[0], row[1], ["--foo\0"]]]):
        with pytest.raises(ValueError):
            recipes.invocation(_with_jobs(trees, {"all": rows}), "all")
    request = _paired_request(_with_jobs(trees), "all/programs/v4")
    with pytest.raises(ValueError, match="exporter and arguments"):
        recipes.request(request["name"], request["recipe"]["projection"])


def test_cuda_version_requires_compiler_agreement_with_optional_manifest(tmp_path):
    manifest = tmp_path / "version.json"
    evidence = {name: dict(version="Cuda compilation tools, release 13.2, V13.2.78")
                for name in ("ptxas", "nvcc", "nvdisasm")}
    assert toolchain.compiler_release(evidence, manifest) == "13.2"
    manifest.write_text('{"cuda":{"version":"13.2.1"}}')
    assert toolchain.compiler_release(evidence, manifest) == "13.2"
    for version in ("", "release 13.2, V13.2.77", "release 13.1, V13.1.24", "release 13.2, V13.1.78"):
        with pytest.raises(ValueError):
            toolchain.compiler_release({**evidence, "nvdisasm": {"version": version}}, manifest)
    with pytest.raises(ValueError):
        toolchain.compiler_release({"nvcc": evidence["nvcc"]}, manifest)
    manifest.write_text('{"cuda":{"version":"13.3"}}')
    with pytest.raises(ValueError, match="disagrees"):
        toolchain.compiler_release(evidence, manifest)


def test_distribution_inventory_tracks_ngc_exceptions_and_actual_files(tmp_path):
    site = tmp_path / "site"
    dist = site / "primary.dist-info"
    dist.mkdir(parents=True)
    (site / "no_records.egg-info").mkdir()
    body = b"original"
    expected = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
    (site / "primary.py").write_bytes(body)
    (site / "secondary.py").write_bytes(body)
    (dist / "RECORD").write_text(f"primary.py,sha256={expected},8\nsecondary.py,,\nmissing.so,,\nstale.pyc,,\n")
    def measure():
        return toolchain.python_inventory([site], [tmp_path])
    baseline = measure()
    assert baseline["unhashed"] == baseline["absent"] == baseline["no_RECORD"] == 1
    assert baseline["modified"] == 0
    (site / "stale.pyc").write_bytes(body)
    assert measure() == baseline
    (site / "primary.py").write_bytes(b"modified")
    assert measure()["modified"] == 1
    (site / "primary.py").write_bytes(body)
    (site / "secondary.py").write_bytes(b"modified")
    assert measure()["installed_sha256"] != baseline["installed_sha256"]
    (dist / "RECORD").write_text("../../escape.py,,\n")
    with pytest.raises(ValueError, match="outside"):
        measure()


def test_orchestration_cannot_authorize_worker_closure():
    for script in ("compare-sm-exports.py", "export-placement-inputs.py", "kernel-records.py", "placement-jobs.json"):
        bad = [["file", "engine", "scripts/build/" + script]]
        with pytest.raises(ValueError, match="orchestration"):
            queries.closure(_trees(), dict(catalog=bad, sm170=bad, sm188=bad))


def test_reviewed_seed_compiler_lock():
    lock = identity.parse((ROOT / "scripts/build/placement-toolchain.lock.json").read_bytes())
    assert toolchain.host_identity(ROOT, lock, "development") == "24ea72f529e23899c11d096a8cf24a6e"


def test_batch19_git_evidence_and_clean_contract_discovery(tmp_path, monkeypatch):
    paths = [os.getenv("CUTEAFD_GROUP_TEST_" + name) for name in ("ALL", "V4", "TOOLCHAIN")]
    if not all(paths):
        pytest.skip("needs the two archived B19 publications and measured CPU image")
    archive, v4, measurement = map(Path, paths)
    lock = identity.parse(measurement.read_bytes())
    toolchain_id = toolchain.host_identity(ROOT, lock, "development")
    with pytest.raises(ValueError, match="drift"):
        toolchain.host_identity(ROOT, lock, "release")
    changed = deepcopy(lock)
    changed["compiler_flags"]["CXX"] = "other"
    with pytest.raises(ValueError, match="drift"):
        toolchain.host_identity(ROOT, changed, "development")
    altered = deepcopy(lock)
    altered["python"]["no_RECORD"] = False
    with pytest.raises(ValueError, match="incomplete"):
        toolchain.host_identity(ROOT, altered, "development")
    altered = deepcopy(lock)
    altered["cuda_version"] = "13.0"
    with pytest.raises(ValueError, match="inconsistent"):
        toolchain.host_identity(ROOT, altered, "development")
    image = "sha256:50e4378b51e430889d7d002135f8792d28ae2565eddf6552256df0007ce686a8"
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", image)
    altered = deepcopy(lock)
    altered["python"]["installed_sha256"] = "b" * 64
    monkeypatch.setattr(toolchain, "measure", lambda *_: altered)
    with pytest.raises(ValueError, match="differs"):
        toolchain.attest(ROOT, lock, "development", image)
    trees = sources.snapshot(ROOT, B19)
    pin = identity.parse(trees["engine"].files[sources.LOCK].data)
    with pytest.raises(ValueError, match="source lock"):
        sources._validate_fork(trees["fork"], {**pin, "source_tree_sha256": "c" * 64})
    reads, contexts, labels = {}, 0, 0
    for directory, checksum in [
        (archive, "0b270b8e3598b030875495bf3c4e614c8f68ca6f510d08e13f0c646d66ad5884"),
        (v4, "02c88f9c7caad8bbe1359672e617b17497456deb6d023c9d8912c9935d5b4e78"),
    ]:
        data = (directory / "INPUTS.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == checksum
        publication = json.loads(data)
        del data
        assert publication["engine_commit"] == B19
        section = "all" if directory == archive else "v4"
        assert selection.hashes(trees["engine"])[section] == publication["selection_sources_sha256"]
        if section == "all" and os.getenv("CUTEAFD_PMUL_AOT_ROOT") and os.getenv("CUTEAFD_PMUL_SPARK_PROGRAMS"):
            assert selection.pmul(Path(os.environ["CUTEAFD_PMUL_AOT_ROOT"]),
                                  Path(os.environ["CUTEAFD_PMUL_SPARK_PROGRAMS"])) == publication["pmul_aot_inputs"]
        commands = identity.parse(trees["engine"].files[recipes.JOBS].data)[section]
        for (job_name, _, _), context in zip(commands, publication["exports"], strict=True):
            if job_name in ("programs", "131072", "1048576"):
                scope = "all" if job_name == "programs" else job_name
                assert recipes.invocation(trees, scope) == {key: context[key] for key in ("exporter", "args")}
            contexts += 1
            recorded = context["stage0_inputs"]["identity"]
            assert recorded["image_id"] == image
            assert recorded["ptxas_version"].strip() == lock["binaries"]["ptxas"]["version"]
            assert recorded["ptxas_sha256"] == lock["binaries"]["ptxas"]["sha256"]
            assert all(lock["versions"][name] == version for name, version in context["toolchain"].items())
            assert context["build_kind"] == lock["build_kind"]
        for name, record in publication["program_records"].items():
            if name.startswith("pmul/"):
                continue
            labels += 1
            for path, digest in record["source_reads_sha256"].items():
                assert reads.setdefault(path, digest) == digest
        del publication
    assert (len(reads), contexts, labels) == (464, 37, 8573)
    # Historical per-object reads are independent evidence, not complete phase declarations.
    files = queries.from_reads(reads)
    before, _ = queries.evaluate(trees, files)
    for (_, repo, path), value in zip(files, before["results"], strict=True):
        name = sources.FORK + "/" + path if repo == "fork" else path
        assert trees[repo].files[path].sha256 == reads[name]
        assert trees[repo].files[path].xxh128 == value[-1]
    entry = ["fork", CONTRACT, "program_inventory", ["coordinator"]]
    inventory, declaration = discovery.run(trees, tmp_path, entry, [])
    assert declaration["queries"] == [["env", "CUTEAFD_BUILD_KIND"], ["file", "fork", CONTRACT]]
    assert discovery.run(trees, tmp_path, entry, [], expected=declaration) == (inventory, declaration)
    pmul = [p["name"] for p in identity.parse((archive / "share/PROGRAMS.json").read_bytes())["programs"]
            if p["name"].startswith("kimi_pmul1x_k1p5_")]
    actual = []
    for role, schedule in inventory:
        args = ["fork", CONTRACT, "programs", [role, schedule]]
        names, _ = discovery.run(trees, tmp_path, args, [], expected={**declaration, "entry": args})
        actual.extend(names)
    assert actual == pmul
    # The LFM3 catalog is absent from historical kernel reads. A catalog-only
    # edit must still invalidate discovery while identical kernel reads stay reusable.
    lfm3 = "python/tools/aot/lfm3_programs.py"
    assert lfm3 not in reads
    recipe = [["file", "engine", lfm3]]
    catalog_before, _ = queries.evaluate(trees, recipe)
    trees["engine"].files[lfm3] = sources.File("100644", trees["engine"].files[lfm3].data + b"\n")
    assert queries.evaluate(trees, recipe)[0] != catalog_before
    assert queries.evaluate(trees, files)[0] == before
    print(f"B19 contexts={contexts} labels={labels} reads={len(reads)} PMUL={len(actual)} toolchain={toolchain_id}")


def test_group_dispatch_uses_local_recipe_and_source_results(pair, tmp_path):
    from scripts.lib.placement_groups import store
    selection, workers = pair
    groups = []
    for previous, (context, raw, data) in workers.items():
        measured = context["source_reads_sha256"]
        trees = _with_jobs({"engine": sources.Tree({p: sources.File("100644", (ROOT / p).read_bytes())
                                                    for p in measured}), "fork": sources.Tree({})})
        rows = queries.from_reads(measured)
        phases = dict(catalog=rows, sm170=rows, sm188=rows)
        # This request is formed from the paired worklist, before looking at the worker fragment.
        request = _paired_request(trees, previous.name)
        recipe_with_result = deepcopy(request["recipe"])
        recipe_with_result["projection"]["programs"][0]["object_sha256"] = next(iter(raw.values()))["object_sha256"]
        with pytest.raises(ValueError, match="measured fields"):
            recipes.request(previous.name, recipe_with_result)
        job = queries.bind_job(trees, phases, request, context["toolchain"])
        assert job.reads_xxh128 == previous.reads_xxh128
        def dispatch(selected):
            queries.require_same(trees, phases, selected, context["build_kind"])
            return context, raw, data
        groups.append(store.produce(tmp_path, job, dispatch))
    snapshot = store.publish(tmp_path, selection, groups)
    assert store.read(tmp_path, selection, groups, snapshot.receipt_xxh128).files == snapshot.files


def test_working_sources_ignore_bytecode_and_include_dirty_helpers(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("*.pyc\nlocal_*.py\n")
    module = tmp_path / "python/tools/main.py"
    module.parent.mkdir(parents=True)
    module.write_text("value = 1")
    subprocess.run(["git", "-C", str(tmp_path), "add", ".gitignore", "python"], check=True)
    initial = sources._working(tmp_path, False)
    module.write_text("value = 2")
    (module.parent / "local_shadow.py").write_text("value = 3")
    (module.parent / "other.pyc").write_bytes(b"not source")
    configs = tmp_path / "examples/configs"
    configs.mkdir(parents=True)
    (configs / ".gitignore").write_text("ignored.config\n")
    for name in ("ignored.config", "untracked.config"):
        (configs / name).write_bytes(next((ROOT / "examples/configs").glob("*.config")).read_bytes())
    observed = sources._working(tmp_path, False)
    assert "examples/configs/ignored.config" in observed.files
    assert "examples/configs/untracked.config" in observed.files
    assert initial.files["python/tools/main.py"].xxh128 != observed.files["python/tools/main.py"].xxh128
    assert "python/tools/local_shadow.py" in observed.files
    assert "python/tools/other.pyc" not in observed.files


def test_runtime_refuses_undeclared_reads_before_recipe_consumes_bytes(tmp_path):
    code = b"""
from pathlib import Path
def recipe():
    root = Path(__file__).parent
    list(root.glob('*.cfg'))
    return (root / 'a.cfg').read_text()
"""
    trees = _trees(code)
    result, declaration = discovery.run(trees, tmp_path, ENTRY, SEARCH)
    assert result == "a"
    declaration["queries"].remove(["file", "engine", "recipes/a.cfg"])
    with pytest.raises(ValueError, match="undeclared recipe dependency"):
        discovery.run(trees, tmp_path, ENTRY, SEARCH, expected=declaration)


def test_b19_offline_catalog_before_dispatch(tmp_path, monkeypatch):
    """Construct the catalog in the verified CPU image with all AOT factories uncalled."""
    destination = os.getenv("CUTEAFD_GROUP_TEST_CATALOG")
    if not destination:
        pytest.skip("requires the pinned CPU compiler image and an explicit private catalog output path")
    import sys
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))
    import _pinned_sparkinfer
    from b12x._lib.aot_target import describe_target
    describe_target((12, 0), sm_count=188, preserve_existing=False)
    import torch
    import export_b12x_dsv4_aot as exporter

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    trees = _with_jobs({"engine": sources.Tree({})})
    def catalog_args(scope):
        command = recipes.invocation(trees, scope)
        assert command["exporter"] == Path(exporter.__file__).name
        return exporter.parse_args(["--output-dir", str(tmp_path), *command["args"]])
    args = catalog_args("all")
    projected = recipes.catalog_only(exporter, args, torch.cuda.get_device_properties(0))
    raw = (json.dumps(recipes.legacy_projection(projected), indent=2) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == "c6e832797bc8dd89c27254cd8f2f7d8e26e25940b7a046d99e622ac4b6721358"
    assert not torch.cuda.is_initialized()
    assert not list(tmp_path.rglob("*.o")) and not list(tmp_path.rglob("*.h"))
    assert projected["sparkinfer_revision"] == _pinned_sparkinfer.LOCK_DATA["revision"]
    programs = projected["programs"]
    assert len(programs) == 5260 and sum(len(p["labels"]) for p in programs) == 5416
    assert sum(p["family"] == "minimax" and p["name"].startswith("exlr8_dense_") for p in programs) == 20
    assert sum(p["family"] == "lfm3" for p in programs) == 66
    print(f"Catalog-only programs={len(programs)} sha256={hashlib.sha256(raw).hexdigest()}")
    Path(destination).write_text(json.dumps(projected))
    for scope in ("131072", "1048576"):
        v4 = recipes.catalog_only(exporter, catalog_args(scope), torch.cuda.get_device_properties(0))
        assert sum(len(p["labels"]) for p in v4["programs"]) == 299
        Path(destination).with_name(f"pre-dispatch-{scope}.json").write_text(json.dumps(v4))
    assert not torch.cuda.is_initialized() and not list(tmp_path.rglob("*.o"))


def test_selection_uses_config_bytes_and_retirement_membership():
    spec = identity.parse((ROOT / selection.SPEC).read_bytes())
    paths = [selection.SPEC, selection.MATRIX, *spec["selection"]["all"]["files"]]
    paths.extend(str(p.relative_to(ROOT)) for p in (ROOT / selection.CONFIGS).glob("*.config"))
    files = {p: sources.File("100644", (ROOT / p).read_bytes()) for p in paths}
    tree = sources.Tree(files)
    initial = selection.hashes(tree)
    live = next(name for name in initial["all"] if name.startswith(selection.CONFIGS))
    files[live] = sources.File("100644", files[live].data + b"\n")
    changed = selection.hashes(sources.Tree(files))
    assert changed["all"][live] != initial["all"][live]
    assert changed["all"]["installed_live_configs"] == initial["all"]["installed_live_configs"]
    matrix = identity.parse(files[selection.MATRIX].data)
    matrix["retired"].append({"config": live})
    files[selection.MATRIX] = sources.File("100644", json.dumps(matrix).encode())
    retired = selection.hashes(sources.Tree(files))
    assert live not in retired["all"]
    assert retired["all"]["installed_live_configs"] != initial["all"]["installed_live_configs"]
    del files[live]
    assert selection.hashes(sources.Tree(files)) == retired
    del files[selection.MEMORY]
    with pytest.raises(ValueError, match="selection source"):
        selection.hashes(sources.Tree(files))
    with pytest.raises(ValueError, match="both PMUL paths"):
        selection.pmul(ROOT, None)
