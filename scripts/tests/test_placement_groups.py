"""Private, CPU-only group publication. Historical inputs are independent parity evidence."""
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import MagicMock

import pytest

from scripts.lib.placement_groups import assembly, catalog, declarations, identity, normalizer, recipes, records, sources, store
from scripts.tests.test_kernel_records import generic_job
from scripts.lib.placement_parity_receipt import archive_spec

ARCHIVES = archive_spec()

BASELINE, CANDIDATE = ARCHIVES["batches"]

ROOT = Path(__file__).resolve().parents[2]
JOBS = json.loads((ROOT / "scripts/build/placement-jobs.json").read_bytes())
LOCK = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_bytes())
PROGRAM_ARGS = JOBS["all"][0][2]
PROGRAM_GEOMETRIES = PROGRAM_ARGS[PROGRAM_ARGS.index("--geometry") + 1].split(",")
# B109/B110 parity projects the reviewed pre-Ergo jobs into the checkout.
# Pin the partition independently of the checkout's current geometries.
GENERIC_GROUPS, PACKAGES = 37, 33
GROUPS = GENERIC_GROUPS + PACKAGES


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dense():
    args = JOBS["all"][0][2]
    families = args[args.index("--dense-trellis-families") + 1].split(",")
    dense = _module("grouped_dense", "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    return dense, families


def test_ling33_routed_placement_matches_slot_packages():
    from scripts.lib.placement_groups import native_packages

    packager = _module("ling33_placement", "python/tools/aot/package_exl3_aot.py")
    for geometry in packager.LING33_EXPERTS:
        for cls, bits in packager.FITQ_SLOT_CLASSES.items():
            args = {"--geometry": geometry, "--bits": ",".join(map(str, bits)),
                    "--capacities": "1,16,80,128,256,1024,2048,2752,4096",
                    "--role": "coordinator", "--codebook": "fitq", "--fitq-a8-decode": True}
            name = "exl3/" + packager.package_name(geometry, bits, "fitq")
            assert catalog.package_owner((name, "package_exl3_aot.py", ["--geometry", geometry])) == "ling33"
            variants = list(native_packages.exl3_variants(packager, geometry, args))
            assert {(p, width, experts) for p, _, _, width, experts, *_ in variants} == {
                ("rtx-tp1", 1280, 512), ("rtx-tp2", 640, 512)}
            decode = [(rows, opts["slot_class"]) for _, rows, suffix, *_, opts in variants if suffix == "-a8-decode"]
            assert decode == [(c, cls) for c in (1, 16, 64)] * 2


def test_v41_fitq_placement_jobs_cover_both_slot_classes():
    from scripts.lib.placement_groups import native_packages

    package = _module("v41_placement", "python/tools/aot/package_exl3_aot.py")
    jobs = {name: (exporter, args) for name, exporter, args in JOBS["all"] if name.startswith("exl3/exl3-v41-kfq")}
    assert set(package.FITQ_SLOT_CLASSES) == {"M", "X"}
    for cls, bits in package.FITQ_SLOT_CLASSES.items():
        exporter, args = jobs.pop("exl3/" + package.package_name("v41", bits, "fitq"))
        options = native_packages.package_options({"exporter": exporter, "args": args})
        assert options["--geometry"] == "v41"
        variants = list(native_packages.exl3_variants(package, "v41", options))
        assert {(p, width, experts, topk, opts["slot_class"]) for p, _, _, width, experts, topk, _, _, opts
                in variants} == {("rtx-tp1", 2304, 384, 6, cls), ("rtx-tp2", 1152, 384, 6, cls)}
        assert {rows for _, rows, suffix, *_ in variants if suffix == "-a8-decode"} == {1, 16, 64}
    assert not jobs


@pytest.mark.parametrize("repo,revision", [
    ("Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw", "7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1"),
    ("AdrienBrault--DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw", "4deced772d8aba18858917de3540c6965f528b1a"),
])
def test_v41_fitq_placement_covers_mounted_checkpoint(repo, revision, monkeypatch):
    path = Path("/mnt/sparknest/hf-home/hub") / ("models--" + repo) / "snapshots" / revision / "fitq_manifest.json"
    if not path.is_file():
        pytest.skip(f"snapshot not mounted: {repo}")
    tensors = json.loads(path.read_bytes())["tensors"]
    dense, families = _dense()
    required, vision = set(), set()
    for name, entry in tensors.items():
        if entry["kind"] not in ("packed", "plain8") or ".experts." in name:
            continue
        n, k = entry["shape"]
        code = entry.get("code", entry["kind"])
        if name.startswith(("vision.", "aligner.")):
            assert (code, entry["rot_in"], entry["rot_out"]) == ("fq6", 128, 1)
            vision.add((k, n, 1024 if name.startswith("aligner.") else 9216, name.removesuffix("weight") + "bias" in tensors))
        if not name.startswith("layers."):
            continue
        if name.endswith(".attn.wo_a.weight"):
            n //= 8
        required.add((k, n, 1, code))
        if name.endswith((".shared_experts.w1.weight", ".shared_experts.w3.weight")):
            required.add((k, n // 2, 1, code))
        elif name.endswith(".shared_experts.w2.weight"):
            required.add((k // 2, n, 2, code))
    dsv4 = _module("v41_dsv4_vision", "python/tools/aot/export_b12x_dsv4_aot.py")
    assert required and vision == set(dsv4.FITQ2_V41_VISION_SPECS)
    for module in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + module, MagicMock())
    for selected in (("v41_fitq",), families):
        standalone = selected == ("v41_fitq",)
        codes = dense.V41_FITQ_CODES if standalone else declarations.fitq_dense_codes(PROGRAM_ARGS)
        decode = selected if standalone else declarations.a8_decode_families(PROGRAM_ARGS)
        recipe = catalog.dense_recipe(dense, selected, decode, codes)
        books = {"fitq_q4k6": "fq6", "fitq_plain8": "plain8"}
        books.update({dense.FITQ_EXTRA_CODES[code][0]: code for code in codes})
        rows = {}
        for row in recipe["row_policies"]:
            if row["codebook"] in books:
                key = (row["input_features"], row["output_features"], row["sharded_side"], books[row["codebook"]])
                assert key not in rows
                rows[key] = row
        assert required <= rows.keys()
        for key in required:
            assert all(rows[key].get(field) for field in (
                "native_program", "native_input", "output_program", "a8_program", "a8_decode_input", "a8_decode_program"
            )), key


def test_dense_union_and_package_owners():
    dense, families = _dense()
    dsv4 = _module("grouped_dsv4_scopes", "python/tools/aot/export_b12x_dsv4_aot.py")
    assert dsv4.dense_family_scopes(",".join(families)) == tuple(families)
    recipe = catalog.dense_recipe(dense, families)
    assert len(families) == 17 and len(dense.shapes_for(families)) == 425
    assert len(recipe["static_row_policies"]) == 20
    assert {p["codebook"] for p in recipe["static_row_policies"]} == {"mul1"}
    assert set(catalog.FAMILIES["ergo"]) <= set(PROGRAM_GEOMETRIES)
    assert sum(len(dense.shapes_for([f])) for f in families) - len(dense.shapes_for(families)) == 140
    assert dense.output_dtype(2048, 248320, 1) == "f32"
    assert dense.output_dtype(5632, 262144, 1) == "f32"
    assert dense.output_dtype(3072, 262144, 1) == "f32"
    widened = {p["codebook"]: p for p in recipe["row_policies"] if p["shape"] == "glm_q_b_tp2"}
    assert widened["fitq_q4k6"]["a8_program"] == "trellis_glm_q_b_tp2_fitq_q4k6_a8"
    assert widened["fitq_plain8"]["fused_program"] == "trellis_glm_q_b_tp2_fitq_plain8_k8_fused"
    assert widened["fitq_plain8"]["a8_program"] == "trellis_glm_q_b_tp2_fitq_plain8_k8_a8"
    assert not dense.shared_codebooks([f for f in families if f not in ("qwen4moe", "glm54")]).get(("glm_q_b_tp2", 8))
    # NemoChonk widens shared hy4f_* geometries (e.g. 3072x4096) with MCG + FITQ codebooks.
    nemo_shared = {p["codebook"] for p in recipe["row_policies"] if p["shape"] == "hy4f_gate_dsa_tp2" and p.get("bits", 6) == 6}
    assert {"mul1", "mcg", "fitq_q4k6"} <= nemo_shared
    assert not dense.shared_codebooks([f for f in families if f != "nemochonk"]).get(("hy4f_gate_dsa_tp2", 6))
    assigned = {j[0]: catalog.package_owner(j) for j in JOBS["all"][1:]}
    packages = {"exl3/exl3-qwen4moe-k45-mul1"}
    hy4f = [name for name in assigned if name.startswith("exl3/exl3-hy4f-") and name.endswith("-fitq")]
    assert [assigned[name] for name in hy4f] == ["hy4"]  # slot class X (#1187)
    # GLM-5.4's experts: slot classes M (3 bits) and X (4 bits).
    glm = [name for name in assigned if name.startswith("exl3/exl3-glm-kfq0p5")]
    assert [assigned[name] for name in glm] == ["glm", "glm"]
    # Ling-3.3's: slot classes M (2 bits) and X (4 bits), a package for each activation class.
    ling = [name for name in assigned if name.startswith("exl3/exl3-ling33_")]
    assert [assigned[name] for name in ling] == ["ling33"] * 4
    # Qwen4 MoE's: slot classes M (its fq2+fq3 checkpoint) and X (fq4+fq6); GLM Flash's: class X.
    qwen = [name for name in assigned if name.startswith("exl3/exl3-qwen4moe-kfq0p5")]
    glmf = [name for name in assigned if name.startswith("exl3/exl3-glmf-kfq0p5")]
    assert [assigned[name] for name in qwen] == ["qwen", "qwen"]
    assert len(glmf) == 1
    # NemoChonk's: slot classes M and X of Nano and of Flash, no cap on the codes (#1477).
    nemo = [name for name in assigned if name.startswith("exl3/exl3-nemochonk_") and name.endswith("-fitq")]
    assert [assigned[name] for name in nemo] == ["nemochonk"] * 4
    v41 = [name for name in assigned if name.startswith("exl3/exl3-v41-kfq")]
    assert [assigned[name] for name in v41] == ["v41", "v41"]
    assert "fitq2_fq6_vision" in PROGRAM_GEOMETRIES and catalog.OWNERS["fitq2_fq6_vision"] == "v41"
    slots = hy4f + glm + ling + qwen + glmf + nemo + v41
    ling_fp8 = {"fp8/fp8-ling33", "fp8/fp8-ling33_post10"}
    assert {name: assigned[name] for name in ling_fp8} == dict.fromkeys(ling_fp8, "ling33")
    assert len(assigned) == 29 + len(packages) + len(slots) + len(ling_fp8)
    assert {k: v for k, v in assigned.items() if "exl3-qwen4moe-" in k} == dict.fromkeys([*packages, *qwen], "qwen")
    assert assigned["fp8/fp8-nemochonk_nano"] == "nemochonk"
    assert assigned["exl3/exl3-v41-k2p53-mul1"] == "v41"
    assert assigned["exl3/exl3-v41_dspark-k34-mul1"] == "v41"


def _int8_decode_of_recipe(dense, recipe):
    """(needed, listed) INT8 decode programs per dense family that has any, as (matrix, codebook) pairs."""
    listed = {(row["input_features"], row["output_features"], row["sharded_side"], row.get("bits", 6), row["codebook"])
              for row in recipe["row_policies"] if "a8_decode_program" in row}
    result = {}
    for family in dense.FITQ_A8_DECODE_FAMILIES:
        if family in recipe["architectures"]:
            needed = {(item[1], item[2], item[3], dense._bits(item), book) for item in dense.shapes_for((family,))
                      if dense._runs_a8(item[0]) for book in dense._codebooks(item[0], dense._bits(item))
                      if dense._is_fitq_codebook(book)}
            result[family] = needed, needed & listed
    return result


def test_placement_requests_dense_int8_decode_for_the_families_of_the_regular_build():
    args = JOBS["all"][0][2]
    dense, families = _dense()
    assert set(declarations.a8_decode_families(args)) == set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES) & set(families)
    assert declarations.a8_decode_families(["--dense-trellis-families", "glm"]) == ()
    with pytest.raises(ValueError, match="missing or repeated catalog option --fitq-a8-decode-families"):
        declarations.a8_decode_families(["--fitq-a8-decode"])
    dsv4 = _module("grouped_dsv4_args", "python/tools/aot/export_b12x_dsv4_aot.py")
    parsed = dsv4.parse_args(["--output-dir", "unused", *args])
    assert parsed.fitq_a8_decode and tuple(parsed.fitq_a8_decode_families.split(",")) == declarations.a8_decode_families(args)


def test_dense_recipe_has_all_int8_decode_programs_of_every_family(monkeypatch):
    """Families share matrix shapes: with one of them missing from the list, it finds a part of its programs."""
    # The recipe only names the programs. Their factories need the compiler, which a CPU host doesn't have.
    for name in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    dense, families = _dense()
    decode = declarations.a8_decode_families(JOBS["all"][0][2])
    plain, recipe = catalog.dense_recipe(dense, families), catalog.dense_recipe(dense, families, decode)
    assert "a8_decode_stacks" not in plain and not any("a8_decode_program" in row for row in plain["row_policies"])
    # The INT8 programs are added; nothing else of the recipe changes.
    names = ("a8_decode_input", "a8_decode_program")
    assert [{k: v for k, v in row.items() if k not in names} for row in recipe["row_policies"]] == plain["row_policies"]
    assert {k: v for k, v in recipe.items() if k not in ("row_policies", "a8_decode_stacks")} == {
        k: v for k, v in plain.items() if k != "row_policies"}
    found = _int8_decode_of_recipe(dense, recipe)
    assert set(found) == set(decode) and all(needed and needed == listed for needed, listed in found.values())
    stacks = {stack["core_program"] for stack in recipe["a8_decode_stacks"]}
    # Families with a stack of equal sizes share the first one's (GLM Flash's Q+K is Ling-3.3's too).
    assert {(stack["input_features"], tuple(stack["output_widths"])) for stack in recipe["a8_decode_stacks"]} == {
        (k, widths) for family in decode for _, k, widths, _ in dense.A8_DECODE_STACKS.get(family, ())}
    assert len(stacks) == len(recipe["a8_decode_stacks"])
    # NemoChonk without Hy4-flash: 14 of Hy4-flash's 44 programs, a build that it refuses.
    without = catalog.dense_recipe(dense, families, tuple(family for family in decode if family != "hy4f"))
    needed, listed = _int8_decode_of_recipe(dense, without)["hy4f"]
    assert (len(needed), len(listed)) == (44, 14)


def test_dense_recipe_has_the_fitq_codes_of_the_job(monkeypatch):
    """The recipe is compared with the table of the exporter, which has rows for the codes of `--fitq-dense-codes`."""
    for name in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    dense, families = _dense()
    args = JOBS["all"][0][2]
    decode, codes = declarations.a8_decode_families(args), declarations.fitq_dense_codes(args)
    assert codes and set(codes) <= set(dense.FITQ_EXTRA_CODES)
    assert declarations.fitq_dense_codes(["--dense-trellis-families", "glm"]) == ()
    plain, recipe = catalog.dense_recipe(dense, families, decode), catalog.dense_recipe(dense, families, decode, codes)
    count = len(plain["row_policies"])
    assert recipe["row_policies"][:count] == plain["row_policies"]
    # What the exporter's own worklist writes (`build_worklist`), in its order.
    header = {"row_policies": dense.row_policies(families)}
    dense.add_fitq_extra_codes([], header, families, codes)
    dense.add_fitq_a8_decode([], header, families, a8_families=decode)
    assert {key: recipe[key] for key in header} == header
    added = recipe["row_policies"][count:]
    assert {(row["codebook"], row["bits"]) for row in added} == {dense.FITQ_EXTRA_CODES[code] for code in codes}
    assert {row["shape"].split("_")[0] for row in added} >= {"ling33", "glm54", "glmf", "hy4f"}


def test_no_int8_decode_program_of_the_catalog_can_go_missing(monkeypatch):
    """Every INT8 decode program that the exporter makes for the placement families, removed one at a time."""
    for name in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    dense, families = _dense()
    decode, header = declarations.a8_decode_families(JOBS["all"][0][2]), {"row_policies": dense.row_policies(families)}
    dense.add_fitq_a8_decode(work := [], header, families, a8_families=decode)
    int8 = [item[1] for item in work]
    recipe = dict(architectures=families, **header)
    fields = ("native_program", "native_input", "output_program", "input_mix_program", "a8_program", "a8_input_program",
              "fused_program", "fused_f32_program")
    regular = {row[field] for row in recipe["row_policies"] for field in fields if field in row}
    assert len(set(int8)) == len(int8) and not regular & set(int8) and dense.QWEN4MOE_JOINED_ACT in int8
    recipe["static_row_policies"] = static = dense.static_row_policies(families)
    regular |= {row[field] for row in static for field in fields if field in row}

    def split(names):
        # The programs as the exporter names them; `split` reads nothing else of them here.
        manifest = dict(schema=1, capability=[12, 0], sparkinfer_revision=LOCK["revision"], capacities={},
                        families={"dense_trellis_k6": recipe}, family_capacities={},
                        programs=[dict(name=f"dense_trellis_k6_{name}", family="dense_trellis_k6", op="trellis_linear",
                                       labels=[f"dense_trellis_k6_{name}"]) for name in names])
        return normalizer.split("all", manifest, LOCK["revision"], LOCK["source_tree_sha256"], recipe)

    split([*regular, *int8])
    for name in int8:
        with pytest.raises(ValueError, match=f"missing dense program {name}$"):
            split([*regular, *(other for other in int8 if other != name)])


def test_group_worker_loads_the_int8_decode_kernels_before_it_seals_its_sources():
    from scripts.lib.placement_groups.compiler import _generic_dependencies

    # The factories of the INT8 decode programs import their kernels only when they compile.
    factories = (ROOT / "third_party/sparkinfer/b12x/integration/cuteafd/trellis_linear.py").read_text()
    kernels = {node.module for item in ast.parse(factories).body
               if isinstance(item, (ast.FunctionDef, ast.ClassDef)) and "a8_decode" in item.name
               for node in ast.walk(item) if isinstance(node, ast.ImportFrom)}
    assert kernels == {"b12x.gemm.trellis_linear._fitq_a8_decode"}
    assert kernels <= set(_generic_dependencies(
        {"owner": "shared-core", "name": "all/programs/shared-core/dense_trellis_k6"}))


def test_declarations_accept_stacks_only_with_the_int8_decode_option(monkeypatch):
    monkeypatch.setattr(declarations.normalizer, "split", lambda *_: ("layout", {}))
    base = ["--decode-rows", "64", "--prefill-rows", "4096", "--max-context", "1048576", "--dense-trellis-families", "hy4f"]
    option = ["--fitq-a8-decode", "--fitq-a8-decode-families", "hy4f"]
    manifest = dict(capacities=dict(decode_rows=64, prefill_rows=4096, max_context=1048576),
                    families=dict(dense_trellis_k6={}), programs=[])
    plain = dict(architectures=["hy4f"], row_policies=[])
    stacked = dict(plain, a8_decode_stacks=[])

    def accept(args, dense):
        jobs = dict(all=[["programs", "export_b12x_dsv4_aot.py", args]], v4=[])
        trees = dict(engine=sources.Tree({
            recipes.JOBS: sources.File("100644", json.dumps(jobs).encode()),
            sources.LOCK: sources.File("100644", json.dumps(LOCK).encode())}))
        return declarations._generic(trees, "all", manifest, dense)

    assert accept(base, plain) == accept(base + option, stacked) == ("layout", [])
    for args, dense in ((base, stacked), (base + option, plain), (base + option, dict(stacked, other=[]))):
        with pytest.raises(ValueError, match="missing or inconsistent shared dense recipe"):
            accept(args, dense)


def _archive(root, digest):
    # Require the complete immutable measurement for each replay.
    raw = (root / "INPUTS.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    metadata = json.loads(raw)
    assert metadata["sparkinfer_revision"] == LOCK["revision"]
    assert metadata["source_tree_sha256"] == LOCK["source_tree_sha256"]
    for name, expected in metadata["files"].items():
        assert hashlib.sha256((root / identity.relative(name)).read_bytes()).hexdigest() == expected
    return metadata


def _package_input(kind, job, root, metadata):
    if job in catalog.V41:
        name = catalog.V41[job]
        return {name: (root / "share" / name).read_bytes()}
    if job.startswith("fp8/"):
        return {"manifest.json": (root / "lib" / job / "manifest.json").read_bytes()}
    assert kind == "all" or job == "exl3"
    prefix = f".workers/{job}/"
    return {name[len(prefix):]: (root / name).read_bytes() for name in metadata["files"]
            if name.startswith(prefix) and name.endswith(("/v41_exl3.json", "/v41_exl3_routes.json"))}


def _archive_dense(manifest, reference):
    # Pin catalog.dense_recipe from each reviewed exporter. The FITQ input
    # transform changed between waves even though the fork stayed fixed.
    header = manifest["families"]["dense_trellis_k6"]
    recipe = {key: header[key] for key in ("architectures", "row_policies", "v41_programs", "mul1_programs")}
    for key in ("static_row_policies", "a8_decode_stacks"):
        if key in header:
            recipe[key] = header[key]
    if hashlib.sha256(identity.canonical(recipe)).hexdigest() != reference["dense_recipe_sha256"]:
        raise ValueError("wrong archived dense recipe")
    return recipe


def test_archive_dense_rejects_changed_recipe():
    recipe = catalog.dense_recipe(*_dense())
    header = {"families": {"dense_trellis_k6": recipe}}
    pin = {"dense_recipe_sha256": hashlib.sha256(identity.canonical(recipe)).hexdigest()}
    assert _archive_dense(header, pin) == recipe
    recipe["row_policies"].pop()
    with pytest.raises(ValueError, match="wrong archived dense recipe"):
        _archive_dense(header, pin)


RETIRED_EXLR8_FAMILIES = frozenset({
    "exlr8", "exlr8_glmf", "exlr8_dense", "kimi_pmul1x_k2_shared", "kimi_pmul1x_k1p5",
})


def _strip_retired_generic(generic):
    retired_labels = {
        label for program in generic["programs"]
        if program["family"] in RETIRED_EXLR8_FAMILIES
        for label, _ in normalizer._labels(program)
    }
    filtered = dict(
        generic,
        families={k: v for k, v in generic["families"].items() if k not in RETIRED_EXLR8_FAMILIES},
        family_capacities={
            k: v for k, v in generic.get("family_capacities", {}).items()
            if k not in RETIRED_EXLR8_FAMILIES
        },
        programs=[p for p in generic["programs"] if p["family"] not in RETIRED_EXLR8_FAMILIES],
    )
    return filtered, retired_labels


def _measurements(archives, layout, reference, jobs=JOBS):
    for kind, (root, metadata) in archives.items():
        observed = set()
        retired_records = set()
        for job, context in zip(jobs[kind], metadata["exports"], strict=True):
            name, exporter, args = job
            assert [context["exporter"], context["args"]] == [exporter, args]
            raw = {k.removeprefix(name + "/"): v for k, v in metadata["program_records"].items()
                   if k.startswith(name + "/")}
            if name == "programs" or name in catalog.CONTEXTS:
                scope = "all" if name == "programs" else name
                path = "share/PROGRAMS.json" if kind == "all" else f"flash-1-{name}/PROGRAMS.json"
                generic = identity.parse((root / path).read_bytes())
                dense = None
                if kind == "all":
                    generic, retired_labels = _strip_retired_generic(generic)
                    retired_records.update(name + "/" + label for label in retired_labels)
                    raw = {k: v for k, v in raw.items() if k not in retired_labels}
                    if reference is not None:
                        dense = _archive_dense(generic, reference)
                layout[scope], fragments = normalizer.split(scope, generic, LOCK["revision"],
                                                         LOCK["source_tree_sha256"], dense)
                for part, data in fragments.items():
                    local = normalizer.measured_records(identity.parse(data), raw)
                    assert not observed.intersection((name, label) for label in local)
                    observed.update((name, label) for label in local)
                    yield part, catalog.local_owner(part), context, local, {"catalog.json": data}
            else:
                group = kind + "/" + name
                layout["packages"].append(group)
                files = _package_input(kind, name, root, metadata)
                observed.update((name, label) for label in raw)
                yield group, catalog.package_owner(job), context, raw, normalizer.package_fragments(
                    files, LOCK["revision"], LOCK["source_tree_sha256"])
        assert {job + "/" + label for job, label in observed} == {
            k for k in metadata["program_records"] if not k.startswith("pmul/") and k not in retired_records}


def _command(scope, jobs=JOBS):
    entries = jobs["all" if scope == "all" else "v4"]
    lookup = "programs" if scope == "all" else scope
    (command,) = [(exporter, args) for name, exporter, args in entries if name == lookup]
    return command


def _evidence_request(name, owner, context, raw, data, jobs=JOBS):
    # Scope these test jobs to recorded compiler inputs. They are never live discovery declarations.
    reads = {path: digest for record in raw.values() for path, digest in record["source_reads_sha256"].items()}
    if "catalog.json" in data:
        recipe = normalizer.recipe(identity.parse(data["catalog.json"]), *_command(name.split("/", 1)[0], jobs))
    else:
        recipe = [context["exporter"], context["args"], name.split("/", 1)[1]]
    return store.Job.request(owner, name, recipe,
                             ["archive-measured-reads", *sorted(reads)], reads, context["toolchain"], context["build_kind"],
                             raw if "catalog.json" in data else None)


def _offline_command(root, selection, groups):
    plan = root.parent / "plan.json"
    plan.write_bytes(identity.canonical(dict(schema=1, selection=asdict(selection), groups=list(map(asdict, groups)))))
    expected = identity.key("set", selection.inputs(groups))
    return ["--recorded", "--stage", str(root.parent), "--plan", str(plan), "--set-xxh128", expected]


def _offline(action, args, *extra, error=None):
    proc = subprocess.run([sys.executable, "-B", ROOT / "scripts/build/placement-offline.py", action, *args, *extra],
                          capture_output=True, text=True, timeout=90)
    if error:
        assert proc.returncode == 2 and not proc.stdout and error in proc.stderr, proc
    else:
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)


def _check_archived_inventory_mutations(name, context, raw, fragments):
    """Exercise the real manifest/record contracts before sealing the intact group."""
    local = name.split("/", 1)[1]

    def refuse(records, data, reason):
        with pytest.raises(ValueError, match=reason):
            normalizer.check_package(local, records, data, context["args"])

    def remove_and_swap(first, second, reason):
        missing = dict(raw)
        del missing[first]
        refuse(missing, fragments, reason)
        refuse({**raw, first: raw[second], second: raw[first]}, fragments, reason)

    if local in catalog.V41:
        first, last = min(raw), max(raw)
        remove_and_swap(first, last, "V4.1 artifact inventory|V4.1 object or ABI")
        for field in ("abi_sha256", "object_sha256"):
            alternate = next(record[field] for record in raw.values() if record[field] != raw[first][field])
            refuse({**raw, first: {**raw[first], field: alternate}}, fragments, "V4.1 object or ABI")
        refuse({**raw, first: {**raw[first], "planner_metadata": {}}}, fragments, "V4.1 planner metadata")
        metadata = raw[first]["planner_metadata"]
        assert all("planner_metadata" not in record for key, record in raw.items() if key != first)
        refuse({**raw, last: dict(raw[last], planner_metadata=metadata)}, fragments, "incomplete coverage")
        repeated = {key: dict(record, planner_metadata=metadata) for key, record in reversed(raw.items())}
        normalizer.check_package(local, repeated, fragments, context["args"])
        repeated[last]["planner_metadata"] = dict(metadata, role="other")
        refuse(repeated, fragments, "V4.1 planner metadata differs")
        del repeated[first]["planner_metadata"]
        refuse(repeated, fragments, "incomplete coverage")
        path = catalog.V41[local]
        doc = identity.parse(fragments[path])
        dimension = "input_dim" if local == "v41-fp8" else "width"
        doc["variants"][0][dimension] += 1
        refuse(raw, {path: normalizer.payload(doc)}, "invalid V4.1")
        doc["variants"].pop(0)
        refuse(raw, {path: normalizer.payload(doc)}, "V4.1")
    elif local.startswith("fp8/"):
        defaults = [k for k, v in raw.items() if v["planner_metadata"]["form"] == "auto"]
        remove_and_swap(defaults[0], defaults[-1], "FP8 object")
        doc = identity.parse(fragments["manifest.json"])
        rank = doc["layouts"]["tp1"]
        rank["capacities"][0]["scratch_bytes"] += 1
        refuse(raw, {"manifest.json": normalizer.payload(doc)}, "FP8 manifest layouts")
        del doc["layouts"]["tp1"]
        refuse(raw, {"manifest.json": normalizer.payload(doc)}, "FP8 manifest layouts")
    elif local == "exl3" or local.startswith("exl3/"):
        for suffix in (".o", ".cubin"):
            first = next(k for k in raw if k.endswith(suffix))
            second = next(k for k in raw if k.endswith(suffix) and raw[k]["object_sha256"] != raw[first]["object_sha256"])
            remove_and_swap(first, second, "EXL3 object|manifest inventory")
        path = next(k for k in fragments if k.endswith("/v41_exl3.json"))
        doc = identity.parse(fragments[path])
        doc["objects"].pop()
        refuse(raw, {**fragments, path: normalizer.payload(doc)}, "EXL3 object inventory")


@pytest.mark.parametrize("batch,digest", [(f"B{row['batch']}", row["all"]) for row in ARCHIVES["batches"]])
def test_v41_retained_artifacts(tmp_path, batch, digest):
    source = os.getenv("CUTEAFD_GROUP_TEST_V41_" + batch)
    if not source:
        pytest.skip("requires retained placement and worker artifacts")
    root = Path(source)
    metadata = _archive(root, digest)
    stage = root.with_name("staging-" + root.name)
    inspector = _module("placement_v41_objects", "scripts/qualify/deepseek_v41/inspect-cute-object.py")
    count = images = 0
    for name, path in catalog.V41.items():
        (job,) = [row for row in JOBS["all"] if row[0] == name]
        (context,) = [row for row in metadata["exports"] if [row["exporter"], row["args"]] == job[1:]]
        raw = {k.removeprefix(name + "/"): v for k, v in metadata["program_records"].items()
               if k.startswith(name + "/")}
        files = _package_input("all", name, root, metadata)
        doc = identity.parse(files[path])
        artifacts = doc["artifacts" if name == "v41-fp8" else "artifact_sha256"]
        for filename, expected in artifacts.items():
            blob = (stage / name / identity.relative(filename)).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == expected
            if filename.endswith(".o"):
                hashes = [hashlib.sha256(image).hexdigest() for _, image in inspector.cuda_images(blob)]
                assert hashes and hashes == raw[filename]["cubin_sha256"]
                images += len(hashes)
        parts = normalizer.package_fragments(files, LOCK["revision"], LOCK["source_tree_sha256"])
        _check_archived_inventory_mutations("all/" + name, context, raw, parts)
        reads = {p: d for record in raw.values() for p, d in record["source_reads_sha256"].items()}
        request = store.Job.request("v41", "all/" + name, [job[1], job[2], name], [batch, *sorted(reads)],
                                    reads, context["toolchain"], context["build_kind"])
        group = store.produce(tmp_path, request, lambda _: (context, raw, parts))
        assert store._group(tmp_path, request, group.receipt_xxh128)[2] == parts
        count += len(raw)
    assert count == 243
    print(f"{batch} V4.1 packages={len(catalog.V41)} objects={count} CUDA images={images}")


def _check_reader_snapshot(reference, archives, selection, groups, snapshot):
    """Report Rust reader inputs after verifying every file against pinned archive metadata."""
    expected = {kind + "/" + path: digest for kind, (_, meta) in archives.items()
                for path, digest in meta["files"].items()
                if not path.startswith(".workers/") and path != "share/PROGRAMS.spark.json"}
    filtered, _ = _strip_retired_generic(identity.parse((archives["all"][0] / "share/PROGRAMS.json").read_bytes()))
    expected["all/share/PROGRAMS.json"] = hashlib.sha256(normalizer.payload(filtered)).hexdigest()
    assert {k: hashlib.sha256(v).hexdigest() for k, v in snapshot.files.items()} == expected
    views = {kind: hashlib.sha256(identity.canonical(
        {k: v for k, v in expected.items() if k.startswith(kind + "/")})).hexdigest() for kind in archives}
    assert selection.selection_xxh128 == reference["selection"]
    assert len(expected) == reference["views"]
    assert sum(map(len, snapshot.files.values())) == reference["payload_bytes"]
    # Derive the set pin from the requested inputs, independently of the on-disk marker.
    set_id = identity.key("set", selection.inputs(groups))
    assert set_id == snapshot.directory.name
    print("\nReader pins", identity.canonical(dict(
        batch=reference["batch"], root=str(snapshot.directory.parents[2]), selection=selection.selection_xxh128,
        set=set_id, receipt=snapshot.receipt_xxh128,
        receipt_bytes=snapshot.receipt_bytes, max_index_bytes=records.MAX_INDEX_BYTES, views_sha256=views)).decode())


# Independent of cutover pins. Supply CUTEAFD_GROUP_TEST_B{121,122}_{ALL,V4}
# in a checkout containing the reviewed engine commits and their shared fork pin.
ADDITIVE_PAIR = (
    {
        "batch": 121,
        "jobs": "42f4fe513ecb44b2ebb06b6679ff680a91b6b0e888cd0d5c70e0cbb625e65185",
        "all": "5cd0530cff7d25db75c15f935b3318bb7fe145da4af1da92ad84175d7c9610ae",
        "v4": "1b299f7c70fe1682a1cbeaa71c776e7e646bb4ef0c4fe7a61f1e87dff2d52c19",
        "dense_recipe_sha256": "929cfc8295432e65a7b630af9b07b6bd68bb524625ba183c6e2424dfaba0507e",
        "groups": "bb883dd38ad43c79bafd635051fa34e995bcbaf12d94e775e76afc12d9ee5450",
    },
    {
        "batch": 122,
        "jobs": "1c2e86ea15d1a4865adceb98388cb643ffadc639e0320cb24eaf99266744695e",
        "all": "bb6356cd69e89d0981c7b5b714bdd7c09cb282d7c748d9ae72aa267cff50bcb0",
        "v4": "b2272351a5c2447a1aae099724f37222d060237de8df2c3d9649c3f946eed027",
        "dense_recipe_sha256": "9c576ea1486653f71b47d6909fe70c2a8da0b9e0aaaf436bb90f9cc83db5cc70",
        "groups": "cffeb86f0442103646eada8989179b87abcfc1579e38d069f68ff6702f263571",
    },
)


def _retained_waves(pair):
    if not any(os.getenv(f"CUTEAFD_GROUP_TEST_B{ref['batch']}_{kind}")
               for ref in pair for kind in ("ALL", "V4")):
        pytest.skip(f"requires retained waves {pair[0]['batch']} and {pair[1]['batch']}")
    for ref in pair:
        archives = {}
        for kind in ("all", "v4"):
            path = Path(os.environ[f"CUTEAFD_GROUP_TEST_B{ref['batch']}_{kind.upper()}"])
            archives[kind] = path, _archive(path, ref[kind])
        commit, = {meta["engine_commit"] for _, meta in archives.values()}
        blob = f"{identity.hexdigest(commit, 40)}:{recipes.JOBS}"
        raw = subprocess.check_output(["git", "show", blob], cwd=ROOT)
        assert hashlib.sha256(raw).hexdigest() == ref["jobs"]
        yield ref, archives, identity.parse(raw)


def _archive_workers(archives, layout, ref, jobs):
    workers = {}
    for row in _measurements(archives, layout, ref, jobs):
        job = _evidence_request(*row, jobs=jobs)
        assert job not in workers
        workers[job] = row[2:]
    assert len({job.name for job in workers}) == len(workers)
    return workers


def test_retained_additive_group_transition(tmp_path):
    """Replay the pre-Ergo and Ergo measurements through the real group store."""
    root = tmp_path / "placement-offline"
    root.mkdir()
    receipts = {}
    previous = {}
    for ref, archives, jobs in _retained_waves(ADDITIVE_PAIR):
        workers = _archive_workers(archives, {"packages": []}, ref, jobs)
        current = {job.name: job for job in workers}
        assert hashlib.sha256(identity.canonical(sorted(current))).hexdigest() == ref["groups"]
        if previous:
            assert previous.keys() < current.keys()
            assert current.keys() - previous.keys() == {"all/programs/ergo"}
            assert all(current[name].reads_xxh128 != job.reads_xxh128 for name, job in previous.items())
        report = store.plan_reuse(root, workers, receipts)
        assert report["counts"] == dict(build=len(current), reuse=0, blocked=0, verify=0)
        calls = []

        def worker(job):
            calls.append(job.name)
            return workers[job]

        groups = [store.produce(root, job, worker) for job in workers]
        assert calls == list(current)
        receipts = {group.job.identity(): group.receipt_xxh128 for group in groups}
        assert len(receipts) == len(current)
        assert store.plan_reuse(root, workers, receipts)["reusable"] == receipts
        print(f"Wave {ref['batch']} rebuilt {len(previous)}, new {len(current)-len(previous)}, "
              f"verified reusable {len(receipts)}")
        previous = current
        del archives, workers


# W195 and W200c share the fork and the group names. The FP8 Nano
# invocation changed from tp1 to tp1,tp2. Never replay both with HEAD's jobs.
NANO_PAIR = (
    {
        "batch": 195,
        "jobs": "be3cadfd4f693b6f729233353cd8342db6bd49da5c605bc8d3bec7bb4e50a93b",
        "all": "25b4eeb6cbe43203545ac12c2123dc160704e46f67fa37c988703350f786cc27",
        "v4": "ce84c56d62914ed9e9bab7d797dad9cb5a7a76a8f1a587222daf9a485aa1861e",
        "dense_recipe_sha256": "dd6d4196fabd21c8eb813be7f4257725be2be58bd31273c84a2679ad555e182f",
        "selection": "caed8b327efdea18885a502e5dc1c27f",
        "views": 946, "payload_bytes": 44707992, "labels": 18454, "generic_labels": 13576,
    },
    {
        "batch": 200,
        "jobs": "c9596e8174416d2cbc43e4e1509e34248b0450105eba86446a94404a04a6ff02",
        "all": "26e1ad5f4a1379f13a9d431db8fa8299f22e183e7ce16b2330a3879ba3b8cb0d",
        "v4": "ebf6dc1a5ee44b2f292eed79d698ec5318321c1df63d75338cf4e302f6960842",
        "dense_recipe_sha256": "dd6d4196fabd21c8eb813be7f4257725be2be58bd31273c84a2679ad555e182f",
        "selection": "5799f4c524eb24f77cef06487908aaf7",
        "views": 946, "payload_bytes": 44708976, "labels": 18461, "generic_labels": 13576,
    },
)


def test_retained_nano_layout_transition(tmp_path):
    """Opt in with CUTEAFD_GROUP_TEST_B{195,200}_{ALL,V4}, independent of cutover pins."""
    rebuilt, reads, recipes_changed, packages = _check_pair_reuse(
        tmp_path, _retained_waves(NANO_PAIR), generic_groups=41, packages=49,
        inventory="81fb7c97d2fda0fc91299118dc72a61695eba1adf5d6b65c5db93997312cbd03",
        toolchain="203c1aaab3c4013cff29cf4d3ae94f7e")
    assert rebuilt == reads == packages
    assert recipes_changed == {"all/fp8/fp8-nemochonk_nano"}


def test_retained_pair_reuse(tmp_path):
    def projected_waves():
        # B110 retained B109's V4 store. Both use the same reviewed projected jobs.
        for prefix, reference in (("", BASELINE), (f"B{CANDIDATE['batch']}_", CANDIDATE)):
            paths = [os.getenv("CUTEAFD_GROUP_TEST_" + prefix + k) for k in ("ALL", "V4")]
            if not all(paths):
                pytest.skip("requires both verified archive pairs")
            archives = {k: (Path(p), _archive(Path(p), reference[k]))
                        for k, p in zip(("all", "v4"), paths, strict=True)}
            yield reference, archives, JOBS

    rebuilt, reads, recipes_changed, _ = _check_pair_reuse(
        tmp_path, projected_waves(), generic_groups=GENERIC_GROUPS, packages=PACKAGES,
        inventory="5a98ecce4547fb220fa2654ed5742f503d619c807978b5c751a4c4f72b00560c",
        toolchain=ARCHIVES["toolchain_xxh128"])
    assert len(rebuilt) == ARCHIVES["rebuilds"]
    assert len(reads) == ARCHIVES["changed_reads"]
    assert not recipes_changed


def _check_pair_reuse(tmp_path, waves, *, generic_groups, packages, inventory, toolchain):
    replica = tmp_path / "replica" / "placement-offline"
    replica.parent.mkdir()
    tmp_path = tmp_path / "placement-offline"
    tmp_path.mkdir()
    expected = generic_groups + packages
    receipts = {}
    previous = {}
    for reference, archives, jobs in waves:
        layout = {"packages": []}
        workers = _archive_workers(archives, layout, reference, jobs)
        assert len(workers) == expected and len(layout["packages"]) == packages
        assert hashlib.sha256(identity.canonical(sorted(j.name for j in workers))).hexdigest() == inventory
        assert {job.toolchain_xxh128 for job in workers} == {toolchain}
        assert sum(len(raw) for _, raw, _ in workers.values()) == reference["labels"]
        generic = [job for job in workers if "/programs/" in job.name]
        assert len(generic) == generic_groups
        assert sum(len(workers[job][1]) for job in generic) == reference["generic_labels"]
        report = store.plan_reuse(tmp_path, workers, receipts)
        assert identity.canonical(report) == identity.canonical(store.plan_reuse(tmp_path, workers, receipts))
        calls = []

        def worker(job):
            calls.append(job.identity())
            return workers[job]

        groups = [store.produce(tmp_path, job, worker) for job in workers]
        assert calls == [row["job_xxh128"] for row in report["decisions"] if row["action"] == "build"]
        assert len(calls) + len(report["reusable"]) == expected
        receipts = {g.job.identity(): g.receipt_xxh128 for g in groups}
        selection = store.Selection(LOCK["revision"], LOCK["source_tree_sha256"], layout,
                                    identity.key("selection", {k: m["selection_sources_sha256"]
                                                               for k, (_, m) in archives.items()}))
        if not previous:
            # The cutover baseline has its own CLI parity test and emits its reader pins there.
            if reference is not BASELINE:
                snapshot = store.publish(tmp_path, selection, groups)
                verified = store.read(tmp_path, selection, groups, snapshot.receipt_xxh128)
                _check_reader_snapshot(reference, archives, selection, groups, verified)
            assert len(calls) == expected
            previous = {job.name: job for job in workers}
            del archives, workers
            continue
        print("Retained pair measured reuse", report["counts"])
        rebuilt = {row["name"] for row in report["decisions"] if row["action"] == "build"}
        changed_reads = {j.name for j in workers if previous[j.name].reads_xxh128 != j.reads_xxh128}
        changed_recipes = {j.name for j in workers if previous[j.name].recipe_xxh128 != j.recipe_xxh128}
        for job in workers:
            if job.identity() in report["reusable"]:
                store.produce(tmp_path, job, workers.__getitem__, verify=True)
        assert store.plan_reuse(tmp_path, workers, receipts)["reusable"] == receipts
        # Resume the second batch with one missing package and all other groups sealed.
        missing = groups[-1].job
        (tmp_path / "placement-groups" / missing.owner / missing.identity()).rename(tmp_path / "held")
        partial = store.plan_reuse(tmp_path, workers, receipts)
        assert partial["counts"] == dict(reuse=expected - 1, build=1, blocked=0, verify=0)
        calls.clear()
        resumed = [store.produce(tmp_path, job, worker) for job in workers]
        assert calls == [missing.identity()] and resumed == groups
        snapshot = store.publish(tmp_path, selection, resumed)
        verified = store.read(tmp_path, selection, groups, snapshot.receipt_xxh128)
        copy, report = store.replicate(tmp_path, replica, selection, groups, verified.receipt_xxh128)
        assert report == dict(groups_copied=expected, set_copied=True)
        assert copy.files == verified.files and copy.receipt_xxh128 == verified.receipt_xxh128
        _check_reader_snapshot(reference, archives, selection, groups, copy)
    return rebuilt, changed_reads, changed_recipes, set(layout["packages"])


def test_baseline_both_views_without_workers(tmp_path, monkeypatch):
    paths = [os.getenv("CUTEAFD_GROUP_TEST_" + kind) for kind in ("ALL", "V4")]
    if not all(paths):
        pytest.skip("requires the verified baseline pair")
    a, v = map(Path, paths)
    # When supplied by the independent CPU discovery pass, compute every generic
    # recipe before opening any historical compiler outputs.
    before = {}
    if source := os.getenv("CUTEAFD_GROUP_TEST_CATALOG"):
        offline = _module("offline", "scripts/build/placement-offline.py")
        catalogs, layouts, requests, native = {}, {}, [], {}
        for scope in ("all", *catalog.CONTEXTS):
            path = Path(source)
            if scope != "all":
                path = path.with_name(f"{path.stem}-{scope}.json")
            inputs = identity.parse(path.read_bytes())
            dense = None
            if scope == "all":
                rows = [{"name": p["name"], "labels": p["labels"]} for p in inputs["programs"]]
                original = normalizer.payload({"manifest": {**inputs, "programs": []}, "programs": rows})
                assert hashlib.sha256(original).hexdigest() == "d119fcca3f7262da5049c3721ce9779c24ec4f4efb56afd12580d64b3a3fafc4"
                dense = _archive_dense(inputs, BASELINE)
            native[scope] = inputs
            catalogs[scope] = offline.catalog_digest(inputs)
            layouts[scope], parts = normalizer.split(scope, inputs, LOCK["revision"], LOCK["source_tree_sha256"], dense)
            for name, part in parts.items():
                recipe = normalizer.recipe(identity.parse(part), *_command(scope))
                labels = [label + ".o" for entry in recipe["projection"]["programs"] for label in entry["labels"]]
                before[name] = (recipe, labels)
                requests.append(dict(request=dict(name=name, recipe=recipe)))
        offline.check_catalogs(layouts, requests, catalogs)
        runs = layouts["all"]["runs"]
        runs[0], runs[1] = runs[1], runs[0]
        with pytest.raises(ValueError, match="catalog order|invalid program run"):
            offline.check_catalogs(layouts, requests, catalogs)
        assert len(before) == GENERIC_GROUPS
        assert sum(len(labels) for _, labels in before.values()) == BASELINE["generic_labels"]
        from scripts.lib.placement_groups import declarations, recipes, sources
        files = {name: sources.File("100644", (ROOT / name).read_bytes()) for name in (recipes.JOBS, sources.LOCK)}
        derived, rows = declarations.requests({"engine": sources.Tree(files)}, native,
                                              _archive_dense(native["all"], BASELINE))
        assert len(rows) == GROUPS and sum("labels" not in row for row in rows) == PACKAGES
        print(f"Baseline pre-dispatch generic={len(before)} labels={BASELINE['generic_labels']} packages={PACKAGES}")
    archives = {
        "all": (a, _archive(a, BASELINE["all"])),
        "v4": (v, _archive(v, BASELINE["v4"])),
    }
    tmp_path = tmp_path / "placement-offline"
    tmp_path.mkdir()
    layout, groups, labels = {"packages": []}, [], 0
    for name, owner, context, raw, data in _measurements(archives, layout, BASELINE):
        if "/programs/" not in name:
            _check_archived_inventory_mutations(name, context, raw, data)
        if source and "/programs/" in name:
            recipe, inventory = before.pop(name)
            # Historical replay uses the measured source results in lieu of running discovery.
            reads = {p: d for r in raw.values() for p, d in r["source_reads_sha256"].items()}
            request = store.Job.request(owner, name, recipe, ["archive-measured-reads", *sorted(reads)], reads,
                                        context["toolchain"], context["build_kind"], inventory)
        else:
            request = _evidence_request(name, owner, context, raw, data)
        groups.append(store.produce(tmp_path, request, lambda _: (context, raw, data)))
        labels += len(raw)
    assert not before
    if source:
        assert derived == layout
        for row, group in zip(rows, groups, strict=True):
            assert row["name"] == group.job.name and row["owner"] == group.job.owner
            assert identity.key("recipe", row["recipe"]) == group.job.recipe_xxh128
            if "labels" in row:
                assert records.labels_xxh128(row["labels"]) == group.job.labels_xxh128
            else:
                assert identity.key("package-labels", group.job.recipe_xxh128) == group.job.labels_xxh128
    assert labels == BASELINE["labels"]
    expected_owners = set(catalog.FAMILIES)
    if "fp8/fp8-nemochonk_nano" not in {j[0] for j in JOBS["all"][1:]}:
        expected_owners.remove("nemochonk")
    package_owners = {catalog.package_owner(job) for job in JOBS["all"][1:]}
    for owner in ("ling3", "ling33", "ergo", "glm54"):
        if owner not in package_owners and set(catalog.FAMILIES[owner]).isdisjoint(PROGRAM_GEOMETRIES):
            expected_owners.remove(owner)
    assert {g.job.owner for g in groups} == expected_owners
    selection = store.Selection(LOCK["revision"], LOCK["source_tree_sha256"], layout,
                                identity.key("selection", {k: m["selection_sources_sha256"]
                                                           for k, (_, m) in archives.items()}))
    start = time.monotonic()
    args = _offline_command(tmp_path, selection, groups)
    report = _offline("assemble", args)
    snapshot = store.read(tmp_path, selection, groups, report["receipt_xxh128"])
    assert report["receipt_bytes"] == snapshot.receipt_bytes
    assert report["groups"] == GROUPS and report["views"] == BASELINE["views"] and report["recorded"]
    assert not report["receipt_warning"]
    assert _offline("verify", args, "--receipt-xxh128", snapshot.receipt_xxh128) == dict(report, action="verify")
    elapsed = time.monotonic() - start
    destination = tmp_path.parent / "replica"
    destination.mkdir()
    copied = _offline("replicate", args, "--receipt-xxh128", snapshot.receipt_xxh128, "--destination", destination)
    assert copied == dict(report, action="replicate", groups_copied=GROUPS, set_copied=True)
    replica = store.read(destination / "placement-offline", selection, groups, snapshot.receipt_xxh128)
    assert replica.files == snapshot.files
    assert (replica.directory / "all/lib/fp8/fp8-glm/tp1").is_dir()
    assert (replica.directory / "v4/flash-1-131072/PROGRAMS.json").samefile(
        replica.directory / "v4/pro-2-131072/PROGRAMS.json")
    _check_reader_snapshot(BASELINE, archives, selection, groups, replica)
    assert snapshot.receipt_bytes <= 3.5 * 1024**2
    assert (snapshot.directory / "all/lib/fp8/fp8-glm/tp1").is_dir()
    assert (snapshot.directory / "v4/flash-1-131072/PROGRAMS.json").samefile(
        snapshot.directory / "v4/pro-2-131072/PROGRAMS.json")
    assert not list(tmp_path.rglob("*.o")) and not list(tmp_path.rglob("*.h"))
    start = time.monotonic()
    assert store.read(tmp_path, selection, groups, snapshot.receipt_xxh128).files == snapshot.files
    lookup = time.monotonic() - start
    fragments = sum(p.stat().st_size for p in (tmp_path / "placement-groups").glob("*/*/fragments/**/*.json"))
    print(f"Baseline labels={labels} groups={len(groups)} views={len(snapshot.files)} receipts={snapshot.receipt_bytes} "
          f"payload={sum(map(len, snapshot.files.values()))} fragments={fragments} "
          f"cli_roundtrip={elapsed:.3f}s lookup={lookup:.3f}s")
    def forbidden(*_):
        pytest.fail("unexpected worker or assembly on an exact hit")
    assert [store.produce(tmp_path, g.job, forbidden) for g in groups] == groups
    monkeypatch.setattr(assembly, "assemble", forbidden)
    assert store.publish(tmp_path, selection, groups).files == snapshot.files


def test_xxh3_contract_and_json_domains():
    assert identity.xxh128(b"abc") == "06b05ab6733a618578af5f94892f3950"
    data = bytes(range(256)) * 81
    assert identity.stream_xxh128([b"", data[:81], data[81:]]) == identity.xxh128(data)
    value = {"é": "敬", "a": [1, None, False]}
    assert identity.key("probe", value) == "119315c05b48f450033a5fd91d5366ab"
    assert identity.key("probe", value) == identity.key("probe", dict(reversed(list(value.items()))))
    assert identity.key("probe", value) != identity.key("job", value)
    assert identity.key("job", False) != identity.key("job", 0)
    for illegal in (64.0, float("nan"), (1, 2), {1: True}, 2**64):
        with pytest.raises(ValueError):
            identity.key("job", illegal)
    for illegal in (b'{"a":{"x":2,"x":3}}', b'{"x":NaN}'):
        with pytest.raises(ValueError):
            identity.parse(illegal)
    for illegal in ("", ".", "../escape", "/absolute", "nested/./path", "a//b", "a\\b", "a\0b"):
        with pytest.raises(ValueError):
            identity.relative(illegal)


@pytest.fixture
def pair(generic_job, tmp_path):
    """Use the same paired ELF and Recorder.finish fixture as the Stage 0 publisher."""
    publisher, job, context, lock = generic_job
    stage = tmp_path / "stage"
    path = stage / "programs/dsv4_programs.json"
    manifest = identity.parse(path.read_bytes())
    manifest["programs"][0]["family"] = "dsv4f"
    manifest.update(families={"dsv4f": {}}, family_capacities={}, capacities={})
    path.write_bytes(normalizer.payload(manifest))
    raw = {k.removeprefix("programs/"): v for k, v in publisher.publication_records(stage, [job]).items()}
    for record in raw.values():
        record.update(ir_kind="original_mlir", source_reads_sha256=context["source_reads_sha256"])
    layout, workers = {"packages": []}, {}
    for scope in ("all", *catalog.CONTEXTS):
        manifest["capacities"] = {"max_context": 1048576 if scope == "all" else int(scope)}
        layout[scope], parts = normalizer.split(scope, manifest, lock["revision"], lock["source_tree_sha256"])
        (name, data), = parts.items()
        exporter, args = _command(scope)
        worker = dict(context, exporter=exporter, args=list(args))
        parts = {"catalog.json": data}
        workers[_evidence_request(name, "v4", worker, raw, parts)] = (worker, raw, parts)
    selection = store.Selection(lock["revision"], lock["source_tree_sha256"], layout, identity.key("selection", []))
    return selection, workers


def _produce(root, workers):
    return [store.produce(root, request, workers.__getitem__) for request in workers]


def test_reuse_classifies_only_pinned_current_hits(tmp_path, pair):
    _, workers = pair
    assert store.plan_reuse(tmp_path, workers, {})["counts"]["build"] == len(workers)
    assert not (tmp_path / "placement-groups").exists()
    groups = _produce(tmp_path, workers)
    pins = {g.job.identity(): g.receipt_xxh128 for g in groups}
    assert store.plan_reuse(tmp_path, workers, pins)["reusable"] == pins
    for receipts, verify, reason in [({}, False, "unpinned"), (pins, True, "verify-skips")]:
        report = store.plan_reuse(tmp_path, workers, receipts, verify_skips=verify)
        assert not report["reusable"] and report["counts"]["verify"] == len(workers)
        assert {r["reason"] for r in report["decisions"]} == {reason}
    first, second, other = workers
    changed = replace(first, closure_xxh128="1" * 32)
    (tmp_path / "placement-groups" / second.owner / second.identity()).rename(tmp_path / "away")
    report = store.plan_reuse(tmp_path, [changed, second, other], pins)
    assert [row["reason"] for row in report["decisions"]] == ["new-key", "missing", "verified"]
    assert report["reusable"] == {other.identity(): pins[other.identity()]}
    assert report["pinned_missing"] == 1
    assert store.plan_reuse(tmp_path / "wrong-stage", workers, pins)["pinned_missing"] == len(workers)
    with pytest.raises(ValueError):
        store.plan_reuse(tmp_path, workers, {**pins, "bogus": "0" * 32})


@pytest.mark.parametrize("damage", ["receipt", "marker", "records", "link"])
def test_reuse_isolates_corruption(tmp_path, pair, damage):
    _, workers = pair
    groups = _produce(tmp_path, workers)
    pins = {g.job.identity(): g.receipt_xxh128 for g in groups}
    job = groups[0].job
    directory = tmp_path / "placement-groups" / job.owner / job.identity()
    if damage == "receipt":
        pins[job.identity()] = "0" * 32
    elif damage == "marker":
        (directory / "GROUP.json").unlink()
    elif damage == "records":
        (directory / "RECORDS.json").write_bytes(b"{}")
    else:
        directory.rename(tmp_path / "away")
        directory.symlink_to(tmp_path / "away")
    report = store.plan_reuse(tmp_path, workers, pins)
    assert report == store.plan_reuse(tmp_path, workers, pins)
    assert report["counts"] == dict(build=0, reuse=2, verify=0, blocked=1)
    assert report["decisions"][0]["action"] == "blocked"
    assert report["reusable"] == {g.job.identity(): g.receipt_xxh128 for g in groups[1:]}


def test_group_hits_selection_change_and_verified_rebuild(tmp_path, pair, monkeypatch):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    first = store.publish(tmp_path, selection, groups)
    assert store.publish(tmp_path, selection, groups, verify=True) == first
    other = replace(selection, selection_xxh128=identity.key("selection", ["new"]))
    second = store.publish(tmp_path, other, groups)
    assert first.directory != second.directory and second.files == first.files
    assert store.read(tmp_path, selection, groups, first.receipt_xxh128) == first
    with pytest.raises(ValueError, match="modified SET"):
        store.read(tmp_path, other, groups, first.receipt_xxh128)
    with pytest.raises(ValueError, match="duplicate group"):
        store.publish(tmp_path, other, [*groups, groups[0]])
    with pytest.raises(ValueError, match="group inventories differ"):
        store.publish(tmp_path, selection, groups[:-1])
    changed = replace(groups[0].job, closure_xxh128=identity.key("queries", ["changed"]))
    calls = []
    def worker(request):
        calls.append(request)
        return workers[groups[0].job]
    for request in (changed, *workers):
        store.produce(tmp_path, request, worker)
    assert calls == [changed]
    monkeypatch.setattr(store, "BUDGET", 1)
    with pytest.warns(RuntimeWarning, match="80%"):
        assert store.read(tmp_path, selection, groups, first.receipt_xxh128) == first
    with pytest.raises(ValueError, match="5 MiB"):
        store.publish(tmp_path, replace(selection, selection_xxh128=identity.key("selection", ["large"])), groups)
    assert len(list(first.directory.parent.glob("*/SET.json"))) == 2


def test_concurrent_builders_verify_winner_and_refuse_divergence(tmp_path, pair):
    _, workers = pair
    request = next(iter(workers))
    calls = []
    def build(job):
        calls.append(job)
        return workers[job]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: store.produce(tmp_path, request, build), range(4)))
    assert calls == [request] and len(set(results)) == 1
    assert store.produce(tmp_path, request, build, verify=True) == results[0]
    _, raw, _ = workers[request]
    next(iter(raw.values()))["ir_sha256"] = hashlib.sha256(b"other").hexdigest()
    with pytest.raises(ValueError, match="modified GROUP"):
        store.produce(tmp_path, request, build, verify=True)
    assert store.produce(tmp_path, request, build) == results[0]
    assert calls == [request] * 3


@pytest.mark.parametrize("fault", [
    "recipe", "pin", "tree", "short-pin", "record-pin", "toolchain", "build-kind", "cuda", "wrong-sm", "missing-sm", "resources", "card", "inventory", "path", "source", "scratch", "changed-read",
])
def test_group_refuses_incomplete_worker_before_seal(tmp_path, pair, fault):
    _, workers = pair
    request = next(iter(workers))
    context, raw, parts = workers[request]
    record = next(iter(raw.values()))
    if fault == "recipe":
        document = identity.parse(parts["catalog.json"])
        document["family_capacities"]["dsv4f"] = {"max_context": 1}
        parts["catalog.json"] = normalizer.payload(document)
    elif fault in ("pin", "tree", "short-pin"):
        document = identity.parse(parts["catalog.json"])
        value = context["source_tree_sha256" if fault == "tree" else "sparkinfer_revision"]
        document["families"]["dsv4f"]["unexpected"] = value[:12] if fault == "short-pin" else value
        parts["catalog.json"] = normalizer.payload(document)
        request = _evidence_request(request.name, request.owner, context, raw, parts)
        workers[request] = (context, raw, parts)
    elif fault == "record-pin":
        kernels = record["resources"][0]["kernels"]
        leaked = "kernel_" + context["sparkinfer_revision"][:12]
        for rec in raw.values():
            rec["resources"][0]["kernels"] = {leaked: kernels["kernel"]}
    elif fault == "toolchain":
        context["toolchain"] = {"compiler": "other"}
    elif fault == "build-kind":
        context["build_kind"] = "release"
    elif fault == "cuda":
        context["cuda_initialized"] = True
    elif fault == "wrong-sm":
        record["sm170_object_sha256"] = hashlib.sha256(b"other").hexdigest()
    elif fault == "missing-sm":
        del record["sm170_object_sha256"]
    elif fault == "resources":
        record["resources"][0]["kernels"]["kernel"]["registers"] = True
    elif fault == "source":
        record["source_reads_sha256"].clear()
    elif fault == "changed-read":
        record["source_reads_sha256"][next(iter(record["source_reads_sha256"]))] = hashlib.sha256(b"changed").hexdigest()
    elif fault == "scratch":
        record["scratch_bytes_at_capacity"]["64"]["workspace"] = 170.0
    elif fault == "inventory":
        raw.popitem()
    elif fault == "path":
        parts["../extra"] = b""
    else:
        data = identity.parse(parts["catalog.json"])
        data["programs"][0]["card_plans"].reverse()
        parts["catalog.json"] = normalizer.payload(data)
    with pytest.raises(ValueError):
        store.produce(tmp_path, request, workers.__getitem__)
    assert not list(tmp_path.rglob("GROUP.json"))


@pytest.mark.parametrize("fault", ["file", "extra", "directory", "link", "records", "group", "set", "missing"])
def test_group_reader_refuses_content_drift(tmp_path, pair, fault):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    snapshot = store.publish(tmp_path, selection, groups)
    path = snapshot.directory / "all/share/PROGRAMS.json"
    job = groups[0].job
    directory = tmp_path / "placement-groups" / job.owner / job.identity()
    if fault == "file":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "extra":
        (path.parent / "unexpected.json").touch()
    elif fault == "directory":
        (path.parent / "extra").mkdir()
    elif fault == "link":
        target = tmp_path / "linked"
        path.rename(target)
        path.symlink_to(target)
    elif fault == "missing":
        path.unlink()
    elif fault == "records":
        (directory / "RECORDS.json").write_bytes(b"{}")
    else:
        marker = directory / "GROUP.json" if fault == "group" else snapshot.directory / "SET.json"
        metadata = identity.parse(marker.read_bytes())
        metadata["required_features"] = ["unknown"]
        marker.write_bytes(identity.canonical(metadata))
    with pytest.raises(ValueError):
        store.read(tmp_path, selection, groups, snapshot.receipt_xxh128)


def test_route_provenance_changes_only_at_assembly(pair):
    selection, _ = pair
    pin, tree = selection.revision, selection.source_tree_sha256
    route = "rtx-tp1/m1/routes/v41_exl3_routes.json"
    manifest = "rtx-tp1/m1/v41_exl3.json"
    measured = normalizer.payload({"sparkinfer_revision": pin, "capacity": 1})
    link = {"manifest": "routes/v41_exl3_routes.json", "sha256": hashlib.sha256(measured).hexdigest()}
    files = {route: measured, manifest: normalizer.payload({"sparkinfer_revision": pin, "route_preparation": link})}
    normalized = normalizer.package_fragments(files, pin, tree)
    assert all(pin.encode() not in data for data in normalized.values())
    assert assembly._restore_package(normalized, selection) == {manifest: files[manifest]}
    new = replace(selection, revision="a" * 40)
    staged = identity.parse(assembly._restore_package(normalized, new)[manifest])
    expected = normalizer.payload({"sparkinfer_revision": new.revision, "capacity": 1})
    assert staged["sparkinfer_revision"] == new.revision
    assert staged["route_preparation"]["sha256"] == hashlib.sha256(expected).hexdigest()
    assert assembly._restore_package(normalized, selection) == {manifest: files[manifest]}
    with pytest.raises(ValueError, match="route digest differs"):
        normalizer.package_fragments({**files, route: measured + b" "}, pin, tree)
    with pytest.raises(ValueError, match="outside declared slot"):
        normalizer.package_fragments({"manifest.json": normalizer.payload({"leaked": pin})}, pin, tree)


def test_release_rebuilds_existing_group(tmp_path, pair):
    _, workers = pair
    request = next(iter(workers))
    context, raw, fragments = workers[request]
    release = replace(request, build_kind="release")
    calls = []
    def worker(job):
        calls.append(job)
        return {**context, "build_kind": "release"}, raw, fragments
    first = store.produce(tmp_path, release, worker)
    report = store.plan_reuse(tmp_path, [release], {release.identity(): first.receipt_xxh128})
    assert not report["reusable"] and report["counts"]["verify"] == 1
    assert report["decisions"][0]["reason"] == "release"
    assert store.produce(tmp_path, release, worker) == first
    assert calls == [release, release]


@pytest.mark.parametrize("fault", ["missing-manifest", "extra-manifest", "recipe", "fp8", "v41", "route",
                                    "missing-object", "duplicate-object", "wrong-digest", "wrong-label"])
def test_package_refuses_wrong_inventory_before_sealing(tmp_path, pair, fault):
    _, workers = pair
    context, raw, _ = next(iter(workers.values()))
    prefix = {"fp8": "fp8/", "v41": "v41-"}.get(fault, "exl3/")
    name, exporter, args = next(job for job in JOBS["all"] if job[0].startswith(prefix))
    context = dict(context, exporter=exporter, args=args)
    records_by_path = {f"rtx-tp1/m{i}/kernel.o": record for i, record in enumerate(raw.values(), 1)}
    parts = _package_output(workers, (name, exporter, args), 2, context["toolchain"])[2]
    request = _evidence_request("all/" + name, catalog.package_owner((name, exporter, args)),
                                context, records_by_path, parts)
    if fault == "missing-manifest":
        parts.pop("rtx-tp1/m2/v41_exl3.json")
    elif fault == "extra-manifest":
        parts["rtx-tp1/m3/v41_exl3.json"] = normalizer.payload({})
    elif fault == "recipe":
        context["args"] = [*args, "--different"]
    elif fault == "route":
        parts["rtx-tp1/m1/routes/v41_exl3_routes.json"] = normalizer.payload({})
    elif fault in ("missing-object", "duplicate-object", "wrong-digest", "wrong-label"):
        path = "rtx-tp1/m1/v41_exl3.json"
        doc = identity.parse(parts[path])
        obj = doc["objects"][0]
        if fault == "missing-object":
            doc["objects"].clear()
        elif fault == "duplicate-object":
            doc["objects"].append(obj)
        elif fault == "wrong-digest":
            obj["object_sha256"] = hashlib.sha256(parts[path]).hexdigest()
        else:
            obj["label"] = "other"
        parts[path] = normalizer.payload(doc)
    with pytest.raises(ValueError, match="inventory|recipe|EXL3 object"):
        store.produce(tmp_path, request, lambda _: (context, records_by_path, parts))
    assert not list(tmp_path.rglob("GROUP.json"))


def _checkout(checkout):
    shutil.copytree(ROOT / store.MODULES, checkout / store.MODULES)
    for name in assembly.ASSEMBLY_HELPERS:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, checkout / name)


@pytest.mark.parametrize("source", [*assembly.ASSEMBLY_HELPERS, store.MODULES / "assembly.py", store.MODULES / "catalog.py"])
def test_implementation_keys_cover_serializer_and_assembler(tmp_path, pair, monkeypatch, source):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    request = groups[0].job
    header = store._set_header(selection, groups)
    checkout = tmp_path / "checkout"
    _checkout(checkout)
    ids = [g.job.identity() for g in groups]
    assert store._set_header(selection, groups, checkout) == header
    with (checkout / source).open("ab") as f:
        f.write(b'\nFAMILIES["future"] = ("future",)\n' if Path(source).name == "catalog.py" else b"\n")
    with pytest.raises(ValueError, match="implementation differs"):
        store.publish(tmp_path, selection, groups, checkout=checkout)
    monkeypatch.setattr(store, "CHECKOUT", checkout)
    assert store._set_header(selection, groups, checkout)["set_xxh128"] != header["set_xxh128"]
    assert ids == [g.job.identity() for g in groups]
    with (checkout / store.MODULES / "records.py").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="normalizer"):
        store.produce(tmp_path, request, workers.__getitem__)


def test_short_wait_does_not_steal_builder_lock(tmp_path, pair, monkeypatch):
    _, workers = pair
    job = next(iter(workers))
    directory = tmp_path / "placement-groups" / job.owner
    directory.mkdir(parents=True)
    monkeypatch.setattr(store, "LOCK_TIMEOUT", 0)
    with (directory / f".{job.identity()}.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="placement key"):
            store.produce(tmp_path, job, workers.__getitem__)
        assert not list(directory.glob("*/GROUP.json"))
    assert store.produce(tmp_path, job, workers.__getitem__).job == job


def test_compact_record_hashes_roundtrip(pair):
    _, workers = pair
    _, raw, _ = next(iter(workers.values()))
    packed = records.pack(raw)
    wire = records.envelope(packed)
    index = records.unpack(wire)
    assert identity.canonical(index) == packed
    assert index["schema"] == 3
    assert records.source_results(index) == next(iter(raw.values()))["source_reads_sha256"]
    assert list(records.labels(index)) == list(raw)
    for label, (_, _, _, ir, abi, obj, images, *_) in zip(records.labels(index), index["rows"], strict=True):
        record = raw[label]
        assert records._decode(index["ir"][ir]) == record["ir_sha256"]
        assert records._decode(abi) == record["abi_sha256"]
        assert records._decode(obj) == record["object_sha256"]
        assert [records._decode(index["images"][i][0]) for i in images] == record["cubin_sha256"]
    with pytest.raises(ValueError):
        records._decode("A" * 42 + "B")


def test_record_envelope_is_canonical_bounded_and_single_stream(monkeypatch):
    from base64 import urlsafe_b64encode
    import zlib

    def wire(data):
        return identity.canonical(dict(schema=4, zlib=urlsafe_b64encode(data).decode().rstrip("=")))

    stream = zlib.compress(b"{}")
    valid = wire(stream)
    assert records.unpack(valid) == {}
    for invalid in (valid + b" ", wire(stream[:-1]), wire(stream * 2), wire(stream + b"x"),
                    wire(b""), wire(zlib.compress(b"{ }")), wire(zlib.compress(b'{"a":1,"a":1}')),
                    identity.canonical(dict(schema=4, zlib="=")),
                    identity.canonical(dict(schema=4, zlib="A", extra=1))):
        with pytest.raises(ValueError):
            records.unpack(invalid)
    monkeypatch.setattr(records, "MAX_INDEX_BYTES", 2)
    assert records.unpack(valid) == {}
    with pytest.raises(ValueError, match="oversized"):
        records.unpack(wire(zlib.compress(b"[0]")))
    with pytest.raises(ValueError, match="oversized"):
        records.envelope(b"[0]")


def test_label_prefixes_preserve_order_and_reject_noncanonical_encodings():
    labels = ["é/乙.o", "é/甲.o", "a/file.o", "a/f.o"]
    rows = [[prefix] for prefix in records._prefixes(labels)]
    assert rows[1] == [[2, "甲.o"]]
    assert list(records.labels({"rows": rows})) == labels
    for invalid in ([True, "b"], [6, "b"], [0, labels[1]], [2, "../b"], [2, 1]):
        with pytest.raises(ValueError):
            list(records.labels({"rows": [rows[0], [invalid]]}))


def test_cleanup_failure_preserves_hash_stream_error(monkeypatch):
    free = identity._free

    def failed(state):
        free(state)
        return 1

    monkeypatch.setattr(identity, "_free", failed)
    with pytest.raises(RuntimeError, match="freeState"):
        identity.stream_xxh128([b"abc"])
    monkeypatch.setattr(identity, "_reset", lambda _: 1)
    with pytest.raises(RuntimeError, match="reset"):
        identity.stream_xxh128([b"abc"])


def test_every_program_a_dense_policy_names_is_in_the_catalog():
    policy = dict(native_program="core", native_input="input", output_program="output")
    dense = dict(architectures=["v41"], row_policies=[policy], v41_programs=["v41_decode", "v41_prefill"])
    names = ["core", "input", "output", "v41_decode", "v41_prefill"]

    def split(names, dense=dense, header=dense):
        manifest = dict(schema=1, capability=[12, 0], sparkinfer_revision=LOCK["revision"], capacities={},
                        families={"dense_trellis_k6": header}, family_capacities={},
                        programs=[dict(name=f"dense_trellis_k6_{name}", family="dense_trellis_k6", op="trellis_linear",
                                       labels=[f"dense_trellis_k6_{name}"]) for name in names])
        return normalizer.split("all", manifest, LOCK["revision"], LOCK["source_tree_sha256"], dense)

    split(names)
    for name in names:
        own = name.startswith("v41_")
        with pytest.raises(ValueError, match="V4.1's dense programs differ" if own else f"missing dense program {name}"):
            split([other for other in names if other != name])
    with pytest.raises(ValueError, match="V4.1's dense programs differ"):
        split([*names, "v41_unstated"])
    # A package that states programs its recipe doesn't: an export of another pin.
    with pytest.raises(ValueError, match="V4.1's dense programs differ"):
        split(names, {key: value for key, value in dense.items() if key != "v41_programs"})

    ergo = dict(architectures=["ergo"], row_policies=[], static_row_policies=[policy])
    split(names[:3], ergo, ergo)
    with pytest.raises(ValueError, match="missing dense program core"):
        split(names[1:3], ergo, ergo)
    with pytest.raises(ValueError, match="Ergo static policies differ"):
        split(names[:3], dict(architectures=["ergo"], row_policies=[]), ergo)

    # INT8 decode: the programs of a matrix, and those of a stack.
    int8 = dict(architectures=["hy4f"], row_policies=[dict(policy, a8_decode_input="int8_in", a8_decode_program="int8_core")],
                a8_decode_stacks=[dict(stack="pair", input_program="stack_in", core_program="stack_core", output_program="stack_out")])
    int8_names = [*names[:3], "int8_in", "int8_core", "stack_in", "stack_core", "stack_out"]
    split(int8_names, int8, int8)
    for name in int8_names[3:]:
        with pytest.raises(ValueError, match=f"missing dense program {name}"):
            split([other for other in int8_names if other != name], int8, int8)
    for key in ("row_policies", "a8_decode_stacks"):
        with pytest.raises((KeyError, ValueError)):
            split(int8_names, int8, dict(int8, **{key: []}))

    # Non-V4.1 fused MUL1 dense decode programs (`mul1_programs`) obey the exact same bijection.
    dense_mul1 = dict(
        architectures=["glmf"],
        row_policies=[policy],
        mul1_programs=["mul1_decode_k6_s1_i4096_o154880_f32", "mul1_decode_k8_s1_i4096_o154880_f32"],
    )
    mul1_names = ["core", "input", "output", *dense_mul1["mul1_programs"]]
    split(mul1_names, dense_mul1, dense_mul1)
    with pytest.raises(ValueError, match="MUL1 fused dense programs differ"):
        split(mul1_names[:-1], dense_mul1, dense_mul1)
    with pytest.raises(ValueError, match="MUL1 fused dense programs differ"):
        split([*mul1_names, "mul1_unstated"], dense_mul1, dense_mul1)
    with pytest.raises(ValueError, match="MUL1 fused dense programs differ"):
        split(mul1_names, {key: value for key, value in dense_mul1.items() if key != "mul1_programs"}, dense_mul1)


def test_request_precedes_worker_outputs(tmp_path, request):
    # Input from the paired worklist, before instantiating even the recorder fixture.
    labels = ["paired_sm170", "paired_sm188"]
    manifest = dict(schema=1, capability=[12, 0], sparkinfer_revision=LOCK["revision"],
                    families={"dsv4f": {}}, family_capacities={}, capacities={"max_context": 1048576},
                    programs=[dict(name="paired", family="dsv4f", op="sparse_mla", labels=labels)])
    _, parts = normalizer.split("all", manifest, LOCK["revision"], LOCK["source_tree_sha256"])
    (name, data), = parts.items()
    recipe = normalizer.recipe(identity.parse(data), *_command("all"))
    assert recipe["projection"] == dict(families={"dsv4f": {}}, family_capacities={},
                                        programs=[dict(name="paired", labels=labels)])
    source = "python/tools/aot/export_b12x_dsv4_aot.py"
    reads = {source: hashlib.sha256((ROOT / source).read_bytes()).hexdigest()}
    job = store.Job.request("v4", name, recipe, ["archive-measured-reads", source], reads, {}, "development",
                            [label + ".o" for label in labels])
    before = job.identity()
    assert not (tmp_path / "stage").exists()

    def compile_worker(actual):
        assert actual.identity() == before
        return request.getfixturevalue("pair")[1][actual]

    group = store.produce(tmp_path, job, compile_worker)
    assert group.job.identity() == before
    assert store.produce(tmp_path, job, lambda _: pytest.fail("unexpected compile")) == group


def test_measured_changes_signal_same_key_divergence(tmp_path, pair):
    _, workers = pair
    job = next(iter(workers))
    store.produce(tmp_path, job, workers.__getitem__)
    context, raw, parts = workers[job]
    fragment = identity.parse(parts["catalog.json"])
    plan = fragment["programs"][0]["card_plans"][0]
    changed = hashlib.sha256(b"different compiler output").hexdigest()
    plan["object_sha256"] = changed
    record = raw[plan["label"] + ".o"]
    record["object_sha256"] = record["sm170_object_sha256"] = changed
    record["planner_metadata"]["plan"]["object_sha256"] = changed
    parts["catalog.json"] = normalizer.payload(fragment)
    assert _evidence_request(job.name, job.owner, context, raw, parts) == job
    with pytest.raises(ValueError, match="modified GROUP.json"):
        store.produce(tmp_path, job, workers.__getitem__, verify=True)


@pytest.mark.parametrize("attr", ["ZLIB_RUNTIME_VERSION", "ZLIBNG_VERSION", "COMPRESSION_LEVEL"])
def test_encoder_changes_job_but_does_not_prevent_sealed_reads(tmp_path, pair, monkeypatch, attr):
    _, workers = pair
    job = next(iter(workers))
    group = store.produce(tmp_path, job, workers.__getitem__)
    if attr == "COMPRESSION_LEVEL":
        monkeypatch.setattr(records, attr, 1)
    else:
        monkeypatch.setattr(records.zlib, attr, "different", raising=False)
    new = _evidence_request(job.name, job.owner, *workers[job])
    assert new == replace(job, encoder_xxh128=records.encoder_identity())
    assert new.identity() != job.identity()
    receipts = {job.identity(): group.receipt_xxh128}
    assert store.plan_reuse(tmp_path, [new], receipts)["counts"]["build"] == 1
    assert store._group(tmp_path, job, group.receipt_xxh128)[0] == group
    with pytest.raises(ValueError, match="encoder differs"):
        store.produce(tmp_path, job, lambda _: pytest.fail("unexpected dispatch"), verify=True)


def test_group_schema_changes_key(pair, monkeypatch):
    job = next(iter(pair[1]))
    original = job.identity()
    monkeypatch.setattr(store, "GROUP_SCHEMA", store.GROUP_SCHEMA + 1)
    assert job.identity() != original


def test_pending_identity_durable_before_views(tmp_path, monkeypatch, pair):
    selection, workers = pair
    groups = _produce(tmp_path, workers)
    target = store._set_header(selection, groups)["set_xxh128"]
    sync = store._sync
    seen = []

    def inspect(directory):
        sync(directory)
        if directory.name.startswith(".pending-") and not seen:
            assert [p.name for p in directory.rglob("*") if p.is_file()] == ["SET.json"]
            marker = identity.parse((directory / "SET.json").read_bytes())
            assert marker["revision"] == selection.revision
            seen.append(marker["set_xxh128"])

    monkeypatch.setattr(store, "_sync", inspect)
    store.publish(tmp_path, selection, groups)
    assert seen == [target]


@pytest.mark.parametrize("change", ["exporter", "capacity"])
def test_command_changes_key_and_stale_worker_cannot_seal(tmp_path, pair, change):
    _, workers = pair
    job = next(iter(workers))
    context, raw, parts = workers[job]
    if change == "exporter":
        context["exporter"] = "other.py"
    else:
        context["args"][context["args"].index("--prefill-rows") + 1] = "2048"
    fragment = identity.parse(parts["catalog.json"])
    recipe = normalizer.recipe(fragment, context["exporter"], context["args"])
    changed = replace(job, recipe_xxh128=identity.key("recipe", recipe))
    assert changed.identity() != job.identity()
    with pytest.raises(ValueError, match="worker recipe differs"):
        store.produce(tmp_path, job, lambda _: (context, raw, parts))
    assert not list(tmp_path.rglob("GROUP.json"))


def test_group_header_and_inventory_golden_bytes(tmp_path, monkeypatch):
    # Fix the source fingerprint so only the wire format affects this vector.
    monkeypatch.setattr(store, "_implementation", lambda domain, checkout: "f" * 32)
    job = store.Job("v4", "all/programs/v4", "a" * 32, "b" * 32, "c" * 32,
                    "d" * 32, "development", "e" * 32, "f" * 32, "0" * 32)
    target = tmp_path / job.identity()
    store._install(target, "GROUP.json", store._group_header(job),
                   {"fragments/catalog.json": b"abc", "RECORDS.json": b"{}"}, [])
    assert (target / "GROUP.json").read_bytes() == (
        b'{"cuda_initialized":false,"empty":[],"files":{"RECORDS.json":[2,"dc7048f8f8747f561349cde127705c16"],'
        b'"fragments/catalog.json":[3,"06b05ab6733a618578af5f94892f3950"]},"job":{"build_kind":"development",'
        b'"closure_xxh128":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",'
        b'"encoder_xxh128":"00000000000000000000000000000000","labels_xxh128":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",'
        b'"name":"all/programs/v4","normalizer_xxh128":"ffffffffffffffffffffffffffffffff","owner":"v4",'
        b'"reads_xxh128":"cccccccccccccccccccccccccccccccc","recipe_xxh128":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
        b'"toolchain_xxh128":"dddddddddddddddddddddddddddddddd"},"job_xxh128":"81d727faa0628cb0280026ad97c2b025",'
        b'"required_features":[],"schema":2,"targets":[[12,0,170],[12,0,188]]}'
    ), "bump GROUP_SCHEMA before changing the group header or inventory format"


def test_offline_commands_fail_closed(tmp_path, pair):
    selection, workers = pair
    root = tmp_path / "placement-offline"
    root.mkdir()
    groups = _produce(root, workers)
    args = _offline_command(root, selection, groups)
    _offline("assemble", [*args[:-1], "f" * 32], error="set key mismatch")
    _offline("assemble", args[1:], error="expected fields")
    assert not (root / "placement-sets").exists()
    # Even if every independent pin is supplied, archive envelopes have
    # no production declarations and must stop before touching the target.
    target = tmp_path / "seed"
    seed = subprocess.run([ROOT / "scripts/dev/placement-seed", *args[1:],
                           "--head", "0" * 40, "--destination", target, "--journal", target,
                           "--policy", target, "--policy-sha256", "0" * 64, "--attempt", "0" * 32,
                           "--receipt-xxh128", "0" * 32,
                           "--declarations-xxh128", "0" * 32, "--receipts-xxh128", "0" * 32, target],
                          capture_output=True, text=True, timeout=30)
    assert seed.returncode == 2 and "expected fields" in seed.stderr and not target.exists()
    report = _offline("assemble", args)
    assert report["set_xxh128"] == args[-1] and report["receipt_budget"] == 5 * 1024**2
    _offline("verify", args, "--receipt-xxh128", "0" * 32, error="modified SET.json")
    marker = next(root.glob("placement-groups/*/*/GROUP.json"))
    marker.write_bytes(marker.read_bytes() + b"\n")
    _offline("verify", args, "--receipt-xxh128", report["receipt_xxh128"], error="modified GROUP.json")
    _offline("assemble", args, error="modified GROUP.json")
    assert not list(root.rglob("current"))


def _check_discovery_reuse(offline, trees, declare, reuse, package_worker, monkeypatch):
    """Recompute reviewed declarations after independent edits against the same four seals."""
    from argparse import Namespace
    from scripts.lib.placement_groups import queries, sources

    inputs = identity.parse(declare.inputs.read_bytes())
    baseline = identity.parse(declare.declarations.read_bytes())
    original = {row["request"]["name"]: row["job_xxh128"] for row in baseline["groups"]}
    pins = identity.parse(reuse.receipts.read_bytes())
    all_jobs = set(original)
    package = "v4/exl3"
    cases = [
        ("python/tools/aot/package_exl3_aot.py", {package}),
        ("python/tools/aot/export_b12x_dsv4_aot.py", all_jobs),
        ("queries.py", all_jobs),
        ("recipes.py", all_jobs - {package}),
        ("scripts/build/compare-sm-exports.py", set()),
    ]
    for path, rebuilt in cases:
        stage = reuse.stage / Path(path).stem
        stage.mkdir()
        with monkeypatch.context() as edit:
            if path in ("queries.py", "recipes.py"):
                # The implementation identity is read from the running tools,
                # independently of the source snapshot being projected.
                local = stage / path
                for name in (*queries._implementation(), "recipes.py"):
                    shutil.copyfile(Path(queries.__file__).with_name(name), stage / name)
                local.write_bytes(local.read_bytes() + b"\n")
                edit.setattr(queries if path == "queries.py" else queries.recipes, "__file__", str(local))
            else:
                files = trees["engine"].files
                edit.setitem(files, path, sources.File("100644", files[path].data + b"\n"))
            for name, dependency in inputs["dependencies"].items():
                observed = queries._job_closure(trees, dependency["phases"], name, "development")
                dependency["closure_xxh128"] = identity.key("closure", observed)
            reviewed, declarations = stage / "inputs.json", stage / "declarations.json"
            reviewed.write_bytes(identity.canonical(inputs))
            generated = offline.run(Namespace(action="declare", inputs=reviewed, declarations=declarations,
                                              inputs_xxh128=identity.xxh128(reviewed.read_bytes())))
            subset = stage / "verified.json"
            candidate = Namespace(**{**vars(reuse), "declarations": declarations, "reused_receipts": subset,
                                     "declarations_xxh128": generated["declarations_xxh128"]})
            report = offline.run(candidate)
            assert report["pinned_missing"] == 0
            for row in report["decisions"]:
                changed = row["name"] in rebuilt
                assert (row["job_xxh128"] != original[row["name"]]) == changed
                expected = ("build", "new-key") if changed else ("reuse", "verified")
                assert (row["action"], row["reason"]) == expected
            mixed = identity.parse(subset.read_bytes())
            assert mixed == {original[n]: pins[original[n]] for n in all_jobs - rebuilt}
            if rebuilt != {package}:
                continue
            doc = identity.parse(declarations.read_bytes())
            row = next(r for r in doc["groups"] if r["request"]["name"] == package)
            job = queries.bind_job(trees, row["phases"], row["request"], doc["toolchain"])
            # A worker that reports the old source digest must fail before seal.
            context, raw, fragments = package_worker(job)
            old = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for record in raw.values():
                record["source_reads_sha256"][path] = old
            with pytest.raises(ValueError, match="worker source reads differ"):
                store.produce(reuse.stage / "placement-offline", job, lambda _: (context, raw, fragments))
            group = store.produce(reuse.stage / "placement-offline", job, package_worker)
            mixed[job.identity()] = group.receipt_xxh128
            receipts, plan = stage / "mixed.json", stage / "plan.json"
            receipts.write_bytes(identity.canonical(mixed))
            candidate.receipts = receipts
            candidate.receipts_xxh128 = identity.xxh128(receipts.read_bytes())
            candidate.reused_receipts = None
            assert offline.run(candidate)["reusable"] == mixed
            pins_args = dict(receipts_xxh128=candidate.receipts_xxh128, plan=plan,
                             declarations_xxh128=candidate.declarations_xxh128)
            planned = offline.run(Namespace(action="plan", declarations=declarations, receipts=receipts, **pins_args))
            args = Namespace(action="assemble", stage=reuse.stage, recorded=False,
                             set_xxh128=planned["set_xxh128"], **pins_args)
            sealed = offline.run(args)
            args.action, args.receipt_xxh128 = "verify", sealed["receipt_xxh128"]
            assert offline.run(args) == dict(sealed, action="verify")
            args.action, args.destination = "replicate", stage / "replica"
            args.destination.mkdir()
            assert offline.run(args) == dict(sealed, action="replicate", groups_copied=sealed["groups"], set_copied=True)
            args.action, args.stage = "verify", args.destination
            assert offline.run(args) == dict(sealed, action="verify")


def test_offline_discovery_and_drift(tmp_path, pair, monkeypatch, capsys):
    from argparse import Namespace
    from scripts.lib.placement_groups import queries, recipes, selection as selectors, sources
    offline = _module("offline", "scripts/build/placement-offline.py")
    selection, workers = pair
    root = tmp_path / "placement-offline"
    root.mkdir()
    jobs = {k: [row for row in JOBS[k] if row[0] in ("programs", *catalog.CONTEXTS)] for k in ("all", "v4")}
    package = next(row for row in JOBS["v4"] if row[0] == "exl3")
    jobs["v4"].append(package)
    selection.layout["packages"].append("v4/exl3")
    source = "python/tools/aot/export_b12x_dsv4_aot.py"
    files = {sources.LOCK: identity.canonical(LOCK), recipes.JOBS: identity.canonical(jobs),
             source: (ROOT / source).read_bytes()}
    exporter = "python/tools/aot/" + package[1]
    for name in (exporter, "scripts/build/compare-sm-exports.py"):
        files[name] = (ROOT / name).read_bytes()
    spec = identity.parse((ROOT / selectors.SPEC).read_bytes())
    for name in [selectors.SPEC, selectors.MATRIX, *spec["selection"]["all"]["files"]]:
        files[name] = (ROOT / name).read_bytes()
    for config in (ROOT / selectors.CONFIGS).glob("*.config"):
        files[str(config.relative_to(ROOT))] = config.read_bytes()
    trees = {"engine": sources.Tree({p: sources.File("100644", data) for p, data in files.items()}),
             "fork": sources.Tree({})}
    monkeypatch.setattr(sources, "snapshot", lambda root: trees)
    compiler = dict(build_kind="development")
    monkeypatch.setattr(offline.toolchain, "host_identity", lambda *args: identity.key("toolchain", compiler))
    rows = queries.from_reads([source])
    phases = dict(catalog=rows, sm170=rows, sm188=rows)
    inputs = tmp_path / "inputs.json"
    reviewed = tmp_path / "declarations.json"
    catalogs, dependencies = {}, {}
    for previous in workers:
        scope = previous.name.split("/")[0]
        capacities = selection.layout[scope]["capacities"]
        capacities.update(decode_rows=64, prefill_rows=4096)
        catalogs[scope] = dict(schema=1, capability=[12, 0], sparkinfer_revision=LOCK["revision"],
                               families={"dsv4f": {}}, family_capacities={}, capacities=capacities,
                               programs=[dict(name="paired", labels=["paired_sm170", "paired_sm188"],
                                              family="dsv4f", op="sparse_mla")])
        observed = queries._job_closure(trees, phases, previous.name, "development")
        dependencies[previous.name] = dict(phases=phases, closure_xxh128=identity.key("closure", observed))
    package_reads = queries.from_reads([source, exporter])
    phases = dict(catalog=package_reads, sm170=package_reads, sm188=package_reads)
    observed = queries._job_closure(trees, phases, "v4/exl3", "development")
    dependencies["v4/exl3"] = dict(phases=phases, closure_xxh128=identity.key("closure", observed))
    inputs.write_bytes(identity.canonical(dict(schema=1, toolchain=compiler, catalogs=catalogs, dense=None,
                                               dependencies=dependencies,
                                               jobs_xxh128=identity.xxh128(files[recipes.JOBS]))))
    declare = Namespace(action="declare", inputs=inputs, inputs_xxh128=identity.xxh128(inputs.read_bytes()),
                        declarations=reviewed)
    _offline("declare", ["--inputs", inputs, "--inputs-xxh128", "0" * 32, "--declarations", reviewed],
             error="reviewed input digest mismatch")
    item = trees["engine"].files[source]
    trees["engine"].files[source] = sources.File("100644", item.data + b"\n")
    with pytest.raises(ValueError, match="discovery inputs changed"):
        offline.run(declare)
    trees["engine"].files[source] = item
    assert not reviewed.exists()
    changed = identity.parse(inputs.read_bytes())
    changed["jobs_xxh128"] = "0" * 32
    with pytest.raises(ValueError, match="invocations changed"):
        offline.declarations.generate(trees, changed)
    changed = identity.parse(inputs.read_bytes())
    changed["dependencies"].popitem()
    with pytest.raises(ValueError, match="discovery inventory"):
        offline.declarations.generate(trees, changed)
    changed = identity.parse(inputs.read_bytes())
    changed["catalogs"]["all"]["programs"][0]["object_sha256"] = trees["engine"].files[source].sha256
    with pytest.raises(ValueError, match="measured outputs"):
        offline.declarations.generate(trees, changed)
    generated = offline.run(declare)
    again = Namespace(**{**vars(declare), "declarations": tmp_path / "again.json"})
    assert generated == offline.run(again)
    assert reviewed.read_bytes() == again.declarations.read_bytes()
    declarations = identity.parse(reviewed.read_bytes())
    assert declarations["layout"] == selection.layout
    assert not list(root.iterdir())
    groups = []
    *generic, package_row = declarations["groups"]
    assert package_row["request"]["name"] == "v4/exl3" and "labels" not in package_row["request"]
    for row, (previous, (context, raw, fragments)) in zip(generic, workers.items(), strict=True):
        assert "receipt_xxh128" not in row and row["request"]["name"] == previous.name
        job = queries.bind_job(trees, row["phases"], row["request"], compiler)
        assert job.identity() == row["job_xxh128"]
        context["toolchain"] = compiler
        groups.append(store.produce(root, job, lambda _: (context, raw, fragments)))
    package_job = queries.bind_job(trees, phases, package_row["request"], compiler)
    assert package_job.identity() == package_row["job_xxh128"]

    def package_worker(_):
        context, raw, fragments = _package_output(workers, package, 1, compiler)
        reads = {p: trees["engine"].files[p].sha256 for p in (source, exporter)}
        return context, {k: dict(r, source_reads_sha256=reads) for k, r in raw.items()}, fragments

    groups.append(store.produce(root, package_job, package_worker))
    plan = tmp_path / "plan.json"
    receipts = tmp_path / "receipts.json"
    planning = Namespace(action="plan", declarations=reviewed, declarations_xxh128=generated["declarations_xxh128"],
                         plan=plan, receipts=receipts, receipts_xxh128="f" * 32)
    receipts.write_bytes(b"{}")
    with pytest.raises(ValueError, match="receipt map digest mismatch"):
        offline.run(planning)
    planning.receipts_xxh128 = identity.xxh128(receipts.read_bytes())
    with pytest.raises(ValueError, match="receipt keys differ"):
        offline.run(planning)
    receipts.write_bytes(identity.canonical({g.job.identity(): g.receipt_xxh128 for g in groups}))
    planning.receipts_xxh128 = identity.xxh128(receipts.read_bytes())
    subset = tmp_path / "reused.json"
    reuse = Namespace(action="reuse", stage=tmp_path, declarations=reviewed, verify_skips=False,
                      declarations_xxh128=planning.declarations_xxh128, receipts=receipts,
                      receipts_xxh128=planning.receipts_xxh128, reused_receipts=subset)
    report = offline.run(reuse)
    assert report["counts"]["reuse"] == 4 and report["reused_receipts_xxh128"] == planning.receipts_xxh128
    assert subset.read_bytes() == receipts.read_bytes()
    planning.receipts = subset
    blocked = tmp_path / "blocked.json"
    marker = root / "placement-groups" / package_job.owner / package_job.identity() / "GROUP.json"
    marker.rename(tmp_path / "saved")
    monkeypatch.setattr(sys, "argv", ["placement-offline", "reuse", "--stage", str(tmp_path),
                                     "--declarations", str(reviewed), "--declarations-xxh128", reuse.declarations_xxh128,
                                     "--receipts", str(receipts), "--receipts-xxh128", reuse.receipts_xxh128,
                                     "--reused-receipts", str(blocked)])
    capsys.readouterr()
    with pytest.raises(SystemExit) as result:
        offline.main()
    assert result.value.code == 1 and not blocked.exists()
    assert json.loads(capsys.readouterr().out)["counts"] == dict(build=0, reuse=3, blocked=1, verify=0)
    (tmp_path / "saved").rename(marker)
    trees["engine"].files[source] = sources.File("100644", item.data + b"\n")
    with pytest.raises(ValueError, match="stale discovery"):
        offline.run(planning)
    with pytest.raises(ValueError, match="stale discovery"):
        offline.run(reuse)
    trees["engine"].files[source] = item
    assert not plan.exists()
    invalid = identity.parse(reviewed.read_bytes())
    invalid["layout"]["all"]["runs"][0][1] += 1
    invalid_file = tmp_path / "incomplete.json"
    invalid_file.write_bytes(identity.canonical(invalid))
    with pytest.raises(ValueError, match="program inventory"):
        offline.run(Namespace(**{**vars(planning), "declarations": invalid_file,
                                 "declarations_xxh128": identity.xxh128(invalid_file.read_bytes())}))
    invalid = identity.parse(reviewed.read_bytes())
    invalid["layout"]["all"]["capacities"]["max_context"] -= 1
    invalid_file.write_bytes(identity.canonical(invalid))
    with pytest.raises(ValueError, match="capacities differ"):
        offline.run(Namespace(**{**vars(planning), "declarations": invalid_file,
                                 "declarations_xxh128": identity.xxh128(invalid_file.read_bytes())}))
    assert not plan.exists()
    _offline("plan", ["--declarations", reviewed, "--declarations-xxh128", "0" * 32, "--plan", plan,
                      "--receipts", receipts, "--receipts-xxh128", planning.receipts_xxh128],
             error="digest mismatch")
    planned = offline.run(planning)
    with pytest.raises(FileExistsError):
        offline.run(planning)
    selection = replace(selection, selection_xxh128=selectors.digest(trees["engine"]))
    assert planned["set_xxh128"] == identity.key("set", selection.inputs(groups))
    args = Namespace(action="assemble", stage=tmp_path, plan=plan, recorded=False,
                     set_xxh128=identity.key("set", selection.inputs(groups)),
                     declarations_xxh128=planned["declarations_xxh128"], receipts_xxh128=planned["receipts_xxh128"])
    envelope = identity.parse(plan.read_bytes())
    assert envelope["declarations_xxh128"] == planning.declarations_xxh128
    assert envelope["declarations_json"].encode() == reviewed.read_bytes()
    assert envelope["receipts_json"].encode() == receipts.read_bytes()
    assert envelope["receipts_xxh128"] == planning.receipts_xxh128
    for change, error in [({"declarations_xxh128": "0" * 32}, "matching --declarations"),
                          ({"receipts_xxh128": "0" * 32}, "matching --receipts"),
                          ({"receipts_json": envelope["receipts_json"] + " "}, "receipt map digest mismatch"),
                          ({"declarations_json": envelope["declarations_json"] + " "}, "digest mismatch")]:
        invalid_file.write_bytes(identity.canonical({**envelope, **change}))
        with pytest.raises(ValueError, match=error):
            offline.run(Namespace(**{**vars(args), "plan": invalid_file}))
    assemble = assembly.assemble

    def drifting(*inputs):
        result = assemble(*inputs)
        trees["engine"].files[source] = sources.File("100644", files[source] + b"\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(assembly, "assemble", drifting)
        with pytest.raises(ValueError, match="stale discovery"):
            offline.run(args)
    assert not list(root.rglob("SET.json"))
    trees["engine"].files[source] = sources.File("100644", files[source])
    report = offline.run(args)
    assert not report["recorded"]
    assert report["declarations_xxh128"] == planning.declarations_xxh128
    args.action, args.receipt_xxh128 = "verify", report["receipt_xxh128"]
    verified = offline.run(args)
    assert verified["declarations_xxh128"] == planning.declarations_xxh128
    assert verified["receipts_xxh128"] == report["receipts_xxh128"] == planning.receipts_xxh128
    with pytest.raises(ValueError, match="matching --receipts"):
        offline.run(Namespace(**{**vars(args), "receipts_xxh128": "0" * 32}))
    with pytest.raises(ValueError, match="matching --declarations"):
        offline.run(Namespace(**{**vars(args), "declarations_xxh128": "0" * 32}))
    _check_discovery_reuse(offline, trees, declare, reuse, package_worker, monkeypatch)
    memory = trees["engine"].files[selectors.MEMORY]
    trees["engine"].files[selectors.MEMORY] = sources.File("100644", memory.data + b"\n")
    with pytest.raises(ValueError, match="selection differs.*ignored or untracked"):
        offline.run(args)
    planning.plan = tmp_path / "new.json"
    changed = offline.run(planning)
    assert changed["set_xxh128"] != planned["set_xxh128"]
    assert envelope["declarations_json"] == identity.parse(planning.plan.read_bytes())["declarations_json"]
    trees["engine"].files[selectors.MEMORY] = memory
    monkeypatch.setattr(store, "BUDGET", report["receipt_bytes"])
    with pytest.warns(RuntimeWarning, match="over 80%"):
        assert offline.run(args)["receipt_warning"]
    monkeypatch.setattr(store, "BUDGET", report["receipt_bytes"] - 1)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="exceed"):
        offline.run(args)


def test_capacity_order_survives_plan_roundtrip(tmp_path, pair):
    selection, workers = pair
    for scope in ("all", *catalog.CONTEXTS):
        layout = selection.layout[scope]
        layout["capacities"] = dict(decode_rows=64, prefill_rows=4096, **layout["capacities"])
    groups = _produce(tmp_path, workers)
    original = store.publish(tmp_path, selection, groups)
    restored = store.Selection(**identity.parse(identity.canonical(asdict(selection))))
    assert store.publish(tmp_path, restored, groups, verify=True) == original
    for data in original.files.values():
        assert list(identity.parse(data)["capacities"]) == ["decode_rows", "prefill_rows", "max_context"]


def _package_output(workers, package, count, compiler):
    context, raw, _ = next(iter(workers.values()))
    _, exporter, args = package
    records = {f"rtx-tp1/m{i}/kernel.o": value for i, value in enumerate(list(raw.values())[:count], 1)}
    parts = {str(Path(label).with_name("v41_exl3.json")): normalizer.payload(
        dict(sparkinfer_revision=None, objects=[dict(label="kernel", object_sha256=record["object_sha256"])]))
             for label, record in records.items()}
    return dict(context, exporter=exporter, args=args, toolchain=compiler), records, parts


def test_package_inventory_changes_follow_inputs_and_receipts(tmp_path, pair):
    from scripts.lib.placement_groups import queries, recipes, sources
    selection, workers = pair
    generic = _produce(tmp_path, workers)
    package = next(row for row in JOBS["v4"] if row[0] == "exl3")
    name = "v4/exl3"
    selection.layout["packages"].append(name)
    source = "python/tools/aot/export_b12x_dsv4_aot.py"
    tree = sources.Tree({p: sources.File("100644", (ROOT / p).read_bytes()) for p in (source, recipes.JOBS)})
    trees = {"engine": tree, "fork": sources.Tree({})}
    rows = queries.from_reads([source])
    phases = dict(catalog=rows, sm170=rows, sm188=rows)
    request = dict(name=name, owner=catalog.package_owner(package), recipe=[package[1], package[2], package[0]])
    job = queries.bind_job(trees, phases, request, {})
    with pytest.raises(ValueError, match="measured labels"):
        queries.bind_job(trees, phases, dict(request, labels=[]), {})
    with pytest.raises(ValueError, match="package label domain"):
        replace(job, labels_xxh128="0" * 32).identity()
    first = store.produce(tmp_path, job, lambda _: _package_output(workers, package, 1, {}))
    old = store.publish(tmp_path, selection, [*generic, first])
    with pytest.raises(ValueError, match="modified GROUP.json"):
        store.produce(tmp_path, job, lambda _: _package_output(workers, package, 2, {}), verify=True)

    # A new catalog dependency changes the job before the new capacity cell exists.
    phases["catalog"] = queries.specification([*rows, ["env", "CUTEAFD_BUILD_KIND"]])
    changed = queries.bind_job(trees, phases, request, {})
    assert changed.identity() != job.identity() and changed.labels_xxh128 == job.labels_xxh128
    second = store.produce(tmp_path, changed, lambda _: _package_output(workers, package, 2, {}))
    assert first.receipt_xxh128 != second.receipt_xxh128
    groups = [*generic, second]
    new = store.publish(tmp_path, selection, groups)
    assert store.read(tmp_path, selection, groups, new.receipt_xxh128) == new
    assert store.read(tmp_path, selection, [*generic, first], old.receipt_xxh128) == old
    assert len(new.files.keys() - old.files.keys()) == 4
    with pytest.raises(ValueError, match="modified GROUP.json"):
        store.publish(tmp_path, selection, [*generic, replace(second, receipt_xxh128=first.receipt_xxh128)])


def test_offline_replication_resume_and_conflicts(tmp_path, pair, monkeypatch):
    selection, workers = pair
    source = tmp_path / "placement-offline"
    source.mkdir()
    groups = _produce(source, workers)
    args = _offline_command(source, selection, groups)
    report = _offline("assemble", args)
    receipt = report["receipt_xxh128"]
    stage = tmp_path / "remote"
    stage.mkdir()
    replica = stage / "placement-offline"
    dest = ["--destination", stage, "--receipt-xxh128", receipt]
    _offline("replicate", args, *dest[:-1], "0" * 32, error="modified SET.json")
    assert not replica.exists()
    _offline("replicate", args, "--destination", tmp_path, "--receipt-xxh128", receipt, error="overlapping")
    _offline("replicate", args, "--destination", source, "--receipt-xxh128", receipt, error="overlapping")
    replica.symlink_to(source)
    _offline("replicate", args, *dest, error="real placement-offline")
    replica.unlink()

    # Lose the acknowledgement after the first immutable group is sealed.
    install = store._install

    def interrupt(*argv):
        install(*argv)
        raise InterruptedError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_install", interrupt)
        with pytest.raises(InterruptedError, match="lost acknowledgement"):
            store.replicate(source, replica, selection, groups, receipt)
    marker, = replica.glob("placement-groups/*/*/GROUP.json")
    inode = marker.stat().st_ino
    assert not list(replica.rglob("SET.json"))
    assert not list(replica.rglob(".pending-*"))
    expected = dict(report, action="replicate", groups_copied=len(groups) - 1, set_copied=True)
    assert _offline("replicate", args, *dest) == expected
    assert marker.stat().st_ino == inode
    assert _offline("replicate", args, *dest) == dict(expected, groups_copied=0, set_copied=False)
    assert not list(replica.rglob("current")) and not list(replica.rglob("refs"))

    # A hit is verified on both sides. Never mutate a conflicting key or
    # share writable inodes with the original store.
    for path, message in [(marker, "modified GROUP.json"),
                          (next(replica.rglob("SET.json")), "modified SET.json"),
                          (next(replica.rglob("PROGRAMS.json")), "inventory mismatch")]:
        original = path.read_bytes()
        assert not path.samefile(source / path.relative_to(replica))
        path.write_bytes(original[:-1])
        _offline("replicate", args, *dest, error=message)
        assert path.read_bytes() == original[:-1]
        assert (source / path.relative_to(replica)).read_bytes() == original
        path.write_bytes(original)
    (source / marker.relative_to(replica)).write_bytes(b"stale")
    _offline("replicate", args, *dest, error="modified GROUP.json")


def test_replication_truncated_view_retries_without_recopies(tmp_path, pair, monkeypatch):
    selection, workers = pair
    source = tmp_path / "placement-offline"
    source.mkdir()
    groups = _produce(source, workers)
    snapshot = store.publish(source, selection, groups)
    dest = tmp_path / "second" / "placement-offline"
    dest.parent.mkdir()
    read = store._read

    def truncate(path, marker, *args):
        if marker == "SET.json" and path.name.startswith(".pending-"):
            (path / "all/share/PROGRAMS.json").write_bytes(b"truncated")
        return read(path, marker, *args)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_read", truncate)
        with pytest.raises(ValueError, match="inventory mismatch"):
            store.replicate(source, dest, selection, groups, snapshot.receipt_xxh128)
    assert not list(dest.rglob("SET.json")) and not list(dest.rglob(".pending-*"))

    def drift():
        raise ValueError("changed selection")

    with pytest.raises(ValueError, match="changed selection"):
        store.replicate(source, dest, selection, groups, snapshot.receipt_xxh128, before_seal=drift)
    assert not list(dest.rglob("SET.json"))
    first, *_ = dest.glob("placement-groups/*/*/GROUP.json")
    data = first.read_bytes()
    with pytest.raises(ValueError, match="modified GROUP.json"):
        store.replicate(source, dest, selection, groups, snapshot.receipt_xxh128,
                        before_seal=lambda: first.write_bytes(b"changed while waiting"))
    assert not list(dest.rglob("SET.json"))
    first.write_bytes(data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: store.replicate(source, dest, selection, groups,
                                                            snapshot.receipt_xxh128), range(2)))
    assert all(copy.files == snapshot.files and not stats["groups_copied"] for copy, stats in outcomes)
    assert sum(stats["set_copied"] for _, stats in outcomes) == 1


def test_immutable_tree_reads_linked_payload_once_per_walk(tmp_path, pair, monkeypatch):
    _, workers = pair
    job = _produce(tmp_path, workers)[0].job
    header = store._group_header(job)
    source = tmp_path / "placement-groups" / job.owner / job.identity()
    records = (source / "RECORDS.json").read_bytes()
    target = tmp_path / "linked"
    pin = store._install(target, "GROUP.json", header, {"one": records, "two": records}, [])
    one, two = target / "one", target / "two"
    assert one.samefile(two)
    read = Path.read_bytes
    opened = []

    def count(path):
        if path in (one, two):
            opened.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", count)
    assert store._read(target, "GROUP.json", header, pin)[1] == {"one": records, "two": records}
    assert len(opened) == 1
    info = one.stat()
    two.write_bytes(records[:-1] + bytes([records[-1] ^ 1]))
    os.utime(one, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(ValueError, match="inventory mismatch"):
        store._read(target, "GROUP.json", header, pin)
    assert len(opened) == 2
    one.write_bytes(records)
    two.unlink()
    two.write_bytes(records[:-1] + bytes([records[-1] ^ 1]))
    with pytest.raises(ValueError, match="inventory mismatch"):
        store._read(target, "GROUP.json", header, pin)
    assert len(opened) == 4


@pytest.mark.parametrize("args", [
    ["--role", "coordinator", "--fitq-a8-decode", "--fitq-a8-decode"],
    ["--role", "coordinator", "--unknown"],
    ["--role", "spark", "--fitq-a8-decode"],
])
def test_grouped_package_options_reject_invalid_arguments(args):
    from scripts.lib.placement_groups.native_packages import package_options

    with pytest.raises(ValueError, match="coordinator package"):
        package_options({"exporter": "package_exl3_aot.py", "args": args})


SLOT_M_BITS = "20050,20075,20100,20125,20150,20175,2020,10325,2030,10235"


# Every slot package decodes in INT8 on the cards (#1477); a package of another codebook still doesn't.
@pytest.mark.parametrize("geometry,bits,codebook", [("glmf", "3,4", "mcg"), ("glmf", "3,4", "mul1")])
def test_fitq_int8_decode_rejects_unsupported_packages_before_export(tmp_path, monkeypatch, geometry, bits, codebook):
    from scripts.lib.placement_groups.native_packages import exl3_variants, package_options
    from scripts.tests.test_compare_sm_exports import _recorded_exl3

    package = _module("grouped_invalid_decode", "python/tools/aot/package_exl3_aot.py")
    extra = ["--role", "coordinator", "--geometry", geometry, "--capacities", "128",
             "--bits", bits, "--codebook", codebook, "--fitq-a8-decode"]
    options = package_options({"exporter": "package_exl3_aot.py", "args": extra})
    monkeypatch.setattr(package, "profiles_for_role", lambda *_: pytest.fail("selected a profile before validation"))
    with pytest.raises(ValueError, match="--fitq-a8-decode requires"):
        next(exl3_variants(package, geometry, options))
    with pytest.raises(ValueError, match="--fitq-a8-decode requires"):
        _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))


def test_group_worker_loads_the_slot_kernels_before_it_seals_its_sources():
    """#1187: the slot kernels import each other only when they compile; the worker names all of them up front."""
    kernels = ROOT / "third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16"
    siblings = {path.stem for path in kernels.glob("*.py")}

    def imports(tree, deferred):
        functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        inside = {id(node) for function in functions for node in ast.walk(function)}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and (id(node) in inside) == deferred:
                names = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
                yield from (name for name in names if name in siblings)

    trees = {name: ast.parse((kernels / f"{name}.py").read_text()) for name in siblings}
    compiler = ast.parse((ROOT / "scripts/lib/placement_groups/compiler.py").read_text())
    setup, = (node for node in compiler.body if isinstance(node, ast.FunctionDef) and node.name == "_setup")
    loaded = {alias.name for node in ast.walk(setup) if isinstance(node, ast.ImportFrom)
              and node.module == "b12x.moe._shared.kernels.w4a16" for alias in node.names}
    pending = list(loaded)
    while pending:  # what those modules import at their top is loaded with them
        for name in imports(trees[pending.pop()], deferred=False):
            if name not in loaded:
                loaded.add(name)
                pending.append(name)
    slots = {name for name in loaded if name.startswith("fitq2_slots")}
    assert {"fitq2_slots", "fitq2_slots_a16_decode", "fitq2_slots_ws_a16_host", "fitq2_slots_ws_a8_host"} <= slots
    assert {name for slot in slots for name in imports(trees[slot], deferred=True)} <= loaded


def test_grouped_exl3_matches_all_placement_constructions(tmp_path, monkeypatch):
    from scripts.lib.placement_groups.native_packages import exl3_variants, package_options
    from scripts.tests.test_compare_sm_exports import _recorded_exl3

    package = _module("grouped_exl3", "python/tools/aot/package_exl3_aot.py")
    for name, exporter, extra in JOBS["all"]:
        if exporter != "package_exl3_aot.py":
            continue
        baseline = _recorded_exl3(monkeypatch, package, extra, tmp_path, (12, 0))
        args = package_options({"exporter": exporter, "args": extra})
        actual = []
        for profile, rows, suffix, width, experts, topk, dtype, bits, options in exl3_variants(
                package, args["--geometry"], args):
            assert options.pop("compile_only", None) is (None if "slot_class" in options else True)
            actual.append((f"{profile}/m{rows}{suffix}", json.dumps(
                [width, experts, rows, topk, dtype, list(bits), options], sort_keys=True)))
        assert actual == baseline, name


def test_pinned_miss_cannot_install_a_different_group(tmp_path, pair):
    _, workers = pair
    first, second, _ = workers
    other = store.produce(tmp_path, second, workers.__getitem__)
    with pytest.raises(ValueError, match="receipt differs"):
        store.produce(tmp_path, first, workers.__getitem__, expected_receipt=other.receipt_xxh128)
    assert not (tmp_path / "placement-groups" / first.owner / first.identity()).exists()
    store.produce(tmp_path, first, workers.__getitem__)
    with pytest.raises(ValueError):
        store.produce(tmp_path, first, workers.__getitem__, expected_receipt=other.receipt_xxh128)


def test_grouped_native_trace_rejects_unreviewed_helper():
    from scripts.lib.placement_groups.native_trace import Trace

    helper = ROOT / "scripts/lib/placement_groups/compiler.py"
    with Trace() as capture:
        helper.read_bytes()
    with Trace(capture.result()):
        helper.read_bytes()
    with pytest.raises(ValueError, match="undeclared native placement dependency"):
        with Trace(capture.result()):
            helper.with_name("native_packages.py").read_bytes()


def test_nano_header_and_capacity_stay_with_nemochonk_programs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))
    import export_b12x_nemochonk_aot as nano

    plan = nano.plan_programs(geometries=("nano",), include_live=False)
    dry = nano.dry_run_manifest(
        plan, geometries=("nano",), kv_formats=nano.SUPPORTED_KV_FORMATS, core_view="original",
        decode_rows=nano.SUPPORTED_DECODE_ROWS, prefill_rows=nano.PREFILL_ROWS,
        max_context=nano.DEFAULT_MAX_CONTEXT, capability=120)
    geometry = "nemochonk_nano"
    # Use the native DSV4 worklist header order to check byte parity.
    manifest = dict(schema=dry["schema"], families={geometry: dry["families"]["nano"]},
                    family_capacities={geometry: {"max_context": nano.DEFAULT_MAX_CONTEXT}},
                    capacities=dry["capacities"], sparkinfer_revision=LOCK["revision"], capability=dry["capability"],
                    programs=[dict(name=d.name, family=d.family, op=d.op, labels=[d.name]) for d in plan])
    layout, fragments = normalizer.split("all", manifest, LOCK["revision"], LOCK["source_tree_sha256"])
    assert list(fragments) == ["all/programs/nemochonk"]
    selection = store.Selection(LOCK["revision"], LOCK["source_tree_sha256"], layout, identity.key("selection", []))
    rebuilt = assembly.join("all", layout, {k: {"catalog.json": v} for k, v in fragments.items()}, selection)
    assert normalizer.payload(rebuilt) == normalizer.payload(manifest)


def test_native_bootstrap_reads_bound_before_reuse(tmp_path):
    from scripts.lib.placement_groups import queries, sources

    # Use a fresh interpreter with the real pin and compiler imports. Stop
    # before any CUDA or CuTe setup, just as the bootstrap does in discovery.
    inputs = _module("placement_inputs", "scripts/build/placement-discovery-inputs.py")
    local, exporter, args = JOBS["all"][1]
    request = dict(name="all/" + local, owner=catalog.package_owner(JOBS["all"][1]),
                   recipe=[exporter, args, local])
    payload = dict(request=request, sms=170)
    (tmp_path / "payload.json").write_bytes(identity.canonical(payload))
    (tmp_path / "output").mkdir()
    command = """
from scripts.lib.placement_groups import native_discovery as nd
import sys
directory = nd.Path(sys.argv[1])
nd.dispatcher.bootstrap()
with nd.dispatcher._worker_trace(None) as trace:
    from scripts.lib.placement_groups import compiler
    nd.dispatcher._probe_loaded_paths(trace)
nd._write_reads(directory, nd.parse((directory / 'payload.json').read_bytes()), trace.result())
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="development",
               CUTEAFD_SPARKINFER_SOURCE_DIR=str(ROOT / sources.FORK),
               CUTEAFD_SPARKINFER_LOCK_FILE=str(ROOT / sources.LOCK))
    subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={tmp_path}/cache", "-c", command, tmp_path],
                   env=env, cwd=ROOT, check=True, timeout=60)
    raw = (tmp_path / "reads.json").read_bytes()
    names = queries.read_names(identity.parse(raw)["queries"])
    files = {"engine": {}, "fork": {}}
    for name, (repo, path) in names.items():
        files[repo][path] = sources.File("100644", (ROOT / name).read_bytes())
    trees = {repo: sources.Tree(items) for repo, items in files.items()}
    rows = inputs.reads(trees, tmp_path, payload, identity.xxh128(raw))
    phases = dict(catalog=rows, sm170=rows, sm188=rows)
    before = queries.bind_job(trees, phases, request, {})
    assert before.reads_xxh128 == identity.key("read-results", identity.parse(raw)["sha256"])
    for repo, path in [("fork", "b12x/_lib/aot_host.py"), ("fork", "b12x/_lib/runtime_patches.py"),
                       ("engine", "scripts/lib/placement_groups/catalog.py"),
                       ("engine", "scripts/build/verify-sparkinfer-source.py")]:
        row = ["bootstrap", repo, path]
        assert row in rows
        edited = sources.File("100644", files[repo][path].data + b"\n")
        changed = {**trees, repo: sources.Tree({**files[repo], path: edited})}
        after = queries.bind_job(changed, phases, request, {})
        assert before.reads_xxh128 != after.reads_xxh128
        assert before.closure_xxh128 != after.closure_xxh128
        assert before.identity() != after.identity()
        with pytest.raises(ValueError, match="discovery source changed"):
            inputs.reads(changed, tmp_path, payload, identity.xxh128(raw))
        with pytest.raises(ValueError, match="inconsistent native bootstrap"):
            queries.closure(trees, dict(phases, catalog=[q for q in rows if q != row]))
    legacy = [q for q in rows if q[0] != "bootstrap"]
    with pytest.raises(ValueError, match="missing or inconsistent native bootstrap"):
        queries.closure(trees, dict(catalog=legacy, sm170=legacy, sm188=legacy))


def test_native_trace_requires_exact_preloaded_set(monkeypatch):
    from scripts.lib.placement_groups.native_trace import Trace

    with Trace() as before:
        pass
    with monkeypatch.context() as edit:
        edit.delitem(sys.modules, Trace.__module__)
        with pytest.raises(ValueError, match="bootstrap differs"):
            with Trace(before.result()):
                pytest.fail("missing module admitted")
        with Trace() as after:
            pass
    with pytest.raises(ValueError, match="bootstrap differs"):
        with Trace(after.result()):
            pytest.fail("unexpected module admitted")


def test_native_target_planner_parity(pair, tmp_path):
    from copy import deepcopy
    from scripts.lib.placement_groups import compiler

    produce = _module("placement_produce", "scripts/build/placement-produce.py")
    selection, workers = pair
    job, (context, measured, fragments) = next(iter(workers.items()))
    recipe = normalizer.recipe(identity.parse(fragments["catalog.json"]), context["exporter"], context["args"])
    request = dict(name=job.name, labels=list(measured), recipe=recipe)
    records, actual = compiler._generic(request, context, tmp_path / "stage/programs", deepcopy(measured))
    assert actual == fragments
    target = (context, records, actual)
    previous = deepcopy((dict(context, sms=170), records, actual))
    label = next(iter(records))
    previous[1][label]["planner_metadata"]["capacity_rows"] += 1
    with pytest.raises(ValueError, match="planner_metadata mismatch"):
        produce.combine(job, selection, {}, [previous, target])
    previous = deepcopy((dict(context, sms=170), records, actual))
    previous[2]["catalog.json"] = normalizer.payload(dict(identity.parse(actual["catalog.json"]), programs=[]))
    with pytest.raises(ValueError, match="planner fragments differ"):
        produce.combine(job, selection, {}, [previous, target])
    previous[2].update(actual)
    assert produce.combine(job, selection, {}, [previous, target])[2] == fragments
    # Only the top-level hardware stamp may vary, and it must match the worker.
    def stamped(sms):
        return {"v41_fp8.json": normalizer.payload(dict(capability=context["capability"], physical_sms=sms))}
    assert dict(produce._fragments(stamped(170), 170)) == dict(produce._fragments(stamped(188), 188))
    with pytest.raises(ValueError, match="incorrect physical_sms"):
        dict(produce._fragments(stamped(188), 170))
