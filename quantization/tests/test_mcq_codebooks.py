"""One pass, several codebooks: package names, the recipe's codebook list and the CLI end to end
on the small GLM Flash snapshot (CPU).

Calibration runs on the original model's activations, so one pass with the codebooks MCG, MUL1
and FITQ writes three complete MC packages, each exactly the package a single-codebook run of
that codebook writes: byte for byte, except the metadata that names the recipe's codebook list
(its provenance, and the manifest digests of those files), which is compared structurally.
"""
import collections
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, journal as journaling, naming, source as sourcing, verify, writer
from mcq.adapters import glm5_flash
import file_layout
import mc_package
import mcq_glm5_flash_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

CODEBOOKS = ("mcg", "mul1", "fitq")
NAMES = {"mcg": "glm5-flash-tiny-MCG-K4-MC", "mul1": "glm5-flash-tiny-MUL1-K4-MC", "fitq": "glm5-flash-tiny-FITQp-K4-MC"}
SIDECAR = mc_package.mc_manifest.REPLY_REF_FILE
# The metadata files whose bytes carry the recipe's codebook list (provenance) or digests of those.
PROVENANCE_FILES = {"cuteafd-mc.json", "quantize_config.json", "quantize_config.k8.json", "quantize_config.k6.json"}
TOOL_COMMIT = "c0ffee" + "0" * 34


def beam(codebook):
    """What only a FITQ package's provenance says besides: the beam of its encodes."""
    return {"fitq_keep": 1024} if codebook == "fitq" else {}


# Package and repository names.

@pytest.mark.parametrize("repo,codebook,bits,mc,name", [
    ("zai-org/GLM-5.3-Flash-BF16", "mcg", 4, True, "GLM-5.3-Flash-MCG-K4-MC"),
    ("Qwen/Qwen4-35B-A3B", "fitq", 4, True, "Qwen4-35B-A3B-FITQp-K4-MC"),
    ("inclusionAI/Ling-3.2-flash", "mul1", 4, False, "Ling-3.2-flash-MUL1-K4"),
    ("org/Model-bf16", "mul1", 3, False, "Model-MUL1-K3"),            # the suffix in any case
    ("Model-BF16", "mcg", 8, True, "Model-MCG-K8-MC"),                # a bare name
    ("org/Model-BF16-Base", "mcg", 4, True, "Model-BF16-Base-MCG-K4-MC"),   # only a trailing suffix
    ("org/Model-BF16-BF16", "mcg", 4, False, "Model-BF16-MCG-K4"),    # and only once
    ("test/glm5-flash-tiny", "fitq", 4, True, NAMES["fitq"]),
    ("Qwen/Qwen4-35B-A3B", "fitq", 2.5, True, "Qwen4-35B-A3B-FITQp-K2P5-MC"),   # FITQ t2p5 (#631)
])
def test_package_names_put_the_codebook_where_exl3_was(repo, codebook, bits, mc, name):
    assert naming.package_name(repo, codebook, bits, mc=mc) == name
    assert naming.repo_id(repo, codebook, bits, mc=mc) == f"{naming.ORGANIZATION}/{name}" == f"wrldsuksgo2mars/{name}"


def test_a_mix_names_both_widths_and_the_mean():
    for widths, mean, tag in (((3, 4), 3.25, "K3-4M3P25"), ((3, 3.5), 3.25, "K3-3P5M3P25"), ((3, 5), 4, "K3-5M4")):
        name = naming.package_name("zai-org/GLM-5.3-Flash-BF16", "fitq", mean, mc=True, widths=widths)
        assert name == f"GLM-5.3-Flash-FITQp-{tag}-MC"


@pytest.mark.parametrize("mc,name", [(True, "Qwen4-35B-A3B-MUL1-K2-REFIT-MC"), (False, "Qwen4-35B-A3B-MUL1-K2-REFIT")])
def test_a_refitted_package_says_so_after_its_width(mc, name):
    assert naming.package_name("Qwen/Qwen4-35B-A3B", "mul1", 2, mc=mc, refit=True) == name
    assert naming.repo_id("Qwen/Qwen4-35B-A3B", "mul1", 2, mc=mc, refit=True) == f"wrldsuksgo2mars/{name}"


@pytest.mark.parametrize("codebook", ["MCG", "mc-g", "", "mul 1", "mul1/x", "fitq."])
def test_package_names_refuse_an_invalid_codebook(codebook):
    with pytest.raises(ValueError, match="invalid codebook"):
        naming.package_name("org/Model", codebook, 4, mc=True)


@pytest.mark.parametrize("bits", [0, -2, 2.0, True, "2.5", None, float("nan"), float("inf")])
def test_package_names_refuse_an_invalid_width(bits):
    # A name states a positive integer or a non-integer number: a width like 2.5, or the mean of two widths.
    with pytest.raises(ValueError, match="invalid codebook"):
        naming.package_name("org/Model", "fitq", bits, mc=True)


def test_width_tags_spell_a_non_integer_rate_with_p():
    assert [naming.width_tag(bits) for bits in (2, 2.5, 3, 4.125, 8)] == ["2", "2p5", "3", "4p125", "8"]
    assert naming.is_width(2.5) and naming.is_width(3.125) and not naming.is_width(2.3) and not naming.is_width(2.0)


@pytest.mark.parametrize("codebook", [None, 4, b"mcg"])
def test_package_names_refuse_a_codebook_that_is_not_text(codebook):
    # The recipe admits only non-empty strings; naming itself refuses anything else as well.
    with pytest.raises((TypeError, ValueError)):
        naming.package_name("org/Model", codebook, 4, mc=True)


@pytest.mark.parametrize("bits", [0, -4, True, 4.0, "4", None])
def test_package_names_refuse_an_invalid_expert_width(bits):
    with pytest.raises(ValueError, match="invalid codebook .* or expert width"):
        naming.package_name("org/Model", "mcg", bits, mc=True)


@pytest.mark.parametrize("repo", ["org/", "org/-BF16", "org/.hidden", "org/a b", "org/-x", "", "org/x?y"])
def test_package_names_refuse_a_source_they_cannot_name(repo):
    with pytest.raises(ValueError, match="cannot name a package"):
        naming.package_name(repo, "mcg", 4, mc=True)
    with pytest.raises(ValueError, match="cannot name a package"):
        naming.repo_id(repo, "mcg", 4, mc=False)


# The recipe's codebook list.

@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


def test_the_recipe_lists_its_codebooks(snapshot, tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=list(CODEBOOKS))
    recipe = cli.Recipe.load(path)
    assert recipe.codebooks == CODEBOOKS and recipe.identity()["codebooks"] == list(CODEBOOKS)
    assert recipe.identity()["activations"] == calibrate.ACTIVATIONS == "original"
    rows = cli.packages(recipe, sourcing.SnapshotSource(snapshot), tmp_path / "root")
    assert [(row.codebook, row.name, row.output, row.receipts, row.repo) for row in rows] == [
        (codebook, NAMES[codebook], tmp_path / "output" / NAMES[codebook], tmp_path / "root/packages" / NAMES[codebook],
         f"wrldsuksgo2mars/{NAMES[codebook]}") for codebook in CODEBOOKS]
    text = path.read_text()
    line = 'codebooks = ["mcg", "mul1", "fitq"]\n'
    assert line in text
    for replacement, message in (('codebooks = []\n', "invalid recipe field types"),
                                 ('codebooks = "mul1"\n', "invalid recipe field types"),
                                 ('codebooks = ["mul1", "mul1"]\n', "invalid recipe field types"),
                                 ('codebooks = ["mul1", ""]\n', "invalid recipe field types"),
                                 ('codebooks = ["mul1", 1]\n', "invalid recipe field types"),
                                 ('codebooks = [["mul1"]]\n', "invalid recipe field types"),
                                 ('codebook = "mul1"\n', "exactly these keys"),        # the old key
                                 ('codebook = "mul1"\n' + line, "exactly these keys"),
                                 ('', "exactly these keys")):
        path.write_text(text.replace(line, replacement))
        with pytest.raises(ValueError, match=message):
            cli.Recipe.load(path)
    # Any non-empty name loads; the package name refuses one it cannot carry.
    path.write_text(text.replace(line, 'codebooks = ["MUL1"]\n'))
    with pytest.raises(ValueError, match="invalid codebook 'MUL1'"):
        cli.packages(cli.Recipe.load(path), sourcing.SnapshotSource(snapshot), tmp_path / "root")


# One pass, three packages, through the CLI functions.

def complete(base, snapshot, codebooks, workers, refit_scales=0, input_scales=None):
    """A complete run: (recipe, root, output parent, result, the tool record it ran under). The probe's encodes are made
    before it, and ``tiny.CALLS`` counts the run's alone."""
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output, codebooks=list(codebooks),
                                               refit_scales=refit_scales, input_scales=input_scales))
    with pytest.MonkeyPatch.context() as patch:
        # The container sees no Git metadata of a worktree: the run records the commit it is told.
        patch.setenv("MCQ_TOOL_COMMIT", TOOL_COMMIT)
        tiny.prepare(root, patch.setattr)
        cli.probe(recipe, root, device="cpu", workers=workers, budgets=tiny.BUDGETS)
        tiny.CALLS.clear()
        result = cli.run(recipe, root, device="cpu", workers=workers, witness=True, budgets=tiny.BUDGETS)
        tool = cli.tool_commit()
    return recipe, root, output, result, tool


@pytest.fixture(scope="module")
def triple(snapshot, tmp_path_factory):
    return complete(tmp_path_factory.mktemp("triple"), snapshot, CODEBOOKS, workers=2)


@pytest.fixture(scope="module")
def singles(snapshot, tmp_path_factory):
    return {codebook: complete(tmp_path_factory.mktemp(codebook), snapshot, (codebook,), workers=1)
            for codebook in CODEBOOKS}


def files(directory):
    return {path.name: path.read_bytes() for path in sorted(Path(directory).iterdir())}


def plan_of(snapshot, codebook):
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())
    return adapter, writer.Plan(adapter, tiny.Codebook(codebook))


def stored_bytes(directory, plan, entry):
    with (Path(directory) / entry.file).open("rb") as file:
        file.seek(entry.offset)
        return file.read(entry.nbytes)


def test_one_pass_writes_one_named_package_per_codebook(triple, snapshot):
    recipe, root, output, result, tool = triple
    assert result["status"] == "complete" and result["output"] == str(output)
    assert list(result["packages"]) == [NAMES[codebook] for codebook in CODEBOOKS]      # recipe order
    assert sorted(path.name for path in output.iterdir()) == sorted(NAMES.values())
    for codebook in CODEBOOKS:
        row = result["packages"][NAMES[codebook]]
        assert row["status"] == "complete" and row["codebook"] == codebook
        assert row["output"] == str(output / NAMES[codebook])
        assert row["repo"] == naming.repo_id("test/glm5-flash-tiny", codebook, 4, mc=True)
        assert row["receipts"] == str(root / "packages" / NAMES[codebook])
    # The run's receipt: the result, the journal identity and the provenance of every package.
    run = json.loads((root / "run.json").read_text())
    assert {key: value for key, value in run.items() if key not in ("identity", "provenance")} == result
    provenance = run["provenance"]
    assert provenance["activations"] == provenance["recipe"]["activations"] == "original"
    assert provenance["recipe"]["codebooks"] == list(CODEBOOKS) and "codebook" not in provenance
    assert provenance["tool"] == tool and tool["commit"] == TOOL_COMMIT
    assert provenance["source"] == dict(repo="test/glm5-flash-tiny", revision=snapshot.name)
    # One journal for the pass: its key is the identity, its planned files every package's.
    journal = json.loads((root / "journal/identity.json").read_text())
    assert provenance["identity"] == run["identity"] == journal["key"] == journaling.digest(journal["identity"])
    assert journal["identity"]["recipe"]["codebooks"] == list(CODEBOOKS)
    assert sorted({name.split("/")[0] for name in journal["files"]}) == sorted(NAMES.values())
    # Each package's own provenance is the run's with its codebook.
    for codebook in CODEBOOKS:
        directory = output / NAMES[codebook]
        for view in mc_package.mc_manifest.FILES.values():
            metadata = json.loads((directory / view[2]).read_text())
            assert metadata["meta"]["provenance"] == dict(provenance, codebook=codebook, expert_bits=4, **beam(codebook))


def test_every_package_is_a_complete_valid_mc_package(triple, snapshot):
    recipe, root, output, result, _ = triple
    multipliers = dict(mcg=0xCBAC1FED, mul1=0x83DCD12D)
    # MCG is the format's default codebook: a view declares only another one, and MUL1's multiplier.
    declared = dict(mcg={}, mul1=dict(codebook="mul1", codebook_multiplier=0x83DCD12D), fitq=dict(codebook="fitq"))
    for codebook in CODEBOOKS:
        directory = output / NAMES[codebook]
        adapter, plan = plan_of(snapshot, codebook)
        assert result["packages"][NAMES[codebook]]["weight_files"] == len(plan.files)
        assert {path.name for path in directory.glob("*.safetensors")} == set(plan.files) | {SIDECAR}
        assert all((directory / name).stat().st_size == plan.sizes[name] for name in plan.files)
        manifest = json.loads((directory / "cuteafd-mc.json").read_text())
        assert mc_package.mc_manifest.validate(manifest, directory) == manifest
        assert manifest["source"] == dict(repo="test/glm5-flash-tiny", revision=snapshot.name)
        if codebook == "fitq":
            assert manifest["required_features"] == ["exl3-codebook-fitq"] and "exl3_codebook" not in manifest
        else:
            assert manifest["exl3_codebook"] == dict(name=codebook, multiplier=multipliers[codebook])
            assert "required_features" not in manifest
        assert file_layout.require_snapshot_layout(directory)["stacks"] == [
            "experts", "k6-compact", "k8-compact", "native", "original"]
        for view in plan.views:
            index, config, quantize, bits = mc_package.mc_manifest.FILES[view]
            declaration = json.loads((directory / config).read_text())["quantization_config"]
            assert {key: declaration[key] for key in ("codebook", "codebook_multiplier")
                    if key in declaration} == declared[codebook]
            metadata = json.loads((directory / quantize).read_text())
            storage = metadata["tensor_storage"]
            draft = "model.language_model.layers.5.mlp.experts.0.gate_proj"
            assert (draft in storage) == (view != "original")
            assert (draft + ".weight" in metadata["retained_native_tensors"]) == (view == "original")
            expert = storage["model.language_model.layers.4.mlp.experts.0.gate_proj"]
            assert {key: expert[key] for key in ("codebook", "mcg_multiplier", "mul1_multiplier")
                    if key in expert} == dict(mcg=dict(mcg_multiplier=0xCBAC1FED),
                                              mul1=dict(mul1_multiplier=0x83DCD12D),
                                              fitq=dict(codebook="fitq_t4"))[codebook]
            assert json.loads((directory / index).read_text())["weight_map"] == plan.weight_map(view)
        # Every header, index, marker and native byte against the plan and the source.
        checked = verify.package(adapter, plan, tiny.Codebook(codebook), directory, exhaustive=True)
        assert checked["source_comparison"] == "exhaustive" and checked["views"] == list(plan.views)
        mc_package.mc_manifest.check_reply_ref_file(directory, manifest["reply_ref"])
    sidecars = {(output / NAMES[codebook] / SIDECAR).read_bytes() for codebook in CODEBOOKS}
    assert sidecars == {(root / "reply-ref/output" / SIDECAR).read_bytes()}


def test_native_bytes_are_shared_and_packed_bytes_differ(triple, snapshot):
    _, _, output, _, _ = triple
    plans = {codebook: plan_of(snapshot, codebook) for codebook in CODEBOOKS}
    adapter = plans["mul1"][0]
    native = {codebook: {name: stored_bytes(output / NAMES[codebook], plan, entry)
                         for (kind, name), entry in plan.entries.items()
                         if kind == "original" or name in plan.native}
              for codebook, (_, plan) in plans.items()}
    assert native["mcg"].keys() == native["mul1"].keys() == native["fitq"].keys()
    assert native["mul1"].keys() == {name for name in adapter.inventory if adapter.role(name) != "expert"}
    for name in native["mul1"]:
        assert native["mcg"][name] == native["mul1"][name] == native["fitq"][name]
    # And they are the source's bytes.
    for name, data in native["mul1"].items():
        extent = adapter.inventory[name]
        with (snapshot / extent.file).open("rb") as file:
            file.seek(extent.offset)
            assert file.read(extent.nbytes) == data
    # Every packed projection differs between codebooks, at every width; each stores its own marker.
    for module in plans["mul1"][1].modules.values():
        for bits in module.bits:
            kind = writer.packed_kind(module, bits)
            trellis = {stored_bytes(output / NAMES[codebook], plan, plan.entries[kind, module.name + ".trellis"])
                       for codebook, (_, plan) in plans.items()}
            assert len(trellis) == 3, (module.name, bits)
            for codebook, (_, plan) in plans.items():
                suffixes = {name.removeprefix(module.name + ".") for entry_kind, name in plan.entries
                            if entry_kind == kind and name.startswith(module.name + ".")}
                assert suffixes == {"trellis", "suh", "svh", codebook, *(["fitq_srow"] if codebook == "fitq" else [])}
    for stack in ("experts", "k8-compact", "k6-compact"):
        data = {codebook: b"".join((output / NAMES[codebook] / name).read_bytes()
                                   for name in plan.files if plan.stacks[name] == stack)
                for codebook, (_, plan) in plans.items()}
        assert len(set(data.values())) == 3


def normalized(document, *, files=()):
    """A metadata document without what names the recipe's codebook list: the provenance's journal
    identity and codebook list, and (in the manifest) the digests of the files that carry them."""
    document = json.loads(json.dumps(document))
    provenance = document.get("meta", {}).get("provenance")
    if provenance is not None:
        provenance.pop("identity")
        provenance["recipe"].pop("codebooks")
    for variant in document.get("variants", []):
        variant.pop("fingerprint")
        for name in files:
            variant["metadata_sha256"].pop(name, None)
    return document


def test_the_fitq_core_keeps_input_scales_per_matrix_and_routed_experts_store_signs(triple, snapshot):
    """The run takes the panel's held-out records for the gate: each core projection stores its own scales where the
    held-out errors favour them (the stand-in's rule), signs elsewhere; routed experts always store signs."""
    _, root, output, _, _ = triple
    adapter, plan = plan_of(snapshot, "fitq")
    units = {module.name: unit for unit in adapter.units() for module in adapter.modules(unit)}
    with (output / NAMES["fitq"] / "per-module-errors.csv").open(newline="") as file:
        gates = {(row["module"], int(row["bits"])): row["input_scale_gate"] for row in csv.DictReader(file)}
    kept = collections.Counter()
    for entry in plan.entries.values():
        module, suffix = entry.name.rsplit(".", 1)
        if suffix != "suh" or module not in plan.modules:
            continue
        values = np.frombuffer(stored_bytes(output / NAMES["fitq"], plan, entry), dtype="<f2")
        expert = plan.modules[module].expert
        kept[expert, float(values[0])] += 1
        assert (values == values[0]).all()
        for bits in plan.modules[module].bits:
            assert bool(gates[module, bits]) is not expert
            if not expert:
                gate = json.loads(gates[module, bits])
                # The drafter pairs each position with the next token: one row fewer per prompt.
                shifted = sum(tiny.PROMPTS) - adapter.tokens(units[module])
                assert shifted in (0, len(tiny.PROMPTS))
                assert gate["rows"] == sum(tiny.HELDOUT) - (len(tiny.HELDOUT) if shifted else 0)
                assert (gate["own"]["exact"] < 1) == (values[0] == 2)
    assert kept[False, 2.0] and kept[False, 1.0] and kept[True, 1.0] and not kept[True, 2.0]


def test_the_recipe_names_signs_only_in_its_identity_and_takes_it_for_fitq_alone(tmp_path, snapshot):
    path = tmp_path / "recipe.toml"

    def load(**options):
        return cli.Recipe.load(tiny.write_recipe(path, snapshot, tmp_path / "output", **options))
    gated = load(codebook="fitq")
    assert gated.input_scales == "gated" and "input_scales" not in gated.identity()
    assert load(codebook="fitq", input_scales="gated").identity() == gated.identity()
    signs = load(codebook="fitq", input_scales="signs")
    assert signs.identity() == dict(gated.identity(), input_scales="signs")
    source = sourcing.SnapshotSource(snapshot)
    assert [cli.packages(recipe, source, tmp_path)[0].codec().gates_input_scales for recipe in (gated, signs)] == [True, False]
    with pytest.raises(ValueError, match="input_scales is one of"):
        load(codebook="fitq", input_scales="own")
    with pytest.raises(ValueError, match="mul1 has no input scales"):
        cli.packages(load(codebooks=["fitq", "mul1"], input_scales="signs"), source, tmp_path)


def test_a_signs_only_pass_stores_signs_everywhere_and_encodes_the_core_once(snapshot, singles, tmp_path):
    """No held-out record is replayed, the Hessians are the gated pass's, and only the core ``suh`` differ."""
    _, root, output, _, _ = complete(tmp_path, snapshot, ("fitq",), workers=1, input_scales="signs")
    calls = collections.Counter(tiny.CALLS)
    _, gated_root, gated_output, _, _ = singles["fitq"]
    _, plan = plan_of(snapshot, "fitq")
    core = [module for module in plan.modules.values() if not module.expert]
    assert [calls["fitq", bits] for bits in (8, 6)] == [sum(bits in module.bits for module in core) for bits in (8, 6)]
    changed = set()
    for entry in plan.entries.values():
        ours, theirs = (stored_bytes(base / NAMES["fitq"], plan, entry) for base in (output, gated_output))
        if entry.name.endswith(".suh"):
            assert (np.frombuffer(ours, dtype="<f2") == 1).all(), entry.name
        if ours != theirs:
            changed.add(entry.name)
    assert changed and all(name.endswith(".suh") and not plan.modules[name[:-4]].expert for name in changed)
    with (output / NAMES["fitq"] / "per-module-errors.csv").open(newline="") as file:
        assert not any(row.get("input_scale_gate") for row in csv.DictReader(file))
    for path in sorted((root / "journal/layers").iterdir()):
        ours, theirs = (json.loads((base / "journal/layers" / path.name).read_text())["evidence"] for base in (root, gated_root))
        assert all(ours.get(key) == theirs.get(key) for key in ("hessians", "routes", "route_rows"))


def test_each_package_is_what_a_single_codebook_run_writes(triple, singles):
    _, triple_root, output, _, _ = triple
    joint = {path.stem: json.loads(path.read_text()) for path in (triple_root / "journal/layers").iterdir()}
    for codebook in CODEBOOKS:
        _, root, single_output, result, _ = singles[codebook]
        assert list(result["packages"]) == [NAMES[codebook]]
        ours, theirs = files(single_output / NAMES[codebook]), files(output / NAMES[codebook])
        assert ours.keys() == theirs.keys()
        differing = {name for name in ours if ours[name] != theirs[name]}
        # Every weight file, index, config, asset, sidecar and the error table: byte for byte.
        assert differing <= PROVENANCE_FILES and not any(name.endswith(".safetensors") for name in differing)
        assert {"per-module-errors.csv", "config.json", "model.safetensors.index.json"} <= ours.keys() - differing
        single_provenance = json.loads((root / "run.json").read_text())["provenance"]
        joint_provenance = json.loads((triple_root / "run.json").read_text())["provenance"]
        assert single_provenance["recipe"]["codebooks"] == [codebook]
        assert joint_provenance["recipe"]["codebooks"] == list(CODEBOOKS)
        for name in PROVENANCE_FILES:
            single, both = json.loads(ours[name]), json.loads(theirs[name])
            if name != "cuteafd-mc.json":
                assert single["meta"]["provenance"] == dict(single_provenance, codebook=codebook, expert_bits=4, **beam(codebook))
                assert both["meta"]["provenance"] == dict(joint_provenance, codebook=codebook, expert_bits=4, **beam(codebook))
            assert normalized(single, files=differing) == normalized(both, files=differing), name
        # One calibration: the same Hessians and routes; this codebook's encodes alone. The boundaries agree where
        # both runs replay the held-out records, which only a FITQ run does.
        for path in sorted((root / "journal/layers").iterdir()):
            layer = json.loads(path.read_text())["evidence"]
            other = joint[path.stem]["evidence"]
            for key in ("hessians", "routes", "route_rows", *(["frontier"] if codebook == "fitq" else [])):
                assert layer.get(key) == other.get(key), (path.stem, key)
            assert layer["modules"] == {key: value for key, value in other["modules"].items()
                                        if key.startswith(codebook + ":")}
            assert all(key.startswith(codebook + ":") for key in layer["modules"])


class Decode(tiny.Codebook):
    """A plugin decode in the engine reference's own tile layout and dtype (FITQ: FP32 values)."""

    def decode_tiles(self, packed, bits):
        import numpy as np
        reference = verify.engine_reference(self)
        tiles = reference.decode_tiles(packed.numpy().tobytes(), bits)
        dtype = np.dtype(getattr(reference, "dtype", "float16"))
        return torch.from_numpy(tiles.transpose(1, 0, 2).reshape(16, 128).astype(dtype))


def test_verify_checks_the_package_its_codebook_names(triple, singles, monkeypatch, capsys):
    recipe, root, output, _, _ = triple
    tiny.prepare(root, monkeypatch.setattr)
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    for codebook in (None, "mul2", "MUL1", ""):
        with pytest.raises(ValueError, match="name one of the recipe's packages with --codebook"):
            cli.verify(recipe, root, device="cpu", codebook=codebook)
    assert not (root / "packages").exists() and not (root / "verification.json").exists()
    for codebook in CODEBOOKS:
        report = cli.verify(recipe, root, device="cpu", codebook=codebook)
        assert report["status"] == "loader-pending" and report["codebook"] == codebook
        assert report["output"] == str(output / NAMES[codebook]) and report["repo"] == f"wrldsuksgo2mars/{NAMES[codebook]}"
        assert json.loads((root / "packages" / NAMES[codebook] / "verification.json").read_text()) == report
        assert report["package"]["source_comparison"] == "sampled"
        assert [(row["module"].rsplit(".", 1)[1], row["bits"]) for row in report["golden_decode"]] == [
            ("q_proj", 8), ("q_proj", 6), ("gate_proj", 4)]
        assert all(0 < row["heldout_nmse"] <= row["heldout_bar"] for row in report["heldout"])
    assert sorted(path.name for path in (root / "packages").iterdir()) == sorted(NAMES.values())
    assert not (root / "verification.json").exists()
    # The command line takes the codebook by name.
    cli.main(["verify", "--recipe", str(root.parent / "recipe.toml"), "--root", str(root), "--device", "cpu",
              "--codebook", "fitq"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["codebook"] == "fitq" and printed["package"]["views"] == ["original", "k8-compact", "k6-compact"]
    # A single-codebook recipe needs no --codebook, and refuses one it does not list.
    single_recipe, single_root, _, _, _ = singles["mul1"]
    tiny.prepare(single_root, monkeypatch.setattr)
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    with pytest.raises(ValueError, match="name one of the recipe's packages"):
        cli.verify(single_recipe, single_root, device="cpu", codebook="mcg")
    assert cli.verify(single_recipe, single_root, device="cpu", codebook="mul1")["codebook"] == "mul1"


def test_kill_mid_layer_then_restart_writes_all_three_packages_byte_identically(triple, snapshot, tmp_path):
    _, reference_root, reference_output, _, _ = triple
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=list(CODEBOOKS))
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root"),
               "--workers", "3"]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path), MCQ_TOOL_COMMIT=TOOL_COMMIT)
    unit = "layer-04"
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", "1"], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    units = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert frontier["units"] == units[:units.index(unit)]
    # Every package's open layer has bytes past its committed length, and none has metadata yet.
    assert sorted({name.split("/")[0] for name in frontier["files"]}) == sorted(NAMES.values())
    for name in NAMES.values():
        experts = [file for file in frontier["files"] if file.startswith(f"{name}/experts-")]
        assert any((tmp_path / "output" / file).stat().st_size > frontier["files"][file] for file in experts)
        assert not (tmp_path / "output" / name / "cuteafd-mc.json").exists()
    assert not (tmp_path / "root/run.json").exists()
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    for name in NAMES.values():
        assert files(tmp_path / "output" / name) == files(reference_output / name), name
    layers = lambda root: [json.loads(path.read_text()) | dict(evidence=None)
                           for path in sorted((root / "journal/layers").iterdir())]
    assert layers(tmp_path / "root") == layers(reference_root)
    assert json.loads((tmp_path / "root/journal/frontier.json").read_text())["files"] == \
        json.loads((reference_root / "journal/frontier.json").read_text())["files"]
    for name in NAMES.values():
        assert sorted(path.name for path in (tmp_path / "root/journal/metrics" / name).iterdir()) == \
            sorted(path.name for path in (reference_root / "journal/metrics" / name).iterdir())


def test_tool_commit_records_git_or_the_stated_commit(monkeypatch):
    import subprocess as process

    def git(arguments, **_):
        output = dict(zip(("rev-parse", "status"), ("abc123\n", " M x.py\n")))[arguments[3]]
        return process.CompletedProcess(arguments, 0, stdout=output)

    monkeypatch.setattr(process, "run", git)
    assert cli.tool_commit() == dict(commit="abc123", dirty=True)

    def missing(arguments, **_):
        raise process.CalledProcessError(128, arguments)

    monkeypatch.setattr(process, "run", missing)
    monkeypatch.delenv("MCQ_TOOL_COMMIT", raising=False)
    assert cli.tool_commit() is None
    monkeypatch.setenv("MCQ_TOOL_COMMIT", TOOL_COMMIT)
    assert cli.tool_commit() == dict(commit=TOOL_COMMIT, dirty=None, recorded_by="MCQ_TOOL_COMMIT")


# Packages of one codebook at two routed-expert widths (a K3 package beside a K4 one): one pass,
# every core encode shared, the experts encoded once per width. The stand-in codec supports 4, 6
# and 8, so the second width here is 8.

WIDTHS = ("mul1", {"codebook": "mul1", "expert_bits": 8})
WIDE = "glm5-flash-tiny-MUL1-K8-MC"


def test_a_recipe_entry_may_name_its_own_expert_width(snapshot, tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=list(WIDTHS))
    recipe = cli.Recipe.load(path)
    assert recipe.variants() == [("mul1", 4), ("mul1", 8)]
    assert recipe.identity()["codebooks"] == ["mul1", {"codebook": "mul1", "expert_bits": 8}]
    rows = cli.packages(recipe, sourcing.SnapshotSource(snapshot), tmp_path / "root")
    assert [(row.codebook, row.expert_bits, row.name) for row in rows] == [
        ("mul1", 4, NAMES["mul1"]), ("mul1", 8, WIDE)]
    text = path.read_text()
    line = 'codebooks = ["mul1", {codebook = "mul1", expert_bits = 8}]\n'
    assert line in text
    for replacement in ('codebooks = ["mul1", {codebook = "mul1", expert_bits = 4}]\n',   # the same package twice
                        'codebooks = [{codebook = "mul1"}]\n',
                        'codebooks = [{expert_bits = 8}]\n',
                        'codebooks = [{codebook = "mul1", expert_bits = 8, extra = 1}]\n',
                        'codebooks = [{codebook = "mul1", expert_bits = true}]\n',
                        'codebooks = [{codebook = "mul1", expert_bits = "8"}]\n',
                        'codebooks = [{codebook = "", expert_bits = 8}]\n',
                        'codebooks = ["mul1", {codebook = "mul1", expert_bits = 2.3}]\n',   # no whole int16 tile
                        'codebooks = ["mul1", {codebook = "mul1", expert_bits = 8.0}]\n'):
        path.write_text(text.replace(line, replacement))
        with pytest.raises(ValueError, match="invalid recipe field types"):
            cli.Recipe.load(path)


@pytest.fixture(scope="module")
def widths(snapshot, tmp_path_factory):
    return complete(tmp_path_factory.mktemp("widths"), snapshot, WIDTHS, workers=2)


def test_one_pass_writes_a_package_per_expert_width(widths, singles, snapshot):
    recipe, root, output, result, _ = widths
    assert list(result["packages"]) == [NAMES["mul1"], WIDE]
    assert [(row["codebook"], row["expert_bits"]) for row in result["packages"].values()] == [("mul1", 4), ("mul1", 8)]
    narrow, wide = output / NAMES["mul1"], output / WIDE
    for directory, bits in ((narrow, 4), (wide, 8)):
        manifest = json.loads((directory / "cuteafd-mc.json").read_text())
        assert mc_package.mc_manifest.validate(manifest, directory) == manifest
        for view in mc_package.mc_manifest.FILES.values():
            metadata = json.loads((directory / view[2]).read_text())
            assert metadata["meta"]["provenance"]["expert_bits"] == bits
    # The K4 package is the single MUL1 run's, byte for byte outside the provenance metadata.
    _, _, single_output, _, _ = singles["mul1"]
    ours, theirs = files(single_output / NAMES["mul1"]), files(narrow)
    assert ours.keys() == theirs.keys()
    assert {name for name in ours if ours[name] != theirs[name]} <= PROVENANCE_FILES
    # Every core encode and native byte is shared; only the routed experts differ, at their width.
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), [], expert_bits=8)
    plans = {4: plan_of(snapshot, "mul1")[1], 8: writer.Plan(adapter, tiny.Codebook("mul1"))}
    assert plans[4].entries.keys() == plans[8].entries.keys()
    experts = 0
    for key, entry in plans[4].entries.items():
        other = plans[8].entries[key]
        a, b = stored_bytes(narrow, plans[4], entry), stored_bytes(wide, plans[8], other)
        module = plans[4].modules.get(key[1].rsplit(".", 1)[0])
        if module is not None and module.expert:
            if key[1].endswith(".trellis"):      # the codes; sign and scale vectors may coincide
                experts += 1
                assert a != b and len(a) < len(b), key
        else:
            assert a == b, key
    assert experts
    # One calibration: one Hessian per capture; each width's encodes under its own key.
    for path in sorted((root / "journal/layers").iterdir()):
        modules = json.loads(path.read_text())["evidence"]["modules"]
        assert {key.split(":")[0] for key in modules} <= {"mul1", "mul1-k8"}
        for key, value in modules.items():
            if key.startswith("mul1:") and ".experts." not in key:
                assert modules["mul1-k8:" + key[5:]] == value, key


def test_verify_takes_a_package_name_when_a_codebook_has_two(widths, monkeypatch):
    recipe, root, output, _, _ = widths
    tiny.prepare(root, monkeypatch.setattr)
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    with pytest.raises(ValueError, match="name one of the recipe's packages"):
        cli.verify(recipe, root, device="cpu", codebook="mul1")
    for name, bits in ((NAMES["mul1"], 4), (WIDE, 8)):
        report = cli.verify(recipe, root, device="cpu", codebook=name)
        assert report["status"] == "loader-pending" and report["expert_bits"] == bits
        assert report["output"] == str(output / name)
        assert [(row["module"].rsplit(".", 1)[1], row["bits"]) for row in report["golden_decode"]] == [
            ("q_proj", 8), ("q_proj", 6), ("gate_proj", bits)]
        assert json.loads((root / "packages" / name / "verification.json").read_text()) == report


# The scale refit (#780): one pass writes every MCG and MUL1 package without and with the refit, from the same encodes,
# and the FITQ package, whose encode always refits, once.

REFIT = {codebook: NAMES[codebook].replace("-K4-MC", "-K4-REFIT-MC") for codebook in ("mcg", "mul1")}


@pytest.fixture(scope="module")
def refitted(snapshot, tmp_path_factory):
    """The three codebooks with the refit on, beside the same pass with it off, and the encodes each made."""
    runs = {}
    for refit_scales in (0, 2):
        run = complete(tmp_path_factory.mktemp(f"refit{refit_scales}"), snapshot, CODEBOOKS, workers=2,
                       refit_scales=refit_scales)
        runs[refit_scales] = run, collections.Counter(tiny.CALLS)
    return runs


def test_the_recipe_writes_each_package_without_and_with_the_refit(snapshot, tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=["mcg", "fitq"],
                             refit_scales=3)
    recipe = cli.Recipe.load(path)
    rows = cli.packages(recipe, sourcing.SnapshotSource(snapshot), tmp_path / "root")
    assert [(row.codebook, row.name, row.refit, cli._output_key(recipe, row)) for row in rows] == [
        ("mcg", NAMES["mcg"], False, "mcg"), ("mcg", REFIT["mcg"], True, "mcg-refit"),
        ("fitq", NAMES["fitq"], None, "fitq")]
    assert recipe.identity()["refit_scales"] == 3
    path.write_text(path.read_text().replace("refit_scales = 3\n", ""))
    assert [row.refit for row in cli.packages(cli.Recipe.load(path), sourcing.SnapshotSource(snapshot),
                                              tmp_path / "root")] == [None, None]


def test_one_encode_writes_the_package_without_and_with_the_refit(refitted, snapshot):
    (_, _, off_output, off_result, _), off_calls = refitted[0]
    (_, root, output, result, _), calls = refitted[2]
    assert list(result["packages"]) == [name for codebook in CODEBOOKS
                                        for name in (NAMES[codebook], REFIT.get(codebook)) if name]
    assert calls == off_calls and sum(calls.values()) > 0             # no encode twice
    run = json.loads((root / "run.json").read_text())
    for codebook in CODEBOOKS:
        # Without the refit: the off pass's package, byte for byte (records included) outside the provenance.
        plain, off = files(output / NAMES[codebook]), files(off_output / NAMES[codebook])
        assert plain.keys() == off.keys()
        differing = {name for name in plain if plain[name] != off[name]}
        assert differing <= PROVENANCE_FILES and "per-module-errors.csv" not in differing
        if codebook not in REFIT:
            metadata = json.loads((output / NAMES[codebook] / mc_package.mc_manifest.FILES["original"][2]).read_text())
            assert metadata["meta"]["provenance"] == dict(run["provenance"], codebook=codebook, expert_bits=4, **beam(codebook))
            continue
        # With the refit: the same codes and every other byte; only the refitted scale tensors differ.
        adapter, plan = plan_of(snapshot, codebook)
        refit_dir, plain_dir = output / REFIT[codebook], output / NAMES[codebook]
        moved = 0
        for entry in plan.entries.values():
            a, b = stored_bytes(plain_dir, plan, entry), stored_bytes(refit_dir, plan, entry)
            module = entry.name.rsplit(".", 1)
            if module[-1] == "svh" and module[0] in plan.modules:
                moved += a != b
            else:
                assert a == b, entry.name
        assert moved
        manifest = json.loads((refit_dir / "cuteafd-mc.json").read_text())
        assert mc_package.mc_manifest.validate(manifest, refit_dir) == manifest
        for directory, refit in ((plain_dir, False), (refit_dir, True)):
            metadata = json.loads((directory / mc_package.mc_manifest.FILES["original"][2]).read_text())
            assert metadata["meta"]["provenance"] == dict(run["provenance"], codebook=codebook, expert_bits=4,
                                                          scale_refit=refit)
        errors = [(refit_dir / "per-module-errors.csv").read_text(), plain[("per-module-errors.csv")].decode()]
        assert errors[0] != errors[1]
    keys = {key.split(":")[0] for path in (root / "journal/layers").iterdir()
            for key in json.loads(path.read_text())["evidence"]["modules"]}
    assert keys == {*CODEBOOKS, *(f"{codebook}-refit" for codebook in REFIT)}


def test_package_scales_must_match_the_encode():
    tensors = {"svh": torch.ones(2), "trellis": torch.zeros(2), "plain.svh": torch.zeros(2)}
    assert encode.package_tensors(tensors, "refit").keys() == {"svh", "trellis"}
    assert torch.equal(encode.package_tensors(tensors, "plain")["svh"], torch.zeros(2))
    for value, scales in ((tensors, None), ({"svh": torch.ones(2)}, "plain"), ({"svh": torch.ones(2)}, "refit"),
                          (tensors, "both")):
        with pytest.raises(ValueError, match="do not match"):
            encode.package_tensors(value, scales)
    assert encode.package_tensors({"svh": tensors["svh"]}, None) == {"svh": tensors["svh"]}
    record = {"hessian_weighted_relative_error": .9e-3, "module": "m", "codebook": "mul1", "bits": 6,
              "scale_refit": {"status": "ok", "plain": {"hessian_weighted_relative_error": 1e-3}}}
    assert encode.package_record(record, "plain") == {"hessian_weighted_relative_error": 1e-3, "module": "m",
                                                      "codebook": "mul1", "bits": 6}
    assert encode.package_record(record, "refit") is record and encode.package_record(record, None) is record


@pytest.mark.parametrize("bits,error", [(6, encode.ERROR_BARS[6] * 1.01), (6, float("nan")), (4, -1e-9),
                                        (4, float("inf"))])
def test_the_package_without_the_refit_keeps_the_training_error_contract(bits, error):
    """The refitted error passed ``_checked``; the plain one must pass the same check before its package is written,
    as it would in a run with the refit off."""
    record = {"hessian_weighted_relative_error": 1e-4, "module": "m", "codebook": "mul1", "bits": bits,
              "scale_refit": {"status": "ok", "plain": {"hessian_weighted_relative_error": error}}}
    assert encode.package_record(record, "refit") is record
    with pytest.raises(ValueError, match="m mul1 K.* training error outside contract"):
        encode.package_record(record, "plain")


def test_packages_of_one_codebook_and_width_differ_in_their_scales():
    codec, sink = SimpleNamespace(name="mul1"), object()
    for scales in ((None, None), ("refit", "refit"), (None, "plain")):
        outputs = [calibrate.Output(codec, sink, name=f"p{index}", scales=value) for index, value in enumerate(scales)]
        with pytest.raises(ValueError, match="differ in their scales"):
            calibrate.CausalPass(None, None, None, outputs, contract=None, profile=None, device="cpu")
