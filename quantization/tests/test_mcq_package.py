"""The writer, the verifier and the CLI on the small GLM Flash snapshot (CPU).

One complete run through the CLI functions is the reference package. The
kill-mid-layer restart goes through the same writer and must leave every file
of the package byte-identical.
"""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, journal as journaling, naming, probe, source as sourcing, verify, writer
from mcq.adapters import Module, first_units, glm5_flash
import file_layout
import mc_package
import mcq_glm5_flash_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

VIEW_FILES = mc_package.mc_manifest.FILES
SIDECAR = mc_package.mc_manifest.REPLY_REF_FILE
# The package a single-codebook MUL1 recipe writes under its ``output`` (``naming.package_name``).
NAME = "glm5-flash-tiny-MUL1-K4-MC"


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    """A complete run: (recipe, root, the package directory, the package's finalize result)."""
    base = tmp_path_factory.mktemp("reference")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        patch.setattr(probe, "ROUNDS", 1)
        patch.setattr(probe, "EXPERT_ROUNDS", 1)
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "complete" and result["output"] == str(output) and list(result["packages"]) == [NAME]
    assert sorted(path.name for path in output.iterdir()) == [NAME]
    return recipe, root, output / NAME, result["packages"][NAME]


@pytest.fixture
def stubs(monkeypatch, reference):
    tiny.prepare(reference[1], monkeypatch.setattr)


def journal_files(plan, directory=NAME):
    """A package's planned files as the journal names them: under the package directory."""
    return [f"{directory}/{filename}" for filename in plan.files]


def adapter_and_plan(snapshot, **bounds):
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())
    return adapter, writer.Plan(adapter, tiny.Codebook("mul1"), **bounds)


def package_files(output):
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


def test_plan_keeps_whole_layers_per_file_and_never_mixes_stacks(snapshot):
    adapter, plan = adapter_and_plan(snapshot, min_bytes=300_000, max_bytes=700_000)
    by_stack = {}
    for filename in plan.files:
        by_stack.setdefault(plan.stacks[filename], []).append(filename)
    assert set(by_stack) == {"native", "experts", "original", "k8-compact", "k6-compact"}
    assert len(by_stack["experts"]) == 2 and len(by_stack["original"]) > 1      # several files, several layers each
    names = {filename: [name for (_, name), entry in plan.entries.items() if entry.file == filename]
             for filename in plan.files}
    file_layout.require_layout(names, {(filename, name): plan.stacks[filename]
                                       for filename, members in names.items() for name in members})
    for filename in by_stack["experts"]:
        assert len({file_layout.layer_unit(name) for name in names[filename]}) == 1     # one layer's experts per file
    # Inside a file the tensors are contiguous in the order the pass writes them.
    order = {unit: index for index, unit in enumerate(adapter.units())}
    for filename in plan.files:
        rows = sorted((entry for entry in plan.entries.values() if entry.file == filename), key=lambda e: e.offset)
        assert rows[0].offset == len(plan.header(filename))
        assert all(a.offset + a.nbytes == b.offset for a, b in zip(rows, rows[1:]))
        assert rows[-1].offset + rows[-1].nbytes == plan.sizes[filename]
        assert [order[entry.unit] for entry in rows] == sorted(order[entry.unit] for entry in rows)
    assert plan.views == ("original", "k8-compact", "k6-compact") and plan.upstream == "k8-compact"
    # The embedding is read by two units and planned once.
    assert plan.entries["shared", "model.language_model.embed_tokens.weight"].unit == "embed"


def test_package_files_are_safetensors_with_native_bytes_and_planned_packed_tensors(reference, snapshot):
    recipe, root, output, result = reference
    adapter, plan = adapter_and_plan(snapshot)
    assert result["status"] == "complete" and result["weight_files"] == len(plan.files) == 5
    assert {path.name for path in output.glob("*.safetensors")} == set(plan.files) | {SIDECAR}
    # The pass's reply-reference sidecar: indexed nowhere, bound to the source, without the MTP layer.
    manifest = json.loads((output / "cuteafd-mc.json").read_text())
    mc_package.mc_manifest.check_reply_ref_file(output, manifest["reply_ref"])
    assert manifest["reply_ref"]["source"] == manifest["source"] and manifest["reply_ref"]["layers"] == [3, 4]
    assert (output / SIDECAR).read_bytes() == (root / "reply-ref/output" / SIDECAR).read_bytes()
    native = {}
    for shard in snapshot.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as file:
            native.update({name: file.get_tensor(name) for name in file.keys()})
    seen = {}
    for filename in plan.files:
        assert (output / filename).stat().st_size == plan.sizes[filename]
        with safe_open(str(output / filename), framework="pt") as file:
            for name in file.keys():
                seen[filename, name] = file.get_tensor(name)
    assert len(seen) == len(plan.entries)
    for (kind, name), entry in plan.entries.items():
        tensor = seen[entry.file, name]
        if name in native:
            assert adapter.role(name) != "expert" and tensor.dtype == native[name].dtype
            assert torch.equal(tensor.view(torch.uint8), native[name].view(torch.uint8))     # byte for byte
    # Original holds native core weights and the drafter experts.
    original = [name for kind, name in plan.entries if kind == "original"]
    assert sorted(original) == sorted(m.source for m in plan.modules.values() if not m.expert or m.drafter)
    # A packed module read back reconstructs as the codec's serialized reconstruction.
    module = plan.modules["model.language_model.layers.3.mlp.experts.5.down_proj"]
    packed = {suffix: seen[plan.entries["shared", f"{module.name}.{suffix}"].file, f"{module.name}.{suffix}"]
              for suffix in ("trellis", "suh", "svh", "mul1")}
    assert int(packed["mul1"].view(torch.uint32)) == 0x83DCD12D
    restored = tiny.reconstruct(packed, (128, 128))
    assert torch.isfinite(restored).all() and restored.abs().sum() > 0


# GLM Flash MUL1 with dual-view MTP experts (#725). SHA-256 of each view's ``quantization_config`` and of its quantize file with the run's
# provenance taken out. Everything else in a view's config.json is the source config.
MUL1_VIEWS = {
    "original": ("15b9064fd841fd0b656d8d43cc16496637b0ad8b4f4f5fac45a05a1ec13e303d",
                 "cc285722c8d92ee8c8bcd354bc8c67266cfdc7d34a980641d106baf4f40f57fc"),
    "k8-compact": ("97b61110c38913e07bf3b16b6e8dd864d3e57c61bd2e5b023c5000e3ed9d5c89",
                   "8a86de97d1e662678482594062393a3dc038c2e502f39a110aa3bb6d4522c9d3"),
    "k6-compact": ("85b665e8e46379ea2552497f31ec58771df1329c2b57eff39f08b3ab2653bfc0",
                   "f00fc5162f8f5c4ab048a6cf701e532a995762df51af527928be6d44b2efd170"),
}


def without_provenance(value, provenance):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "provenance":
                assert item == provenance
                out[key] = "<run.json provenance>"
            else:
                out[key] = without_provenance(item, provenance)
        return out
    if isinstance(value, list):
        return [without_provenance(item, provenance) for item in value]
    return value


def sha256_json(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_metadata_matches_the_mul1_recipe_and_the_manifest_validates(reference, snapshot):
    recipe, root, output, result = reference
    adapter, plan = adapter_and_plan(snapshot)
    manifest = json.loads((output / "cuteafd-mc.json").read_text())
    assert mc_package.mc_manifest.validate(manifest, output) == manifest
    assert manifest["exl3_codebook"] == dict(name="mul1", multiplier=0x83DCD12D)
    assert "required_features" not in manifest and manifest["original_core_dtype"] == "BF16"
    assert manifest["source"] == dict(repo="test/glm5-flash-tiny", revision=snapshot.name)
    assert file_layout.require_snapshot_layout(output)["stacks"] == [
        "experts", "k6-compact", "k8-compact", "native", "original"]
    # Each package's provenance is the run's with its own codebook.
    provenance = dict(json.loads((root / "run.json").read_text())["provenance"], codebook="mul1", expert_bits=4)
    source = json.loads((snapshot / "config.json").read_text())
    for view in plan.views:
        index, config, quantize, bits = VIEW_FILES[view]
        written = json.loads((output / config).read_text())
        declaration = written.pop("quantization_config")
        assert written["text_config"].pop("quantization_config") == declaration and written == source
        assert (sha256_json(declaration), sha256_json(without_provenance(
            json.loads((output / quantize).read_text()), provenance))) == MUL1_VIEWS[view]
        document = json.loads((output / index).read_text())
        assert document["weight_map"] == plan.weight_map(view)
        assert document["metadata"]["total_size"] == result["view_payload_bytes"][view]
    assert provenance["recipe"]["codebooks"] == ["mul1"] and provenance["contract"]["covariance"].startswith("fp32-products-k128")
    assert provenance["activations"] == provenance["recipe"]["activations"] == calibrate.ACTIVATIONS == "original"
    # MTP: BF16 core in original, packed core in the compact views, eh_proj native in all three.
    mtp = "model.language_model.layers.5."
    maps = {view: json.loads((output / VIEW_FILES[view][0]).read_text())["weight_map"] for view in plan.views}
    assert mtp + "self_attn.o_proj.weight" in maps["original"] and mtp + "self_attn.o_proj.trellis" not in maps["original"]
    for view in ("k8-compact", "k6-compact"):
        assert mtp + "self_attn.o_proj.trellis" in maps[view] and mtp + "self_attn.o_proj.weight" not in maps[view]
    assert all(mtp + "eh_proj.weight" in weights for weights in maps.values())
    for module in (m for m in adapter.modules("layer-05") if m.drafter):
        packed = module.name + ".trellis"
        assert module.source in maps["original"] and packed not in maps["original"]
        assert maps["k8-compact"][packed] == maps["k6-compact"][packed]
        assert all(module.source not in maps[view] for view in ("k8-compact", "k6-compact"))
    # Per-module errors cover every encode once; assets are the source's.
    rows = (output / "per-module-errors.csv").read_text().splitlines()
    assert len(rows) == 1 + sum(len(m.bits) for m in plan.modules.values())
    assert (output / "tokenizer.json").read_bytes() == (snapshot / "tokenizer.json").read_bytes()


def test_no_weight_byte_is_hashed_with_sha256(reference, snapshot, tmp_path, monkeypatch):
    """The manifest's SHA-256 fields cover names, the small metadata files and the reply-ref sidecar only."""
    import hashlib
    recipe, root, output, _ = reference
    hashed, sha256 = [], hashlib.sha256

    class Tracked:
        def __init__(self, data=b""):
            self.state = sha256()
            self.update(data)

        def update(self, data):
            hashed.append(len(data))
            self.state.update(data)

        def hexdigest(self):
            return self.state.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", Tracked)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    tiny.prepare(tmp_path / "root", monkeypatch.setattr)
    other = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    cli.run(other, tmp_path / "root", device="cpu", workers=2, budgets=tiny.BUDGETS)
    metadata = {name for view in VIEW_FILES.values() for name in view[:3]}
    sidecar = (output / SIDECAR).stat().st_size
    assert sorted(size for size in hashed if size > 1024 and size != sidecar) == sorted(
        (output / name).stat().st_size for name in metadata)
    # Worker count and the witness are orchestration: the package is the same.
    assert package_files(tmp_path / "output" / NAME) == package_files(output)


def test_the_sidecar_is_the_stand_alone_pass_s_byte_for_byte(reference, snapshot, tmp_path, stubs):
    """The encode's own sums against ``reply_ref.py run`` over the same records, in one window as the encode's bank."""
    import reply_ref
    _, root, output, _ = reference
    records, manifest = tiny.records(root, None, "calibration")
    reply_ref.source_pass(glm5_flash.Adapter, sourcing.SnapshotSource(snapshot),
                          [torch.tensor(row["input_ids"]) for row in records], tmp_path, corpus_digest="tiny",
                          dataset=manifest["dataset"], device="cpu", window_tokens=1 << 20)
    assert (output / SIDECAR).read_bytes() == (tmp_path / "output" / SIDECAR).read_bytes()
    receipts = [json.loads((at / reply_ref.RECEIPT).read_text()) for at in (root / "reply-ref/output", tmp_path / "output")]
    assert receipts[0] == receipts[1]


@pytest.mark.parametrize("unit,groups,workers", [("layer-05", 1, 1)])
def test_kill_mid_layer_then_restart_through_the_writer_is_byte_identical(reference, snapshot, tmp_path, monkeypatch,
                                                                         unit, groups, workers):
    import shutil
    _, reference_root, reference_output, _ = reference
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    run_root = tmp_path / "root"
    run_root.mkdir()
    shutil.copy(reference_root / "probe.json", run_root / "probe.json")
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(run_root),
               "--workers", str(workers)]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    units = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert frontier["units"] == units[:units.index(unit)]
    # The kill left the open layer's bytes past the committed lengths, and no package metadata.
    for stack in ("original", "k8-compact"):
        filename = next(name for name in frontier["files"] if name.startswith(f"{NAME}/{stack}-"))
        assert (tmp_path / "output" / filename).stat().st_size > frontier["files"][filename]
    assert not (tmp_path / "output" / NAME / "cuteafd-mc.json").exists() and not (tmp_path / "root/run.json").exists()
    tiny.prepare(tmp_path / "root", monkeypatch.setattr)
    resumed = cli.run(cli.Recipe.load(recipe), tmp_path / "root", device="cpu", workers=workers, witness=True,
                      budgets=tiny.BUDGETS)
    assert resumed["status"] == "complete"
    assert package_files(tmp_path / "output" / NAME) == package_files(reference_output)
    layers = lambda r: [json.loads(path.read_text()) | dict(evidence=None)
                        for path in sorted((r / "journal/layers").iterdir())]
    assert layers(tmp_path / "root") == layers(reference_root)
    assert json.loads((tmp_path / "root/journal/frontier.json").read_text())["files"] == \
        json.loads((reference_root / "journal/frontier.json").read_text())["files"]


def test_writer_refuses_bytes_outside_the_plan(reference, snapshot, tmp_path, stubs):
    adapter, plan = adapter_and_plan(snapshot)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(test=1), journal_files(plan))
    sink = writer.Writer(journal, plan, adapter, tiny.Codebook("mul1"), directory=NAME, provenance={})
    name = "model.language_model.layers.0.self_attn.q_proj"
    weight = torch.randn(256, 128).to(torch.bfloat16)
    good = {bits: tiny.quantize_projection(weight, dict(H=torch.eye(128), count=1), bits=bits, seed=0, sigma=0,
                                           device="cpu", codebook="mul1")[0] for bits in (8, 6)}
    with pytest.raises(ValueError, match="encoded at"):
        sink.core("layer-00", name, {8: good[8]}, {8: {}})
    with pytest.raises(ValueError, match="planned I16"):
        sink.core("layer-00", name, {8: dict(good[8], trellis=good[8]["trellis"][:1]), 6: good[6]}, {8: {}, 6: {}})
    with pytest.raises(ValueError, match="differ from the plan"):
        sink.core("layer-00", name, {8: dict(good[8], fitq_srow=good[8]["svh"]), 6: good[6]}, {8: {}, 6: {}})
    # The k_proj tensors lie after q_proj in the K8 file: writing them first is refused.
    with pytest.raises(ValueError, match="out of the planned order"):
        sink.core("layer-00", name.replace("q_proj", "k_proj"), good, {8: {}, 6: {}})
    with pytest.raises(ValueError, match="left .* bytes"):
        sink.seal("layer-00")
    with pytest.raises(ValueError, match="complete pass"):
        sink.finalize()
    journal.close()
    with pytest.raises(ValueError, match="different file plan"):
        writer.Writer(journaling.Journal(tmp_path / "j2", tmp_path / "o2", dict(test=1), journal_files(plan)[:-1]),
                      plan, adapter, tiny.Codebook("mul1"), directory=NAME, provenance={})


class Fitq(tiny.Codebook):
    """A codebook with its own code names, a marker that is not a multiplier and an extra tensor."""
    extra_suffixes = ("fitq_srow",)

    def code(self, bits):
        return {4: "fitq_t4", 6: "fitq_q4k6", 8: "fitq_plain8"}[bits]

    def marker(self, bits):
        return "fitq", bits

    def extra_specs(self, inputs, outputs, bits):
        return {"fitq_srow": ("F32", [outputs])}


def test_fitq_is_planned_from_the_registry_and_declared_as_the_mc_format_defines_it(snapshot, tmp_path):
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())
    module = Module("m", 128, 200, (4,), expert=True)
    assert writer.packed_specs(Fitq("fitq"), module, 4) == {
        "trellis": ("I16", [8, 16, 64]), "suh": ("F16", [1, 128]), "svh": ("F16", [2, 128]), "fitq": ("I32", []),
        "fitq_srow": ("F32", [256])}
    assert writer.codebook_fields(Fitq("fitq"), 6) == {"codebook": "fitq_q4k6"}
    assert writer.codebook_fields(tiny.Codebook("mcg"), 6) == {"mcg_multiplier": 0xCBAC1FED}
    assert writer.required_features(Fitq("fitq")) == ["exl3-codebook-fitq"]
    assert writer.required_features(tiny.Codebook("mul1")) == []
    plan = writer.Plan(adapter, Fitq("fitq"))
    name = "model.language_model.layers.4.mlp.experts.0.gate_proj"
    assert plan.entries["shared", name + ".fitq_srow"].nbytes == 4 * 128
    assert plan.total_bytes > writer.Plan(adapter, tiny.Codebook("mul1")).total_bytes
    # The fork's FITQ plugin names its extra tensor without stating its geometry: the format defines it.
    Plugin = type("Plugin", (tiny.Codebook,), dict(extra_suffixes=("fitq_srow",), code=Fitq.code, marker=Fitq.marker))
    assert writer.packed_specs(Plugin("fitq"), module, 4) == writer.packed_specs(Fitq("fitq"), module, 4)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(test=1), journal_files(plan, "fitq"))
    sink = writer.Writer(journal, plan, adapter, Fitq("fitq"), directory="fitq", provenance={})
    # Metadata is built before the first byte; no weight file is written yet (only the package directory).
    assert [path.relative_to(tmp_path / "output") for path in (tmp_path / "output").rglob("*")] == [Path("fitq")]
    journal.close()
    manifest = json.loads(sink._metadata[mc_package.mc_manifest.MANIFEST])
    assert manifest["required_features"] == ["exl3-codebook-fitq"] and "exl3_codebook" not in manifest
    for view in plan.views:
        index, config_name, quantize, bits = VIEW_FILES[view]
        config = json.loads(sink._metadata[config_name])
        metadata = json.loads(sink._metadata[quantize])
        for declaration in (config["quantization_config"], metadata):
            assert declaration["codebook"] == "fitq" and "codebook_multiplier" not in declaration
        storage = metadata["tensor_storage"]
        expert = storage["model.language_model.layers.4.mlp.experts.0.gate_proj"]
        assert expert["codebook"] == "fitq_t4" and "mcg_multiplier" not in expert and "mul1_multiplier" not in expert
        assert set(expert["stored_tensors"]) == {f"model.language_model.layers.4.mlp.experts.0.gate_proj.{suffix}"
                                                 for suffix in ("trellis", "suh", "svh", "fitq", "fitq_srow")}
        core = [entry for name, entry in storage.items() if ".mlp.experts." not in name]
        assert (view == "original") == (not core)
        assert all(entry["codebook"] == {8: "fitq_plain8", 6: "fitq_q4k6"}[bits] for entry in core)
    # A codebook geometry that disagrees with the format, or an extra tensor the format lacks, is refused.
    wrong = Fitq("fitq")
    wrong.extra_specs = lambda inputs, outputs, bits: {"fitq_srow": ("F16", [outputs])}
    with pytest.raises(ValueError, match="differs from the MC format"):
        writer.Plan(adapter, wrong)
    unknown = Fitq("fitq")
    unknown.extra_suffixes = ("fitq_srow", "fitq_scale2")
    with pytest.raises(ValueError, match="not in the MC format"):
        writer.Plan(adapter, unknown)
    with pytest.raises(ValueError, match="core widths"):
        writer.Plan(glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), [], core_widths=(8, 5)), tiny.Codebook("mul1"))


def planner(path, refuse=None):
    """A stand-in ``cuteafd`` that answers ``plan`` like the loader and records its commands."""
    path.write_text(f"""#!{sys.executable}
import json, sys
open({str(path) + ".log"!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
view = sys.argv[sys.argv.index("--core-view") + 1]
print(json.dumps(dict(fits=view != {refuse!r}, config_error=None, missing_shards=[], numerics_deviations=[])))
""")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class Decode(tiny.Codebook):
    """A plugin decode in the engine reference's own tile layout."""

    def decode_tiles(self, packed, bits):
        import numpy as np
        tiles = verify.engine_reference(self).decode_tiles(packed.numpy().tobytes(), bits)
        return torch.from_numpy(tiles.transpose(1, 0, 2).reshape(16, 128).astype(np.float16))


@pytest.mark.parametrize("bits,code", [(4, "fitq_t4"), (8, "fitq_plain8")])
def test_fitq_golden_decode_compares_the_fork_decode_with_the_engine_fitq_oracle(bits, code):
    """FITQ has its own engine oracle (``fitq_trellis``): the quantizer's golden tile and random
    tiles decode to the same FP32 format values through it and through the pinned fork."""
    import base64
    import numpy as np
    codebook = encode.fork.codebook("fitq")
    reference = verify.engine_reference(codebook)
    assert type(reference).__name__ == "FitqReference" and reference.dtype == "float32"
    path = verify.REPOSITORY / "third_party/sparkinfer/tests/_reference/data/mc_fitq_golden_decode.json"
    golden = json.loads(path.read_text())["decode"][code]
    tile = base64.b64decode(golden["tile_int16_b64"])
    raw = tile + np.random.default_rng(bits).integers(0, 256, 7 * 32 * bits, dtype=np.uint8).tobytes()
    expected = reference.decode_tiles(raw, bits)
    if bits == 8:
        codes = np.frombuffer(base64.b64decode(golden["q_i16_b64"]), dtype="<i2").astype(np.float32)
        values = codes
    else:
        codes = np.frombuffer(base64.b64decode(golden["q_u8_b64"]), dtype=np.uint8).astype(np.float32)
        values = (codes - np.float32(28.5)) * np.array([0x3DF62ACF], dtype="<u4").view("<f4")[0]
    placed = reference.oracle.tile_matrix(torch.from_numpy(values.copy()).reshape(1, 256))[0].numpy()
    assert expected.dtype == np.float32 and expected.shape == (8, 16, 16)
    assert np.array_equal(expected[0].view(np.uint32), placed.view(np.uint32))
    actual = verify.plugin_tiles(codebook, raw, bits, "cpu")
    assert actual.dtype == np.float32 and np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
    # One flipped stored bit is a different tile.
    flipped = bytearray(raw)
    flipped[5] ^= 1
    assert not np.array_equal(verify.plugin_tiles(codebook, bytes(flipped), bits, "cpu")[0], expected[0])


def test_fitq_golden_decode_of_the_six_bit_code():
    """``fitq_q4k6``: the quantizer's golden tiles and random ones decode to the same FP32 values through SparkInfer's
    reference decoder and the pinned fork, and as ``fitq_t6``, which shares the tile width, to others."""
    import numpy as np
    codebook = encode.fork.codebook("fitq")
    reference = verify.engine_reference(codebook)
    assert codebook.code(6) == reference.code(6) == "fitq_q4k6"
    golden = reference.oracle.q4k6_golden()
    assert (golden["code"], golden["marker"]) == ("fitq_q4k6", codebook.marker(6)[1])
    raw = golden["trellis_i16"] + np.random.default_rng(6).integers(0, 256, 8 * 32 * 6, dtype=np.uint8).tobytes()
    for start in range(0, len(raw), 8 * 32 * 6):
        group = raw[start:start + 8 * 32 * 6]
        expected = reference.decode_tiles(group, 6)
        assert expected.dtype == np.float32 and expected.shape == (8, 16, 16)
        assert np.array_equal(verify.plugin_tiles(codebook, group, 6, "cpu").view(np.uint32), expected.view(np.uint32))
        t6 = reference.oracle.format_weight(reference.oracle.tile_matrix(reference.oracle.decode_codes(group, "fitq_t6")),
                                            torch.ones((), dtype=torch.float32), "fitq_t6").numpy()
        assert not np.array_equal(t6, expected)


@pytest.mark.parametrize("bits,code", [(2, "fitq_q3k2"), (3, "fitq_q3k3"), (2.5, "fitq_q3k2p5")])
def test_fitq_q_golden_decode_takes_the_codebooks_code_not_the_tile_width(bits, code):
    """The FITQ Q codes share the t2 / t3 tile widths (#796): the engine oracle decodes the code
    FITQp writes at that width (Q3), bit for bit with the pinned fork's decode, never the SyAv
    code a width lookup would pick."""
    import numpy as np
    codebook = encode.fork.codebook("fitq")
    reference = verify.engine_reference(codebook)
    assert type(reference).__name__ == "FitqReference" and reference.code(bits) == code
    raw = np.random.default_rng(int(10 * bits)).integers(0, 256, int(8 * 32 * bits), dtype=np.uint8).tobytes()
    expected = reference.decode_tiles(raw, bits)
    assert expected.dtype == np.float32 and expected.shape == (8, 16, 16)
    actual = verify.plugin_tiles(codebook, raw, bits, "cpu")
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
    if isinstance(bits, int):
        syav = reference.oracle.format_weight(
            reference.oracle.tile_matrix(reference.oracle.decode_codes(raw, f"fitq_t{bits}")),
            torch.ones((), dtype=torch.float32), f"fitq_t{bits}").numpy()
        assert not np.array_equal(syav, expected)


@pytest.mark.parametrize("bits,code", [(2.5, "fitq_q3k2p5"), (3.5, "fitq_q2k3p5"), (4.5, "fitq_q3k4p5"), (5, "fitq_q3k5"),
                                       (5.5, "fitq_q3k5p5")])
def test_the_tool_reference_decodes_every_stream_code_as_the_pinned_fork_does(bits, code):
    """The stream codes of the pinned fork's ``fitq`` codebook, decoded from the format document (``fitq_reference``) and
    by the fork, bit for bit: random tiles with an all-zero and an all-ones tile among them."""
    import numpy as np
    from mcq import fitq_reference
    codebook = encode.fork.codebook("fitq")
    assert codebook.code(bits) == code and code in fitq_reference.CODES
    size = int(32 * bits)
    raw = bytearray(np.random.default_rng(int(10 * bits)).integers(0, 256, 8 * size, dtype=np.uint8).tobytes())
    raw[:size], raw[size:2 * size] = bytes(size), b"\xff" * size
    expected = fitq_reference.decode_tiles(bytes(raw), code)
    assert expected.dtype == np.float32 and expected.shape == (8, 16, 16)
    assert np.array_equal(verify.plugin_tiles(codebook, bytes(raw), bits, "cpu").view(np.uint32), expected.view(np.uint32))
    assert np.array_equal(verify.engine_reference(codebook).decode_tiles(bytes(raw), bits).view(np.uint32),
                          expected.view(np.uint32))


def test_a_q3k2p5_package_never_decodes_as_t2p5():
    """2.5 bits shares its 40-int16 tile with the SyAv ``fitq_t2p5``: the storage record and the marker name the Q code,
    and every decoder is chosen by that name, never by the tile size."""
    import numpy as np
    from mcq import fitq_reference
    codebook = encode.fork.codebook("fitq")
    assert codebook.code(2.5) == "fitq_q3k2p5" and writer.codebook_fields(codebook, 2.5) == {"codebook": "fitq_q3k2p5"}
    assert int(codebook.marker_tensors(2.5)["fitq"]) == 10325
    raw = np.random.default_rng(25).integers(0, 256, 8 * 80, dtype=np.uint8).tobytes()
    q3 = fitq_reference.decode_tiles(raw, "fitq_q3k2p5")
    reference = verify.engine_reference(codebook)
    assert np.array_equal(reference.decode_tiles(raw, 2.5).view(np.uint32), q3.view(np.uint32))
    syav = reference.oracle.format_weight(reference.oracle.tile_matrix(reference.oracle.decode_codes(raw, "fitq_t2p5")),
                                          torch.ones((), dtype=torch.float32), "fitq_t2p5").numpy()
    assert not np.array_equal(syav, q3)


@pytest.mark.parametrize("bits,code", [(2, "fitq_q3k2"), (3, "fitq_q3k3")])
def test_fitq_golden_decode_uses_the_encoding_codebooks_unit(bits, code, monkeypatch):
    """A Q code's unit is the codebook's (#802): the engine oracle takes it from there, whatever default it has."""
    import dataclasses
    import numpy as np
    codebook = encode.fork.codebook("fitq")
    assert codebook.code(bits) == code
    raw = np.random.default_rng(bits).integers(0, 256, 8 * 32 * bits, dtype=np.uint8).tobytes()
    shipped = verify.engine_reference(codebook).decode_tiles(raw, bits)
    table = dict(codebook.codes)
    table[bits] = dataclasses.replace(table[bits], unit=0.25)
    monkeypatch.setattr(codebook, "codes", table, raising=False)
    changed = verify.engine_reference(codebook).decode_tiles(raw, bits)
    assert not np.array_equal(changed, shipped)
    assert np.array_equal(changed.view(np.uint32), verify.plugin_tiles(codebook, raw, bits, "cpu").view(np.uint32))


# codes.json as MCQ wrote it for the FITQp K2 and K3 (Q3 pair) packages before fitq_q4k6; a K4 package has none.
FITQP_CODES_JSON = b"""{
 "codes": [
  {
   "name": "fitq_q3k2",
   "code_id": 1032,
   "value": "q3",
   "K": 2,
   "delta": 0,
   "centre": 22.5,
   "unit": 0.1328258514404297
  },
  {
   "name": "fitq_q3k3",
   "code_id": 1033,
   "value": "q3",
   "K": 3,
   "delta": 8,
   "centre": 26.5,
   "unit": 0.11967027932405472
  }
 ]
}
"""


@pytest.mark.parametrize("expert_bits,stored", [(2, {"codes.json": FITQP_CODES_JSON}), (3, {"codes.json": FITQP_CODES_JSON}),
                                                (4, {})])
def test_the_six_bit_code_leaves_codes_json_as_it_was(expert_bits, stored):
    """Experts at 2, 3 or 4 bits beside the 8- and 6-bit core: the same bytes, or no file, as before fitq_q4k6. The split
    codes state no unit, so none of them may appear in the file."""
    modules = [SimpleNamespace(bits=(expert_bits,)), SimpleNamespace(bits=(8, 6))]
    assert writer.fitq_codes(encode.fork.codebook("fitq"), modules) == stored


def test_a_package_with_fitq_q_codes_carries_the_codebooks_units(snapshot, tmp_path):
    """``codes.json`` (#802): K2 and K3 packages list both Q codes of the encoding codebook with its own units, other
    packages have none, the writer emits it and verification compares it."""
    import numpy as np
    codebook = encode.fork.codebook("fitq")
    modules = lambda *widths: [SimpleNamespace(bits=tuple(widths))]
    files = writer.fitq_codes(codebook, modules(2))
    assert files == writer.fitq_codes(codebook, modules(3)) and list(files) == [writer.FITQ_CODES] == ["codes.json"]
    rows = json.loads(files["codes.json"])["codes"]
    assert [(row["name"], row["code_id"], row["value"], row["K"], row["delta"], row["centre"]) for row in rows] == [
        ("fitq_q3k2", 1032, "q3", 2, 0, 22.5), ("fitq_q3k3", 1033, "q3", 3, 8, 26.5)]
    assert [np.float32(row["unit"]).view(np.uint32).item() for row in rows] == [
        codebook.codes[2].unit_bits, codebook.codes[3].unit_bits] == [0x3E080380, 0x3DF515B1]
    # The SparkInfer oracle's codes.json describes the codes with the same fields and values.
    oracle = verify._reference_module("fitq_trellis.py").q_codes_json()["codes"]
    assert rows == [row for row in oracle if row["name"] in ("fitq_q3k2", "fitq_q3k3")]
    for other, widths in ((codebook, (4,)), (codebook, (2.5,)), (codebook, (8, 6)), (tiny.Codebook("mul1"), (2,))):
        assert writer.fitq_codes(other, modules(*widths)) == {}
    # The writer adds it to the package metadata; verification refuses a changed, missing or stray file.
    adapter, _ = adapter_and_plan(snapshot)
    book = Fitq("fitq")
    book.codes = {4: codebook.codes[2], 6: codebook.codes[6], 8: codebook.codes[8]}      # the tiny plan's K4 stands in
    with pytest.raises(ValueError, match=r"fitq_q3 codes only at K\[2\]"):      # one width of the pair has no unit
        writer.fitq_codes(book, modules(4))
    assert writer.fitq_codes(book, modules(8, 6)) == {}
    book.codes[3] = codebook.codes[3]
    plan = writer.Plan(adapter, book)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(test=1), journal_files(plan, "fitq"))
    sink = writer.Writer(journal, plan, adapter, book, directory="fitq", provenance={})
    journal.close()
    stored = sink._metadata["codes.json"]
    assert [row["name"] for row in json.loads(stored)["codes"]] == ["fitq_q3k2", "fitq_q3k3"]
    path = tmp_path / "codes.json"
    path.write_bytes(stored)
    verify._fitq_codes(tmp_path, plan, book)
    path.write_bytes(stored.replace(b"0.13", b"0.12"))
    with pytest.raises(ValueError, match="differs from the encoding codebook"):
        verify._fitq_codes(tmp_path, plan, book)
    with pytest.raises(ValueError, match="without FITQ Q codes"):
        verify._fitq_codes(tmp_path, plan, Fitq("fitq"))
    path.unlink()
    with pytest.raises(ValueError, match="differs from the encoding codebook"):
        verify._fitq_codes(tmp_path, plan, book)
    verify._fitq_codes(tmp_path, plan, Fitq("fitq"))


def test_golden_decode_compares_in_the_reference_dtype(reference, snapshot):
    """A reference that declares FP32 values refuses a plugin that returns F16, even with equal values."""
    _, _, output, _ = reference
    adapter, plan = adapter_and_plan(snapshot)
    module = plan.modules["model.language_model.layers.0.self_attn.q_proj"]
    plugin = Decode("mul1")
    native = verify.engine_reference(plugin)
    wide = SimpleNamespace(dtype="float32", comparison="wide", decode_tiles=native.decode_tiles)
    with pytest.raises(ValueError, match="golden decode differs"):
        verify.golden_decode(plan, plugin, output, module, 8, device="cpu", reference=wide)
    assert verify.golden_decode(plan, plugin, output, module, 8, device="cpu")["comparison"] == \
        "plugin-F16-vs-engine-reference-exact"


def test_verify_measures_heldout_bars_and_checks_the_package_on_all_four_views(reference, snapshot, tmp_path,
                                                                               stubs, monkeypatch):
    recipe, root, output, _ = reference
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    tool = planner(tmp_path / "cuteafd")
    report = cli.verify(recipe, root, device="cpu", planner=tool, plan_arguments=["--layout", "--rtx", "2"])
    assert report["status"] == "passed" == json.loads((root / "packages" / NAME / "verification.json").read_text())["status"]
    assert not (root / "verification.json").exists()
    assert (report["codebook"], report["repo"], report["output"]) == ("mul1", f"{naming.ORGANIZATION}/{NAME}", str(output))
    adapter, plan = adapter_and_plan(snapshot)
    measured = {(row["module"], row["bits"]) for row in report["heldout"]}
    core = {(m.name, bits) for unit in first_units(adapter) for m in adapter.modules(unit) if not m.expert for bits in m.bits}
    assert core <= measured and len(report["heldout"]) == len(core) + 3 * 3      # one expert in each routed kind
    for row in report["heldout"]:
        assert 0 < row["heldout_nmse"] <= row["heldout_bar"] == encode.ERROR_BARS[row["bits"]]
        assert row["heldout_rows"] > 0
    experts = [row for row in report["heldout"] if row["bits"] == 4]
    assert {row["module"].rsplit(".", 1)[1] for row in experts} == {"gate_proj", "up_proj", "down_proj"}
    checked = report["package"]
    assert checked["views"] == ["original", "k8-compact", "k6-compact"] and checked["fp8_source"] == "original"
    native = sum(extent.nbytes for name, extent in adapter.inventory.items() if adapter.role(name) != "expert")
    assert checked["source_bytes_compared"] == native and checked["source_comparison"] == "sampled"
    assert [(row["module"].rsplit(".", 1)[1], row["bits"]) for row in report["golden_decode"]] == [
        ("q_proj", 8), ("q_proj", 6), ("gate_proj", 4)]
    commands = [json.loads(line) for line in Path(str(tool) + ".log").read_text().splitlines()]
    assert [command[command.index("--core-view") + 1] for command in commands] == [
        "original", "k8-compact", "k6-compact", "fp8-compact"]
    assert all(command[:2] == ["plan", str(output)] and "--require-ready" in command and "--rtx" in command
               for command in commands)
    # Without a planner the loader check is pending, never passed; a refused view fails.
    assert cli.verify(recipe, root, device="cpu")["status"] == "loader-pending"
    with pytest.raises(ValueError, match="fp8-compact view is not ready"):
        cli.verify(recipe, root, device="cpu", planner=planner(tmp_path / "refusing", refuse="fp8-compact"))


def corrupt(path, offset, size=1):
    with path.open("r+b") as file:
        file.seek(offset)
        data = bytes(value ^ 0x55 for value in file.read(size))
        file.seek(offset)
        file.write(data)


def test_every_storage_record_is_the_planned_modules_at_its_width(reference, snapshot, tmp_path, monkeypatch):
    """Each view's tensor_storage holds exactly the modules the view plans, each the record of its planned width."""
    _, _, output, _ = reference
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    adapter, plan = adapter_and_plan(snapshot)
    codebook = Decode("mul1")
    verify._storage_records(output, plan, codebook)
    quantize = VIEW_FILES["k8-compact"][2]
    routed = "model.language_model.layers.3.mlp.experts.0.down_proj"
    for name, change, message in (
            ("width", lambda d: d[routed].update(bits_per_weight=6), f"k8-compact {routed}: the storage record"),
            ("missing", lambda d: d.pop(routed), "k8-compact tensor_storage differs from the planned modules")):
        changed = tmp_path / name
        shutil.copytree(output, changed)
        document = json.loads((changed / quantize).read_text())
        change(document["tensor_storage"])
        (changed / quantize).write_text(json.dumps(document))
        with pytest.raises(ValueError, match=message):
            verify._storage_records(changed, plan, codebook)


def test_verify_fails_closed_on_changed_bytes(reference, snapshot, tmp_path, stubs, monkeypatch):
    import shutil
    recipe, root, output, _ = reference
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    adapter, plan = adapter_and_plan(snapshot)
    codebook = Decode("mul1")

    def copy(name):
        target = tmp_path / name
        shutil.copytree(output, target)
        return target

    changed = copy("original")
    entry = plan.entries["original", "lm_head.weight"]
    corrupt(changed / entry.file, entry.offset + entry.nbytes - 1)
    with pytest.raises(ValueError, match="lm_head.weight differs from the source bytes"):
        verify.package(adapter, plan, codebook, changed)
    changed = copy("marker")
    entry = plan.entries["k6-compact", "model.language_model.layers.5.mlp.shared_experts.up_proj.mul1"]
    corrupt(changed / entry.file, entry.offset)
    with pytest.raises(ValueError, match="K6 codebook marker differs"):
        verify.package(adapter, plan, codebook, changed)
    changed = copy("index")
    document = json.loads((changed / "model.k8.safetensors.index.json").read_text())
    document["weight_map"].pop("lm_head.svh")
    (changed / "model.k8.safetensors.index.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="metadata digest mismatch"):
        verify.package(adapter, plan, codebook, changed)
    changed = copy("stray")
    (changed / "extra-00001-of-00001.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="unplanned or missing weight files"):
        verify.package(adapter, plan, codebook, changed)
    # Held-out bars read the packed bytes: a damaged trellis is outside its bar.
    changed = copy("packed")
    entry = plan.entries["k8-compact", "model.language_model.layers.0.self_attn.v_proj.trellis"]
    corrupt(changed / entry.file, entry.offset, entry.nbytes // 2)
    with pytest.raises(ValueError, match="v_proj K8 held-out NMSE .* exceeds 0.0001"):
        verify.heldout(adapter, plan, encode.ForkCodec("mul1"), changed, root / "heldout", device="cpu")
    # The golden decode compares the plugin with the engine reference on real tiles.
    module = plan.modules["model.language_model.layers.0.self_attn.q_proj"]
    broken = Decode("mul1")
    broken.decode_tiles = lambda packed, bits: Decode.decode_tiles(broken, packed, bits) + 1
    with pytest.raises(ValueError, match="golden decode differs"):
        verify.golden_decode(plan, broken, output, module, 8, device="cpu")
    exhaustive = verify.package(adapter, plan, codebook, output, exhaustive=True)
    assert exhaustive["source_comparison"] == "exhaustive"


def test_a_mix_names_its_codebook_without_a_table_of_its_own_width(snapshot, tmp_path):
    """A table entry states a width of its own, which the mix's target would replace in the name and provenance."""
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebook="fitq")
    text, mixed = path.read_text(), "expert_widths = [3, 4]\nexpert_target = 3.25\n"
    path.write_text(mixed + text)
    assert cli.Recipe.load(path).variants() == [("fitq", 3.25)]
    path.write_text(mixed + text.replace('codebooks = ["fitq"]', 'codebooks = [{codebook = "fitq", expert_bits = 4}]'))
    with pytest.raises(ValueError, match="named without a table of its own width"):
        cli.Recipe.load(path)


def test_recipe_is_exactly_the_documented_fields(snapshot, tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    recipe = cli.Recipe.load(path)
    assert recipe.identity() == dict(adapter="glm5_flash", codebooks=["mul1"], expert_bits=4, core_widths=[8, 6],
                                     panel_revision=tiny.PANEL, activations="original", long_context="full")
    assert recipe.contract().covariance == "fp32-products-k128-fp64-sum-fp32-storage-v1"
    text = path.read_text()
    for change, message in (('workers = 4\n' + text, "exactly these keys"),
                            (text.replace('codebooks = ["mul1"]\n', ""), "exactly these keys"),
                            (text.replace("[8, 6]", "[8, 8]"), "invalid recipe field types"),
                            (text + "window_bytes = 1\n", "may pin"),
                            (text.replace('covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"\n', ""),
                             "pins covariance and host_class")):
        path.write_text(change)
        with pytest.raises(ValueError, match=message):
            cli.Recipe.load(path)
    for value, message in (("-1", "number of rounds"), ("true", "number of rounds"), ("1.5", "number of rounds")):
        path.write_text(f"refit_scales = {value}\n" + text)
        with pytest.raises(ValueError, match=message):
            cli.Recipe.load(path)
    path.write_text("refit_scales = 0\n" + text)
    assert cli.Recipe.load(path).identity() == recipe.identity()      # off: the same runs as before the option
    path.write_text("refit_scales = 4\n" + text)
    assert cli.Recipe.load(path).identity() == dict(recipe.identity(), refit_scales=4)
    path.write_text(text.replace("k128", "k2048"))
    with pytest.raises(ValueError, match="unknown covariance contract"):
        cli.Recipe.load(path).contract()


@pytest.mark.parametrize("given, used", [("cuda", "cuda:0"), (torch.device("cuda"), "cuda:0"), ("cuda:1", "cuda:1"),
                                         ("cpu", "cpu")])
def test_every_command_resolves_a_bare_cuda_to_an_indexed_device(tmp_path, monkeypatch, given, used):
    """``torch.cuda.set_device`` refuses a device without an index, long after the run took the GPU. Every command caps
    that device's memory before anything else."""
    from mcq import probe
    seen = []
    recipe = SimpleNamespace(output=tmp_path / "out", adapter="x", expert_widths=None, contract=lambda: SimpleNamespace(host_class="rtx"))
    monkeypatch.setattr(cli, "_run", lambda recipe, root, device, *rest: seen.append(device))
    monkeypatch.setattr(cli, "_verify", lambda recipe, root, device, *rest: seen.append(device))
    monkeypatch.setattr(probe, "run", lambda *args, device, **rest: seen.append(device))

    class Adapter:
        prompts, audit = [], dict

        def __init__(self, source, prompts):
            pass

        def units(self):
            return ["embed"]

        def read_plan(self, unit):
            return []
    for name, value in (("_source", None), ("_pass", (None, None, [], {}, Adapter(None, []))), ("_identity", {}),
                        ("_options", {}), ("_admit_memory", None)):
        monkeypatch.setattr(cli, name, lambda *args, value=value, **options: value)
    monkeypatch.setattr(cli.profiles, "limit_gpu", lambda device, share: seen.append((str(device), share)))
    cli.run(recipe, tmp_path, device=given)
    cli.verify(recipe, tmp_path, device=given, gpu_share=.5)
    cli.probe(recipe, tmp_path, device=given)
    assert seen[::2] == [(used, .80), (used, .5), (used, .80)] and list(map(str, seen[1::2])) == [used] * 3


def test_the_gpu_memory_limit_is_in_the_provenance_and_not_in_the_identity(reference, snapshot, tmp_path, stubs, monkeypatch):
    limit = dict(share=.8, cap_bytes=8, device_bytes=10, allocator="x")
    monkeypatch.setattr(cli.profiles, "limit_gpu", lambda device, share: limit)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    root, output = tmp_path / "root", tmp_path / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))
    tiny.prepare(root, monkeypatch.setattr)
    cli.run(recipe, root, device="cpu", layers=1, budgets=tiny.BUDGETS)
    run = json.loads((root / "run.json").read_text())
    assert run["provenance"]["gpu_memory"] == limit
    assert "gpu_memory" not in json.dumps(json.loads((root / "journal/identity.json").read_text()))
    assert "gpu_memory" not in json.loads((reference[1] / "run.json").read_text())["provenance"]     # no GPU


def test_attention_outputs_in_host_memory_give_the_same_package(reference, snapshot, tmp_path, monkeypatch):
    """A discrete card's host keeps them in memory when it has room; the tiny runs otherwise take the unified profile."""
    admit, scratch, memory = cli._admit, journaling.Journal.scratch, []
    monkeypatch.setattr(cli, "_admit", lambda *arguments: (admit(*arguments)[0], True, False))
    monkeypatch.setattr(journaling.Journal, "scratch", lambda self, unit, name, **options: (
        memory.append((name, options)), scratch(self, unit, name, **options))[1])
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    root, output = tmp_path / "root", tmp_path / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))
    tiny.prepare(root, monkeypatch.setattr)
    cli.run(recipe, root, device="cpu", workers=2, witness=True, budgets=tiny.BUDGETS)
    assert ("attention", dict(memory=True)) in memory
    ours, theirs = package_files(output / NAME), package_files(reference[2])
    assert ours.keys() == theirs.keys() and all(ours[name] == theirs[name] for name in ours if name.endswith(".safetensors"))
    for path in sorted((root / "journal/layers").iterdir()):
        ours, theirs = (json.loads((base / "journal/layers" / path.name).read_text())["evidence"]
                        for base in (root, reference[1]))
        assert all(ours[key] == theirs[key] for key in ours if key != "prefetch")


def test_run_needs_an_admission_and_the_same_identity(reference, snapshot, tmp_path, monkeypatch):
    import shutil
    root, output = tmp_path / "root", tmp_path / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))
    tiny.prepare(root, monkeypatch.setattr)
    shutil.copytree(root, tmp_path / "pilot")
    with pytest.raises(MemoryError, match="unified RAM cannot admit"):
        cli.run(recipe, root, device="cpu", budgets=dict(tiny.BUDGETS, mem_available=(10 << 30) + (1 << 20)))
    assert not (root / "probe.json").exists() and not (root / "probe").exists()      # refused before the probe allocates
    with pytest.raises(sourcing.InsufficientDisk, match="cannot hold"):
        cli.run(recipe, root, device="cpu", budgets=dict(tiny.BUDGETS, disk_free=1 << 20))
    assert not (root / "probe.json").exists()                                       # nor does the probe run before this
    assert not any(output.rglob("*.safetensors"))
    # A pilot over the leading layers: sealed units, no package, held-out bars only.
    root = tmp_path / "pilot"
    shutil.copy(reference[1] / "probe.json", root / "probe.json")
    audit = cli.audit(recipe, root, layers=2)
    assert audit["views"] == ["original", "k8-compact", "k6-compact"] and audit["working_set"]["disk"]["edge"] > 0
    assert list(audit["packages"]) == [NAME]
    assert set(audit["packages"][NAME]["stacks"]) == {"native", "original", "k8-compact", "k6-compact"}
    result = cli.run(recipe, root, device="cpu", layers=2, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "pilot" and result["units"] == ["embed", "layer-00", "layer-01"]
    assert not (output / NAME / "cuteafd-mc.json").exists() and not (root / "reply-ref/output").exists()
    evidence = json.loads((root / "journal/layers/00002.json").read_text())["evidence"]
    assert evidence["frontier"] and len(evidence["hessians"]) == 4 and len(evidence["modules"]) == 7
    report = cli.verify(recipe, root, device="cpu", layers=2)
    assert report["status"] == "pilot-passed" and "package" not in report
    assert {row["module"].split(".")[3] for row in report["heldout"]} == {"0"}         # one kind so far
    # The same root with another unit list, or another recipe, is a different journal identity.
    with pytest.raises(journaling.IdentityMismatch):
        cli.run(recipe, root, device="cpu", budgets=tiny.BUDGETS)
    other = cli.Recipe.load(tiny.write_recipe(tmp_path / "other.toml", snapshot, output, minimum=128))
    with pytest.raises(journaling.IdentityMismatch):
        cli.run(other, root, device="cpu", layers=2, budgets=tiny.BUDGETS)
    for layers in (None, 1):
        with pytest.raises(ValueError, match="needs a finished run of the same source"):
            cli.verify(recipe, root, device="cpu", layers=layers)
    with pytest.raises(ValueError, match="needs a finished run of the same source"):
        cli.verify(other, root, device="cpu", layers=2)


def test_command_line_reads_one_recipe_and_prints_one_json_result(reference, snapshot, tmp_path, stubs, capsys,
                                                                  monkeypatch):
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, reference[2].parent)
    cli.main(["audit", "--recipe", str(recipe), "--root", str(reference[1])])
    report = json.loads(capsys.readouterr().out)
    assert report["tensors"]["drafter"] == 3 * tiny.EXPERTS
    assert report["tensors"]["expert"] == 2 * 3 * tiny.EXPERTS and report["output_bytes"] == sum(
        path.stat().st_size for path in reference[2].glob("*.safetensors") if path.name != SIDECAR)
    cli.main(["verify", "--recipe", str(recipe), "--root", str(reference[1]), "--device", "cpu"])
    assert json.loads(capsys.readouterr().out)["status"] == "loader-pending"
    with pytest.raises(SystemExit):
        cli.main(["corpus", "--recipe", str(recipe), "--root", str(tmp_path / "root")])
    with pytest.raises(SystemExit):
        cli.main(["publish", "--recipe", str(recipe), "--root", str(tmp_path / "root")])


def test_a_probe_receipt_binds_recipe_contract_pins_corpus_code_and_card(reference, snapshot, tmp_path, monkeypatch):
    """A run takes the receipt in its root when it belongs to the same numbers on the same card, else it probes."""
    import shutil
    from mcq import probe
    _, reference_root, _, _ = reference
    root, output, runs = tmp_path / "root", tmp_path / "output", []
    tiny.prepare(root, monkeypatch.setattr)
    shutil.copy(reference_root / "probe.json", root / "probe.json")
    monkeypatch.setattr(probe, "run", lambda *args, binding, **options: runs.append(binding))
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))

    def probes(recipe=recipe, **options):
        runs.clear()
        cli.probe(recipe, root, device="cpu", budgets=tiny.BUDGETS, **options)
        return len(runs)
    assert probes() == 0
    # The recipe's contract, widths and codebook, and the worker count.
    for change in (dict(minimum=128), dict(codebook="mcg")):
        assert probes(cli.Recipe.load(tiny.write_recipe(tmp_path / "other.toml", snapshot, output, **change))) == 1
    (tmp_path / "other.toml").write_text((tmp_path / "recipe.toml").read_text().replace("[8, 6]", "[8]"))
    assert probes(cli.Recipe.load(tmp_path / "other.toml")) == 1 and probes(workers=3) == 1
    # The fork pin, the adapter's vendor pin, a numeric source file, the corpus and the card.
    digest = journaling.file_digest
    for target, name, value in (
            (cli_fork(), "pin", lambda: dict(revision="other", source_tree_sha256="0")),
            (glm5_flash.Adapter, "pins", lambda self: dict(transformers=dict(revision="other"))),
            (journaling, "file_digest",
             lambda path: "0" * 32 if Path(path).name == "modeling_glm5_next.py" else digest(path)),
            (journaling, "file_digest", lambda path: "0" * 32 if Path(path).name == "rotation.py" else digest(path)),
            (cli.profiles, "limit_gpu", lambda device, share: dict(cap_bytes=1))):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert probes() == 1, name
    manifest = (root / "corpus/manifest.json").read_text()
    (root / "corpus/manifest.json").write_text(manifest.replace("agentic", "agentic2"))
    assert probes() == 1
    (root / "corpus/manifest.json").write_text(manifest)
    # Another output path or pilot length is not a numeric input.
    runs.clear()
    assert cli.run(recipe, root, device="cpu", layers=1, budgets=tiny.BUDGETS)["status"] == "pilot" and not runs
    assert cli.verify(recipe, root, device="cpu", layers=1)["status"] == "pilot-passed"
    # The pins are in the journal identity too: a resume across a Transformers change is refused.
    identity = json.loads((root / "journal/identity.json").read_text())["identity"]
    assert identity["recipe"]["pins"] == glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []).pins()
    assert {"rotation.py", "glm5_flash.py", "modeling_glm5_next.py",
            "configuration_glm5_next.py"} <= identity["numeric_files"].keys()


def test_a_journal_of_other_rotation_rules_is_not_resumed(reference, snapshot, tmp_path, monkeypatch):
    root = tmp_path / "root"
    tiny.prepare(root, monkeypatch.setattr)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    run = lambda: cli.run(recipe, root, device="cpu", layers=1, budgets=tiny.BUDGETS)
    create = journaling.numeric_identity
    # A journal from before ``rotation.py`` was a numeric file, then one made with another ``rotation.py``.
    with monkeypatch.context() as patch:
        patch.setattr(journaling, "numeric_identity", lambda *, numeric_files, **rest: create(
            numeric_files=[path for path in numeric_files if Path(path).name != "rotation.py"], **rest))
        assert run()["status"] == "pilot"
    with pytest.raises(journaling.IdentityMismatch, match="a resume needs the same identity"):
        run()
    other = tmp_path / "other/rotation.py"
    other.parent.mkdir()
    other.write_text(Path(cli.rotating.__file__).read_text().replace("MAX = 4096", "MAX = 2048"))
    shutil.rmtree(root / "journal")
    shutil.rmtree(tmp_path / "output")
    with monkeypatch.context() as patch:
        patch.setattr(cli.rotating, "__file__", str(other))
        assert run()["status"] == "pilot"
    with pytest.raises(journaling.IdentityMismatch, match="a resume needs the same identity"):
        run()


def cli_fork():
    from mcq import fork
    return fork


@pytest.mark.parametrize("layers", [0, -1, tiny.LAYERS, tiny.LAYERS + 1, tiny.LAYERS + 2, tiny.LAYERS + 3, True])
def test_a_pilot_is_strictly_shorter_than_the_decoder_and_never_a_package(reference, snapshot, tmp_path, stubs,
                                                                         layers):
    """The unit list also holds embed, head and the drafter: ``--layers`` up to its length must
    not select the whole pass and finalize a package under a pilot's name."""
    _, reference_root, _, _ = reference
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    units = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert len(units) == tiny.LAYERS + 3
    for command in (lambda: cli.run(recipe, reference_root, device="cpu", layers=layers, budgets=tiny.BUDGETS),
                    lambda: cli.verify(recipe, reference_root, device="cpu", layers=layers),
                    lambda: cli.audit(recipe, reference_root, layers=layers)):
        with pytest.raises(ValueError, match=f"--layers must be between 1 and {tiny.LAYERS - 1}"):
            command()
    assert not (tmp_path / "output").exists()


def test_the_longest_pilot_stops_before_the_last_decoder_layer(snapshot):
    recipe = SimpleNamespace(core_widths=(8, 6), expert_bits=4)
    source = sourcing.SnapshotSource(snapshot)
    units = cli._pilot(glm5_flash.Adapter, source, recipe, tiny.LAYERS - 1)
    assert units == ["embed", *[f"layer-{i:02d}" for i in range(tiny.LAYERS - 1)]]
    assert not glm5_flash.Adapter(source, [], units=units).complete
    assert cli._pilot(glm5_flash.Adapter, source, recipe, None) is None


@pytest.mark.parametrize("mode", ["windowed", "full"])
def test_the_corpus_renders_long_documents_the_way_the_recipe_asks(tmp_path, monkeypatch, mode):
    """Whole documents by default, through an adapter that declares it computes them (Qwen4, #836); windows only for
    a pinned older recipe. The run reads the prepared corpus in the same mode, or the loader refuses it."""
    import panel_corpus
    from mcq import adapters

    family = type("Family", (), {"chat": {}, "whole_documents": True})
    seen = []
    monkeypatch.setattr(adapters, "load", lambda name: family)
    monkeypatch.setattr(cli, "_source", lambda recipe: SimpleNamespace(snapshot=tmp_path, repo="org/model",
                                                                       revision="0" * 40))
    monkeypatch.setattr(panel_corpus, "prepare_panel_corpus", lambda *args, **options: (
        seen.append(("prepare", options["long_context_mode"])), dict(dataset={}, components={}))[1])
    monkeypatch.setattr(panel_corpus, "panel_pin", lambda revision: SimpleNamespace(revision="r", repo_id="d"))
    monkeypatch.setattr(panel_corpus, "load_token_records", lambda corpus, split, **options: (
        seen.append(("load", options["long_context_mode"])), [])[1])
    recipe = SimpleNamespace(adapter="family", panel_revision="r", long_context=mode)
    cli.corpus(recipe, tmp_path, tmp_path / "panel")
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "manifest.json").write_text(json.dumps(dict(dataset=dict(revision="r", repo_id="d"))))
    cli._records(tmp_path, recipe, "calibration")
    assert seen == [("prepare", mode), ("load", mode)]


def test_whole_documents_need_an_adapter_that_declares_them(tmp_path):
    """A recipe in full mode (the default) with an adapter that has not declared whole-document calibration is
    refused, naming the adapter; windowed mode still reads it."""
    recipe = tmp_path / "recipe.toml"
    tiny.write_recipe(recipe, tmp_path, tmp_path / "out")
    loaded = cli.Recipe.load(recipe)
    assert loaded.long_context == "full" and loaded.identity()["long_context"] == "full"
    undeclared = SimpleNamespace(whole_documents=False)
    with pytest.raises(ValueError, match="adapter glm5_flash does not declare whole-document calibration"):
        cli.long_context_mode(loaded, undeclared)
    from dataclasses import replace
    assert cli.long_context_mode(replace(loaded, long_context="windowed"), undeclared) == "windowed"
    assert cli.long_context_mode(loaded, glm5_flash.Adapter) == "full"
    recipe.write_text('long_context = "whole"\n' + recipe.read_text())
    with pytest.raises(ValueError, match="long_context is one of full, windowed"):
        cli.Recipe.load(recipe)


@pytest.mark.parametrize("widths,names", [((3, 3.5), ["fitq_q3k3", "fitq_q2k3p5", "fitq_t4"]), ((3, 4), ["fitq_q3k3", "fitq_t4"])])
def test_a_mix_records_both_codes_and_checks_each_width(widths, names):
    """The 3.5-bit code's own reference agrees bit for bit with the pinned fork's decoder; the engine does not know it yet."""
    import numpy as np
    codec = encode.ForkCodec("fitq")
    reference = verify.engine_reference(codec.codebook)
    recipe = SimpleNamespace(core_widths=(6, 8), expert_bits=4)
    stored = lambda *bits: SimpleNamespace(modules={str(i): SimpleNamespace(expert=True, bits=(b,)) for i, b in enumerate(bits)})
    record = cli._code_record(recipe, codec, stored(*widths, 4))      # the drafter's experts at expert_bits
    assert record["expert_code"] == [dict(name=name, beam=1024) for name in names]
    assert ("engine_decode_check" in record) == (3.5 in widths)
    # Without experts at expert_bits (no drafter, or a pilot before it) the record names only the mix's widths.
    alone = cli._code_record(recipe, codec, stored(*widths))
    assert alone["expert_code"] == [dict(name=codec.codebook.code(bits), beam=1024) for bits in widths]
    assert "expert_code" not in cli._code_record(recipe, codec, SimpleNamespace(modules={}))
    for bits in widths:
        raw = np.random.default_rng(35).integers(0, 256, 8 * int(32 * bits), dtype=np.uint8).tobytes()
        expected = reference.decode_tiles(raw, bits)
        assert np.array_equal(verify.plugin_tiles(codec.codebook, raw, bits, "cpu").view(np.uint32), expected.view(np.uint32))
    modules = {str(bits): SimpleNamespace(expert=True, bits=(bits,)) for bits in (widths[1], *widths)}
    assert [bits for _, bits in verify.golden_modules(SimpleNamespace(modules=modules))] == list(widths)
