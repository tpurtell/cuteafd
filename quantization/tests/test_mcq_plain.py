"""The plain mixed-format package (D1 #515) on a small FP8-origin snapshot (CPU).

The source has an FP8 block-scaled core (``weight_scale_inv``), FP8 routed
experts with their scales, an FP8 MTP layer whose experts stay native, and
BF16 embeddings, norms, router and head. The writer stores the routed experts
in EXL3 and every other tensor byte for byte; the experts' FP8 scales leave
with their weights.
"""
import json
from pathlib import Path
import shutil
import stat
import struct
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import (allocate, calibrate, cli, file_layout, journal as journaling, naming, plain, source as sourcing, verify,
                 writer)
from mcq.adapters import Module, glm5_flash
import mcq_glm5_flash_tiny as tiny

HIDDEN, VOCAB, EXPERTS, TOP_K, GROUP, LAYERS = 128, 64, 4, 2, 2, 3       # layers 1-2 routed, layer 3 the MTP layer
PARTS = ("gate_proj", "up_proj", "down_proj")
NATIVE_QC = dict(quant_method="fp8", activation_scheme="dynamic", weight_block_size=[128, 128])
PREFIX = "model.layers."


def fp8(name, out_features, in_features, generator, tensors):
    """An FP8 block-scaled projection: E4M3 weight and one F32 scale per 128x128 block."""
    tensors[name + ".weight"] = torch.randn(out_features, in_features, generator=generator).to(torch.float8_e4m3fn)
    tensors[name + ".weight_scale_inv"] = torch.rand(-(-out_features // 128), -(-in_features // 128),
                                                     generator=generator) / 50 + 1e-3


def write_safetensors(path, tensors):
    header, payload = {}, bytearray()
    codes = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3"}
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = dict(dtype=codes[tensor.dtype], shape=list(tensor.shape),
                            data_offsets=[len(payload), len(payload) + len(raw)])
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + payload)


def write_snapshot(root, seed=17):
    """Two shards and an index in an HF cache layout, so the source names its repo and revision."""
    root.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    tensors = {"model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=g).to(torch.bfloat16)}
    for layer in range(LAYERS + 1):
        prefix = f"{PREFIX}{layer}."
        tensors[prefix + "input_layernorm.weight"] = (1 + torch.randn(HIDDEN, generator=g) / 20).to(torch.bfloat16)
        fp8(prefix + "self_attn.q_proj", 256, HIDDEN, g, tensors)
        if layer == 0:
            for part in PARTS:
                fp8(f"{prefix}mlp.{part}", *((HIDDEN, 256) if part == "down_proj" else (256, HIDDEN)), g, tensors)
            continue
        tensors[prefix + "mlp.gate.weight"] = torch.randn(EXPERTS, HIDDEN, generator=g).to(torch.bfloat16)
        for expert in range(EXPERTS):
            for part in PARTS:
                fp8(f"{prefix}mlp.experts.{expert}.{part}", HIDDEN, HIDDEN, g, tensors)
    fp8(f"{PREFIX}{LAYERS}.eh_proj", HIDDEN, 2 * HIDDEN, g, tensors)
    tensors["model.norm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = torch.randn(VOCAB, HIDDEN, generator=g).to(torch.bfloat16)
    names = list(tensors)
    shards = {"model-00001-of-00002.safetensors": names[:len(names) // 2],
              "model-00002-of-00002.safetensors": names[len(names) // 2:]}
    for shard, members in shards.items():
        write_safetensors(root / shard, {name: tensors[name] for name in members})
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata={}, weight_map={name: shard for shard, members in shards.items() for name in members})))
    (root / "config.json").write_text(json.dumps(dict(
        architectures=["PlainTinyForCausalLM"], model_type="plain_tiny", hidden_size=HIDDEN,
        num_hidden_layers=LAYERS, quantization_config=NATIVE_QC)))
    (root / "tokenizer.json").write_text('{"model": "tiny"}')
    return root


class Adapter:
    """The geometry side of a plain-recipe adapter: roles, units, read plan, modules."""
    name = "plain_tiny"
    assets = ("tokenizer.json",)
    complete = True

    def __init__(self, source):
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())

    def units(self):
        return ["embed", *[f"layer-{i:02d}" for i in range(LAYERS)], "head", f"layer-{LAYERS:02d}"]

    def _layer(self, unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    def _routed(self, layer):
        return layer is not None and 0 < layer < LAYERS

    def role(self, name):
        parts = name.split(".")
        routed = name.startswith(PREFIX) and self._routed(int(parts[2])) and ".mlp.experts." in name
        return "expert" if routed else "native"

    def _owner(self, name):
        if name.startswith(PREFIX):
            return f"layer-{int(name.split('.')[2]):02d}"
        return "embed" if name == "model.embed_tokens.weight" else "head"

    def modules(self, unit):
        layer = self._layer(unit)
        if not self._routed(layer):
            return []
        return [Module(f"{PREFIX}{layer}.mlp.experts.{expert}.{part}", HIDDEN, HIDDEN, (4,), expert=True)
                for expert in range(EXPERTS) for part in PARTS]

    def expert_groups(self, unit):
        """GLM Flash's expert stages, which ``allocate.matrices`` reads each matrix's role from."""
        if not self._routed(self._layer(unit)):
            return None
        return calibrate.ExpertSpec(count=EXPERTS, top_k=TOP_K, width=HIDDEN, group_size=GROUP,
                                    stages=glm5_flash.EXPERT_STAGES)

    def read_plan(self, unit):
        core = sorted((extent for name, extent in self.inventory.items()
                       if self._owner(name) == unit and self.role(name) != "expert"),
                      key=lambda extent: (extent.file, extent.offset))
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        layer = self._layer(unit)
        if self._routed(layer):
            for start in range(0, EXPERTS, GROUP):
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start}", tuple(
                    self.inventory[f"{PREFIX}{layer}.mlp.experts.{expert}.{part}.{leaf}"]
                    for expert in range(start, start + GROUP) for part in PARTS
                    for leaf in ("weight", "weight_scale_inv")), unit))
        return plan

    def expert_patterns(self):
        return [r"^model\.layers\.(?:1|2)\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"]

    def view_config(self, view, config, index):
        assert view == "plain"
        return config


def dequantized(lease, name):
    """FP8 dequant from the lease's raw bytes (MCQ's FP8 read path is L4b's)."""
    raw = lambda leaf, dtype: torch.frombuffer(bytearray(lease.raw(f"{name}.{leaf}")), dtype=dtype)
    weight = raw("weight", torch.float8_e4m3fn).reshape(HIDDEN, HIDDEN).float()
    scale = raw("weight_scale_inv", torch.float32).reshape(1, 1)
    return (weight * scale.repeat_interleave(128, 0)[:weight.shape[0]]
            .repeat_interleave(128, 1)[:, :weight.shape[1]]).to(torch.bfloat16)


def build(adapter, output, root, codebook, mix=None):
    """Write the whole package through the writer, as the causal pass does, into its named
    directory under ``output``. ``mix`` (``allocate.Split``): each layer's experts take its layout's widths."""
    plan = writer.Plan(adapter, codebook, mix=mix)
    for layer, rows in ({} if mix is None else mix.layers).items():
        plan.decide(mix.check(layer, {row.name: mix.layout()[row.name] for row in rows}))
    name = naming.package_name(adapter.source.repo, codebook.name, 4, mc=False)
    journal = journaling.Journal(root / "journal", output, dict(test="plain"),
                                 [f"{name}/{filename}" for filename in plan.files])
    sink = writer.Writer(journal, plan, adapter, codebook, directory=name, provenance=dict(schema="test"))
    groups = [group for unit in adapter.units() for group in adapter.read_plan(unit)]
    with adapter.source.open(groups, root / "prefetch") as prefetcher:
        for unit in adapter.units():
            for index, group in enumerate(adapter.read_plan(unit)):
                lease = prefetcher.take(group.id)
                if index == 0:
                    sink.original(unit, lease)
                else:
                    packed, metrics = {}, []
                    for module in adapter.modules(unit):
                        if any(extent.name == module.name + ".weight" for extent in group.extents):
                            weight, bits = dequantized(lease, module.name), plan.modules[module.name].bits[0]
                            packed[module.name] = tiny.quantize_projection(
                                weight, dict(H=torch.eye(HIDDEN), count=1), bits=bits, seed=0, sigma=0, device="cpu",
                                codebook=codebook.name)[0]
                            metrics.append(dict(module=module.name, bits=bits))
                    sink.experts(unit, index - 1, packed, metrics)
                lease.release()
            sink.seal(unit)
            journal.seal(unit)
    result = sink.finalize()
    journal.close()
    return plan, result


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    base = tmp_path_factory.mktemp("plain")
    snapshot = write_snapshot(base / "hub/models--test--plain-tiny/snapshots/89abcdef0123456789abcdef0123456789abcdef")
    adapter = Adapter(sourcing.SnapshotSource(snapshot))
    plan, result = build(adapter, base / "output", base / "root", tiny.Codebook("mul1"))
    assert result["output"] == str(base / "output" / "plain-tiny-MUL1-K4")
    return adapter, plan, result, base / "output" / "plain-tiny-MUL1-K4"


def copy(output, target):
    shutil.copytree(output, target)
    return target


def rewrite(package, *, drop=(), add=None):
    """Re-serialize a package's weight files without ``drop`` and with ``add`` (name -> (file, raw
    tensor)), and its index to match."""
    inventory = sourcing.SnapshotSource(package).inventory()
    files = {}
    for name, extent in inventory.items():
        if name not in drop:
            with open(package / extent.file, "rb") as handle:
                handle.seek(extent.offset)
                data = handle.read(extent.nbytes)
            files.setdefault(extent.file, {})[name] = (extent.dtype, list(extent.shape), data)
    for name, (filename, extent, data) in (add or {}).items():
        files.setdefault(filename, {})[name] = (extent.dtype, list(extent.shape), data)
    for filename, members in files.items():
        header, payload = {}, b""
        for name, (dtype, shape, data) in members.items():
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(payload), len(payload) + len(data)])
            payload += data
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        (package / filename).write_bytes(struct.pack("<Q", len(text)) + text + payload)
    index = json.loads((package / writer.PLAIN_INDEX).read_text())
    index["weight_map"] = {name: filename for filename, members in files.items() for name in members}
    (package / writer.PLAIN_INDEX).write_text(json.dumps(index))


def source_raw(adapter, name):
    extent = adapter.inventory[name]
    with open(adapter.source.snapshot / extent.file, "rb") as handle:
        handle.seek(extent.offset)
        return extent, handle.read(extent.nbytes)


def test_plain_plan_keeps_the_native_core_with_its_scales_and_drops_expert_scales(made):
    adapter, plan, _, _ = made
    assert plan.plain and plan.views == () and plan.upstream is None
    assert {kind for kind, _ in plan.entries} == {"shared"}
    assert set(plan.stacks.values()) == {"native", "experts"}
    kept = {name for name in adapter.inventory if adapter.role(name) == "native"}
    stored = {name for _, name in plan.entries}
    assert kept <= stored and not any(name in stored for name in adapter.inventory if adapter.role(name) == "expert")
    assert f"{PREFIX}0.self_attn.q_proj.weight_scale_inv" in stored                         # core scales stay
    assert f"{PREFIX}{LAYERS}.mlp.experts.0.up_proj.weight_scale_inv" in stored              # so do the MTP's
    assert f"{PREFIX}1.mlp.experts.0.up_proj.weight_scale_inv" not in stored                # routed ones leave
    assert all(module.expert for module in plan.modules.values()) and len(plan.modules) == 2 * EXPERTS * 3
    assert plan.weight_map() == {name: entry.file for (_, name), entry in plan.entries.items()}
    # Several small files: the layout rule holds, whole layers per file, never two stacks in one.
    small = writer.Plan(adapter, tiny.Codebook("mul1"), min_bytes=60_000, max_bytes=150_000)
    names = {filename: [name for (_, name), entry in small.entries.items() if entry.file == filename]
             for filename in small.files}
    assert len(small.files) > 2
    file_layout.require_layout(names, {(filename, name): small.stacks[filename]
                                       for filename, members in names.items() for name in members})


def test_plain_package_has_no_mc_files_and_declares_the_native_fp8_core(made):
    adapter, plan, result, output = made
    assert result["kind"] == "plain" and result["weight_files"] == len(plan.files)
    assert not (output / "cuteafd-mc.json").exists() and not list(output.glob("model.k*.safetensors.index.json"))
    assert not list(output.glob("quantize_config.k*.json"))
    assert sorted(result["metadata_files"]) == sorted(
        ["config.json", "model.safetensors.index.json", "quantize_config.json", "per-module-errors.csv",
         "tokenizer.json"])
    config = json.loads((output / "config.json").read_text())
    metadata = json.loads((output / "quantize_config.json").read_text())
    declaration = config.pop("quantization_config")
    assert declaration == dict(quant_method="exl3", format="exl3", checkpoint_format="exl3", bits=4,
                               per_module_metadata="quantize_config.json:tensor_storage", codebook="mul1",
                               codebook_multiplier=0x83DCD12D, native_quantization_config=NATIVE_QC)
    source = json.loads((adapter.source.snapshot / "config.json").read_text())
    source.pop("quantization_config")
    assert config == source
    assert {key: metadata[key] for key in declaration} == declaration and "core_bits" not in metadata
    assert set(metadata["tensor_storage"]) == set(plan.modules)
    assert metadata["retained_native_tensors"].keys() == {
        name for name in adapter.inventory if adapter.role(name) == "native"}
    assert file_layout.require_snapshot_layout(output)["stacks"] == ["core", "experts"]
    discovered = plain.discover(output)
    assert discovered.summary()["expert_bits"] == [4] and discovered.summary()["codebook"] == "mul1"
    assert discovered.native.keys() == metadata["retained_native_tensors"].keys()


def test_verify_checks_every_native_byte_and_agrees_with_the_writer(made, tmp_path):
    adapter, plan, _, output = made
    checked = verify.plain_package(adapter, plan, tiny.Codebook("mul1"), output)
    native = sum(extent.nbytes for name, extent in adapter.inventory.items() if adapter.role(name) == "native")
    assert checked["source"]["native_bytes_compared"] == native and checked["source"]["comparison"] == "exhaustive"
    assert checked["source"]["dropped_expert_weights"] == checked["source"]["dropped_expert_scales"] == 2 * EXPERTS * 3
    assert checked["writer"]["storage_records"] == len(plan.modules)
    # One cuteafd plan, without a core view.
    tool = planner(tmp_path / "cuteafd")
    assert verify.loader_plain(output, tool, ["--layout", "--rtx", "2"])["exit_code"] == 0
    commands = [json.loads(line) for line in Path(str(tool) + ".log").read_text().splitlines()]
    assert commands == [["plan", str(output), "--layout", "--rtx", "2", "--json", "--require-ready"]]
    with pytest.raises(ValueError, match="plain package is not ready"):
        verify.loader_plain(output, planner(tmp_path / "refusing", ready=False))


def test_a_mixed_width_plain_package_passes_verify(made, tmp_path):
    """Routed experts at two widths: the writer declares the lower one, and verify agrees with every record."""
    adapter, codebook = made[0], tiny.Codebook("mul1")
    mix = allocate.Split((4, 6), 5, allocate.matrices(adapter), codebook)
    plan, result = build(adapter, tmp_path / "output", tmp_path / "root", codebook, mix=mix)
    widths = [module.bits[0] for module in plan.modules.values()]
    assert widths.count(6) == widths.count(4) == len(widths) // 2
    checked = verify.plain_package(adapter, plan, codebook, Path(result["output"]))
    assert checked["writer"]["storage_records"] == len(plan.modules)
    declared = json.loads((Path(result["output"]) / plain.PLAIN_QUANTIZE).read_text())
    assert {entry["bits_per_weight"] for entry in declared["tensor_storage"].values()} == {4, 6}


def test_the_pilot_check_reads_any_plain_package_with_its_source(made, tmp_path, monkeypatch):
    from mcq import fork
    adapter, plan, _, output = made
    monkeypatch.setattr(fork, "codebook", tiny.Codebook)
    report = plain.check(output, adapter.source.snapshot, planner=planner(tmp_path / "cuteafd"))
    assert report["status"] == "passed" and report["layout"]["violations"] == 0
    assert report["layout"]["rule"].startswith("advisory")
    assert report["discovered"]["fp8_native"] == sum(
        extent.dtype == "F8_E4M3" for name, extent in adapter.inventory.items() if adapter.role(name) == "native")
    assert plain.check(output, adapter.source.snapshot)["status"] == "loader-pending"
    plain.main(["--package", str(output), "--source", str(adapter.source.snapshot), "--report",
                str(tmp_path / "report.json")])
    assert json.loads((tmp_path / "report.json").read_text())["source"]["comparison"] == "exhaustive"


def test_discovery_fails_closed(made, tmp_path):
    adapter, plan, _, output = made
    routed, core = f"{PREFIX}1.mlp.experts.0.gate_proj", f"{PREFIX}0.self_attn.q_proj"
    weights = plan.entries["shared", core + ".weight"].file
    cases = [
        (lambda p: (p / "cuteafd-mc.json").write_text("{}"), "not a plain package"),
        (lambda p: edit(p, "quantize_config.json", lambda d: d.pop("native_quantization_config")),
         "disagree at native_quantization_config"),
        (lambda p: edit(p, "config.json", lambda d: d["quantization_config"].update(core_bits=8)),
         "declares no core width"),
        (lambda p: edit(p, "config.json", lambda d: d["quantization_config"].update(codebook="fitq")),
         "unsupported EXL3 codebook"),
        (lambda p: edit(p, "quantize_config.json", lambda d: d.update(codebook="fitq")),
         "unsupported EXL3 codebook"),
        (lambda p: rewrite(p, add={routed + ".weight_scale_inv":
                                   (weights, *source_raw(adapter, routed + ".weight_scale_inv"))}),
         "quantized modules keep native tensors"),
        (lambda p: rewrite(p, drop={core + ".weight_scale_inv"}), "needs exactly one block-scale companion"),
        (lambda p: rewrite(p, drop={core + ".weight"}), "has no native FP8 weight"),
        (lambda p: rewrite(p, drop={routed + ".mul1"}), "missing, foreign or stored twice"),
        (lambda p: edit(p, "quantize_config.json",
                        lambda d: d["tensor_storage"][routed]["stored_tensors"][routed + ".svh"].update(shape=[64])),
         "differs from its storage record"),
        (lambda p: (p / "extra.safetensors").write_bytes(b""), "weight files differ from the index"),
    ]
    for index, (change, message) in enumerate(cases):
        package = copy(output, tmp_path / str(index))
        change(package)
        with pytest.raises(ValueError, match=message):
            plain.discover(package)


def edit(package, name, change):
    document = json.loads((package / name).read_text())
    change(document)
    (package / name).write_text(json.dumps(document))


def test_source_and_writer_checks_fail_closed(made, tmp_path):
    adapter, plan, _, output = made
    codebook = tiny.Codebook("mul1")
    changed = copy(output, tmp_path / "bytes")
    entry = plan.entries["shared", f"{PREFIX}{LAYERS}.mlp.experts.3.down_proj.weight_scale_inv"]
    with (changed / entry.file).open("r+b") as handle:
        handle.seek(entry.offset + entry.nbytes - 1)
        last = handle.read(1)
        handle.seek(entry.offset + entry.nbytes - 1)
        handle.write(bytes([last[0] ^ 0x55]))
    with pytest.raises(ValueError, match="down_proj.weight_scale_inv differs from the source bytes"):
        plain.compare_source(plain.discover(changed), adapter.source)
    with pytest.raises(ValueError, match="native tensors differ from the source tensors the adapter keeps"):
        changed = copy(output, tmp_path / "dropped")
        rewrite(changed, drop={"model.norm.weight"})
        verify.plain_package(adapter, plan, codebook, changed)
    changed = copy(output, tmp_path / "geometry")
    name = f"{PREFIX}2.mlp.experts.1.up_proj"
    edit(changed, "quantize_config.json", lambda d: d["tensor_storage"][name].update(in_features=256))
    with pytest.raises(ValueError, match="the writer's storage record"):
        plain.writer_agreement(plain.discover(changed), adapter.document, codebook)
    changed = copy(output, tmp_path / "declaration")
    for document in ("config.json", "quantize_config.json"):
        edit(changed, document, lambda d: (d.get("quantization_config", d)).update(
            native_quantization_config=dict(NATIVE_QC, weight_block_size=[64, 64])))
    with pytest.raises(ValueError, match="the writer declares"):
        plain.writer_agreement(plain.discover(changed), adapter.document, codebook)
    with pytest.raises(ValueError, match="the package is mul1, not mcg"):
        plain.writer_agreement(plain.discover(output), adapter.document, tiny.Codebook("mcg"))


def test_source_comparison_keeps_the_package_and_source_files_apart(made, tmp_path):
    """A package weight file named like a source shard is still read from the package."""
    adapter, plan, _, output = made
    native = plan.entries["shared", "model.norm.weight"].file
    shard = adapter.inventory["model.norm.weight"].file
    assert native != shard and (adapter.source.snapshot / shard).exists()
    package = copy(output, tmp_path / "renamed")
    (package / native).rename(package / shard)
    index = json.loads((package / writer.PLAIN_INDEX).read_text())
    index["weight_map"] = {name: shard if filename == native else filename
                           for name, filename in index["weight_map"].items()}
    (package / writer.PLAIN_INDEX).write_text(json.dumps(index))
    assert (package / shard).read_bytes() != (adapter.source.snapshot / shard).read_bytes()
    discovered = plain.discover(package)
    assert plain.compare_source(discovered, adapter.source)["native_bytes_compared"] == sum(
        extent.nbytes for name, extent in adapter.inventory.items() if adapter.role(name) == "native")
    extent = discovered.native["model.norm.weight"]
    with (package / shard).open("r+b") as handle:
        handle.seek(extent.offset)
        first = handle.read(1)
        handle.seek(extent.offset)
        handle.write(bytes([first[0] ^ 0x55]))
    with pytest.raises(ValueError, match="model.norm.weight differs from the source bytes"):
        plain.compare_source(plain.discover(package), adapter.source)


def test_verify_binds_storage_and_retained_metadata_to_the_plan_and_source(made, tmp_path):
    adapter, plan, _, output = made
    codebook = tiny.Codebook("mul1")
    name = f"{PREFIX}1.mlp.experts.2.down_proj"
    changed = copy(output, tmp_path / "storage")
    edit(changed, "quantize_config.json", lambda d: d["tensor_storage"][name].update(out_features=96))
    with pytest.raises(ValueError, match="emitted storage record differs from the planned"):
        verify.plain_package(adapter, plan, codebook, changed)
    changed = copy(output, tmp_path / "retained")
    edit(changed, "quantize_config.json",
         lambda d: d["retained_native_tensors"]["model.norm.weight"].update(shape=[64]))
    with pytest.raises(ValueError, match="retained_native_tensors differs from the source tensors"):
        verify.plain_package(adapter, plan, codebook, changed)


def test_a_plain_recipe_needs_an_adapter_without_a_quantized_core(snapshot_glmf, tmp_path):
    """``core_widths = []`` is the plain recipe; an MC adapter refuses it in the plan."""
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot_glmf, tmp_path / "output")
    path.write_text(path.read_text().replace("core_widths = [8, 6]", "core_widths = []"))
    recipe = cli.Recipe.load(path)
    assert recipe.core_widths == () and recipe.identity()["core_widths"] == []
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot_glmf), [], core_widths=recipe.core_widths)
    with pytest.raises(ValueError, match="plain package keeps every core tensor native"):
        cli._plan(recipe, adapter, tiny.Codebook("mul1"))
    mc = cli.Recipe.load(tiny.write_recipe(tmp_path / "mc.toml", snapshot_glmf, tmp_path / "output"))
    with pytest.raises(ValueError, match=r"core widths \[8, 6\] but the adapter plans no quantized core"):
        cli._plan(mc, Adapter(sourcing.SnapshotSource(write_snapshot(tmp_path / "plain"))), tiny.Codebook("mul1"))


def test_a_plain_plan_refuses_a_core_role_and_a_core_module(made):
    adapter = made[0]

    class CoreRole(Adapter):
        def role(self, name):
            return "core" if name.endswith("q_proj.weight") else super().role(name)

    with pytest.raises(ValueError, match="keeps every core tensor native"):
        writer.Plan(CoreRole(adapter.source), tiny.Codebook("mul1"))

    class Unwidthed(Adapter):
        def modules(self, unit):
            rows = super().modules(unit)
            return rows + ([Module(f"{PREFIX}0.self_attn.q_proj", HIDDEN, 256, ())] if unit == "layer-00" else [])

    with pytest.raises(ValueError, match="quantizes routed experts only"):
        writer.Plan(Unwidthed(adapter.source), tiny.Codebook("mul1"))


@pytest.fixture(scope="module")
def snapshot_glmf(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("glmf")))


def planner(path, ready=True):
    """A stand-in ``cuteafd`` that answers ``plan`` like the loader and records its commands."""
    path.write_text(f"""#!{sys.executable}
import json, sys
open({str(path) + ".log"!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
print(json.dumps(dict(fits={ready!r}, config_error=None, missing_shards=[], numerics_deviations=[])))
""")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
