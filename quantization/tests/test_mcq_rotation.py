"""Rotation widths per matrix (#843): the recipe's ``rotation``, the policy, the planned sign records and storage
records, the codec's widths, and the verifier's refusal of a package that does not state them."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import (cli, encode, journal as journaling, mc_package, probe, rotation as rotating, source as sourcing,
                 verify, writer)
from mcq.adapters import Module, glm5_flash, qwen4_moe
import mcq_glm5_flash_tiny as tiny

DOWN = r".*mlp\.experts\.\d+\.down_proj"


def test_the_policy_takes_the_largest_power_of_two_factor_except_split_inputs():
    wide = rotating.Rotation("wide", (DOWN,))
    assert wide("model.layers.3.self_attn.q_proj", 2048, 4096) == (2048, 128)
    assert wide("model.layers.3.mlp.experts.7.gate_proj", 2048, 512) == (2048, 128)
    assert wide("model.layers.3.mlp.experts.7.down_proj", 512, 2048) == (128, 128)       # split across Sparks
    assert wide("model.layers.3.mlp.shared_expert.down_proj", 512, 2048) == (512, 128)
    # The engine runs no rotation wider than 4,096 (``MAX_ROTATION``).
    assert [wide("m", width, 128)[0] for width in (4096, 8192, 12288, 16384)] == [4096] * 4
    assert wide("m", 7168, 128) == (1024, 128) and wide("m", 2560, 128) == (512, 128) and wide("m", 384, 128) == (128, 128)
    assert rotating.NARROW("m", 2048, 512) == (128, 128) == rotating.Rotation()("m", 512, 2048)
    for width in (0, 100, 2049, 64):
        with pytest.raises(ValueError, match="multiple of 128"):
            wide("m", width, 128)
    with pytest.raises(ValueError, match="rotation is one of"):
        rotating.Rotation("2048")
    assert rotating.record((2048, 128)) == {"input": 2048, "output": 128}


def test_wide_needs_an_adapter_that_declares_its_split_inputs():
    undeclared = SimpleNamespace(name="family", split_inputs=None)
    assert rotating.for_recipe("128", undeclared) is rotating.NARROW
    with pytest.raises(ValueError, match="family does not declare which matrix inputs"):
        rotating.for_recipe("wide", undeclared)
    assert rotating.for_recipe("wide", qwen4_moe.Adapter) == rotating.Rotation("wide", qwen4_moe.Adapter.split_inputs)


# Every quantized matrix type of Qwen4-35B-A3B: (inputs, outputs) and its input rotation under "wide".
QWEN4_MOE = {
    "lm_head": (2048, 248320, 2048),
    "model.language_model.layers.0.linear_attn.in_proj_qkv": (2048, 8192, 2048),
    "model.language_model.layers.0.linear_attn.in_proj_z": (2048, 4096, 2048),
    "model.language_model.layers.0.linear_attn.out_proj": (4096, 2048, 128),
    "model.language_model.layers.3.self_attn.q_proj": (2048, 8192, 2048),
    "model.language_model.layers.3.self_attn.k_proj": (2048, 512, 2048),
    "model.language_model.layers.3.self_attn.v_proj": (2048, 512, 2048),
    "model.language_model.layers.3.self_attn.o_proj": (4096, 2048, 128),
    "model.language_model.layers.3.self_attn.indexer.index_qk_proj": (2048, 640, 2048),
    "model.language_model.layers.39.mlp.shared_expert.gate_proj": (2048, 512, 2048),
    "model.language_model.layers.39.mlp.shared_expert.up_proj": (2048, 512, 2048),
    "model.language_model.layers.39.mlp.shared_expert.down_proj": (512, 2048, 128),
    "model.language_model.layers.39.mlp.experts.255.gate_proj": (2048, 512, 2048),
    "model.language_model.layers.39.mlp.experts.255.up_proj": (2048, 512, 2048),
    "model.language_model.layers.39.mlp.experts.255.down_proj": (512, 2048, 128),
    "mtp.fc_embedding": (2048, 2048, 2048),
    "mtp.fc_hidden": (2048, 2048, 2048),
    "mtp.layers.0.self_attn.q_proj": (2048, 8192, 2048),
    "mtp.layers.0.self_attn.k_proj": (2048, 512, 2048),
    "mtp.layers.0.self_attn.v_proj": (2048, 512, 2048),
    "mtp.layers.0.self_attn.o_proj": (4096, 2048, 128),
    "mtp.layers.0.self_attn.indexer.index_qk_proj": (2048, 640, 2048),
    "mtp.layers.0.mlp.shared_expert.gate_proj": (2048, 512, 2048),
    "mtp.layers.0.mlp.shared_expert.up_proj": (2048, 512, 2048),
    "mtp.layers.0.mlp.shared_expert.down_proj": (512, 2048, 128),
    "mtp.layers.0.mlp.experts.255.gate_proj": (2048, 512, 2048),
    "mtp.layers.0.mlp.experts.255.up_proj": (2048, 512, 2048),
    "mtp.layers.0.mlp.experts.255.down_proj": (512, 2048, 128),
}


@pytest.mark.parametrize("name", QWEN4_MOE)
def test_qwen4_moe_rotates_wide_only_over_the_hidden_width(name):
    """The stored record and the sign records of every matrix type; tensor-parallel inputs and all outputs keep 128."""
    inputs, outputs, width = QWEN4_MOE[name]
    wide = rotating.for_recipe("wide", qwen4_moe.Adapter)
    module = Module(name, inputs, outputs, (4,) if ".experts." in name else (8, 6), expert=".experts." in name)
    for bits in module.bits:
        entry = writer.storage_entry(tiny.Codebook("fitq"), module, bits, wide)
        assert entry["rotation"] == {"input": width, "output": 128}
        assert entry["stored_tensors"][name + ".suh"]["shape"] == [inputs // width, width]
        assert entry["stored_tensors"][name + ".svh"]["shape"] == [outputs // 128, 128]


# Every quantized matrix type of GLM-5.3-Flash: (inputs, outputs) and its input rotation under "wide". The engine's
# two-RTX split of each (cuteafd-loader families/glm5_flash/core.rs ``split``) is Output or Whole where it is wide.
GLM5_FLASH = {
    "lm_head": (4096, 154880, 4096),
    "model.language_model.layers.0.self_attn.q_proj": (4096, 8192, 4096),
    "model.language_model.layers.0.self_attn.k_proj": (4096, 8192, 4096),
    "model.language_model.layers.0.self_attn.v_proj": (4096, 8192, 4096),
    "model.language_model.layers.0.self_attn.o_proj": (8192, 4096, 128),
    "model.language_model.layers.0.mlp.gate_proj": (4096, 12288, 4096),
    "model.language_model.layers.0.mlp.up_proj": (4096, 12288, 4096),
    "model.language_model.layers.0.mlp.down_proj": (12288, 4096, 128),
    "model.language_model.layers.3.self_attn.q_a_proj": (4096, 1536, 4096),
    "model.language_model.layers.3.self_attn.kv_a_proj_with_mqa": (4096, 512, 4096),
    "model.language_model.layers.3.self_attn.q_b_proj": (1536, 16384, 512),
    "model.language_model.layers.3.self_attn.o_proj": (16384, 4096, 128),
    "model.language_model.layers.44.mlp.shared_experts.gate_proj": (4096, 2048, 4096),
    "model.language_model.layers.44.mlp.shared_experts.up_proj": (4096, 2048, 4096),
    "model.language_model.layers.44.mlp.shared_experts.down_proj": (2048, 4096, 128),
    "model.language_model.layers.44.mlp.experts.287.gate_proj": (4096, 2048, 4096),
    "model.language_model.layers.44.mlp.experts.287.up_proj": (4096, 2048, 4096),
    "model.language_model.layers.44.mlp.experts.287.down_proj": (2048, 4096, 128),
    # The MTP layer: envelope eh_proj plus sparse-attention routed layer.
    "model.language_model.layers.45.eh_proj": (8192, 4096, 4096),
    "model.language_model.layers.45.self_attn.q_b_proj": (1536, 16384, 512),
    "model.language_model.layers.45.self_attn.o_proj": (16384, 4096, 128),
    "model.language_model.layers.45.mlp.shared_experts.down_proj": (2048, 4096, 128),
    "model.language_model.layers.45.mlp.experts.0.gate_proj": (4096, 2048, 4096),
    "model.language_model.layers.45.mlp.experts.0.down_proj": (2048, 4096, 128),
}


@pytest.mark.parametrize("name", GLM5_FLASH)
def test_glm5_flash_rotates_wide_except_on_tensor_parallel_inputs(name):
    """The stored record and the sign records of every matrix type; ``q_b_proj`` (3 x 512) rotates over 512."""
    inputs, outputs, width = GLM5_FLASH[name]
    wide = rotating.for_recipe("wide", glm5_flash.Adapter)
    expert = ".experts." in name
    module = Module(name, inputs, outputs, (4,) if expert else (8, 6), expert=expert)
    for bits in module.bits:
        entry = writer.storage_entry(tiny.Codebook("fitq"), module, bits, wide)
        assert entry["rotation"] == {"input": width, "output": 128}
        assert entry["stored_tensors"][name + ".suh"]["shape"] == [inputs // width, width]
        assert entry["stored_tensors"][name + ".svh"]["shape"] == [outputs // 128, 128]


def test_the_glm5_flash_table_names_every_quantized_matrix_type(wide):
    """The adapter's own module list has no type that the table above misses."""
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(wide.snapshot), [])

    def leaf(name):
        return name if name == "lm_head" else ".".join(
            part for part in name.split("layers.", 1)[1].split(".")[1:] if not part.isdigit())
    table = {leaf(name) for name in GLM5_FLASH}
    assert {leaf(module.name) for unit in adapter.units() for module in adapter.modules(unit)} == table


def test_the_recipe_takes_rotation_and_names_wide_in_its_identity(tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", tmp_path, tmp_path / "output", codebook="fitq")
    narrow = cli.Recipe.load(path)
    assert narrow.rotation == "128" and "rotation" not in narrow.identity()
    tiny.write_recipe(path, tmp_path, tmp_path / "output", codebook="fitq", rotation="128")
    assert cli.Recipe.load(path).identity() == narrow.identity()
    tiny.write_recipe(path, tmp_path, tmp_path / "output", codebook="fitq", rotation="wide")
    assert cli.Recipe.load(path).identity() == dict(narrow.identity(), rotation="wide")
    tiny.write_recipe(path, tmp_path, tmp_path / "output", codebook="fitq", rotation="2048")
    with pytest.raises(ValueError, match="rotation is one of"):
        cli.Recipe.load(path)


def test_the_writer_plans_sign_records_that_carry_the_widths():
    module = Module("model.layers.0.mlp.experts.3.gate_proj", 2048, 512, (4,), expert=True)
    down = Module("model.layers.0.mlp.experts.3.down_proj", 512, 2048, (4,), expert=True)
    wide = rotating.Rotation("wide", (DOWN,))
    fitq, mul1 = tiny.Codebook("fitq"), tiny.Codebook("mul1")
    specs = writer.packed_specs(fitq, module, 4, wide)
    assert specs["suh"] == ("F16", [1, 2048]) and specs["svh"] == ("F16", [4, 128])
    assert writer.packed_specs(fitq, down, 4, wide)["suh"] == ("F16", [4, 128])
    assert writer.packed_specs(fitq, module, 4)["suh"] == ("F16", [16, 128])                 # the 128 default
    entry = writer.storage_entry(fitq, module, 4, wide)
    assert entry["rotation"] == {"input": 2048, "output": 128}
    assert entry["stored_tensors"][module.name + ".suh"]["shape"] == [1, 2048]
    assert writer.storage_entry(fitq, module, 4)["rotation"] == {"input": 128, "output": 128}
    classic = writer.storage_entry(mul1, module, 4)
    assert "rotation" not in classic and classic["stored_tensors"][module.name + ".suh"]["shape"] == [2048]


def test_a_codebook_that_implies_its_rotation_takes_none():
    with pytest.raises(ValueError, match="implies 128 x 128"):
        encode.ForkCodec("mul1", rotation=rotating.Rotation("wide"))


def test_the_codec_gives_each_projection_its_widths(monkeypatch):
    seen = []

    def quantize_projections(items, *, rotation, **options):
        seen.append(rotation)
        return [({}, {"hessian_weighted_relative_error": 0.0}, {}) for _ in items]
    monkeypatch.setattr(encode.fork, "fork_module", lambda name: SimpleNamespace(quantize_projections=quantize_projections))
    monkeypatch.setattr(encode.fork, "codebook", lambda name: SimpleNamespace(
        name=name, marker_suffix=name, states_rotation=name == "fitq", code=lambda bits: name, marker=lambda bits: None))
    codec = encode.ForkCodec("fitq", rotation=rotating.Rotation("wide", (DOWN,)))
    assert codec.widths("l.mlp.experts.0.gate_proj", torch.zeros(512, 2048)) == (2048, 128)
    assert codec.widths("l.mlp.experts.0.down_proj", torch.zeros(2048, 512)) == (128, 128)
    with pytest.raises(ValueError, match="needs the projection's name"):
        codec.widths(None, torch.zeros(512, 2048))
    gate_up = [(torch.zeros(512, 2048), {}), (torch.zeros(512, 2048), {})]
    codec.encode_many(gate_up, 4, "cpu", names=["l.mlp.experts.0.gate_proj", "l.mlp.experts.0.up_proj"])
    codec.encode_many([(torch.zeros(2048, 512), {})], 4, "cpu", names=["l.mlp.experts.0.down_proj"])
    assert seen == [(2048, 128), (128, 128)]
    with pytest.raises(ValueError, match="one rotation"):
        codec.encode_many([gate_up[0], (torch.zeros(2048, 512), {})], 4, "cpu",
                          names=["l.mlp.experts.0.gate_proj", "l.mlp.experts.0.down_proj"])
    assert encode.ForkCodec("mul1").widths("anything", torch.zeros(512, 2048)) is None


# --------------------------------------------------------------------- a complete wide package, and its refusals
@pytest.fixture(scope="module")
def wide(tmp_path_factory):
    """A complete tiny FITQ MC run at rotation = "wide" (no split inputs here: the tiny hidden width is 128)."""
    base = tmp_path_factory.mktemp("wide")
    snapshot = tiny.write_snapshot(tiny.snapshot_path(base / "source"))
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output, codebook="fitq", rotation="wide"))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        patch.setattr(probe, "ROUNDS", 1)
        patch.setattr(probe, "EXPERT_ROUNDS", 1)
        patch.setattr(glm5_flash.Adapter, "split_inputs", (), raising=False)
        result = cli.run(recipe, root, device="cpu", workers=1, budgets=tiny.BUDGETS)
        name, = result["packages"]
        package, = cli.packages(recipe, sourcing.SnapshotSource(snapshot), root)
        adapter = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), [])
        plan = writer.Plan(adapter, tiny.Codebook("fitq"), rotation=package.rotation)
    return SimpleNamespace(recipe=recipe, root=root, output=output / name, plan=plan, adapter=adapter, snapshot=snapshot)


def _storage(output, view):
    _, _, quantize, _ = mc_package.mc_manifest.FILES[view]
    return output / quantize, json.loads((output / quantize).read_text())


def test_a_wide_package_states_its_widths_in_every_view_and_sign_record(wide, monkeypatch):
    monkeypatch.setattr(glm5_flash.Adapter, "split_inputs", (), raising=False)
    tiny.install(monkeypatch.setattr)
    widths = {name: wide.plan.rotation.module(module) for name, module in wide.plan.modules.items()}
    assert any(width[0] > 128 for width in widths.values())
    for view in wide.plan.views:
        _, document = _storage(wide.output, view)
        for name, entry in document["tensor_storage"].items():
            assert (entry["rotation"]["input"], entry["rotation"]["output"]) == widths[name]
    checked = 0
    for path in wide.output.glob("*.safetensors"):
        with safe_open(str(path), "pt") as file:
            for key in file.keys():
                if key.endswith((".suh", ".svh")):
                    name, suffix = key.rsplit(".", 1)
                    shape = file.get_slice(key).get_shape()
                    assert shape[1] == widths[name][0 if suffix == "suh" else 1]
                    checked += 1
    assert checked == 2 * sum(len(module.bits) for module in wide.plan.modules.values())
    assert verify.package(wide.adapter, wide.plan, tiny.Codebook("fitq"), wide.output)["views"] == list(wide.plan.views)


def _drop_a_row(entry, suffix):
    next(row for key, row in entry["stored_tensors"].items() if key.endswith(suffix))["shape"][0] -= 1


@pytest.mark.parametrize("change,message", [
    (lambda entry: entry.pop("rotation"), "states no rotation"),
    (lambda entry: entry.update(rotation={"input": 128}), "states no rotation"),
    (lambda entry: entry.update(rotation={"input": 128, "output": 128}), "differs from the plan"),
    (lambda entry: entry["stored_tensors"][next(key for key in entry["stored_tensors"] if key.endswith(".suh"))]
     .update(shape=[1, 99]), "does not carry"),
    # The right row length with a row too few: some inputs, or outputs, would have no sign.
    (lambda entry: _drop_a_row(entry, ".suh"), "does not carry"),
    (lambda entry: _drop_a_row(entry, ".svh"), "does not carry"),
])
def test_the_verifier_refuses_a_package_without_its_widths(wide, tmp_path, monkeypatch, change, message):
    import shutil
    monkeypatch.setattr(glm5_flash.Adapter, "split_inputs", (), raising=False)
    copy = tmp_path / wide.output.name
    copy.mkdir()
    for src in wide.output.iterdir():
        dst = copy / src.name
        if src.suffix == ".safetensors":
            dst.symlink_to(src)
        elif src.is_file():
            shutil.copyfile(src, dst)
    view = wide.plan.views[-1]
    path, document = _storage(copy, view)
    name = next(name for name, entry in document["tensor_storage"].items()
                if wide.plan.rotation.module(wide.plan.modules[name])[0] > 128)
    change(document["tensor_storage"][name])
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        verify._rotation_records(copy, wide.plan, tiny.Codebook("fitq"))
    # A classic codebook's package has no rotation record to check.
    verify.rotation_records(document["tensor_storage"], wide.plan, tiny.Codebook("mul1"),
                            [(module, module.bits[0]) for module in wide.plan.modules.values()])


@pytest.mark.parametrize("width,accepted", [(128, True), (4096, True), (8192, False), (64, False), (384, False)])
def test_the_verifier_refuses_a_width_the_engine_does_not_run_even_where_the_plan_has_it(width, accepted):
    module = Module("m", 24576, 128, (8, 6))
    plan = SimpleNamespace(rotation=SimpleNamespace(module=lambda module: (width, 128)))
    storage = {"m": dict(rotation={"input": width, "output": 128},
                         stored_tensors={"m.suh": dict(shape=[24576 // width, width]), "m.svh": dict(shape=[1, 128])})}
    check = lambda: verify.rotation_records(storage, plan, tiny.Codebook("fitq"), [(module, 8)])
    if accepted:
        return check()
    with pytest.raises(ValueError, match=f"m: the engine runs no {width}-wide rotation"):
        check()


def _declarations(config, quantize):
    """Every quantization declaration of one config.json and quantize file."""
    return [quantize, config["quantization_config"],
            *([config["text_config"]["quantization_config"]] if "quantization_config" in config.get("text_config", {}) else [])]


def test_every_declaration_of_a_fitq_package_names_format_3(wide):
    for view in wide.plan.views:
        _, config, quantize, _ = mc_package.mc_manifest.FILES[view]
        declarations = _declarations(*(json.loads((wide.output / name).read_text()) for name in (config, quantize)))
        assert len(declarations) == 3
        assert all((entry["codebook"], entry["fitq_format"]) == ("fitq", 3) for entry in declarations)


@pytest.mark.parametrize("name,expected", [("fitq", 3), ("mul1", None), ("mcg", None)])
def test_a_plain_package_names_format_3_for_fitq_alone(name, expected):
    book = tiny.Codebook(name)
    files = writer.plain_metadata(dict(model_type="tiny"), book, bits=4, tensor_storage={}, retained={}, provenance={},
                                  module_include=[], weight_map={}, total_size=0)
    config, quantize = (json.loads(files[key]) for key in (writer.PLAIN_CONFIG, writer.PLAIN_QUANTIZE))
    assert [entry.get("fitq_format") for entry in _declarations(config, quantize)] == [expected] * 2
    assert "fitq_format" in quantize or expected is None
    verify._format_field(book, config, quantize, "plain package")
    for entry in _declarations(config, quantize):            # the field missing, of another format, or where it must not be
        for wrong in {None, 1, 2, 3, 4, True} - {expected}:
            kept = dict(entry)
            entry.update(fitq_format=wrong) if wrong is not None else entry.pop("fitq_format")
            with pytest.raises(ValueError, match="declares fitq_format"):
                verify._format_field(book, config, quantize, "plain package")
            entry.clear()
            entry.update(kept)


def test_the_views_of_another_codebook_name_no_fitq_format(tmp_path):
    adapter = glm5_flash.Adapter(sourcing.SnapshotSource(tiny.write_snapshot(tiny.snapshot_path(tmp_path / "source"))), [])
    book = tiny.Codebook("mul1")
    plan = writer.Plan(adapter, book)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(test=1), [f"p/{name}" for name in plan.files])
    sink = writer.Writer(journal, plan, adapter, book, directory="p", provenance={})
    journal.close()
    assert not any(b"fitq_format" in data for data in sink._metadata.values())


def test_the_verifier_refuses_a_view_without_its_format(wide, tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(glm5_flash.Adapter, "split_inputs", (), raising=False)
    copy = tmp_path / wide.output.name
    copy.mkdir()
    for src in wide.output.iterdir():
        dst = copy / src.name
        if src.suffix == ".safetensors":
            dst.symlink_to(src)
        elif src.is_file():
            shutil.copyfile(src, dst)
    for view in wide.plan.views:
        for path in (copy / name for name in mc_package.mc_manifest.FILES[view][1:3]):
            stored = path.read_text()
            document = json.loads(stored)
            (document.get("quantization_config") or document).pop("fitq_format")
            path.write_text(json.dumps(document))
            with pytest.raises(ValueError, match=f"{view} view declares fitq_format None, not 3"):
                verify._rotation_records(copy, wide.plan, tiny.Codebook("fitq"))
            path.write_text(stored)
    verify._rotation_records(copy, wide.plan, tiny.Codebook("fitq"))
