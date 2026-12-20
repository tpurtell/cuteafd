"""The NemoChonk adapter on a small Mistral-native snapshot with the real params.json shape (CPU).

An MC recipe: K8/K6 core views, MXFP4 routed experts encoded from their dequantized value, the MTP block's experts as
the drafter. The calibration path is held to the reference's one-call forward by the layer probe, one block of every
kind; one complete run goes through the CLI to a verified package, and a kill mid-layer restarts byte-identical.
"""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import adapters, calibrate, cli, encode, naming, probe, profiles, rotation, source as sourcing, verify, writer
from mcq.adapters import _template, load, nemochonk
import mcq_glm5_flash_tiny as glm_tiny
import mcq_nemochonk_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment
import mc_manifest  # noqa: E402

UNITS = ["embed", *[f"layer-{i:02d}" for i in range(tiny.BLOCKS)], "head", f"layer-{tiny.BLOCKS:02d}"]


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("nemochonk")))


@pytest.fixture(scope="module")
def adapter(snapshot):
    return nemochonk.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())


def test_units_kinds_roles_and_modules_follow_params(adapter):
    assert load("nemochonk") is nemochonk.Adapter
    assert adapter.units() == UNITS and adapter.layers == tiny.BLOCKS
    assert [adapter.kind(unit) for unit in UNITS] == [
        None, "gdp, dense", "gdp, none", "dsa, moe", "gdp, moe", "gdp, dense", "head", "mtp"]
    assert adapters.first_units(adapter) == ["layer-00", "layer-01", "layer-02", "layer-03", "head", "layer-05"]
    # Blocks are numbered by the pattern; tensors keep the consolidated sublayer index (a dense FFN at the next one).
    assert [m.name for m in adapter.modules("layer-00")] == [
        "layers.0.attention.wq", "layers.0.attention.wk", "layers.0.attention.wv", "layers.0.attention.wo_gate",
        "layers.0.attention.wo", "layers.1.ffn.ffn.w1", "layers.1.ffn.ffn.w2"]
    assert [m.name for m in adapter.modules("layer-01")] == [
        "layers.2.attention.wq", "layers.2.attention.wk", "layers.2.attention.wv", "layers.2.attention.wo_gate",
        "layers.2.attention.wo"]
    routed = adapter.modules("layer-02")
    assert [m.name for m in routed[:7]] == [
        "layers.3.attention.wq", "layers.3.attention.wk", "layers.3.attention.wv", "layers.3.attention.wo",
        "layers.3.shared_experts.w1", "layers.3.shared_experts.w2", "layers.3.experts.0.w1"]
    experts = routed[6:]
    assert len(experts) == 2 * tiny.EXPERTS and all(m.expert and not m.drafter and m.bits == (4,) for m in experts)
    assert [m.name.rsplit(".", 2)[1:] for m in experts[:3]] == [["0", "w1"], ["0", "w2"], ["1", "w1"]]
    assert all((m.in_features, m.out_features) == (128, 128) for m in experts)
    assert [m.name for m in adapter.modules("head")] == ["output"]
    mtp = adapter.modules("layer-05")
    assert [m.name for m in mtp[:6]] == [f"mtp_layers.0.{leaf}" for leaf in (
        "attention.wq", "attention.wk", "attention.wv", "attention.wo", "shared_experts.w1", "shared_experts.w2")]
    assert all(m.drafter for m in mtp[6:]) and len(mtp) == 6 + 2 * tiny.EXPERTS
    role = adapter.role
    assert role("layers.3.experts.7.w2.weight") == role("layers.3.experts.7.w2.weight_scale") == "expert"
    assert role("mtp_layers.0.experts.7.w1.weight_scale") == "drafter"
    assert role("layers.3.shared_experts.w1.weight") == role("output.weight") == "core"
    for name in ("layers.3.routed_expert_down_proj.weight", "layers.3.routed_expert_up_proj.weight",
                 "layers.3.attention.indexer.wq_b.weight", "layers.0.attention.w_decay.weight", "layers.3.gate.weight",
                 "layers.3.router_biases", "mtp_linear.weight", "mtp_norm.weight", "tok_embeddings.weight",
                 "vision_encoder.ln_pre.weight"):
        assert role(name) == "native", name
    assert adapter.tokens("layer-02") == sum(tiny.PROMPTS) and adapter.tokens("layer-05") == sum(tiny.PROMPTS) - 4


def test_wide_rotation_keeps_128_on_every_split_input_and_widens_the_dsa_output(adapter):
    wide = rotation.for_recipe("wide", adapter)
    widths = {m.name: wide.module(m) for unit in UNITS for m in adapter.modules(unit)}
    for name in ("layers.0.attention.wo", "layers.5.attention.wo", "layers.1.ffn.ffn.w2", "layers.3.shared_experts.w2",
                 "layers.3.experts.5.w2", "mtp_layers.0.shared_experts.w2", "mtp_layers.0.experts.5.w2"):
        assert widths[name] == (128, 128), name
    # Whole on one GPU: the DSA and MTP head outputs (256 here) widen; the hidden width is 128 in this snapshot.
    assert widths["layers.3.attention.wo"] == widths["mtp_layers.0.attention.wo"] == (256, 128)
    assert widths["layers.3.attention.wq"] == (128, 128)
    # Without the checkpoint the class keeps every ``wo`` at 128.
    assert rotation.for_recipe("wide", nemochonk.Adapter)("layers.3.attention.wo", 256, 128) == (128, 128)


def test_read_plan_reads_every_tensor_once_and_the_embedding_again_for_the_mtp_input(adapter):
    seen = {}
    for unit in UNITS:
        for read in adapter.read_plan(unit):
            for extent in read.extents:
                seen.setdefault(extent.name, []).append(unit)
            assert read.keep_original == (unit == "layer-05" and "experts" in read.id)
    assert seen.keys() == adapter.inventory.keys()
    assert {name: units for name, units in seen.items() if len(units) > 1} == {"tok_embeddings.weight": ["embed", "head"]}
    group = adapter.read_plan("layer-02")[1]
    assert [extent.name for extent in group.extents[:4]] == [
        "layers.3.experts.0.w1.weight", "layers.3.experts.0.w1.weight_scale", "layers.3.experts.0.w2.weight",
        "layers.3.experts.0.w2.weight_scale"]


def test_audit_holds_the_inventory_to_the_reference_contract(snapshot, tmp_path):
    adapter = nemochonk.Adapter(sourcing.SnapshotSource(snapshot), [])
    report = adapter.audit()
    assert report["tensors"]["expert"] == 2 * report["tensors"]["drafter"] == 2 * 4 * tiny.EXPERTS     # two routed blocks
    assert report["kinds"]["layer-02"] == "dsa, moe"
    # One tensor of another shape is refused, though every name is there.
    copy = tmp_path / snapshot.relative_to(snapshot.parents[3])
    copy.mkdir(parents=True)
    for path in snapshot.iterdir():
        (copy / path.name).symlink_to(path)
    bindings = json.loads((snapshot / "consolidated.safetensors.index.json").read_text())["weight_map"]
    shard = bindings["layers.3.gate.weight"]
    from safetensors.torch import load_file, save_file
    tensors = load_file(str(snapshot / shard))
    tensors["layers.3.gate.weight"] = tensors["layers.3.gate.weight"][:, :64].contiguous()
    (copy / shard).unlink()
    save_file(tensors, str(copy / shard))
    with pytest.raises(ValueError, match="differ from the reference contract"):
        nemochonk.Adapter(sourcing.SnapshotSource(copy), []).audit()


def test_expert_math_is_the_reference_expert_on_any_rows(adapter, snapshot):
    """W4A8 replay over chunks equals the reference expert; the Hessian rows are its W4A16 activation."""
    r = nemochonk._reference()
    source = sourcing.SnapshotSource(snapshot)
    context = calibrate.UnitContext("layer-02", torch.device("cpu"), None, None)
    plan = adapter.read_plan("layer-02")
    with source.open(plan[:2], snapshot.parent / "expert-prefetch") as prefetcher:
        with prefetcher.take(plan[0].id) as lease:
            module = adapter.build("layer-02", lease.tensors, context)
        with prefetcher.take(plan[1].id) as lease:
            math = adapter.expert_math(module, context)
            weights = {part: value.clone() for part, value in math.weights(lease.tensors, 3).items()}
            exact = r.ops.dequantize_mxfp4_e8m0(lease.tensors["layers.3.experts.3.w1.weight"],
                                                lease.tensors["layers.3.experts.3.w1.weight_scale"],
                                                out_dtype=torch.float32)
    assert torch.equal(weights["w1"].float(), exact) and weights["w1"].dtype == torch.bfloat16
    moe, workspace = module.block.mlp, math.workspace("cpu")
    rows = (torch.randn(37, 128, generator=torch.Generator().manual_seed(4)) * .5).to(torch.bfloat16)
    w1, w2 = weights["w1"].float(), weights["w2"].float()
    expected = moe.expert_forward(r.ops.dequantize_mxfp8_activations(rows), w1, w2, dtype=torch.bfloat16)
    ours = torch.cat([math.forward(part.float(), weights, workspace) for part in rows.split(8)])
    assert torch.equal(ours, expected)
    gamma = torch.rand(37, generator=torch.Generator().manual_seed(5))
    assert torch.equal(math.capture(0, rows.float(), weights, gamma, workspace), rows.float())
    activation = moe.expert_activation(rows.float(), w1, dtype=torch.bfloat16, routed_act_quant="bf16")
    assert torch.equal(math.capture(1, rows.float(), weights, gamma, workspace), activation * gamma[:, None])


def probed(source, root, adapter_class=nemochonk.Adapter, records=None, options=None):
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
    report = probe.run(adapter_class, source, tiny.prompts() if records is None else records, root, outputs=(),
                       contract=contract, profile=profiles.profile("gb10"), device="cpu", workers=1, options=options)
    return {row["unit"]: row for row in report["kinds"]}


def test_the_probe_holds_every_kind_to_the_one_call_reference_bit_for_bit(snapshot, tmp_path):
    rows = probed(sourcing.SnapshotSource(snapshot), tmp_path)
    assert {unit: row["kind"] for unit, row in rows.items()} == {
        "layer-00": "gdp, dense", "layer-01": "gdp, none", "layer-02": "dsa, moe", "layer-03": "gdp, moe",
        "head": "head", "layer-05": "mtp"}
    for unit, row in rows.items():
        assert row["arithmetic"]["exact"] and row["arithmetic"]["equal"], unit
    # The probe's one-call record crosses a query block and the indexer's top-k.
    adapter = nemochonk.Adapter(sourcing.SnapshotSource(snapshot), [])
    assert adapter.reference_tokens == nemochonk.QUERY_BLOCK + tiny.TOPK


def test_the_probe_fails_closed_when_the_staged_path_leaves_the_reference(snapshot, tmp_path, monkeypatch):
    source = sourcing.SnapshotSource(snapshot)
    short = [tiny.prompts()[1]]
    prefix = dict(units=UNITS[:4])
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    down = nemochonk._Experts.down
    monkeypatch.setattr(nemochonk._Experts, "down",
                        lambda self, activation, weights, workspace: down(self, activation, weights, workspace) * 1.01)
    with pytest.raises(ValueError, match="layer-02 differs from the vendor forward"):
        probed(source, tmp_path / "routed", records=short, options=prefix)
    monkeypatch.undo()
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)

    # Query blocks without the cache: each block's queries see only their own keys.
    def forgetful(self, block, streams):
        if block.spec.is_gdp:
            return block.forward_mixer(streams, gdp_mode="chunked", gdp_chunk_size=nemochonk.GDP_CHUNK)[0]
        return torch.cat([block.forward_mixer(streams[start:start + nemochonk.QUERY_BLOCK])[0]
                          for start in range(0, len(streams), nemochonk.QUERY_BLOCK)])
    monkeypatch.setattr(nemochonk.Adapter, "_mixer", forgetful)
    with pytest.raises(ValueError, match="layer-02 differs from the vendor forward"):
        probed(source, tmp_path / "blocks", records=short, options=prefix)


def test_the_head_is_held_to_the_drafter_s_own_forward(snapshot, tmp_path, monkeypatch):
    """The head's reference is ``NemoChonkMTP.forward`` itself, not the ``_envelope`` its finish uses."""
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    envelope = nemochonk.Adapter._envelope
    monkeypatch.setattr(nemochonk.Adapter, "_envelope",
                        lambda self, module, streams, ids: envelope(self, module, streams, ids) * 1.01)
    with pytest.raises(ValueError, match="head differs from the vendor forward"):
        probed(sourcing.SnapshotSource(snapshot), tmp_path, records=[tiny.prompts()[1]])


def test_the_held_out_witness_selects_sparsely_across_query_blocks_in_the_drafter_too(snapshot):
    adapter = nemochonk.Adapter(sourcing.SnapshotSource(snapshot), [])
    records, _ = tiny.records(None, None, "heldout")
    witness = adapter.probes(records)[-1]
    assert len(witness) - 1 > max(tiny.TOPK, nemochonk.QUERY_BLOCK)          # the drafter sees one row fewer
    cutoff = max(tiny.TOPK, nemochonk.QUERY_BLOCK) + 2
    with pytest.raises(ValueError, match=f"no held-out record reaches the {cutoff}-token DSA witness"):
        adapter.probes([dict(record, input_ids=record["input_ids"][:cutoff - 1]) for record in records])


def test_a_scope_must_be_a_causal_prefix_and_a_plain_recipe_is_refused(snapshot):
    source = sourcing.SnapshotSource(snapshot)
    for units in (["embed", "layer-01"], ["layer-00"], [], ["embed", "layer-00", "head"]):
        with pytest.raises(ValueError, match="causal prefix"):
            nemochonk.Adapter(source, [], units=units)
    with pytest.raises(ValueError, match="core widths"):
        nemochonk.Adapter(source, [], core_widths=())


def test_adapter_keeps_the_template_contract_and_pins_the_reference_it_executes(adapter, monkeypatch):
    import inspect
    public = lambda cls: {name: member for name, member in vars(cls).items() if not name.startswith("_")}
    ours, template = public(nemochonk.Adapter), public(_template.Adapter)
    assert ours.keys() - template.keys() == {"tokenizer_assets", "tokenizer", "standard_encoder"}
    assert template.keys() <= ours.keys()
    for name, member in template.items():
        if inspect.isfunction(member):
            assert list(inspect.signature(member).parameters) == list(inspect.signature(ours[name]).parameters), name
    assert [Path(path).name for path in adapter.numeric_files] == [
        "nemochonk.py", "config.py", "model.py", "ops.py", "shape_invariant.py"]
    assert adapter.pins() == dict(shape_invariant_rows=128)
    r = nemochonk._reference()
    monkeypatch.setattr(r.ops, "_linear", torch.nn.functional.linear)
    with pytest.raises(ValueError, match="fell back to F.linear"):
        adapter.pins()


# One complete MC package through the CLI, verified, and a kill mid-layer.

NAME = naming.package_name("test/nemochonk-tiny", "mul1", 4, mc=True)


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    base = tmp_path_factory.mktemp("reference")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        patch.setattr(probe, "ROUNDS", 1)
        patch.setattr(probe, "EXPERT_ROUNDS", 1)
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "complete" and list(result["packages"]) == [NAME]
    return recipe, root, output / NAME, result["packages"][NAME]


class Decode(glm_tiny.Codebook):
    """A plugin decode in the engine reference's own tile layout."""

    def decode_tiles(self, packed, bits):
        import numpy as np
        tiles = verify.engine_reference(self).decode_tiles(packed.numpy().tobytes(), bits)
        return torch.from_numpy(tiles.transpose(1, 0, 2).reshape(16, 128).astype(np.float16))


def package_files(output):
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


def test_the_package_has_three_views_and_keeps_the_drafter_mxfp4_in_original(reference, snapshot, monkeypatch):
    recipe, root, output, result = reference
    assert result["views"] == ["original", "k8-compact", "k6-compact"]
    adapter = nemochonk.Adapter(sourcing.SnapshotSource(snapshot), [])
    params = json.loads((snapshot / "params.json").read_text())
    for view, name in (("original", "config.json"), ("k8-compact", "config.k8.json"), ("k6-compact", "config.k6.json")):
        config = json.loads((output / name).read_text())
        declaration = config.pop("quantization_config")
        assert declaration["quant_method"] == "exl3"
        # One global switch: false in every view, original too; tensor_storage names the EXL3 modules (agy, 31288).
        assert config.pop("converted") == dict(PackMxfp4RoutedExperts=False)
        assert config == {key: value for key, value in params.items() if key != "converted"}, view
    assert (output / "params.json").read_bytes() == (snapshot / "params.json").read_bytes()
    original = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    compact = json.loads((output / "model.k8.safetensors.index.json").read_text())["weight_map"]
    assert "mtp_layers.0.experts.3.w1.weight" in original and "mtp_layers.0.experts.3.w1.weight_scale" in original
    assert "mtp_layers.0.experts.3.w1.trellis" in compact and "mtp_layers.0.experts.3.w1.weight" not in compact
    assert "layers.3.experts.3.w2.trellis" in original and "layers.3.experts.3.w2.weight" not in original
    storage = json.loads((output / "quantize_config.json").read_text())["tensor_storage"]
    assert "layers.3.experts.3.w2" in storage and not any(name.startswith("mtp_layers.0.experts.") for name in storage)
    # The reply-reference sidecar (RFC #573): each routed expert's mean w2 (down) input, F32 [E, I], and its natural
    # rows, I32 [E], for the routed decoder blocks 2 and 3; never the MTP block (5).
    from mcq import reply_ref
    manifest = json.loads((output / "cuteafd-mc.json").read_text())
    entry = manifest["reply_ref"]
    mc_manifest.check_reply_ref_file(output, entry)
    assert entry["source"] == manifest["source"] and entry["layers"] == [2, 3]
    assert (entry["experts"], entry["intermediate"]) == (tiny.EXPERTS, adapter.modules("layer-02")[-1].in_features)
    assert (output / reply_ref.SIDECAR).read_bytes() == (root / "reply-ref/output" / reply_ref.SIDECAR).read_bytes()
    sidecar = reply_ref._read_safetensors(output / reply_ref.SIDECAR)[0]
    tokens = sum(len(row) for row in tiny.prompts())
    assert sorted(sidecar) == sorted(name for layer in (2, 3) for name in mc_manifest.reply_ref_tensors(layer))
    for layer in (2, 3):
        mean, rows = (sidecar[name] for name in mc_manifest.reply_ref_tensors(layer))
        assert mean.dtype == torch.float32 and mean.shape == (tiny.EXPERTS, entry["intermediate"])
        assert rows.dtype == torch.int32 and rows.shape == (tiny.EXPERTS,) and int(rows.sum()) == tokens * tiny.TOP_K
        assert bool(torch.isfinite(mean).all()) and bool((mean[rows > 0] != 0).any())
    tiny.prepare(root, monkeypatch.setattr)
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    report = cli.verify(recipe, root, device="cpu")
    assert report["status"] == "loader-pending"
    assert report["package"]["views"] == ["original", "k8-compact", "k6-compact"]
    for row in report["heldout"]:
        assert 0 <= row["heldout_nmse"] <= row["heldout_bar"], row
    measured = {row["module"].rsplit(".", 1)[1] for row in report["heldout"] if row["bits"] == 4}
    assert measured == {"w1", "w2"}


def test_the_sidecar_is_the_stand_alone_pass_s_byte_for_byte(reference, snapshot, tmp_path, monkeypatch):
    """The encode's own sums against ``reply_ref run`` over the same records, in one window as the encode's bank."""
    from mcq import reply_ref
    monkeypatch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    _, root, output, _ = reference
    records, manifest = tiny.records(root, None, "calibration")
    reply_ref.source_pass(nemochonk.Adapter, sourcing.SnapshotSource(snapshot),
                          [torch.tensor(row["input_ids"]) for row in records], tmp_path, corpus_digest="tiny",
                          dataset=manifest["dataset"], device="cpu", window_tokens=1 << 20)
    assert (output / reply_ref.SIDECAR).read_bytes() == (tmp_path / "output" / reply_ref.SIDECAR).read_bytes()
    receipts = [json.loads((at / reply_ref.RECEIPT).read_text()) for at in (root / "reply-ref/output", tmp_path / "output")]
    assert receipts[0] == receipts[1]


@pytest.mark.parametrize("target_unit,groups", [("layer-02", 1), ("layer-05", 1)])
def test_kill_mid_layer_then_restart_is_byte_identical(reference, snapshot, tmp_path, monkeypatch, target_unit, groups):
    """Mid-layer interruption + resume in both a routed decoder block (layer-02) and the MTP block after head
    (layer-05) produces byte-identical package files (full multi-layer SIGKILL subprocess matrix lives in
    ``test_mcq_nemochonk_dev.py``)."""
    import shutil

    class Stop(RuntimeError):
        pass

    _, reference_root, reference_output, _ = reference
    root = tmp_path / "root"
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    tiny.prepare(root, monkeypatch.setattr)
    shutil.copy(reference_root / "probe.json", root / "probe.json")

    def stop(unit, done):
        if (unit, done) == (target_unit, groups):
            raise Stop(unit)

    with pytest.raises(Stop):
        cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS, hooks=dict(group=stop))
    frontier = json.loads((root / "journal/frontier.json").read_text())
    assert frontier["units"] == UNITS[:UNITS.index(target_unit)]
    resumed = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert resumed["status"] == "complete"
    assert package_files(tmp_path / "output" / NAME) == package_files(reference_output)


def test_a_pilot_over_the_leading_blocks_is_not_a_package(reference, snapshot, tmp_path, monkeypatch):
    import shutil
    _, reference_root, _, _ = reference
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    root = tmp_path / "root"
    tiny.prepare(root, monkeypatch.setattr)
    shutil.copy(reference_root / "probe.json", root / "probe.json")
    result = cli.run(recipe, root, device="cpu", layers=3, budgets=tiny.BUDGETS)
    assert result["status"] == "pilot" and result["units"] == UNITS[:4]
    assert not (tmp_path / "output" / NAME / "config.json").exists()
    audit = cli.audit(recipe, root, layers=3)
    assert audit["views"] == ["original", "k8-compact", "k6-compact"]


def test_the_context_length_comes_from_params_json(snapshot):
    from mcq import panel_corpus
    assert panel_corpus.max_context_from_config(snapshot) == 4096


# The corpus: the checkpoint's own tekken renderer, on the real snapshot and panel when SparkNest is mounted.

HUB = Path(os.environ.get("HF_HOME", "/mnt/sparknest/hf-home")) / "hub"
FLASH = HUB / "models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/418b84aa0a1f4c912fe220f544f515a44b259389"
PANEL = HUB / f"datasets--wrldsuksgo2mars--agentic-quant-panel-v3/snapshots/{tiny.PANEL}"
real = pytest.mark.skipif(not (FLASH / "tekken.json").is_file() or not PANEL.is_dir(),
                          reason="needs the Flash snapshot and the panel (SparkNest)")


@real
def test_the_tekken_renderer_is_the_pinned_mistral_common_at_the_default_effort():
    pytest.importorskip("mistral_common")
    from mcq import tekken
    renderer = nemochonk.Adapter.tokenizer(FLASH)
    messages = [dict(role="user", content="How many primes are there below 100?")]
    ids = renderer.apply_chat_template(messages, **nemochonk.CHAT)
    text = renderer.apply_chat_template(messages, **dict(nemochonk.CHAT, tokenize=False))
    assert text == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' + messages[0]["content"] \
        + "[/INST]" and renderer.decode(ids) == text and len(renderer) == 262144
    # A whole conversation ends complete; a prompt may not end in an assistant turn.
    turns = [*messages, dict(role="assistant", content="25.")]
    complete = renderer.apply_chat_template(turns, tokenize=True, add_generation_prompt=False)
    assert renderer.decode(complete).endswith("25.</s>")
    with pytest.raises(ValueError, match="generation prompt"):
        renderer.apply_chat_template(turns, tokenize=True, add_generation_prompt=True)
    with pytest.raises(ValueError, match="mistral-common"):
        import mistral_common
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(mistral_common, "__version__", "1.0.0")
            tekken.ChatTokenizer(FLASH)


@real
def test_the_raw_text_rows_are_the_panel_packer_s_over_tekken(tmp_path):
    pytest.importorskip("mistral_common")
    from mcq import panel_corpus
    encoder = nemochonk.Adapter.standard_encoder(FLASH)
    rows, meta = panel_corpus.pack_exl3_standard(PANEL, FLASH, tmp_path, encoder.tokenizer_sha256, encoder=encoder)
    assert len(rows) == meta["count"] == 250 and all(row["tokens"] == 2048 for row in rows)
    receipt = json.loads((tmp_path / "exl3_standard.json").read_text())
    assert (receipt["contract"], receipt["tokenizer_file"], receipt["bos"], receipt["eos"]) == (
        panel_corpus.EXL3_STANDARD_CONTRACT, "tekken.json", 1, 2)
    articles = [row for row in rows if row["kind"] == "article"]
    assert articles[0]["input_ids"][0] == 1 and articles[1]["input_ids"][0] != 1     # BOS on even rows only


def test_a_mixed_package_gives_the_mtp_experts_the_layers_share_from_their_own_hessians(adapter, snapshot, tmp_path,
                                                                                         monkeypatch):
    """Contract test for FITQ at 2.5 and 3.5 bits, mean 2.75: every routed layer and the MTP block raise a quarter of
    their matrices, each chosen from its own predicted errors (real Cholesky predictor + stubbed codec so CPU gate stays
    fast; full real-FITQ CPU quantization lives in ``test_mcq_nemochonk_dev.py``); ``original`` keeps the MTP experts'
    MXFP4 source. The core is K6 only: FITQ 2.0 stores plain8 as raw ``[N, K]`` bytes, which no MC view holds."""
    import numpy as np
    from mcq import reply_ref

    real_fitq = encode.fork.codebook("fitq")
    fitq_mod = encode.fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq")
    quantize_mod = encode.fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    core_mod = encode.fork.fork_module("utils.glm5_core")
    recon_mod = encode.fork.fork_module("utils.kimi_k3_core_format")

    class HostStream:
        def wait_stream(self, other):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

    seen_bits = set()

    def stub_quantize(weight, raw, *, bits, seed, sigma, device, codebook, refit_scales=0, plain_scales=False,
                      rotation=None, fitq_keep=None):
        assert codebook == "fitq" and rotation is not None and fitq_keep is not None
        seen_bits.add(bits)
        w = weight.float().cpu()
        outputs, inputs = w.shape
        stored = (outputs + 127) // 128 * 128
        tile_width = real_fitq.tile_width(bits)
        int_bits = int(bits)
        half = 2 ** (int_bits - 1)
        scale = (w.abs().amax(dim=1).clamp_min(1e-4) / max(half - 1, 1))
        diagonal = raw["H"].diagonal().cpu()
        offset = 0.05 * torch.tanh(diagonal / diagonal.mean().clamp_min(1e-8))
        q = torch.round(w / scale[:, None] + offset).clamp(-half, half - 1)
        codes = torch.zeros((stored, inputs), dtype=torch.uint8)
        codes[:outputs] = (q + half).to(torch.uint8)
        planes = np.unpackbits(codes.numpy()[..., None], axis=-1)[..., 8 - int_bits:]
        packed_int = torch.from_numpy(np.packbits(planes.reshape(-1)).view("<i2").copy()).reshape(
            inputs // 16, stored // 16, int_bits * 16)
        trellis = torch.zeros((inputs // 16, stored // 16, tile_width), dtype=torch.int16)
        trellis[..., :int_bits * 16] = packed_int
        suh = torch.ones(inputs, dtype=torch.float16)
        svh = torch.zeros(stored, dtype=torch.float16)
        svh[:outputs] = 1.0
        srow = torch.full((stored,), max(float(fitq_mod.SCALE_FLOOR), 1e-4), dtype=torch.float32)
        srow[:outputs] = scale.float().clamp_min(fitq_mod.FP32_NORMAL_MIN)
        packed = {
            "trellis": trellis,
            "suh": suh.reshape(-1, rotation[0]),
            "svh": svh.reshape(-1, rotation[1]),
            **real_fitq.marker_tensors(bits),
            "fitq_srow": srow,
        }
        evidence = recon_mod.validate_core_tensors(packed, (outputs, inputs), codebook=codebook)
        validated_code = fitq_mod.validate_fitq_tensors(packed, declared=real_fitq.code(bits), rotation=rotation)
        assert validated_code.name == real_fitq.code(bits)
        evidence["hessian_rows"] = raw["count"]
        return packed, {"hessian_weighted_relative_error": 1e-4 / bits}, evidence

    def stub_quantize_many(items, *, bits, seed, sigma, device, codebook, max_batch, **options):
        return [stub_quantize(weight, raw, bits=bits, seed=seed, sigma=sigma, device=device, codebook=codebook,
                              **options) for weight, raw in items]

    def stub_reconstruct(packed, shape, *, device="cpu", dtype=torch.bfloat16, codebook="fitq"):
        recon_mod.validate_core_tensors(packed, shape, codebook=codebook)
        trellis = packed["trellis"].cpu()
        svh = packed["svh"].cpu().flatten().float()
        srow = packed["fitq_srow"].cpu().float()
        int_bits = trellis.shape[-1] // 16
        inputs, stored = trellis.shape[0] * 16, trellis.shape[1] * 16
        planes = np.unpackbits(trellis[..., :int_bits * 16].contiguous().numpy().view(np.uint8)).reshape(
            stored, inputs, int_bits)
        codes = torch.from_numpy((planes * (1 << np.arange(int_bits - 1, -1, -1))).sum(-1).astype(np.int32))
        values = (codes - 2 ** (int_bits - 1)).float() * (srow * svh)[:, None]
        return values[:shape[0]].to(device=device, dtype=dtype)

    # Lock the stub's tensor keys, dtypes, shapes, marker, code id, and metadata contract directly to the
    # REAL FITQ encoder on one 128x128 tile per recipe width so any FITQ format/codebook drift fails immediately.
    contract_widths = (2.5, 3.5, 6)
    expected_keys = {"trellis", "suh", "svh", real_fitq.marker_suffix, *real_fitq.extra_suffixes}
    probe_weight = torch.randn((128, 128), generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16) * 0.1
    probe_hessian = {"H": torch.eye(128, dtype=torch.float32) * 16.0, "count": 16, "finalized": False}
    with monkeypatch.context() as real_patch:
        real_patch.setattr(quantize_mod, "get_quant_stream", lambda device: HostStream())
        real_patch.setattr(quantize_mod, "quant_stream_scope", lambda device: contextlib.nullcontext(HostStream()))
        real_patch.setattr(torch.cuda, "current_stream", lambda device=None: HostStream())
        real_patch.setattr(torch.cuda, "stream", lambda stream: stream)
        for bits in contract_widths:
            real_packed, real_metrics, real_ev = core_mod.quantize_projection(
                probe_weight, probe_hessian, bits=bits, seed=7, sigma=0.025, device="cpu", codebook="fitq",
                rotation=(128, 128), fitq_keep=1,
            )
            stub_packed, stub_metrics, stub_ev = stub_quantize(
                probe_weight, probe_hessian, bits=bits, seed=7, sigma=0.025, device="cpu", codebook="fitq",
                rotation=(128, 128), fitq_keep=1,
            )
            assert set(real_packed) == set(stub_packed) == expected_keys, bits
            assert {k: (v.dtype, tuple(v.shape)) for k, v in stub_packed.items()} == {
                k: (v.dtype, tuple(v.shape)) for k, v in real_packed.items()
            }, bits
            marker_key = real_fitq.marker_suffix
            assert torch.equal(stub_packed[marker_key], real_packed[marker_key]), bits
            assert int(real_packed[marker_key].item()) == real_fitq.marker(bits)[1], bits
            assert fitq_mod.validate_fitq_tensors(real_packed, rotation=(128, 128)).name == real_fitq.code(bits), bits
            assert {k: stub_ev[k] for k in ("native_shape", "stored_shape", "bits", "output_padding", "rotation",
                                            "hessian_rows")} == {
                k: real_ev[k] for k in ("native_shape", "stored_shape", "bits", "output_padding", "rotation",
                                        "hessian_rows")
            }, bits
            assert "hessian_weighted_relative_error" in real_metrics and "hessian_weighted_relative_error" in stub_metrics
            reconstructed = recon_mod.reconstruct_core_projection(
                real_packed, (128, 128), device="cpu", dtype=torch.bfloat16, codebook="fitq",
            )
            assert reconstructed.shape == (128, 128) and reconstructed.dtype == torch.bfloat16
    seen_bits.clear()

    for bits, bar in encode.ERROR_BARS.items():
        monkeypatch.setitem(encode.ERROR_BARS, bits, 4 * bar)
    monkeypatch.setattr(core_mod, "quantize_projection", stub_quantize)
    monkeypatch.setattr(core_mod, "quantize_projections", stub_quantize_many)
    monkeypatch.setattr(recon_mod, "reconstruct_core_projection", stub_reconstruct)
    monkeypatch.setattr(cli, "_records", tiny.records)
    monkeypatch.setattr(cli, "_probe", lambda *arguments: None)
    monkeypatch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    root, output = tmp_path / "root", tmp_path / "output"
    (root / "corpus").mkdir(parents=True)
    (root / "corpus/manifest.json").write_text(json.dumps(tiny.MANIFEST, sort_keys=True))
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output, codebook="fitq", rotation="wide")
    path.write_text('expert_widths = [2.5, 3.5]\nexpert_target = 2.75\n'
                    + path.read_text().replace("core_widths = [8, 6]", "core_widths = [6]"))
    recipe = cli.Recipe.load(path)
    result = cli.run(recipe, root, device="cpu", workers=2, budgets=tiny.BUDGETS)
    assert seen_bits <= set(contract_widths), f"stub encoded unchecked width(s): {seen_bits - set(contract_widths)}"
    (package,) = [Path(package["output"]) for package in result["packages"].values()]
    storage = json.loads((package / "quantize_config.k6.json").read_text())["tensor_storage"]
    evidence = {row["unit"]: row["evidence"] for row in
                (json.loads(path.read_text()) for path in (root / "journal/layers").iterdir())}
    for unit in ("layer-02", "layer-03", "layer-05"):
        bits = {module.name: storage[module.name]["bits_per_weight"] for module in adapter.modules(unit) if module.expert}
        assert len(bits) == 2 * tiny.EXPERTS and list(bits.values()).count(3.5) == 2 * tiny.EXPERTS // 4, unit
        assert set(bits.values()) == {2.5, 3.5}, unit
        for module_name, width in bits.items():
            assert storage[module_name]["codebook"] == real_fitq.code(width), (module_name, width)
        predicted = evidence[unit]["predicted_errors"]
        assert {name.split(":", 1)[-1] for name in predicted} >= bits.keys(), unit
    original = json.loads((package / "model.safetensors.index.json").read_text())["weight_map"]
    assert "mtp_layers.0.experts.3.w1.weight" in original and "mtp_layers.0.experts.3.w1.weight_scale" in original
    assert "mtp_layers.0.experts.3.w1.trellis" not in original
    original_storage = json.loads((package / "quantize_config.json").read_text())["tensor_storage"]
    assert not any(name.startswith("mtp_layers.0.experts.") for name in original_storage)
    report = cli.verify(recipe, root, device="cpu")
    assert report["status"] == "loader-pending"
