"""The GLM Flash adapter on a small snapshot with the real config shape (CPU)."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, encode, fork, journal as journaling, preflight, profiles, source as sourcing
from mcq.adapters import glm5_flash, load
import mcq_glm5_flash_tiny as tiny



def stub_fork(monkeypatch):
    tiny.install(monkeypatch.setattr)


class Recorder:
    """A sink that keeps the digest of every packed tensor and the names written natively."""

    def __init__(self):
        self.packed, self.native = {}, []

    def original(self, unit, lease):
        self.native += [extent.name for extent in lease.unit.extents]

    def core(self, unit, name, packed, metrics):
        for bits, tensors in packed.items():
            for suffix, tensor in tensors.items():
                self.packed[f"k{bits}.{name}.{suffix}"] = journaling.tensor_digest(tensor)

    def experts(self, unit, group, packed, metrics):
        for name, tensors in packed.items():
            for suffix, tensor in tensors.items():
                self.packed[f"k4.{name}.{suffix}"] = journaling.tensor_digest(tensor)


def run(root, snapshot, *, units=None, workers=1, codec=None, minimum=1024, prompts=None, sink=None, hooks=None):
    source = sourcing.SnapshotSource(snapshot)
    adapter = glm5_flash.Adapter(source, prompts or tiny.prompts(), units=units)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=minimum)
    identity = journaling.numeric_identity(source=source.identity(), corpus="tiny", recipe=dict(adapter="glm5_flash"),
                                           fork_pin=dict(revision="test"), numeric_files=[glm5_flash.__file__],
                                           contract=contract.identity())
    journal = journaling.Journal(root / "journal", root / "output", identity, [])
    sink = sink or Recorder()
    boundaries = {}

    def keep():
        if journal.edge_unit is not None:
            boundaries[journal.edge_unit] = [record for _, record in journal.edge().records()]

    plan = [unit for name in adapter.units() for unit in adapter.read_plan(name)]
    with source.open(plan, root / "prefetch") as prefetcher:
        # A unit's input boundary is deleted when it seals: keep each one just before that.
        calibrate.CausalPass(adapter, prefetcher, journal, [calibrate.Output(codec or encode.ForkCodec("mul1"), sink)],
                             contract=contract, profile=profiles.profile("gb10"), device="cpu", workers=workers,
                             witness=True, hooks=dict(hooks or {}, seal=lambda unit: keep())).run()
    keep()
    evidence = {unit: journal.evidence(unit) for unit in journal.sealed}
    journal.close()
    return adapter, sink, evidence, boundaries


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tmp_path_factory.mktemp("glm5-flash") / "snapshot")


@pytest.fixture(scope="module")
def adapter(snapshot):
    return glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())


def test_units_modules_and_roles_follow_the_config(adapter):
    assert load("glm5_flash") is glm5_flash.Adapter
    assert adapter.units() == ["embed", "layer-00", "layer-01", "layer-02", "layer-03", "layer-04", "head", "layer-05"]
    kda = [module.name.split("layers.0.")[1] for module in adapter.modules("layer-00")]
    assert kda == ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    mla = adapter.modules("layer-03")
    assert [m.name.split("layers.3.")[1] for m in mla[:7]] == [
        "self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.q_b_proj", "self_attn.o_proj",
        "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"]
    assert [m.bits for m in mla[:7]] == [(8, 6)] * 7 and len(mla) == 7 + 3 * tiny.EXPERTS
    assert all(m.expert and m.bits == (4,) for m in mla[7:])
    assert mla[7].name.endswith("mlp.experts.0.gate_proj") and mla[-1].name.endswith("mlp.experts.31.down_proj")
    assert [m.name for m in adapter.modules("head")] == ["lm_head"]
    # MTP as the MUL1 MC recipe had it: core at the core widths, experts at K4, eh_proj native.
    mtp = adapter.modules("layer-05")
    assert [m.bits for m in mtp[:7]] == [(8, 6)] * 7 and len(mtp) == 7 + 3 * tiny.EXPERTS
    prefix = "model.language_model.layers.5."
    assert adapter.role(prefix + "eh_proj.weight") == "native" and adapter.role(prefix + "enorm.weight") == "native"
    assert adapter.role(prefix + "self_attn.o_proj.weight") == "core"
    assert adapter.role(prefix + "mlp.experts.3.up_proj.weight") == "drafter"
    assert all(m.expert and m.drafter and m.bits == (4,) for m in mtp[7:])
    assert adapter.role("model.visual.blocks.0.attn.qkv.bias") == "native"
    assert adapter.role("lm_head.weight") == "core" and adapter.role("model.language_model.norm.weight") == "native"
    assert adapter.tokens("layer-03") == sum(tiny.PROMPTS)
    assert adapter.tokens("layer-05") == sum(tiny.PROMPTS) - len(tiny.PROMPTS)


def test_read_plan_reads_every_tensor_once_and_the_embedding_again_for_the_mtp_boundary(adapter):
    names = [extent.name for unit in adapter.units() for group in adapter.read_plan(unit) for extent in group.extents]
    embedding = "model.language_model.embed_tokens.weight"
    assert sorted(set(names)) == sorted(adapter.inventory) and names.count(embedding) == 2
    assert len(names) == len(adapter.inventory) + 1
    plan = adapter.read_plan("layer-03")
    assert [group.id for group in plan] == ["layer-03/core", "layer-03/experts-000", "layer-03/experts-016"]
    assert not any(".mlp.experts." in extent.name for extent in plan[0].extents)
    head = [extent.name for extent in adapter.read_plan("head")[0].extents]
    assert {name.split(".")[-2] for name in head if ".layers.5." in name} == {"enorm", "hnorm", "eh_proj"}
    assert adapter.expert_groups("layer-02") is None and adapter.expert_groups("head") is None
    spec = adapter.expert_groups("layer-05")
    assert (spec.count, spec.top_k, spec.stages, spec.input_dtype) == (
        32, 8, (("gate_proj", "up_proj"), ("down_proj",)), torch.bfloat16)


def test_audit_assigns_every_tensor_and_refuses_an_unknown_one(snapshot, tmp_path):
    report = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts()).audit()
    assert report["tensors"]["drafter"] == 3 * tiny.EXPERTS
    assert report["tensors"]["expert"] == 2 * 3 * tiny.EXPERTS and report["tensors"]["core"] == 6 * 7 + 1
    assert sum(report["tensors"].values()) == len(sourcing.SnapshotSource(snapshot).inventory())
    from safetensors.torch import save_file
    for name, message in (("model.language_model.layers.2.self_attn.surprise.weight", "differ from the vendor module"),
                          ("model.visual.blocks.7.attn.qkv.weight", "vision tensors differ from the vendor module"),
                          ("model.other.weight", "no role"), ("model.language_model.layers.9.x", "outside the layer")):
        other = tmp_path / name.split(".")[-2]
        other.mkdir()
        for path in snapshot.iterdir():
            (other / path.name).symlink_to(path)
        save_file({name: torch.ones(4, dtype=torch.bfloat16)}, str(other / "model-extra.safetensors"))
        with pytest.raises(ValueError, match=message):
            glm5_flash.Adapter(sourcing.SnapshotSource(other), tiny.prompts()).audit()
    with pytest.raises(ValueError, match="causal order"):
        glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts(), units=["layer-00"])


def test_worker_count_and_a_repeat_give_the_same_bytes_through_head_and_mtp(snapshot, tmp_path, monkeypatch):
    stub_fork(monkeypatch)
    adapter, first, evidence, boundaries = run(tmp_path / "one", snapshot, workers=1, minimum=64)
    _, second, repeat, _ = run(tmp_path / "three", snapshot, workers=3, minimum=64)
    for row in (*evidence.values(), *repeat.values()):
        row.pop("prefetch")
    assert first.packed == second.packed and evidence == repeat
    assert list(evidence) == adapter.units()
    expected = {f"k{bits}.{module.name}.{suffix}" for unit in adapter.units() for module in adapter.modules(unit)
                for bits in module.bits for suffix in ("trellis", "suh", "svh", "mul1")}
    assert set(first.packed) == expected
    # Every non-expert tensor is written natively once; the embedding is only read again.
    assert sorted(set(first.native)) == sorted(name for name in adapter.inventory if adapter.role(name) != "expert")
    # The head writes the MTP input boundary: one row fewer per prompt, with shifted positions.
    for record, count in zip(boundaries["head"], tiny.PROMPTS, strict=True):
        assert record["hidden"].shape == (1, count - 1, tiny.WIDTH)
        assert record["position_ids"].tolist() == [list(range(1, count))]
    assert [record["hidden"].shape[1] for record in boundaries["layer-05"]] == [count - 1 for count in tiny.PROMPTS]
    assert len(evidence["layer-05"]["route_rows"]) == tiny.EXPERTS and evidence["head"]["modules"].keys() == {"mul1:lm_head"}


def test_every_boundary_is_the_source_forward_whatever_the_outputs(snapshot, tmp_path, monkeypatch):
    """Calibration runs on the original activations: a pass encoding MUL1, one encoding MCG (other
    packed bytes) and the preflight's pass with no outputs (which accumulates no Hessian and encodes
    nothing) hand on the same boundary after every unit, head and MTP layer included."""
    stub_fork(monkeypatch)
    _, mul1, encoded, boundaries = run(tmp_path / "mul1", snapshot, minimum=64)
    _, other, other_evidence, other_boundaries = run(tmp_path / "mcg", snapshot, minimum=64,
                                                     codec=encode.ForkCodec("mcg"))
    assert mul1.packed.keys() == {key.replace(".mcg", ".mul1") for key in other.packed}
    assert all(mul1.packed[key] != other.packed[key.replace(".mul1", ".mcg")] for key in mul1.packed
               if key.endswith(".trellis"))
    source = sourcing.SnapshotSource(snapshot)
    adapter = glm5_flash.Adapter(source, tiny.prompts())

    def refuse(*_):
        raise AssertionError("the source pass accumulated a Hessian")

    contract = type("Refusing", (), dict(host_class="gb10", min_expert_rows=1024, apply=lambda self, device: None,
                                         accumulator=refuse, identity=lambda self: {}))()
    journal = journaling.Journal(tmp_path / "none/journal", tmp_path / "none/output", dict(source=source.identity()), [])
    plan = [unit for name in adapter.units() for unit in adapter.read_plan(name)]
    with source.open(plan, tmp_path / "none/prefetch") as prefetcher:
        calibrate.CausalPass(adapter, prefetcher, journal, (), contract=contract, profile=profiles.profile("gb10"),
                             device="cpu", workers=2, witness=True).run()
    alone = {unit: journal.evidence(unit) for unit in journal.sealed}
    journal.close()
    assert list(alone) == list(encoded) == adapter.units()
    for unit in adapter.units():
        assert alone[unit]["frontier"] == encoded[unit]["frontier"], unit
        assert not alone[unit]["hessians"] and not alone[unit]["modules"]
        # The two encoding passes share every Hessian and route selection (recovery rows included;
        # the source pass asks for none, so its selection receipts differ).
        for key in ("frontier", "hessians", "routes", "route_rows"):
            assert other_evidence[unit].get(key) == encoded[unit].get(key), (unit, key)
    for unit, records in boundaries.items():
        for ours, theirs in zip(records, other_boundaries[unit], strict=True):
            assert all(torch.equal(ours[key], theirs[key]) for key in ours)


def probes():
    return tiny.prompts([40, 12, 21], seed=8)


def test_reference_forward_preflight_passes_and_keeps_the_heldout_boundaries(snapshot, tmp_path):
    source = sourcing.SnapshotSource(snapshot)
    report = preflight.run(glm5_flash.Adapter, source, probes(), tmp_path, device="cpu")
    assert report["status"] == "passed"
    assert report["units"] == ["embed", "layer-00", "layer-01", "layer-02", "layer-03", "layer-04", "head", "layer-05"]
    checks = {row["unit"]: row for row in report["checks"]}
    assert "embed" not in checks and len(checks) == 7
    for unit in ("layer-00", "layer-01", "layer-02", "head"):
        assert checks[unit]["exact"] and checks[unit]["equal"] and checks[unit]["records"] == 3
    for unit in ("layer-03", "layer-04", "layer-05"):
        assert not checks[unit]["exact"] and 0 <= checks[unit]["nmse"] <= glm5_flash.REFERENCE_BAR
    # The 40-token probe is past the DSA budget of this config: a sparse selection was exercised.
    assert probes()[0].numel() > 8 + 4
    for unit in report["units"][1:]:
        store = journaling.RecordStore.load(tmp_path / "heldout" / unit)
        assert len(store) == 3
    with pytest.raises(ValueError, match="already holds a preflight"):
        preflight.run(glm5_flash.Adapter, source, probes(), tmp_path, device="cpu")


def test_preflight_fails_closed_when_the_adapter_path_leaves_the_vendor_forward(snapshot, tmp_path, monkeypatch):
    source = sourcing.SnapshotSource(snapshot)
    down = glm5_flash._Experts.down
    monkeypatch.setattr(glm5_flash._Experts, "down",
                        lambda self, activation, restored, workspace: down(self, activation, restored, workspace) * 1.5)
    with pytest.raises(ValueError, match="layer-03 differs from the vendor forward"):
        preflight.run(glm5_flash.Adapter, source, probes(), tmp_path / "routed", device="cpu")
    monkeypatch.undo()
    finish = glm5_flash.flash.attention_finish
    monkeypatch.setattr(glm5_flash.flash, "attention_finish", lambda block, residual, output: finish(
        block, residual, output * (1 + 2 ** -6)))
    with pytest.raises(ValueError, match="layer-00 differs from the vendor forward"):
        preflight.run(glm5_flash.Adapter, source, probes(), tmp_path / "dense", device="cpu")


def test_template_declares_the_adapter_contract():
    import inspect
    from mcq.adapters import _template
    public = lambda cls: {name: member for name, member in vars(cls).items() if not name.startswith("_")}
    ours, template = public(glm5_flash.Adapter), public(_template.Adapter)
    assert ours.keys() == template.keys()
    for name, member in template.items():
        if inspect.isfunction(member):
            assert list(inspect.signature(member).parameters) == list(inspect.signature(ours[name]).parameters), name
    assert inspect.signature(_template.Adapter.__init__) == inspect.signature(glm5_flash.Adapter.__init__)
    with pytest.raises(ValueError, match="invalid adapter name"):
        load("_template")
    with pytest.raises(ValueError, match="unknown family adapter"):
        load("nonesuch")


def test_audit_checks_the_vision_tower_against_the_vendor_module(snapshot, tmp_path):
    """A name under ``model.visual.`` is not enough: a missing or reshaped tensor is refused."""
    import json
    from safetensors.torch import load_file, save_file
    shard = next(path for path in sorted(snapshot.glob("*.safetensors"))
                 if any(name.startswith("model.visual.") for name in load_file(str(path))))
    victim = next(name for name in load_file(str(shard)) if name.startswith("model.visual.") and "blocks.1." in name)
    for case, message in (("missing", "missing=\\['" + victim.replace(".", "\\.")), ("reshaped", "shape=")):
        other = tmp_path / case
        other.mkdir()
        for path in snapshot.iterdir():
            if path != shard:
                (other / path.name).symlink_to(path)
        tensors = load_file(str(shard))
        value = tensors.pop(victim)
        if case == "reshaped":
            tensors[victim] = torch.cat([value, value])
        save_file(tensors, str(other / shard.name))
        with pytest.raises(ValueError, match="vision tensors differ from the vendor module: .*" + message):
            glm5_flash.Adapter(sourcing.SnapshotSource(other), tiny.prompts()).audit()
    assert json.loads((snapshot / "config.json").read_text())["vision_config"]["depth"] == 2


def test_the_identity_pins_the_transformers_source_the_adapter_executes(adapter, monkeypatch, tmp_path):
    from transformers.models.glm5_next import modeling_glm5_next
    names = [Path(path).name for path in adapter.numeric_files]
    assert names == ["glm5_flash.py", "kda.py", "configuration_glm5_next.py", "modeling_glm5_next.py"]
    lock = __import__("json").loads((fork.REPOSITORY / "third_party/transformers.lock.json").read_text())
    assert adapter.pins() == dict(transformers=dict(revision=lock["revision"],
                                                    source_tree_sha256=lock["source_tree_sha256"]))
    # The same implementation imported from anywhere but the pinned tree is refused.
    copy = tmp_path / "modeling_glm5_next.py"
    copy.write_text(Path(modeling_glm5_next.__file__).read_text())
    monkeypatch.setattr(modeling_glm5_next, "__file__", str(copy))
    with pytest.raises(ValueError, match="not imported from the pinned Transformers source"):
        adapter.pins()


def test_the_dsa_witness_joins_consecutive_windows_of_one_heldout_record():
    """A windowed corpus caps every record at its window, below index_topk + index_kpool on the real
    model; the witness then joins consecutive windows of one source record, never across sources."""
    def window(source, index, start, count):
        return dict(id=f"{source}/w{index:02d}", input_ids=list(range(start, start + count)))
    records = [dict(id="agentic-1", input_ids=list(range(900))),
               window("lc-a", 0, 0, 2048), window("lc-a", 1, 2048, 3),
               window("lc-b", 0, 10_000, 2048), window("lc-b", 1, 12_048, 2048)]
    joined = glm5_flash._joined_windows(records, 2052)
    assert joined == list(range(10_000, 14_096))
    assert glm5_flash._joined_windows(records[:3], 2052) is None
    skipped = [window("lc-c", 0, 0, 2048), window("lc-c", 2, 4096, 2048)]
    assert glm5_flash._joined_windows(skipped, 2052) is None
