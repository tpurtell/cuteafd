"""The GLM Flash adapter on a small snapshot with the real config shape (CPU)."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, encode, fork, journal as journaling, probe, profiles, source as sourcing
from mcq import adapters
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
    # MTP: the block's core (attention, shared experts) at the core widths (#1079), routed experts at K4; the envelope
    # projection eh_proj is native by its shared role (TJ, Ask #349), as are the norms and the router.
    mtp = adapter.modules("layer-05")
    assert [m.name.split("layers.5.")[1] for m in mtp[:7]] == [
        "self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.q_b_proj", "self_attn.o_proj",
        "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"]
    assert [m.bits for m in mtp[:7]] == [(8, 6)] * 7 and len(mtp) == 7 + 3 * tiny.EXPERTS
    prefix = "model.language_model.layers.5."
    assert glm5_flash.SHARED_ROLES == {"eh_proj": adapters.MTP_ENVELOPE} and adapters.stays_native(adapters.MTP_ENVELOPE)
    for leaf in ("eh_proj", "enorm", "hnorm", "mlp.gate"):
        assert adapter.role(prefix + leaf + ".weight") == "native", leaf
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
    assert not any(".layers.5." in name for name in head) and embedding not in head
    mtp_core = [extent.name for extent in adapter.read_plan("layer-05")[0].extents]
    assert {"enorm", "hnorm", "eh_proj"} <= {name.split(".")[-2] for name in mtp_core if ".layers.5." in name}
    assert embedding in mtp_core
    assert adapter.expert_groups("layer-02") is None and adapter.expert_groups("head") is None
    spec = adapter.expert_groups("layer-05")
    assert (spec.count, spec.top_k, spec.stages, spec.input_dtype) == (
        32, 8, (("gate_proj", "up_proj"), ("down_proj",)), torch.bfloat16)


def test_audit_assigns_every_tensor_and_refuses_an_unknown_one(snapshot, tmp_path):
    report = glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts()).audit()
    assert report["tensors"]["drafter"] == 3 * tiny.EXPERTS
    # Seven core projections in each of the five decoder layers and the MTP layer, and lm_head; eh_proj is native.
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
    with pytest.raises(ValueError, match="two or more"):
        glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), [*tiny.prompts(), torch.tensor([7])])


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
    packed bytes) and a pass with no outputs (which accumulates no Hessian and encodes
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


def test_sparse_attention_in_query_blocks_is_the_vendor_one_call_attention(snapshot, monkeypatch):
    """A whole document's queries run in blocks through the vendor's cache: every pool the indexer may choose has the
    same score as in one call over the record, so the same pools are chosen. Only pools that tie at the cut (the
    vendor's relu makes exact zeros) may differ: ``topk`` promises no order for them."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = glm5_flash.Adapter(source, [])
    generator = torch.Generator().manual_seed(861)
    topk, calls = torch.Tensor.topk, []

    def recorded(scores, k, *args, **kwargs):
        result = topk(scores, k, *args, **kwargs)
        calls.append((scores[0].clone(), k, result.indices[0]))
        return result

    def attention(block, x, size):
        """The ``o_proj`` input, and per query its selectable pools' scores and the chosen ones."""
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(glm5_flash, "QUERY_BLOCK", size)
            patch.setattr(torch.Tensor, "topk", recorded)
            rows = glm5_flash._o_input(block, x, None)
        low, queries = torch.finfo(torch.float32).min, []
        for scores, k, indices in calls:
            for row, chosen in zip(scores, indices):
                valid = row > low
                queries.append((row[valid], k, {int(i) for i in chosen if valid[i]}))
        return rows[0], queries, [len(scores) for scores, _, _ in calls]

    dropped = 0
    for unit in ("layer-03", "layer-05"):                       # a target layer, and the MTP decoder
        with source.open(adapter.read_plan(unit)[:1], snapshot.parent / f"blocks-{unit}") as prefetcher:
            lease = prefetcher.take(f"{unit}/core")
            block = adapter.build(unit, lease.tensors, SimpleNamespace(device=torch.device("cpu")))
            lease.release()
        for length in (61, 64, 33):                             # with and without an incomplete last pool
            x = torch.randn(1, length, tiny.WIDTH, generator=generator).to(torch.bfloat16)
            expected, whole, _ = attention(block, x, length)
            seen, kept = [], block.self_attn.indexer.weights_proj
            hook = kept.register_forward_hook(lambda _, args, output: seen.append(args[0].shape[1]))
            rows, blocked, sizes = attention(block, x, 16)
            hook.remove()
            # The record's own projections run once over all of it, and the block is whole again afterwards.
            assert seen == [length] and block.self_attn.indexer.weights_proj is kept
            assert sizes == [16] * (length // 16) + [length % 16] * bool(length % 16)
            same = []
            for (scores, k, chosen), (other, other_k, other_chosen) in zip(whole, blocked, strict=True):
                assert torch.equal(other, scores)
                ranked = scores.sort(descending=True).values
                tied = len(ranked) > k and bool(ranked[k - 1] == ranked[k])
                assert k == other_k and (chosen == other_chosen or tied)
                same.append(chosen == other_chosen)
                dropped += len(scores) > k
            same = torch.tensor(same)
            assert same.float().mean() > 0.9 and probe.nmse(rows[same], expected[same]) < 1e-4
    assert dropped > 100                                        # a real selection, not every pool
    with monkeypatch.context() as patch:
        patch.setattr("transformers.cache_utils.DynamicCache", None)
        glm5_flash._o_input(block, x, None)                     # 33 tokens, a block of 2,048: no cache, one call


@pytest.mark.parametrize("native", [True, False])
def test_a_fed_capture_is_the_hessian_of_its_rows(snapshot, tmp_path, monkeypatch, native):
    """The encoding pass feeds each core Hessian during its one forward; verification asks the same stages for rows.
    Both give the same Hessian bytes for every core projection of a linear, a sparse and the MTP layer. ``eh_proj`` is
    captured, from the normed next-token embedding beside the normed target, only with its native rule disabled."""
    stub_fork(monkeypatch)
    if not native:
        monkeypatch.setattr(glm5_flash, "stays_native", lambda role: False)
    monkeypatch.setattr(glm5_flash, "QUERY_BLOCK", 16)
    _, _, evidence, boundaries = run(tmp_path / "fed", snapshot, minimum=64)
    source = sourcing.SnapshotSource(snapshot)
    adapter = glm5_flash.Adapter(source, tiny.prompts())
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    for unit, before in (("layer-00", "embed"), ("layer-03", "layer-02"), ("layer-05", "head")):
        with source.open(adapter.read_plan(unit)[:1], tmp_path / f"read-{unit}") as prefetcher:
            lease = prefetcher.take(f"{unit}/core")
            context = calibrate.UnitContext(
                unit, torch.device("cpu"),
                lambda *keys, start=0: ((i, {key: record[key] for key in keys or record})
                                        for i, record in enumerate(boundaries[before])),
                lambda name: journaling.RecordStore(tmp_path / unit / name, durable=False))
            module = adapter.build(unit, lease.tensors, context)
            lease.release()
        captures = list(adapter.stages(module, context))
        assert [name for capture in captures for name in capture.modules] == [
            row.name for row in adapter.modules(unit) if not row.expert]
        if unit == "layer-05":
            eh = "model.language_model.layers.5.eh_proj"
            assert (eh in captures[0].modules) == (not native)
            assert adapter.role(eh + ".weight") == ("native" if native else "core")
            assert ("eh" in adapter._taps(5)) == (not native)
        for capture in captures:
            accumulator = contract.accumulator(next(iter(capture.modules.values())).shape[1], "cpu")
            for rows in capture.rows():
                accumulator.add(rows)
            assert calibrate.hessian_witness(calibrate.raw_hessian(accumulator)) == \
                evidence[unit]["hessians"]["+".join(capture.modules)], (unit, list(capture.modules))


def test_the_long_probe_reaches_past_the_selection_budget(adapter):
    budget = adapter.config["index_topk"]
    records = [dict(id=f"r{i}", input_ids=list(range(count))) for i, count in enumerate((5, 9, 100))]
    assert [len(row) for row in adapter.probes(records)] == [5, 9, 100, glm5_flash.WITNESS_BUDGETS * budget]
    assert len(adapter.probes([*records[:2], dict(id="r", input_ids=list(range(budget + 4)))])[-1]) == budget + 4
    with pytest.raises(ValueError, match="DSA witness length"):
        adapter.probes(records[:2])


def probed(source, root, adapter_class=glm5_flash.Adapter):
    """The probe's arithmetic by unit, without outputs: nothing is accumulated or encoded."""
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
    report = probe.run(adapter_class, source, tiny.prompts(), root, outputs=(), contract=contract,
                       profile=profiles.profile("gb10"), device="cpu", workers=1)
    return {row["unit"]: row for row in report["kinds"]}


def test_the_probe_holds_one_layer_of_every_kind_to_the_vendor_forward(snapshot, tmp_path, monkeypatch):
    """The record is past the DSA budget and several query blocks long; the vendor's forward takes it in one call."""
    monkeypatch.setattr(glm5_flash, "QUERY_BLOCK", 16)
    rows = probed(sourcing.SnapshotSource(snapshot), tmp_path)
    assert {unit: row["kind"] for unit, row in rows.items()} == {
        "layer-00": "linear_attention, dense", "layer-03": "deepseek_sparse_attention, sparse",
        "layer-04": "linear_attention, sparse", "head": "head", "layer-05": "mtp"}
    checks = {unit: row["arithmetic"] for unit, row in rows.items()}
    for unit in ("layer-00", "head"):
        assert checks[unit]["exact"] and checks[unit]["equal"]
    for unit in ("layer-03", "layer-04", "layer-05"):
        assert not checks[unit]["exact"] and 0 <= checks[unit]["nmse"] <= glm5_flash.REFERENCE_BAR
    # The stream grows with the layers before: the input of a later layer is the larger one.
    assert rows["layer-00"]["input_scale"] == 1 and rows["layer-04"]["input_scale"] > 1 and rows["head"]["input_scale"] > 1


def test_the_probe_fails_closed_when_the_adapter_path_leaves_the_vendor_forward(snapshot, tmp_path, monkeypatch):
    source = sourcing.SnapshotSource(snapshot)
    down = glm5_flash._Experts.down
    monkeypatch.setattr(glm5_flash._Experts, "down",
                        lambda self, activation, restored, workspace: down(self, activation, restored, workspace) * 1.5)
    with pytest.raises(ValueError, match="layer-03 differs from the vendor forward"):
        probed(source, tmp_path / "routed")
    assert not (tmp_path / "routed/probe.json").exists() and not (tmp_path / "routed/probe").exists()
    monkeypatch.undo()
    finish = glm5_flash.flash.attention_finish
    monkeypatch.setattr(glm5_flash.flash, "attention_finish", lambda block, residual, output: finish(
        block, residual, output * (1 + 2 ** -6)))
    with pytest.raises(ValueError, match="layer-00 differs from the vendor forward"):
        probed(source, tmp_path / "dense")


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


def test_routed_core_bytes_match_the_materialized_blocks(adapter, tmp_path):
    sizes = []
    for unit in adapter.units():
        if adapter.expert_groups(unit) is None:
            continue
        core = adapter.read_plan(unit)[0]
        with adapter.source.open([core], tmp_path / unit) as prefetcher:
            with prefetcher.take(core.id) as lease:
                block = adapter.build(unit, lease.tensors, SimpleNamespace(device=torch.device("cpu")))
                sizes.append(sum(t.nbytes for t in block.state_dict().values() if not t.is_meta))
    assert adapter._routed_core_bytes() == max(sizes)


def test_the_calculated_working_set_covers_the_measured_peaks():
    """GLM-5.3-Flash, 1,842,467 rows. Larger of GB10 and Max-Q (#1012), then four-worker RTX (#853)."""
    measured = {1: 57_610_224_128, 2: 66_011_411_456, 4: 74_887_126_528}
    layer = SimpleNamespace(tokens=lambda unit: 1_842_467, width=4096, _routed_core_bytes=lambda: 329_959_256,
                            config=dict(hc_mult=4, moe_intermediate_size=2048))
    for workers, peak in measured.items():
        device = glm5_flash.Adapter.working_set(layer, workers)["device"]
        assert 1 <= sum(device.values()) / peak < 1.1, workers
        assert device["gate_up"] == (workers + 1) * (64 << 20)
    # At four workers the default 80% share of the RTX in #853 must still admit the layer
    # (~15.32 MiB static working-set headroom with shared H_all saving 192 MiB runtime stage-0 VRAM
    # over per-worker h_rec; use --workers 3 as the clean fallback if larger corpora exceed the 4-worker RTX cap).
    assert sum(device.values()) <= 81_576_276_787
