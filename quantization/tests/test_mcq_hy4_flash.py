"""The Hy4-flash adapter on small random snapshots of both releases (CPU).

The layer probe holds the pass to the reference's ``layer_forward``, but both sides share the reference's functions and the
adapter's Engram rounding. What the probe cannot see is checked here against expectations written out in this file: the
Engram rounding of either config over the whole stack, and the input rows of every core projection.
"""
import contextlib
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import weakref

import pytest
import torch
from safetensors import safe_open
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, engram_fp8, fitq2, fitq2_verify, fork, journal as journaling, naming, panel_v5, \
    probe, profiles, source as sourcing, verify
from mcq.adapters import hy4_flash
from mcq.adapters.hy4_flash import common, reference
import mcq_hy4_flash_tiny as tiny

PART = 16 * 96 * 2                    # 16 rows: a table of 152 rows is read in ten parts
TABLE = "model.layers.{}." + reference.TABLE


@pytest.fixture(autouse=True)
def small(monkeypatch):
    tiny.small_vision(monkeypatch.setattr)
    monkeypatch.setattr(hy4_flash, "TABLE_PART_BYTES", PART)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    """Hy4-flash (rows rounded to FP8) and Hy4.1-flash (rows as stored), by ``engram_fp8_embedding``."""
    with pytest.MonkeyPatch.context() as patch:
        tiny.small_vision(patch.setattr)
        return {not new: tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")), new=new)
                for new in (False, True)}


def adapter(snapshot, prompts=None, **options):
    return hy4_flash.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts() if prompts is None else prompts, **options)


def official_rounding(rows):
    """The official ``_fp8_round_trip`` on BF16 rows, written out."""
    rows = rows.to(torch.bfloat16)
    scale = rows.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448
    return (rows + ((rows / scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.bfloat16) * scale - rows)).float()


def expected_stack(snapshot, tokens):
    """Every layer's output for one prompt: the reference with its own loader, and the rounding above."""
    checkpoint = reference.Checkpoint(snapshot)
    c = reference.Config.parse(json.loads((snapshot / "config.json").read_text()))
    plain = reference.Config(dict(c.text, engram_layer_ids=()), c.masked_tokens)
    embedding = checkpoint.load(hy4_flash.EMBEDDING)
    x, outputs = embedding[tokens][:, None].expand(-1, c.hc_mult, -1), []
    for index in range(c.num_hidden_layers):
        w = checkpoint.layer(c, index)
        if index + 1 in c.engram_layer_ids:
            x = x + reference.engram(x, tokens, w, c, index, round_trip=official_rounding)
        x = reference.layer_forward(x, tokens, w, plain, index)
        outputs.append(x)
    return outputs


def source_pass(root, subject, outputs=()):
    """The causal pass over ``subject``, with every unit's boundary."""
    source, boundaries, finish = subject.source, {}, subject.finish

    def kept(module, context, combined, bank):
        for record in finish(module, context, combined, bank):
            boundaries.setdefault(context.unit, []).append(record["hidden"].clone())
            yield record
    subject.finish = kept
    journal = journaling.Journal(root / "journal", root / "output", dict(test=1), [])
    plan = [read for unit in subject.units() for read in subject.read_plan(unit)]
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    with source.open(plan, root / "prefetch") as prefetcher:
        calibrate.CausalPass(subject, prefetcher, journal, list(outputs), contract=contract,
                             profile=profiles.profile("gb10"), device="cpu", workers=1).run()
    journal.close()
    return boundaries


def without_encoding(monkeypatch, seen):
    """An output for an encoding pass whose encodes only record ``{matrix: (Hessian, weight)}`` of the core."""
    class Encodes:
        parallel = False

        def __init__(self, captures, device, **_):
            for modules, raw, widths in captures:
                assert tuple(widths) == (6,)
                for name, weight in modules.items():
                    seen[name] = raw["H"].clone(), weight.clone(), raw["count"]

        def results(self):
            return iter(())
        __enter__, __exit__ = lambda self: self, lambda self, *_: None

    class Sink:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(encode, "CoreEncodes", Encodes)
    monkeypatch.setattr(encode, "fit_groups", lambda *args, _fit=encode.fit_groups, **options: _fit(
        *args, **dict(options, codecs=(), commit=lambda group, results: None)))
    return calibrate.Output(encode.Fitq2Codec(), Sink())


def errors(snapshot, root):
    """The pass's worst NMSE per layer against ``expected_stack``."""
    subject = adapter(snapshot)
    boundaries, worst = source_pass(root, subject), {}
    for number, tokens in enumerate(subject.prompts):
        for index, expected in enumerate(expected_stack(snapshot, tokens)):
            unit = f"layer-{index:02d}"
            actual = boundaries[unit][number]
            assert actual.shape == expected.shape and actual.dtype == torch.float32
            worst[unit] = max(worst.get(unit, 0.0), probe.nmse(actual, expected))
    return worst


# The checkpoint.
def test_roles_modules_and_reads_follow_the_config(snapshots):
    subject = adapter(snapshots[True])
    report = subject.audit()
    assert report["tensors"]["expert"] == 2 * 4 and report["tensors"]["core"] == 8 + 4 * 10
    leaves = [module.name.removeprefix("model.layers.0.") for module in subject.modules("layer-00")]
    assert leaves == ["self_attn.q_a_proj", "self_attn.linear_gate", "self_attn.q_b_proj", "self_attn.kv_b_proj",
                      "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    routed = [module.name.removeprefix("model.layers.1.") for module in subject.modules("layer-01")]
    assert routed[5:10] == ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.routed_expert_down_proj",
                            "mlp.shared_experts.down_proj", "mlp.routed_expert_up_proj"]
    assert routed[10:13] == [f"mlp.experts.0.{part}" for part in hy4_flash.PARTS] and len(routed) == 10 + 3 * tiny.EXPERTS
    assert subject.modules("embed") == subject.modules("head") == []
    for name in ("lm_head.weight", "model.layers.1.self_attn.kv_a_proj_with_mqa.weight", TABLE.format(1),
                 "model.layers.1.engram_layer.value_proj.weight", "model.layers.1.mlp.gate.weight",
                 "model.layers.1.self_attn.compressed_indexer.query_projection.weight",
                 "model.dfly_layers.0.mlp.down_proj.weight", "vit.perceive.image_newline"):
        assert subject.role(name) == "native", name
    # Every byte is read exactly once.
    ranges = {}
    for unit in subject.units():
        for read in subject.read_plan(unit):
            for extent in read.extents:
                ranges.setdefault(extent.file, []).append((extent.offset, extent.offset + extent.nbytes))
    whole = {}
    for extent in subject.inventory.values():
        whole.setdefault(extent.file, []).append((extent.offset, extent.offset + extent.nbytes))
    for file, rows in ranges.items():
        rows.sort()
        assert all(a[1] == b[0] for a, b in zip(rows, rows[1:])), file
        assert (rows[0][0], rows[-1][1]) == (min(whole[file])[0], max(whole[file])[1])
    assert set(ranges) == set(whole)


@pytest.mark.parametrize("new", (False, True))
def test_audit_holds_the_whole_inventory_to_the_config(snapshots, tmp_path, new):
    snapshot = snapshots[not new]
    adapter(snapshot).audit()
    config = json.loads((snapshot / "config.json").read_text())
    for change in (dict(dfly_enable_hidden_correction=new, dfly_enable_logit_correction=not new,
                        dfly_logit_correction_rank=8, dfly_logit_correction_num_slots=7,
                        dfly_confidence_head_with_lc=False),          # the other release's drafter
                   dict(text_config=dict(config["text_config"], engram_layer_ids=[2])),
                   dict(text_config=dict(config["text_config"], n_routed_experts=16))):
        root = tmp_path / hashlib.sha256(json.dumps(change).encode()).hexdigest()[:8]
        root.mkdir()
        for path in snapshot.iterdir():
            (root / path.name).symlink_to(path)
        (root / "config.json").unlink()
        (root / "config.json").write_text(json.dumps(dict(config, **change)))
        with pytest.raises(ValueError, match="differ from the Hy4-flash contract"):
            adapter(root).audit()


def test_only_a_fitq2_recipe_and_a_causal_prefix_are_accepted(snapshots):
    for widths in ((), (8, 6)):
        with pytest.raises(ValueError, match="one core width"):
            adapter(snapshots[True], core_widths=widths)
    with pytest.raises(ValueError, match="causal prefix"):
        adapter(snapshots[True], units=["embed", "layer-01"])


# The forward.
@pytest.mark.parametrize("fp8", (True, False))
def test_the_stack_equals_the_reference_with_the_rounding_the_config_names(snapshots, tmp_path, monkeypatch, fp8):
    worst = errors(snapshots[fp8], tmp_path / "right")
    assert set(worst) == {f"layer-{index:02d}" for index in range(tiny.LAYERS)}
    assert max(worst.values()) < 1e-10, worst
    # Planted: the other config's rule. Layer 0 has no Engram table; from layer 1 on every output is off.
    if fp8:
        monkeypatch.setattr(hy4_flash, "engram_round_trip", lambda rows: rows)
    else:
        engram = reference.engram
        monkeypatch.setattr(reference, "engram", lambda x, tokens, w, c, index, round_trip: engram(
            x, tokens, w, type(c)(dict(c.text, engram_fp8_embedding=True), c.masked_tokens), index, round_trip=round_trip))
    subject = adapter(snapshots[fp8])
    boundaries = source_pass(tmp_path / "wrong", subject)
    monkeypatch.undo()
    tokens = subject.prompts[0]
    expected = expected_stack(snapshots[fp8], tokens)
    off = [probe.nmse(boundaries[f"layer-{index:02d}"][0], expected[index]) for index in range(tiny.LAYERS)]
    assert off[0] < 1e-10 and min(off[1:]) > 1e-8, off


def test_the_rounding_is_the_official_one_in_bf16_and_not_the_references_f32_rounding():
    g = torch.Generator().manual_seed(1)
    rows = (torch.randn(4, 4096, 96, generator=g) * .03).to(torch.bfloat16).float()
    ours = hy4_flash.engram_round_trip(rows)
    assert torch.equal(ours, official_rounding(rows)) and not torch.equal(ours, reference.fp8_roundtrip(rows))


def probed(snapshot, root):
    return probe.run(hy4_flash.Adapter, sourcing.SnapshotSource(snapshot), tiny.prompts(), root, outputs=(),
                     contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1),
                     profile=profiles.profile("gb10"), device="cpu", workers=1)


class Live(TorchDispatchMode):
    """The peak of the storage that operations hold at once."""
    def __init__(self):
        super().__init__()
        self.sizes, self.now, self.peak = {}, 0, 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        out = function(*args, **(kwargs or {}))
        for value in tree_leaves(out):
            if isinstance(value, torch.Tensor) and (size := value.untyped_storage().nbytes()):
                storage = value.untyped_storage()
                if storage._cdata not in self.sizes:
                    self.sizes[storage._cdata] = size
                    self.now += size
                    self.peak = max(self.peak, self.now)
                    weakref.finalize(storage, self._drop, storage._cdata)
        return out

    def _drop(self, key):
        self.now -= self.sizes.pop(key)


@pytest.mark.parametrize("index", range(tiny.LAYERS))
def test_a_long_record_costs_its_length_and_the_working_set_counts_it(snapshots, index):
    peaks, unit, stored = [], f"layer-{index:02d}", tensors(snapshots[False])
    for count in (1024, 2048):
        subject = adapter(snapshots[False], tiny.prompts([count]))
        assert subject.whole_documents
        module = subject.build(unit, {extent.name: stored[extent.name] for extent in subject._held(index)},
                               types.SimpleNamespace(unit=unit, device=torch.device("cpu")))
        if hy4_flash.TABLE in module.w:
            module.w[hy4_flash.TABLE].fill(0, stored[TABLE.format(index)])
        hidden = torch.randn(count, subject.config.hc_mult, subject.width)
        with torch.inference_mode(), Live() as live:
            subject._forward(module, hidden, subject.prompts[0])
        peaks.append(live.peak)
        assert .4 < live.peak / subject._forward_bytes() < 1     # with its finished rows
    assert peaks[1] < 2.1 * peaks[0]


def test_the_working_set_counts_the_journals_buffers(snapshots, tmp_path, monkeypatch):
    """The edge's reader, the next edge's writer and the attention's reader live at once, each with its own buffers."""
    monkeypatch.setattr(journaling, "STAGE_BYTES", 1 << 12)
    buffers, peak, reserve = weakref.WeakSet(), 0, journaling._Buffer.reserve

    def counted(self, nbytes):
        nonlocal peak
        value = reserve(self, nbytes)
        buffers.add(self)
        peak = max(peak, sum(buffer.capacity for buffer in buffers))
        return value
    monkeypatch.setattr(journaling._Buffer, "reserve", counted)
    subject = adapter(snapshots[False], tiny.prompts([700] * 8))
    source_pass(tmp_path, subject, [without_encoding(monkeypatch, {})])
    staging = subject.working_set(1)["host"]["record_staging"]
    assert staging / 2 < peak <= staging


def test_admission_counts_the_staging_buffers_in_unified_memory(snapshots):
    subject = adapter(snapshots[False])
    reads = [read for unit in subject.units() for read in subject.read_plan(unit)]

    def admit(available, device="cuda:0"):
        return cli._admit_memory(subject, reads, profiles.profile("gb10"), 1, device, dict(
            mem_available=available + profiles.OS_RESERVE_BYTES, container_remaining=None, device_free=1 << 40,
            device_cap=1 << 40))
    pool = admit(1 << 40)["pools"][0]
    staging = subject.working_set(1)["host"]["record_staging"]
    assert pool["owners"]["record_staging"] == pool["owners"]["pinned_staging_cache"] == staging > 0
    admit(pool["required"])
    for short in (1, staging, 2 * staging):
        with pytest.raises(MemoryError, match="unified RAM"):
            admit(pool["required"] - short)


def test_the_probe_compares_every_layer_kind_past_the_token_budget(snapshots, tmp_path):
    subject = adapter(snapshots[True])
    assert subject.reference_tokens == tiny.BUDGET + 256
    rows = {row["unit"]: row for row in probed(snapshots[True], tmp_path)["kinds"]}
    assert {unit: row["kind"] for unit, row in rows.items()} == {
        "layer-00": "indexed, dense", "layer-01": "indexed, routed, engram", "layer-02": "sliding, routed",
        "layer-03": "indexed, routed", "layer-04": "sliding, routed, engram"}
    assert rows["layer-00"]["arithmetic"]["equal"]


def _silu_first(gate, up, limit):
    torch.nn.functional.silu(gate, inplace=True)
    gate.clamp_(max=limit)
    up.clamp_(min=-limit, max=limit)


def _unlimited(gate, up, limit):
    torch.nn.functional.silu(gate, inplace=True)


def _swapped(self, tensors, expert, *, weights=hy4_flash._Experts.weights):
    found = weights(self, tensors, expert)
    return dict(found, gate_proj=found["up_proj"], up_proj=found["gate_proj"])


def _unscaled(self, module, context, *, routes=hy4_flash.Adapter.routes):
    for rows, ids, gamma in routes(self, module, context):
        yield rows, ids, gamma / self.config.routed_scaling_factor


def _no_shared(x, w, prefix, *, dense=reference.dense):
    return dense(x, w, prefix) * (prefix != hy4_flash.SHARED)


@pytest.mark.parametrize("target, name, mistake", [
    (hy4_flash._Workspace, "_limited", staticmethod(_silu_first)),
    (hy4_flash._Workspace, "_limited", staticmethod(_unlimited)),
    (hy4_flash._Experts, "weights", _swapped),
    (hy4_flash.Adapter, "routes", _unscaled),
    (reference, "dense", _no_shared),
], ids=("silu before the limit", "no limit", "gate and up swapped", "unscaled routes", "no shared expert"))
def test_the_probe_refuses_a_planted_mistake(snapshots, tmp_path, monkeypatch, target, name, mistake):
    if name == "dense":       # wrong in the pass only: the reference side keeps its own function
        whole = reference.layer_forward

        def right(*args, original=reference.dense):
            with monkeypatch.context() as patch:
                patch.setattr(reference, "dense", original)
                return whole(*args)
        monkeypatch.setattr(reference, "layer_forward", right)
    monkeypatch.setattr(target, name, mistake)
    with pytest.raises(ValueError, match="layer-01 differs from the vendor forward"):
        probed(snapshots[True], tmp_path)


# Calibration.
def core_inputs(snapshot, prompts, index):
    """The rows each core projection of a layer reads, from the values between the reference's functions."""
    checkpoint = reference.Checkpoint(snapshot)
    c = reference.Config.parse(json.loads((snapshot / "config.json").read_text()))
    w, found = checkpoint.layer(c, index), {}
    plain = reference.Config(dict(c.text, engram_layer_ids=()), c.masked_tokens)

    def keep(name, value):
        found.setdefault(name, []).append(value)
    with pytest.MonkeyPatch.context() as patch:
        project, mla, tiled, experts = common.project, reference.mla_projections, reference.tiled_sink_attention, \
            reference.routed_experts

        def projections(x, *args):
            keep("self_attn.q_a_proj", x)
            keep("self_attn.linear_gate", x)
            result = mla(x, *args)
            keep("self_attn.q_b_proj", result[0])
            latent = (x @ w["self_attn.kv_a_proj_with_mqa.weight"].T)[:, :c.kv_lora_rank]
            keep("self_attn.kv_b_proj", latent * torch.rsqrt(latent.square().mean(-1, keepdim=True) + c.rms_norm_eps)
                 * w["self_attn.kv_a_layernorm.weight"])
            return result

        def attended(*args, **options):
            result = tiled(*args, **options)
            keep("self_attn.o_proj", result)
            return result

        def routed(*args):
            result = experts(*args)
            keep("mlp.routed_expert_up_proj", result)
            return result

        def fed(x, w, c, index, *, forward=reference.feed_forward):
            prefix = "mlp." if c.mlp_layer_types[index] == "dense" else "mlp.shared_experts."
            for leaf in ("gate_proj", "up_proj"):
                keep(prefix + leaf, x)
            if prefix != "mlp.":
                keep("mlp.routed_expert_down_proj", x)
            keep(prefix + "down_proj", torch.nn.functional.silu(x @ w[prefix + "gate_proj.weight"].T)
                 * (x @ w[prefix + "up_proj.weight"].T))
            return forward(x, w, c, index)
        for name, function in dict(mla_projections=projections, tiled_sink_attention=attended, routed_experts=routed,
                                   feed_forward=fed).items():
            patch.setattr(reference, name, function)
        for tokens in prompts:
            x = checkpoint.load(hy4_flash.EMBEDDING)[tokens][:, None].expand(-1, c.hc_mult, -1)
            if index:
                with patch.context() as unhooked:
                    for name, function in dict(mla_projections=mla, tiled_sink_attention=tiled, routed_experts=experts,
                                               feed_forward=fed.__kwdefaults__["forward"]).items():
                        unhooked.setattr(reference, name, function)
                    x = expected_stack(snapshot, tokens)[index - 1]
            if index + 1 in c.engram_layer_ids:
                x = x + reference.engram(x, tokens, w, c, index, round_trip=official_rounding)
            reference.layer_forward(x, tokens, w, plain, index)
    return {name: torch.cat(rows) for name, rows in found.items()}


@pytest.mark.parametrize("index", range(tiny.LAYERS))
def test_every_core_hessian_is_of_the_rows_its_projection_reads(snapshots, tmp_path, monkeypatch, index):
    seen = {}
    output = without_encoding(monkeypatch, seen)
    subject = adapter(snapshots[True], units=["embed", *[f"layer-{i:02d}" for i in range(index + 1)]])
    source_pass(tmp_path, subject, [output])
    prefix, tensors = f"model.layers.{index}.", reference.Checkpoint(snapshots[True])
    expected = core_inputs(snapshots[True], subject.prompts, index)
    assert {name.removeprefix(prefix) for name in seen if name.startswith(prefix)} == set(expected)
    for name, rows in expected.items():
        hessian, weight, count = seen[prefix + name]
        assert count == sum(tiny.PROMPTS)
        rows = rows.double()
        assert probe.nmse(hessian, rows.T @ rows) < 1e-9, name
        assert torch.equal(weight, tensors.load(f"{prefix}{name}.weight")), name


def test_an_engram_table_needs_every_part_in_order(snapshots):
    subject = adapter(snapshots[True])
    parts = [read.extents[0] for read in subject.read_plan("layer-01") if read.native]
    assert len(parts) == 10 and {part.whole for part in parts} == {TABLE.format(1)}
    rows = hy4_flash._Rows(torch.tensor([0, 20, 151]), (152, 96))
    with pytest.raises(ValueError, match="complete to row 0 of 152"):
        rows.index_select(0, torch.tensor([20]))
    table = torch.randn(152, 96).to(torch.bfloat16)
    rows.fill(0, table[:16])
    with pytest.raises(ValueError, match="starts at row 32, after row 16"):
        rows.fill(32, table[32:48])
    rows.fill(16, table[16:])
    assert torch.equal(rows.index_select(0, torch.tensor([151, 0, 20, 20])), table[[151, 0, 20, 20]])
    with pytest.raises(ValueError, match="outside the gathered rows"):
        rows.index_select(0, torch.tensor([21]))


# The package.
@contextlib.contextmanager
def real_encoder(patch):
    """The fork's encoder itself on the CPU, at beam 1."""
    quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    patch.setattr(quant, "get_quant_stream", lambda device: torch.cpu.current_stream())
    patch.setattr(quant, "quant_stream_scope", lambda device: contextlib.nullcontext(torch.cpu.current_stream()))
    patch.setattr(torch.cuda, "current_stream", lambda device=None: torch.cpu.current_stream())
    patch.setattr(torch.cuda, "stream", torch.cpu.stream)
    patch.setattr(encode, "FITQ_BEAM", 1)
    yield


# Representative projections (ordinary core, late core, expert up, expert down) encoded by the real CPU fork encoder.
REAL_MATRICES = frozenset({
    "model.layers.0.self_attn.q_a_proj",
    "model.layers.1.mlp.routed_expert_up_proj",
    "model.layers.1.mlp.experts.3.up_proj",
    "model.layers.4.mlp.experts.5.down_proj",
})


def run(base, snapshot, patch, *, real=False, adapter_class=None):
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, base / "output"))
    forks, bars = fork.fork_module, dict(encode.ERROR_BARS)
    tiny.prepare(base / "root", snapshot, patch)
    real_seen = set()
    if real:
        stub_fork = fork.fork_module
        orig_encode = encode.Fitq2Codec.encode
        orig_encode_many = encode.Fitq2Codec.encode_many

        def hybrid_encode(self, weight, raw, bits, device, *, name=None):
            if name not in REAL_MATRICES:
                return orig_encode(self, weight, raw, bits, device, name=name)
            with pytest.MonkeyPatch.context() as inner:
                inner.setattr(fork, "fork_module", forks)
                packed, record = orig_encode(self, weight, raw, bits, device, name=name)
            assert record["hessian_weighted_relative_error"] <= 4 * bars[bits], (name, record)
            real_seen.add(name)
            return packed, record

        def hybrid_encode_many(self, items, bits, device, *, names=None):
            items = list(items)
            names = [None] * len(items) if names is None else list(names)
            real_idx = [i for i, n in enumerate(names) if n in REAL_MATRICES]
            if not real_idx:
                return orig_encode_many(self, items, bits, device, names=names)
            stub_idx = [i for i, n in enumerate(names) if n not in REAL_MATRICES]
            out = [None] * len(items)
            if stub_idx:
                stub_res = orig_encode_many(
                    self, [items[i] for i in stub_idx], bits, device, names=[names[i] for i in stub_idx]
                )
                for i, res in zip(stub_idx, stub_res):
                    out[i] = res
            with pytest.MonkeyPatch.context() as inner:
                inner.setattr(fork, "fork_module", forks)
                real_res = orig_encode_many(
                    self, [items[i] for i in real_idx], bits, device, names=[names[i] for i in real_idx]
                )
            for i, res in zip(real_idx, real_res):
                assert res[1]["hessian_weighted_relative_error"] <= 4 * bars[bits], (names[i], res[1])
                real_seen.add(names[i])
                out[i] = res
            return out

        patch.setattr(fork, "fork_module", stub_fork)
        patch.setattr(encode.Fitq2Codec, "encode", hybrid_encode)
        patch.setattr(encode.Fitq2Codec, "encode_many", hybrid_encode_many)
    if adapter_class is not None:
        patch.setattr(hy4_flash, "Adapter", adapter_class)
    with real_encoder(patch) if real else contextlib.nullcontext():
        result = cli.run(recipe, base / "root", device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    if real:
        assert real_seen == REAL_MATRICES, (real_seen, REAL_MATRICES)
    (name, package), = result["packages"].items()
    assert result["status"] == "complete" and package["verify_fitq2"] == "passed"
    return name, Path(package["output"])


@pytest.fixture(scope="module")
def packages(snapshots, tmp_path_factory):
    """One complete package per release: Hy4.1-flash with the real encoder, Hy4-flash with a stand-in."""
    built = {}
    for fp8, snapshot in snapshots.items():
        base = tmp_path_factory.mktemp("package")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(hy4_flash, "TABLE_PART_BYTES", PART)
            built[fp8] = (base, *run(base, snapshot, patch, real=not fp8))
    return built


def tensors(directory):
    found = {}
    for path in Path(directory).glob("*.safetensors"):
        with safe_open(str(path), framework="pt") as reader:
            found.update({name: reader.get_tensor(name) for name in reader.keys() if not name.startswith("__")})
    return found


@pytest.mark.parametrize("fp8", (True, False))
def test_a_complete_encode_verifies_and_keeps_every_native_byte(snapshots, packages, fp8):
    base, name, package = packages[fp8]
    assert name == "hy4-flash-tiny-FITQ2-K4"
    fitq2_verify.verify(package, name=name, fork_decode=fitq2_verify.fork_decoder())
    subject, source, stored = adapter(snapshots[fp8]), tensors(snapshots[fp8]), tensors(package)
    records = json.loads((package / fitq2.MANIFEST).read_text())["tensors"]
    native = [tensor for tensor in subject.inventory if subject.role(tensor) == "native"]
    assert all(records[tensor]["kind"] == "exact" and torch.equal(stored[tensor], source[tensor]) for tensor in native)
    modules = {module.name + ".weight": module for unit in subject.units() for module in subject.modules(unit)}
    packed = {tensor: record for tensor, record in records.items() if record["kind"] == "packed"}
    assert packed.keys() == modules.keys()
    assert all(record["code"] == ("fq4" if modules[tensor].expert else "fq6") for tensor, record in packed.items())
    # The real encoder's codes decode to the source matrices.
    plan = fitq2.Plan.from_adapter(subject)
    for tensor, weight, bar in (
            ("model.layers.0.self_attn.q_a_proj.weight", source["model.layers.0.self_attn.q_a_proj.weight"], 4e-3),
            ("model.layers.1.mlp.routed_expert_up_proj.weight", source["model.layers.1.mlp.routed_expert_up_proj.weight"], 4e-3),
            ("model.layers.1.mlp.experts.3.up_proj.weight", source["model.layers.1." + hy4_flash.GATE_UP][3, 128:], 4e-2),
            ("model.layers.4.mlp.experts.5.down_proj.weight", source["model.layers.4." + hy4_flash.DOWN][5], 4e-2)):
        assert fp8 or probe.nmse(verify.fitq2_matrix(plan, package, tensor, "cpu"), weight) < bar, tensor
    # The held-out check measured the late core projection as every other one.
    events = [json.loads(line) for line in (base / "root/journal/events.jsonl").read_text().splitlines()]
    measured = {row["module"] for event in events if event["event"] == "heldout" for row in event["rows"][name]}
    assert {f"model.layers.{index}.mlp.routed_expert_up_proj" for index in range(1, 5)} <= measured
    assert {module.name for module in subject.modules("layer-00")} <= measured


def test_a_table_in_parts_is_stored_as_the_whole_table(snapshots, packages, tmp_path, monkeypatch):
    """Byte for byte the package of a pass that reads each table as one tensor."""
    class Whole(hy4_flash.Adapter):
        def read_plan(self, unit):
            plan = super().read_plan(unit)
            parts = [read for read in plan if read.native]
            if not parts:
                return plan
            table = self.inventory[parts[0].extents[0].whole]
            return [plan[0], sourcing.ReadUnit(f"{unit}/engram", (table,), unit, native=True), *plan[1 + len(parts):]]

        def gather(self, module, tensors, context):
            for value in tensors.values():
                module.w[hy4_flash.TABLE].fill(0, value)

    base, name, package = packages[True]
    _, whole = run(tmp_path, snapshots[True], monkeypatch, adapter_class=Whole)
    files = sorted(path.name for path in package.iterdir())
    assert files == sorted(path.name for path in whole.iterdir())
    for file in files:
        if file != fitq2.ADDENDUM:            # the numeric identity names the same sources; the addendum the run's own
            assert (package / file).read_bytes() == (whole / file).read_bytes(), file
    digests = json.loads((package / fitq2.MANIFEST).read_text())["meta"]["tensor_sha256"]
    source = tensors(snapshots[True])
    for index in (1, 4):
        raw = source[TABLE.format(index)].view(torch.uint8).numpy().tobytes()
        assert digests[TABLE.format(index)] == hashlib.sha256(raw).hexdigest()


def test_an_interrupted_run_resumes_to_the_same_bytes(snapshots, tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        name, package = run(tmp_path / "whole", snapshots[True], patch)
    base = tmp_path / "resumed"
    recipe = tiny.write_recipe(base / "recipe.toml", snapshots[True], base / "output")
    driver = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(base / "root"),
              "--part-bytes", str(PART)]
    # Killed twice inside a layer: after its table, core and experts are written, before the last core matrix.
    for unit in ("layer-01", "layer-04"):
        assert subprocess.run([*driver, "--kill-unit", unit]).returncode == 137
    subprocess.run(driver, check=True)
    for path in package.glob("*.safetensors"):
        assert path.read_bytes() == (base / "output" / name / path.name).read_bytes(), path.name


@pytest.mark.parametrize("fp8", (True, False))
def test_the_engines_fp8_tables_attach_to_the_package(snapshots, packages, tmp_path, fp8):
    _, name, package = packages[fp8]
    engram_fp8.write(snapshots[fp8], tmp_path / "tables", workers=2)
    engram_fp8.attach(tmp_path / "tables", package)
    report = fitq2_verify.verify(package, name=name, fork_decode=fitq2_verify.fork_decoder())
    assert report["status"] == "passed"
    layers = json.loads((package / fitq2.ADDENDUM).read_text())["engram_fp8"]["layers"]
    assert [row["tensor"] for row in layers] == [TABLE.format(1), TABLE.format(4)]


# Panel v5 through the CLI.
def test_the_cli_reads_a_prepared_panel_v5_whole(snapshots, packages, tmp_path):
    _, _, package = packages[False]
    provenance = json.loads((package / fitq2.ADDENDUM).read_text())
    provenance = provenance.get("provenance", provenance)
    assert provenance["dataset"]["repo_id"] == naming.PANEL_V5_DATASET
    assert sum(row["tokens"] for row in provenance["components"].values()) == sum(tiny.PROMPTS)
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshots[False], tmp_path / "output"))
    tiny.write_corpus(tmp_path, snapshots[False])
    rows, manifest = cli._records(tmp_path, recipe, "calibration")
    assert [len(row["input_ids"]) for row in rows] == tiny.PROMPTS
    assert manifest["dataset"]["manifest_sha256"] == hashlib.sha256((tmp_path / "corpus/manifest.json").read_bytes()).hexdigest()
    assert manifest["chat"]["reasoning_effort"] == dict(high=len(rows)) and not manifest["chat"]["add_generation_prompt"]
    assert provenance["chat"] == manifest["chat"]
    with pytest.raises(ValueError, match="long_context"):
        cli._records(tmp_path, dataclasses.replace(recipe, long_context="windowed"), "calibration")
    with pytest.raises(ValueError, match="needs panel_manifest_sha256"):
        cli._records(tmp_path, dataclasses.replace(recipe, panel_manifest_sha256=None), "calibration")
    # The same rows in another order, with every hash inside the corpus made to fit.
    swapped = tiny.write_corpus(tmp_path, snapshots[False], order=[1, 0, *range(2, len(rows))])
    assert cli._records(tmp_path, dataclasses.replace(recipe, panel_manifest_sha256=swapped), "calibration")
    with pytest.raises(ValueError):
        cli._records(tmp_path, recipe, "calibration")
    tiny.write_corpus(tmp_path, snapshots[False])
    # A corpus of the other checkpoint, and one with other tokens.
    other = tiny.write_snapshot(tiny.snapshot_path(tmp_path, "other"), new=True)
    with pytest.raises(ValueError, match="contract differs"):
        cli._records(tmp_path, dataclasses.replace(recipe, source=other), "calibration")
    path = tmp_path / "corpus/calibration.safetensors"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError):
        cli._records(tmp_path, recipe, "calibration")


def test_the_corpus_command_renders_panel_v5(snapshots, tmp_path, monkeypatch):
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshots[False], tmp_path / "output"))
    seen = []

    def render(source, panel, output, *, source_repo):
        seen.append((source, panel, output, source_repo))
        return dict(manifest_sha256=tiny.write_corpus(tmp_path, snapshots[False]))
    monkeypatch.setattr(panel_v5, "prepare_panel_v5", render)
    manifest = cli.corpus(recipe, tmp_path, tmp_path / "panel")
    assert seen == [(recipe.source, tmp_path / "panel/calibration.jsonl", tmp_path / "corpus", "test/hy4-flash-tiny")]
    assert manifest["components"].keys() == naming.PANEL_V5_COMPONENTS
    assert manifest["panel_manifest_sha256"] == recipe.panel_manifest_sha256
    with pytest.raises(ValueError, match="not the recipe's"):
        cli.corpus(dataclasses.replace(recipe, panel_manifest_sha256="0" * 64), tmp_path, tmp_path / "panel")
