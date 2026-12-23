"""A bundled drafter's routed experts in an MC package (ask #250, #718), on a small synthetic family (CPU).

The family: an embedding, one routed decoder layer with one core projection, the vocabulary head
and an MTP drafter after it (a native dense part and its own routed experts). The drafter is
calibrated from the target's hidden states: ``head`` passes the last decoder output on, and the
drafter pairs it with the next token's embedding. The real causal pass, plan, writer and verifier
run with the GLM tiny suite's stand-in quantizer. The drafter's experts must be packed per expert in
the compact views only, and ``original`` must keep their source stacks byte for byte.
"""
import json
from pathlib import Path
import re
import struct
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import (calibrate, encode, file_layout, journal as journaling, mc_package, profiles, source as sourcing, verify,
                 writer)
from mcq.adapters import Module
import mcq_glm5_flash_tiny as tiny

HIDDEN, INNER, EXPERTS, TOP_K, GROUP, VOCAB = 128, 128, 16, 4, 8, 64
PROMPTS = [37, 41, 29, 44]
TARGET, DRAFT = "model.layers.0.", "mtp.layers.0."
PARTS = ("up", "down")
NAME = "drafter-tiny-MUL1-K4-MC"


def write_snapshot(root, seed=5):
    """A safetensors snapshot in the HF cache layout (the source names its repository and revision)."""
    snapshot = root / "hub/models--test--drafter-tiny/snapshots/0123456789abcdef0123456789abcdef01234567"
    snapshot.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)

    def uniform(*shape):
        return ((torch.rand(shape, generator=g) * 2 - 1) * .1).to(torch.bfloat16)
    tensors = {"model.embed.weight": torch.randn(VOCAB, HIDDEN, generator=g), "lm_head.weight": uniform(VOCAB, HIDDEN),
               "mtp.fc.weight": uniform(HIDDEN, HIDDEN)}
    for prefix in (TARGET, DRAFT):
        tensors[prefix + "proj.weight"] = uniform(HIDDEN, HIDDEN)
        tensors[prefix + "gate.weight"] = torch.randn(EXPERTS, HIDDEN, generator=g) / 4
        tensors[prefix + "experts.up"] = uniform(EXPERTS, INNER, HIDDEN)
        tensors[prefix + "experts.down"] = uniform(EXPERTS, HIDDEN, INNER)
    header, payload = {}, b""
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        code = {torch.bfloat16: "BF16", torch.float32: "F32"}[tensor.dtype]
        header[name] = dict(dtype=code, shape=list(tensor.shape), data_offsets=[len(payload), len(payload) + len(raw)])
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    (snapshot / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + payload)
    (snapshot / "config.json").write_text(json.dumps(dict(model_type="drafter_tiny", hidden_size=HIDDEN)))
    return snapshot


def prompts():
    g = torch.Generator().manual_seed(9)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in PROMPTS]


class Math:
    intermediate = INNER

    def __init__(self, prefix):
        self.prefix = prefix

    def workspace(self, device):
        return None

    def name(self, expert, part):
        return f"{self.prefix}experts.{expert}.{part}"

    def weights(self, tensors, expert):
        return {part: tensors[self.name(expert, part)][0] for part in PARTS}

    def capture(self, stage, chunk, weights, gamma, workspace):
        if stage == 0:
            return chunk * gamma[:, None]
        return torch.relu(chunk.to(torch.bfloat16) @ weights["up"].T).float() * gamma[:, None]

    def down_input(self, chunk, weights, workspace):
        return torch.relu(chunk.to(torch.bfloat16) @ weights["up"].T)

    def down(self, activation, weights, workspace):
        return activation @ weights["down"].T

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


class Adapter:
    """The adapter contract of ``adapters/_template.py`` for the synthetic family, with a drafter.
    ``core_widths=()`` is a plain recipe, which keeps the drafter native (and so has no drafter unit
    here: the test only uses it to show the plan refuses a drafter without a compact view)."""
    name = "drafter_tiny"
    assets = ()
    original_core_dtype = "BF16"

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4):
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        self.prompts = [ids.reshape(-1) for ids in prompts]
        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits

    def units(self):
        return ["embed", "layer-00", "head", "mtp"]

    @property
    def complete(self):
        return True

    def tokens(self, unit):
        shift = int(unit == "mtp")
        return sum(ids.numel() - shift for ids in self.prompts)

    def _experts(self, prefix, drafter):
        return [Module(f"{prefix}experts.{expert}.{part}", *((HIDDEN, INNER) if part == "up" else (INNER, HIDDEN)),
                       (self.expert_bits,), True, drafter) for expert in range(EXPERTS) for part in PARTS]

    def modules(self, unit):
        if unit == "embed":
            return []
        if unit == "head":
            return [Module("lm_head", HIDDEN, VOCAB, self.core_widths)] if self.core_widths else []
        if unit == "mtp":
            return self._experts(DRAFT, True)
        core = [Module(TARGET + "proj", HIDDEN, HIDDEN, self.core_widths)] if self.core_widths else []
        return core + self._experts(TARGET, False)

    def role(self, name):
        if name.startswith(TARGET + "experts."):
            return "expert"
        if name.startswith(DRAFT + "experts."):
            return "drafter"
        core = {TARGET + "proj.weight", "lm_head.weight"}
        return "core" if self.core_widths and name in core else "native"

    def read_plan(self, unit):
        names = {"embed": ["model.embed.weight"], "layer-00": [TARGET + "proj.weight", TARGET + "gate.weight"],
                 "head": ["lm_head.weight"],
                 "mtp": [DRAFT + "proj.weight", DRAFT + "gate.weight", DRAFT + "experts.up", DRAFT + "experts.down",
                         "mtp.fc.weight", "model.embed.weight"]}[unit]
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(self.inventory[name] for name in names), unit)]
        if self.expert_groups(unit) is not None:
            prefix = TARGET if unit == "layer-00" else DRAFT
            for start in range(0, EXPERTS, GROUP):
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", tuple(
                    self.inventory[f"{prefix}experts.{part}"].rows(expert, expert + 1, f"{prefix}experts.{expert}.{part}")
                    for expert in range(start, start + GROUP) for part in PARTS), unit))
        return plan

    def build(self, unit, tensors, context):
        return {name: value.clone().to(context.device) for name, value in tensors.items()}

    @staticmethod
    def _middle(module, prefix, x):
        return x + torch.tanh(x.to(torch.bfloat16) @ module[prefix + "proj.weight"].T).float()

    def _drafter_input(self, module, hidden, ids):
        """The target's hidden state at positions 0..T-2 beside the embedding of tokens 1..T-1."""
        embedded = module["model.embed.weight"][ids[1:]]
        return hidden[:-1] + (embedded.to(torch.bfloat16) @ module["mtp.fc.weight"].T).float()

    def stages(self, module, context):
        unit = context.unit
        if unit == "embed":
            return
        if unit == "head":
            yield calibrate.Capture(modules={"lm_head": module["lm_head.weight"]}, widths=self.core_widths,
                                    rows=lambda: (record["hidden"] for _, record in context.edge("hidden")))
            return
        middle = context.scratch("middle")
        if unit == "mtp":
            # The drafter's dense part is native: only its routed inputs are recorded.
            for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                x = self._drafter_input(module, record["hidden"], ids.to(context.device))
                middle.append(dict(hidden=self._middle(module, DRAFT, x)))
        else:
            yield calibrate.Capture(modules={TARGET + "proj": module[TARGET + "proj.weight"]},
                                    rows=lambda: (record["hidden"] for _, record in context.edge("hidden")),
                                    widths=self.core_widths)
            for _, record in context.edge("hidden"):
                middle.append(dict(hidden=self._middle(module, TARGET, record["hidden"])))
        middle.complete()
        context.state["middle"] = middle

    def expert_groups(self, unit):
        if unit not in ("layer-00", "mtp"):
            return None
        return calibrate.ExpertSpec(count=EXPERTS, top_k=TOP_K, width=HIDDEN, group_size=GROUP,
                                    stages=(("up",), ("down",)), bits=self.expert_bits, chunk_rows=48)

    def routes(self, module, context):
        prefix = DRAFT if context.unit == "mtp" else TARGET
        for _, record in context.state["middle"].records("hidden", device=context.device):
            hidden = record["hidden"]
            scores = torch.sigmoid(hidden @ module[prefix + "gate.weight"].T)
            ids = scores.topk(TOP_K, dim=1, sorted=False).indices
            picked = scores.gather(1, ids)
            yield hidden, ids, picked / picked.sum(dim=1, keepdim=True), calibrate.route_cutoff(scores, ids)

    def cold_scores(self, module, context):
        prefix = DRAFT if context.unit == "mtp" else TARGET
        gate = module[prefix + "gate.weight"]

        def score(inputs, cold):
            weight = gate[cold]
            for chunk in inputs.split(48):
                yield torch.sigmoid(chunk @ weight.T)
        return score

    def expert_math(self, module, context):
        return Math(DRAFT if context.unit == "mtp" else TARGET)

    def finish(self, module, context, combined, bank):
        if context.unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=module["model.embed.weight"][ids.to(context.device)])
            return
        if context.unit == "head":
            # The drafter's input: the target's last decoder output.
            for _, record in context.edge("hidden"):
                yield dict(hidden=record["hidden"])
            return
        offset = 0
        for _, record in context.state["middle"].records("hidden", device=context.device):
            hidden = record["hidden"]
            yield dict(hidden=hidden + combined[offset:offset + len(hidden)])
            offset += len(hidden)

    def expert_patterns(self):
        return [r"^model\.layers\.0\.experts\.\d+\.(?:up|down)$"]

    def view_config(self, view, config, index):
        return config


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return write_snapshot(tmp_path_factory.mktemp("source"))


@pytest.fixture(scope="module")
def package(snapshot, tmp_path_factory):
    """One complete pass through the real writer: (adapter, plan, codebook, package directory, result)."""
    root = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as patch:
        tiny.install(patch.setattr)
        source = sourcing.SnapshotSource(snapshot)
        adapter = Adapter(source, prompts())
        codec = encode.ForkCodec("mul1")
        plan = writer.Plan(adapter, codec.codebook)
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=32)
        journal = journaling.Journal(root / "journal", root / "output", dict(test="drafter"),
                                     [f"{NAME}/{filename}" for filename in plan.files])
        sink = writer.Writer(journal, plan, adapter, codec.codebook, directory=NAME, provenance=dict(test="drafter"))
        read_plan = [read for unit in adapter.units() for read in adapter.read_plan(unit)]
        with source.open(read_plan, root / "prefetch") as prefetcher:
            calibrate.CausalPass(adapter, prefetcher, journal, [calibrate.Output(codec, sink)], contract=contract,
                                 profile=profiles.profile("gb10"), device="cpu", workers=1,
                                 hooks=dict(seal=sink.seal)).run()
        result = sink.finalize()
        journal.close()
    return adapter, plan, codec.codebook, root / "output" / NAME, result


def index(output, view):
    return json.loads((output / mc_package.mc_manifest.FILES[view][0]).read_text())["weight_map"]


def test_the_drafter_unit_follows_the_head_and_its_experts_are_drafter_modules(snapshot):
    adapter = Adapter(sourcing.SnapshotSource(snapshot), prompts())
    assert adapter.units() == ["embed", "layer-00", "head", "mtp"]
    drafter = adapter.modules("mtp")
    assert len(drafter) == 2 * EXPERTS and all(m.expert and m.drafter and m.bits == (4,) for m in drafter)
    assert not any(m.drafter for m in adapter.modules("layer-00"))
    assert adapter.tokens("mtp") == sum(PROMPTS) - len(PROMPTS)
    with pytest.raises(ValueError, match="drafter module is a routed expert"):
        Module(DRAFT + "proj", HIDDEN, HIDDEN, (8, 6), drafter=True)


def test_the_plan_packs_drafter_experts_in_the_compact_views_and_keeps_their_stacks_in_original(snapshot):
    adapter = Adapter(sourcing.SnapshotSource(snapshot), prompts())
    plan = writer.Plan(adapter, tiny.Codebook("mul1"), min_bytes=1, max_bytes=1 << 20)
    stacks = {DRAFT + "experts.up": "original", DRAFT + "experts.down": "original"}
    for name, stack in stacks.items():
        entry = plan.entries["original", name]
        assert plan.stacks[entry.file] == stack and entry.unit == "mtp"
    packed = [entry for (kind, _), entry in plan.entries.items() if kind == writer.COMPACT]
    assert len(packed) == 2 * EXPERTS * 4                    # trellis, suh, svh and the MUL1 marker
    assert {plan.stacks[entry.file] for entry in packed} == {"k8-compact"}
    assert {file_layout.layer_unit(entry.name) for entry in packed} == {("mtp.layers.", 0)}
    # One file per stack and layer, stacks never mixed.
    names = {filename: [name for (_, name), entry in plan.entries.items() if entry.file == filename]
             for filename in plan.files}
    file_layout.require_layout(names, {(filename, name): plan.stacks[filename]
                                       for filename, members in names.items() for name in members})
    original, k8, k6 = (plan.weight_map(view) for view in plan.views)
    module = f"{DRAFT}experts.3.down"
    assert DRAFT + "experts.up" in original and f"{module}.trellis" not in original
    assert DRAFT + "experts.up" not in k8 and k8[f"{module}.trellis"] == k6[f"{module}.trellis"]
    assert f"{TARGET}experts.3.down.trellis" in original and TARGET + "experts.up" not in original
    assert set(plan.core_tensors("original")) == {TARGET + "proj.weight", "lm_head.weight", *stacks}
    assert {f"{module}.trellis", f"{module}.mul1"} <= set(plan.core_tensors("k6-compact"))
    # Every view's shared inventory is the same: the drafter copies are each view's own.
    digests = {mc_package.mc_manifest.shared_inventory_digest(plan.weight_map(view), plan.core_tensors(view))
               for view in plan.views}
    assert len(digests) == 1


def test_the_plan_refuses_a_drafter_whose_source_stacks_are_not_all_kept(snapshot):
    class Partial(Adapter):
        def read_plan(self, unit):
            plan = super().read_plan(unit)
            if unit != "mtp":
                return plan
            core = tuple(extent for extent in plan[0].extents if extent.name != DRAFT + "experts.down")
            return [sourcing.ReadUnit(plan[0].id, core, unit), *plan[1:]]
    with pytest.raises(ValueError, match="not all kept in original.*mtp.layers.0.experts.down"):
        writer.Plan(Partial(sourcing.SnapshotSource(snapshot), prompts()), tiny.Codebook("mul1"))


def test_a_plain_package_keeps_the_drafter_native(snapshot):
    adapter = Adapter(sourcing.SnapshotSource(snapshot), prompts(), core_widths=())
    with pytest.raises(ValueError, match="plain package keeps the drafter native"):
        writer.Plan(adapter, tiny.Codebook("mul1"))


def test_the_package_holds_both_drafter_copies_and_verifies(package, snapshot):
    adapter, plan, codebook, output, result = package
    assert result["status"] == "complete" and result["views"] == ["original", "k8-compact", "k6-compact"]
    checked = verify.package(adapter, plan, codebook, output, exhaustive=True)
    assert checked["modules"] == len(plan.modules) == 1 + 1 + 4 * EXPERTS
    original, k8, k6 = (index(output, view) for view in plan.views)
    with safe_open(str(snapshot / "model.safetensors"), "pt") as file:
        source = {name: file.get_tensor(name) for name in (DRAFT + "experts.up", DRAFT + "experts.down")}
    for name, tensor in source.items():
        with safe_open(str(output / original[name]), "pt") as file:
            assert torch.equal(file.get_tensor(name).view(torch.uint8), tensor.view(torch.uint8))   # byte for byte
        assert name not in k8 and name not in k6
    # Per-expert packed drafter experts in both compact views (one copy), none in original.
    for expert in range(EXPERTS):
        for part in PARTS:
            stem = f"{DRAFT}experts.{expert}.{part}"
            assert stem + ".trellis" not in original and k8[stem + ".trellis"] == k6[stem + ".trellis"]
    with safe_open(str(output / k8[f"{DRAFT}experts.5.up.trellis"]), "pt") as file:
        trellis = file.get_tensor(f"{DRAFT}experts.5.up.trellis")
    assert trellis.dtype == torch.int16 and list(trellis.shape) == [HIDDEN // 16, INNER // 16, 64]
    restored = tiny.reconstruct({"trellis": trellis, "svh": file_tensor(output, k8, f"{DRAFT}experts.5.up.svh")},
                                (INNER, HIDDEN))
    assert torch.isfinite(restored).all() and restored.abs().sum() > 0
    # The metadata: compact views declare the drafter's EXL3 modules, original retains its stacks.
    storage = {view: json.loads((output / mc_package.mc_manifest.FILES[view][2]).read_text()) for view in plan.views}
    drafter = {f"{DRAFT}experts.{e}.{part}" for e in range(EXPERTS) for part in PARTS}
    for view in ("k8-compact", "k6-compact"):
        assert drafter <= storage[view]["tensor_storage"].keys()
        assert storage[view]["tensor_storage"][f"{DRAFT}experts.0.up"]["bits_per_weight"] == 4
        assert "^" + re.escape(f"{DRAFT}experts.0.up") + "$" in storage[view]["module_include"]
        assert not set(source) & storage[view]["retained_native_tensors"].keys()
    assert not drafter & storage["original"]["tensor_storage"].keys()
    assert {name: storage["original"]["retained_native_tensors"][name] for name in source} == {
        name: dict(dtype="BF16", shape=list(tensor.shape)) for name, tensor in source.items()}
    manifest = json.loads((output / "cuteafd-mc.json").read_text())
    cores = {variant["name"]: set(variant["core_tensors"]) for variant in manifest["variants"]}
    assert set(source) <= cores["original"] and f"{DRAFT}experts.0.up.trellis" in cores["k8-compact"]


def file_tensor(output, weight_map, name):
    with safe_open(str(output / weight_map[name]), "pt") as file:
        return file.get_tensor(name)

