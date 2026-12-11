"""Original activations and one pass for several codebooks, on the synthetic family (CPU).

Calibration runs on the source model's activations (``calibrate.ACTIVATIONS``): every boundary the
pass writes is the source forward, whatever the codebooks, and no encode feeds back. So one pass
with three codebooks writes, for each, exactly the bytes a pass with that codebook alone writes,
from Hessians accumulated once.
"""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_synthetic as synthetic
from mcq import calibrate, journal as journaling, profiles, source as sourcing


def layers(root):
    rows = []
    for path in sorted((root / "journal" / "layers").iterdir()):
        layer = json.loads(path.read_text())
        layer["evidence"].pop("prefetch")
        rows.append(layer)
    return rows


def outputs(root, codecs):
    return {name: (root / "output" / name).read_bytes() for name in synthetic.files(codecs)}


def last_edge(root):
    journal = json.loads((root / "journal" / "frontier.json").read_text())
    store = journaling.RecordStore.load(root / "journal" / "edge" / journaling.Journal._edge_name(journal["edge"]))
    return [record["hidden"] for _, record in store.records("hidden")]


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("source") / "snapshot")


@pytest.fixture(scope="module")
def triple(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("triple")
    synthetic.run(root, snapshot, workers=2, codecs=synthetic.TRIPLE)
    return root


def source_forward(snapshot):
    """The synthetic model's own forward from its source weights, independently of the pass: the
    boundary every layer must hand on. The routed sum is reduced in FP32 in ascending expert order,
    the pass's pinned order."""
    tensors = {}
    source = sourcing.SnapshotSource(snapshot)
    inventory = source.inventory()
    raw = (snapshot / "model.safetensors").read_bytes()
    for name, extent in inventory.items():
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[extent.dtype]
        tensors[name] = torch.frombuffer(bytearray(raw[extent.offset:extent.offset + extent.nbytes]),
                                         dtype=dtype).reshape(extent.shape)
    hidden = [tensors["embed.weight"][ids] for ids in synthetic.tokens()]
    for i in range(synthetic.LAYERS):
        proj, gate = tensors[f"layers.{i}.proj.weight"], tensors[f"layers.{i}.gate.weight"]
        up, down = tensors[f"layers.{i}.experts.up"], tensors[f"layers.{i}.experts.down"]
        middle = [x + torch.tanh(x.to(torch.bfloat16) @ proj.T).float() for x in hidden]
        rows = torch.cat(middle)
        scores = torch.sigmoid(rows @ gate.T)
        ids = scores.topk(synthetic.TOP_K, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True)
        combined = torch.zeros_like(rows)
        for expert in range(synthetic.EXPERTS):
            row, slot = (ids == expert).nonzero(as_tuple=True)
            if len(row):
                out = torch.relu(rows[row].to(torch.bfloat16) @ up[expert].T) @ down[expert].T
                combined.index_add_(0, row, out * gamma[row, slot][:, None])
        hidden, offset = [], 0
        for x in middle:
            hidden.append(x + combined[offset:offset + len(x)])
            offset += len(x)
    return hidden


def test_the_boundary_is_the_source_forward(triple, snapshot):
    expected = source_forward(snapshot)
    actual = last_edge(triple)
    assert len(actual) == len(expected)
    for ours, theirs in zip(actual, expected, strict=True):
        # Equal up to the CPU GEMM's blocking of row chunks; a quantized forward would be ~1e-3 off.
        assert (ours - theirs).abs().max() <= 1e-5 * theirs.abs().max()


def test_no_encode_feeds_back_into_calibration(triple, snapshot, tmp_path):
    """A single different codebook sees the same Hessians, routes and boundaries as the triple pass."""
    synthetic.run(tmp_path, snapshot, workers=1, codecs=(synthetic.Codec("delta", -0.45),))
    for single, joint in zip(layers(tmp_path), layers(triple), strict=True):
        assert single["evidence"]["hessians"] == joint["evidence"]["hessians"]
        assert single["evidence"].get("routes") == joint["evidence"].get("routes")
        assert single["evidence"].get("route_rows") == joint["evidence"].get("route_rows")
        assert single["evidence"]["frontier"] == joint["evidence"]["frontier"]


@pytest.mark.parametrize("index", range(len(synthetic.TRIPLE)))
def test_one_pass_writes_what_each_codebook_alone_writes(triple, snapshot, tmp_path, index):
    codec = synthetic.TRIPLE[index]
    synthetic.run(tmp_path, snapshot, workers=3, codecs=(codec,))
    assert outputs(tmp_path, (codec,)) == {name: data for name, data in outputs(triple, synthetic.TRIPLE).items()
                                           if name.startswith(codec.name + "/")}


def test_the_three_packages_differ_and_share_the_source_bytes(triple):
    data = outputs(triple, synthetic.TRIPLE)
    names = [codec.name for codec in synthetic.TRIPLE]
    for kind in ("k8/core.bin", "k6/core.bin", "experts/layer-1.bin"):
        assert len({data[f"{name}/{kind}"] for name in names}) == 3
    assert len({data[f"{name}/original/core.bin"] for name in names}) == 1


def test_every_layer_seals_every_codebook_once(triple):
    for layer in layers(triple)[1:]:
        modules = layer["evidence"]["modules"]
        assert len(modules) == len(synthetic.TRIPLE) * (1 + 2 * synthetic.EXPERTS)
        for codec in synthetic.TRIPLE:
            assert sum(key.startswith(codec.name + ":") for key in modules) == 1 + 2 * synthetic.EXPERTS
        # One Hessian per capture and expert stage, shared by the three codebooks.
        assert len(layer["evidence"]["hessians"]) == 1 + 2 * synthetic.EXPERTS


def test_the_source_pass_without_outputs_writes_the_same_boundaries(triple, snapshot, tmp_path):
    """No outputs: the preflight's pass. No Hessian is accumulated and nothing is encoded."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = synthetic.Adapter(source)

    def refuse(*_):
        raise AssertionError("the source pass accumulated a Hessian")

    contract = type("Refusing", (), dict(host_class="gb10", min_expert_rows=64, apply=lambda self, device: None,
                                         accumulator=refuse))()
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(source=source.identity()), [])
    plan = [unit for name in adapter.units() for unit in adapter.read_plan(name)]
    with source.open(plan, tmp_path / "prefetch") as prefetcher:
        calibrate.CausalPass(adapter, prefetcher, journal, (), contract=contract, profile=profiles.profile("gb10"),
                             device="cpu", workers=2, witness=True).run()
    journal.close()
    assert [layer["evidence"]["frontier"] for layer in layers(tmp_path)] == \
        [layer["evidence"]["frontier"] for layer in layers(triple)]
    assert all(not layer["evidence"]["hessians"] and not layer["evidence"]["modules"] for layer in layers(tmp_path))


def test_one_output_per_codebook(snapshot, tmp_path):
    with pytest.raises(ValueError, match="distinct|one output per codebook"):
        synthetic.run(tmp_path, snapshot, codecs=(synthetic.Codec("same"), synthetic.Codec("same", 0.1)))


def test_the_recipe_names_the_activations():
    assert calibrate.ACTIVATIONS == "original"
