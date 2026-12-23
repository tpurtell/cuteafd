"""The held-out records a pass carries beside its calibration records (CPU, synthetic and tiny GLM Flash families)."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_glm5_flash_tiny as tiny
import mcq_synthetic as synthetic
from mcq import calibrate, cli, encode, heldout, journal as journaling, probe, profiles, source as sourcing
from test_mcq_determinism import evidence, outputs


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("source") / "snapshot")


@pytest.fixture(scope="module")
def carried(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("carried")
    synthetic.run(root, snapshot, cache=False, carried=True, reply_ref=True)
    return root


def files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


# Standard tier checks multi-worker parity (workers=3 vs carried workers=1); workers=1 lives in test_mcq_heldout_dev.py.
@pytest.mark.parametrize("workers", [3])
def test_a_pass_writes_the_same_bytes_with_and_without_them(carried, snapshot, tmp_path, workers):
    """Packed bytes, Hessians, route selections, boundaries and the reply-reference sums."""
    synthetic.run(tmp_path, snapshot, cache=False, reply_ref=True, workers=workers)
    assert outputs(tmp_path) == outputs(carried) and evidence(tmp_path) == evidence(carried)
    assert files(tmp_path / "reply-ref") == files(carried / "reply-ref") and files(carried / "reply-ref")
    assert not (tmp_path / "heldout").exists()


def test_no_expert_chunk_holds_rows_of_both(snapshot, tmp_path, monkeypatch):
    chunks, calibration, beside = calibrate.ExpertBank.chunks, sum(synthetic.PROMPTS), sum(synthetic.CARRIED)
    seen = set()
    monkeypatch.setattr(calibrate.ExpertBank, "chunks", lambda self, rows, *args, **options: seen.add(
        len(self.inputs)) or chunks(self, rows, *args, **options))
    synthetic.run(tmp_path, snapshot, cache=False, carried=True)
    assert seen == {calibration, beside}


def test_the_saved_rows_are_the_source_forward_of_the_records_alone(carried, snapshot, tmp_path):
    """The last layer's core input is the boundary a pass over only these records hands it, and an expert's rows are
    its routed ones."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = synthetic.carried_adapter(source)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
    journal, before = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(alone=True), []), {}

    def keep(unit):
        if journal.edge_unit is not None:
            before[unit] = torch.cat([record["hidden"] for _, record in journal.edge().records()])
    with source.open([read for unit in adapter.units() for read in adapter.read_plan(unit)], tmp_path / "read") as reads:
        calibrate.CausalPass(adapter, reads, journal, (), contract=contract, profile=profiles.profile("gb10"),
                             device="cpu", hooks=dict(seal=keep)).run()
    journal.close()
    assert sorted(path.name for path in (carried / "heldout").iterdir()) == ["edge", "layer-0", "layer-2"]
    inventory = source.inventory()
    for unit in ("layer-0", "layer-2"):
        core, up, down = heldout.Captures.load(carried / "heldout" / unit, torch.device("cpu"))
        (name, weight), = core[1].items()
        assert name == f"layers.{unit[-1]}.proj" and torch.equal(core[0], before[unit])
        raw = (snapshot / "model.safetensors").read_bytes()
        extent = inventory[name + ".weight"]
        assert journaling.tensor_bytes(weight) == raw[extent.offset:extent.offset + extent.nbytes]
        (up_name, _), (down_name, _) = *up[1].items(), *down[1].items()
        assert up_name.removesuffix("up") == down_name.removesuffix("down") and 0 < len(up[0]) == len(down[0])


def test_heldout_routed_stage0_and_stage1_captures_are_g_weighted(carried, snapshot):
    """Held-out routed captures scale rows by sqrt(gamma) on stage 0 (gate/up) and stage 1 (down),
    matching linear g-weighted calibration and catching any g^2 or unweighted regression."""
    from safetensors import safe_open
    with safe_open(str(snapshot / "model.safetensors"), "pt") as file:
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    adapter = synthetic.carried_adapter(sourcing.SnapshotSource(snapshot))
    hidden = torch.cat([tensors["embed.weight"][ids] for ids in adapter.prompts])
    for layer_idx in range(synthetic.LAYERS):
        prefix = f"layers.{layer_idx}."
        proj, gate = tensors[prefix + "proj.weight"], tensors[prefix + "gate.weight"]
        w_up, w_down = tensors[prefix + "experts.up"], tensors[prefix + "experts.down"]
        middle = hidden + torch.tanh(hidden.to(torch.bfloat16) @ proj.T).float()
        scores = torch.sigmoid(middle @ gate.T)
        ids = scores.topk(synthetic.TOP_K, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True)
        if layer_idx in (0, 2):
            unit = f"layer-{layer_idx}"
            _, up_cap, down_cap = heldout.Captures.load(carried / "heldout" / unit, torch.device("cpu"))
            (up_name, up_w), = up_cap[1].items()
            expert = int(up_name.split(".")[3])
            mask = ids == expert
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            exp_x = middle[token_idx]
            exp_g = gamma[token_idx, slot_idx]
            assert not torch.allclose(exp_g, torch.ones_like(exp_g))
            exp_scale = exp_g.clamp_min(0.0).sqrt()[:, None]
            act = torch.relu(exp_x.to(torch.bfloat16) @ up_w.T).float()
            expected_stage0 = exp_x * exp_scale
            expected_stage1 = act * exp_scale
            torch.testing.assert_close(up_cap[0], expected_stage0, rtol=0, atol=0)
            torch.testing.assert_close(down_cap[0], expected_stage1, rtol=0, atol=0)
            # Legacy g^2-weighted and unweighted rows must NOT match the saved held-out captures.
            assert not torch.allclose(up_cap[0], exp_x * exp_g[:, None], rtol=1e-3, atol=1e-4)
            assert not torch.allclose(down_cap[0], act * exp_g[:, None], rtol=1e-3, atol=1e-4)
            assert not torch.allclose(up_cap[0], exp_x, rtol=1e-3, atol=1e-4)
            assert not torch.allclose(down_cap[0], act, rtol=1e-3, atol=1e-4)
        combined = torch.zeros_like(middle)
        for e in range(synthetic.EXPERTS):
            mask = ids == e
            if mask.any():
                t_idx, s_idx = mask.nonzero(as_tuple=True)
                out = (torch.relu(middle[t_idx].to(torch.bfloat16) @ w_up[e].T) @ w_down[e].T).float()
                combined.index_add_(0, t_idx, out * gamma[t_idx, s_idx][:, None])
        hidden = middle + combined


# Standard tier checks late-layer SIGKILL restart with carried held-out records; layer-0 lives in test_mcq_heldout_dev.py.
@pytest.mark.parametrize("unit, groups", [("layer-2", 3)])
def test_a_killed_run_goes_on_with_them(carried, snapshot, tmp_path, unit, groups):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot), "--carried"]
    assert subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)]).returncode == 137
    assert subprocess.run(command).returncode == 0
    assert outputs(tmp_path) == outputs(carried) and files(tmp_path / "heldout") == files(carried / "heldout")


def test_a_held_out_miss_stops_the_run_with_the_layer_open(tmp_path, monkeypatch):
    """The first layer of each kind is measured from its packed bytes before it seals."""
    tiny.cpu_kda()
    snapshot = tiny.write_snapshot(tiny.snapshot_path(tmp_path / "source"))
    root = tmp_path / "root"
    tiny.prepare(root, monkeypatch.setattr)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    with monkeypatch.context() as patch:
        patch.setitem(encode.ERROR_BARS, 4, 1e-12)
        with pytest.raises(ValueError, match=r"layers\.3\.mlp\.experts\.\d+\.gate_proj K4 held-out NMSE"):
            cli.run(recipe, root, device="cpu", budgets=tiny.BUDGETS)
    frontier = json.loads((root / "journal/frontier.json").read_text())
    assert frontier["units"] == ["embed", "layer-00", "layer-01", "layer-02"] and not (root / "run.json").exists()
    result = cli.run(recipe, root, device="cpu", budgets=tiny.BUDGETS)
    events = [json.loads(line) for line in (root / "journal/events.jsonl").read_text().splitlines()]
    measured = {row["unit"]: row["rows"] for row in events if row["event"] == "heldout"}
    assert result["status"] == "complete" and list(measured) == ["layer-00", "layer-03", "layer-04", "head", "layer-05"]
    assert all(0 < row["heldout_nmse"] <= row["heldout_bar"] for rows in measured.values() for row in rows[next(iter(rows))])
