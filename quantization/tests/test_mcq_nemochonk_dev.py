"""Dev-tier NemoChonk MCQ stress tests (full real CPU FITQ quantization + multi-layer SIGKILL subprocess restarts).

Excluded from standard/full ``cpu-gate`` runs; invoke explicitly via:
  scripts/dev/cpu-gate --task <name> --dev quantization/tests/test_mcq_nemochonk_dev.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import cli, encode, naming, source as sourcing
from mcq.adapters import nemochonk
import mcq_nemochonk_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

UNITS = ["embed", *[f"layer-{i:02d}" for i in range(tiny.BLOCKS)], "head", f"layer-{tiny.BLOCKS:02d}"]
NAME = naming.package_name("test/nemochonk-tiny", "mul1", 4, mc=True)


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("nemochonk-dev")))


@pytest.fixture(scope="module")
def adapter(snapshot):
    return nemochonk.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    base = tmp_path_factory.mktemp("reference-dev")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    assert result["status"] == "complete" and list(result["packages"]) == [NAME]
    return recipe, root, output / NAME, result["packages"][NAME]


def package_files(output):
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


@pytest.mark.parametrize("unit,groups", [("layer-02", 0), ("layer-05", 0)])
def test_kill_mid_layer_then_restart_is_byte_identical_subprocess(reference, snapshot, tmp_path, unit, groups):
    _, _, reference_output, _ = reference
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root")]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups + 1)], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    assert frontier["units"] == UNITS[:UNITS.index(unit)]
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert package_files(tmp_path / "output" / NAME) == package_files(reference_output)


class HostStream:
    def wait_stream(self, other):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass


def test_a_mixed_package_gives_the_mtp_experts_the_layers_share_from_their_own_hessians_real_fitq(
        adapter, snapshot, tmp_path, monkeypatch):
    """Real CPU FITQp encoder at 2.5 and 3.5 bits, mean 2.75: every routed layer and the MTP block raise a quarter of
    their matrices, each chosen from its own predicted errors; ``original`` keeps the MTP experts' MXFP4 source."""
    quantize = encode.fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    import reply_ref
    for bits, bar in encode.ERROR_BARS.items():
        monkeypatch.setitem(encode.ERROR_BARS, bits, 3 * bar)            # random weights on a few rows miss the real ones
    monkeypatch.setattr(quantize, "get_quant_stream", lambda device: HostStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: HostStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: stream)
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)
    monkeypatch.setattr(cli, "_records", tiny.records)
    monkeypatch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    root, output = tmp_path / "root", tmp_path / "output"
    (root / "corpus").mkdir(parents=True)
    (root / "corpus/manifest.json").write_text(json.dumps(tiny.MANIFEST, sort_keys=True))
    path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output, codebook="fitq", rotation="wide")
    path.write_text('expert_widths = [2.5, 3.5]\nexpert_target = 2.75\n' + path.read_text())
    recipe = cli.Recipe.load(path)
    result = cli.run(recipe, root, device="cpu", workers=2, budgets=tiny.BUDGETS)
    (package,) = [Path(package["output"]) for package in result["packages"].values()]
    storage = json.loads((package / "quantize_config.k8.json").read_text())["tensor_storage"]
    evidence = {row["unit"]: row["evidence"] for row in
                (json.loads(path.read_text()) for path in (root / "journal/layers").iterdir())}
    for unit in ("layer-02", "layer-03", "layer-05"):
        bits = {module.name: storage[module.name]["bits_per_weight"] for module in adapter.modules(unit) if module.expert}
        assert len(bits) == 2 * tiny.EXPERTS and list(bits.values()).count(3.5) == 2 * tiny.EXPERTS // 4, unit
        assert set(bits.values()) == {2.5, 3.5}, unit
        predicted = evidence[unit]["predicted_errors"]
        assert {name.split(":", 1)[-1] for name in predicted} >= bits.keys(), unit
    original = json.loads((package / "model.safetensors.index.json").read_text())["weight_map"]
    assert "mtp_layers.0.experts.3.w1.weight" in original and "mtp_layers.0.experts.3.w1.weight_scale" in original
    assert "mtp_layers.0.experts.3.w1.trellis" not in original
    original_storage = json.loads((package / "quantize_config.json").read_text())["tensor_storage"]
    assert not any(name.startswith("mtp_layers.0.experts.") for name in original_storage)
    report = cli.verify(recipe, root, device="cpu")
    assert report["status"] == "loader-pending"
