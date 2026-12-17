"""A whole tiny GLM Flash run with routed experts at 3 and 4 bits: dense layers, both cores, the head and the drafter, the
real FITQ encoder on the CPU with a small beam, a kill between two encodes, and ``verify``."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import cli, encode, fork
import mcq_glm5_flash_tiny as tiny


class HostStream:
    def wait_stream(self, other):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    quantize = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    import reply_ref
    for bits, bar in encode.ERROR_BARS.items():
        monkeypatch.setitem(encode.ERROR_BARS, bits, 3 * bar)            # random weights on a few rows miss the real ones
    monkeypatch.setattr(quantize, "get_quant_stream", lambda device: HostStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: HostStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: stream)
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)
    monkeypatch.setattr(cli, "_records", tiny.records)
    monkeypatch.setattr(tiny, "WIDTH", 256)
    monkeypatch.setattr(tiny, "VISION", dict(tiny.VISION, out_hidden_size=256))
    monkeypatch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path / "hub"))


def run(base, name, snapshot, widths, **options):
    root, output = base / name, base / f"{name}-output"
    (root / "corpus").mkdir(parents=True, exist_ok=True)
    (root / "corpus/manifest.json").write_text(json.dumps(tiny.MANIFEST, sort_keys=True))
    path = tiny.write_recipe(base / f"{name}.toml", snapshot, output, codebook="fitq", rotation="wide", input_scales="signs")
    text = path.read_text()
    path.write_text(f"expert_widths = {list(widths)}\nexpert_target = 3.25\n" + text)
    recipe = cli.Recipe.load(path)
    result = cli.run(recipe, root, device="cpu", workers=2, budgets=tiny.BUDGETS, **options)
    (package,) = result["packages"].values()
    return recipe, root, Path(package["output"])


@pytest.mark.parametrize("widths,name,higher", [((3, 4), "K3-4M3P25", 24), ((3, 3.5), "K3-3P5M3P25", 48)])
def test_a_mixed_glm_flash_package(snapshot, tmp_path, widths, name, higher):
    recipe, root, package = run(tmp_path, "whole", snapshot, widths)
    assert package.name == f"glm5-flash-tiny-FITQp-{name}-MC"
    storage = json.loads((package / "quantize_config.k8.json").read_text())["tensor_storage"]
    bits = {name: entry["bits_per_weight"] for name, entry in storage.items() if ".mlp.experts." in name}
    for layer in range(3, tiny.LAYERS + 1):
        rows = {name: value for name, value in bits.items() if f".layers.{layer}." in name}
        assert len(rows) == 3 * tiny.EXPERTS
        if layer == tiny.LAYERS:
            assert set(rows.values()) == {4}                             # the drafter's stay at expert_bits
        else:
            assert list(rows.values()).count(widths[1]) == higher and set(rows.values()) == set(widths)
            assert all(rows[name] == rows[name.replace("gate_proj", "up_proj")] for name in rows)
    report = cli.verify(recipe, root, device="cpu")
    assert report["status"] == "loader-pending" and ("engine_decode_check" in report) == (3.5 in widths)
    assert {row["bits"] for row in report["golden_decode"]} == {*widths, 4, 6, 8}

    def kill(unit, done):
        if (unit, done) == ("layer-04", 1):
            raise RuntimeError("stopped here")
    with pytest.raises(RuntimeError, match="stopped here"):
        run(tmp_path, "parts", snapshot, widths, hooks=dict(group=kill))
    assert json.loads((tmp_path / "parts/journal/frontier.json").read_text())["units"][-1] == "layer-03"
    _, _, again = run(tmp_path, "parts", snapshot, widths)
    files = [path.name for path in package.glob("*.safetensors")]
    assert files and all((again / name).read_bytes() == (package / name).read_bytes() for name in files)
