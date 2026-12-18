"""A whole tiny GLM Flash run with routed experts at 3 and 4 bits: dense layers, both cores, the head and the drafter, the
real FITQ encoder on the CPU with a small beam, a kill between two encodes, and ``verify``."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, fork, journal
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
    monkeypatch.setattr(tiny, "EXPERTS", 16)          # top-8 of 16 still routes; half the expert encodes of 32
    monkeypatch.setattr(tiny, "VISION", dict(tiny.VISION, out_hidden_size=256))
    monkeypatch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path / "hub"))


def start(base, name, snapshot, widths, **options):
    root, output = base / name, base / f"{name}-output"
    (root / "corpus").mkdir(parents=True, exist_ok=True)
    (root / "corpus/manifest.json").write_text(json.dumps(tiny.MANIFEST, sort_keys=True))
    path = tiny.write_recipe(base / f"{name}.toml", snapshot, output, codebook="fitq", rotation="wide", input_scales="signs")
    text = path.read_text()
    path.write_text(f"expert_widths = {json.dumps(widths)}\nexpert_target = 3.25\n" + text)
    recipe = cli.Recipe.load(path)
    result = cli.run(recipe, root, device="cpu", workers=2, budgets=tiny.BUDGETS, **options)
    return recipe, root, [Path(package["output"]) for package in result["packages"].values()]


def run(*arguments, **options):
    recipe, root, (package,) = start(*arguments, **options)
    return recipe, root, package


def kill(unit, done):
    if (unit, done) == ("layer-04", 1):
        raise RuntimeError("stopped here")


def weights(package):
    return {path.name: path.read_bytes() for path in package.glob("*.safetensors")}


PAIR = [[3, 3.5], [3, 4]]


def record_phases(monkeypatch):
    """The phase and groups done of every progress write, and ("boundary", None) where a layer's next boundary is
    written. The pass writes it at once, as on a device without room to write it beside the encodes."""
    seen, progress, boundary, init = [], journal.Journal.progress, calibrate.Boundary, calibrate.CausalPass.__init__

    def recorded(self, **fields):
        seen.append((fields.get("phase", self._progress["phase"]), fields.get("groups_done")))
        return progress(self, **fields)

    class Recorded(boundary):
        def __init__(self, write, device, *, beside):
            super().__init__(lambda: (seen.append(("boundary", None)), write())[1], device, beside=beside)

    def at_once(self, *args, **options):
        init(self, *args, **dict(options, beside_encode=False))
    monkeypatch.setattr(journal.Journal, "progress", recorded)
    monkeypatch.setattr(calibrate, "Boundary", Recorded)
    monkeypatch.setattr(calibrate.CausalPass, "__init__", at_once)
    return seen


def assert_groups_timed_apart(seen, layers):
    """Each phase of groups starts at zero groups, so the watchdog times a group from its own start; the boundary
    written in between is replay."""
    at = [index for index, row in enumerate(seen) if row == ("boundary", None)]
    assert len(at) == layers
    for index in at:
        assert seen[index - 1] == ("replay", None) and seen[index + 1] == ("experts", 0)
    for index, (phase, done) in enumerate(seen):
        if phase == "predict" and done == 1:
            assert seen[index - 1] == ("predict", 0)


def expert_bits(package):
    storage = json.loads((package / "quantize_config.k8.json").read_text())["tensor_storage"]
    return {name: entry["bits_per_weight"] for name, entry in storage.items() if ".mlp.experts." in name}


def evidence(root):
    return {row["unit"]: row["evidence"] for row in map(lambda path: json.loads(path.read_text()),
                                                        (root / "journal/layers").iterdir())}


def test_one_run_writes_two_mixes_and_encodes_each_matrix_once_per_width(snapshot, tmp_path, monkeypatch):
    """Both packages whole, through a kill and a resume; the encodes of a layer are the union of what the two store."""
    seen, real = [], encode.ForkCodec.encode_many

    def counted(self, items, bits, device, *, names=None):
        seen.extend((name, bits) for name in names)
        return real(self, items, bits, device, names=names)
    recipe, root, packages = start(tmp_path, "whole", snapshot, PAIR)
    assert [package.name for package in packages] == [f"glm5-flash-tiny-FITQp-{name}-MC" for name in
                                                      ("K3-3P5M3P25", "K3-4M3P25")]
    bits = [expert_bits(package) for package in packages]
    for package in packages:
        report = cli.verify(recipe, root, device="cpu", codebook=package.name)
        assert report["status"] == "loader-pending" and ("engine_decode_check" in report) == ("3P5" in package.name)
        assert {row["bits"] for row in report["golden_decode"]} == {*PAIR[packages.index(package)], 4, 6, 8}
    with pytest.raises(RuntimeError, match="stopped here"):
        start(tmp_path, "parts", snapshot, PAIR, hooks=dict(group=kill))
    assert json.loads((tmp_path / "parts/journal/frontier.json").read_text())["units"][-1] == "layer-03"
    monkeypatch.setattr(encode.ForkCodec, "encode_many", counted)
    _, again, resumed = start(tmp_path, "parts", snapshot, PAIR)
    for one, other in zip(packages, resumed):
        assert weights(one) and weights(one) == weights(other)
    whole, parts = evidence(root), evidence(again)
    for layer in range(3, tiny.LAYERS + 1):
        wanted = {(name, row[name]) for row in bits for name in row if f".layers.{layer}." in name}
        if layer == tiny.LAYERS:
            assert wanted and {width for _, width in wanted} == {4}                       # the drafter's, once for both
        else:
            counts = {str(width): sum(value == width for _, value in wanted) for width in sorted({w for _, w in wanted})}
            assert whole[f"layer-{layer:02d}"]["expert_encodes"] == parts[f"layer-{layer:02d}"]["expert_encodes"] == counts
        if layer > 3:
            made = [row for row in seen if f".layers.{layer}." in row[0] and row[0] in bits[0]]
            assert len(made) == len(set(made)) and set(made) == wanted


def test_each_of_two_mixes_is_what_its_own_run_writes(snapshot, tmp_path):
    _, root, _ = start(tmp_path, "both", snapshot, PAIR, layers=4)
    both = evidence(root)
    for widths in PAIR:
        _, single, _ = start(tmp_path, "-".join(map(str, widths)), snapshot, widths, layers=4)
        key = f"fitq-k3-{'4' if widths[1] == 4 else '3p5'}:"
        for unit, row in evidence(single).items():
            assert {name: value for name, value in both[unit]["modules"].items() if name.startswith(key)} == row["modules"]
            assert both[unit].get("predicted_errors") == row.get("predicted_errors")


@pytest.mark.parametrize("widths,name,higher", [((3, 4), "K3-4M3P25", 12), ((3, 3.5), "K3-3P5M3P25", 24)])
def test_a_mixed_glm_flash_package(snapshot, tmp_path, monkeypatch, widths, name, higher):
    seen = record_phases(monkeypatch)
    recipe, root, package = run(tmp_path, "whole", snapshot, widths)
    assert_groups_timed_apart(seen, layers=2)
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

    with pytest.raises(RuntimeError, match="stopped here"):
        run(tmp_path, "parts", snapshot, widths, hooks=dict(group=kill))
    assert json.loads((tmp_path / "parts/journal/frontier.json").read_text())["units"][-1] == "layer-03"
    _, _, again = run(tmp_path, "parts", snapshot, widths)
    files = [path.name for path in package.glob("*.safetensors")]
    assert files and all((again / name).read_bytes() == (package / name).read_bytes() for name in files)
