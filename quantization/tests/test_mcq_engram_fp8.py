"""The FP8 Engram repository: its rows, files and origin, on small tables."""
import hashlib
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantization.mcq import engram_fp8

ROWS = {1: 19, 11: 7}
REVISION = "0123456789abcdef0123456789abcdef01234567"


def source_model(x):
    """The source model's expression, written on its own."""
    largest = torch.finfo(torch.float8_e4m3fn).max
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / largest
    decoded = (x / scale).clamp(-largest, largest).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (decoded - x)


def rows(count, seed):
    x = torch.randn(count, 96, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    x[0] = -0.0                                    # signed zeros, an all-zero row
    x[1, :3] = torch.tensor([-0.0, -1e-20, 1e-20])
    x[2] *= 1e-17                                  # below the smallest scale
    return x


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(engram_fp8, "BLOCK_ROWS", 4)
    path = tmp_path / "models--some--Hy4-model" / "snapshots" / REVISION
    path.mkdir(parents=True)
    sizes = {str(layer + 1): [[count - 3, 1], [2]] for layer, count in ROWS.items()}
    (path / "config.json").write_text(json.dumps(dict(model_type="hy_v4_flash", text_config=dict(
        engram_layer_ids=[2, 12], engram_layer_head_vocab_sizes=sizes))))
    (path / "LICENSE").write_text("terms")
    save_file({engram_fp8.TENSOR.format(1): rows(19, 1), "vit.b": torch.arange(6).to(torch.bfloat16).reshape(2, 3),
               "model.norm.weight": torch.ones(3)}, path / "one.safetensors")
    save_file({engram_fp8.TENSOR.format(11): rows(7, 2), "vit.a": torch.ones(5, dtype=torch.bfloat16),
               **{engram_fp8.LOOKUP.format(layer): torch.arange(9, dtype=torch.int32) + layer for layer in ROWS}},
              path / "two.safetensors")
    return path


def tensors(path):
    with safe_open(path, "pt") as file:
        return {name: file.get_tensor(name) for name in file.keys()}, file.metadata()


def test_rows_decode_to_the_source_models_values():
    x = rows(4096, 3)
    packed = engram_fp8.pack_rows(x)
    assert packed.shape == (4096, 100) and packed.dtype == torch.uint8
    assert torch.equal(engram_fp8.unpack_rows(packed).view(torch.int16), source_model(x).view(torch.int16))
    assert not (packed[:, :96] == 0x80).any()
    with pytest.raises(ValueError, match="not finite"):
        engram_fp8.pack_rows(torch.full((1, 96), float("inf"), dtype=torch.bfloat16))


def test_the_repository_has_the_tables_the_tower_and_its_origin(snapshot, tmp_path):
    out = tmp_path / "out"
    engram_fp8.write(snapshot, out, workers=2)
    source = {**tensors(snapshot / "one.safetensors")[0], **tensors(snapshot / "two.safetensors")[0]}
    manifest = json.loads((out / "engram-fp8.json").read_text())
    assert (manifest["schema"], manifest["source"]) == ("cuteafd-engram-fp8-v1", dict(repo="some/Hy4-model", revision=REVISION))
    assert [entry["tensor"] for entry in manifest["engram_fp8"]["layers"]] == [engram_fp8.TENSOR.format(n) for n in ROWS]
    for (layer, count), entry in zip(ROWS.items(), manifest["engram_fp8"]["layers"]):
        table, (part,) = source[entry["tensor"]], entry["parts"]
        assert part["file"] == f"engram-fp8-layer-{layer:02d}-part-00000.safetensors" and part["rows"] == count
        assert entry["sha256"] == hashlib.sha256(table.view(torch.uint8).numpy().tobytes()).hexdigest()
        assert part["sha256"] == hashlib.sha256((out / part["file"]).read_bytes()).hexdigest()
        stored, metadata = tensors(out / part["file"])
        assert metadata["row_start"] == "0" and list(stored) == [part["tensor"]]
        assert torch.equal(engram_fp8.unpack_rows(stored[part["tensor"]]), source_model(table))
    kept, _ = tensors(out / "model.safetensors")
    names = {engram_fp8.LOOKUP.format(1), engram_fp8.LOOKUP.format(11), "vit.a", "vit.b"}
    assert kept.keys() == names == json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].keys()
    assert all(torch.equal(kept[name], source[name]) for name in names)
    assert (out / "config.json").read_bytes() == (snapshot / "config.json").read_bytes()
    assert not list(out.glob("*.partial"))
    result = engram_fp8.check(snapshot, out, blocks=5, workers=2)
    assert {layer: row["of"] for layer, row in result.items()} == ROWS


def test_check_finds_other_bytes_and_another_origin(snapshot, tmp_path):
    out = tmp_path / "out"
    engram_fp8.write(snapshot, out)
    path = out / "engram-fp8-layer-11-part-00000.safetensors"
    good = path.read_bytes()
    for bad in (good[:-1] + bytes([good[-1] ^ 1]), good + b"\0", good.replace(b"row_start", b"row_stort")):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="engram-fp8-layer-11-part-00000.safetensors differs from the source"):
            engram_fp8.check(snapshot, out, blocks=5)
    path.write_bytes(good)
    manifest = json.loads((out / "engram-fp8.json").read_text())
    for blocks in (0, -1):
        with pytest.raises(ValueError, match="at least one block"):
            engram_fp8.check(snapshot, out, blocks=blocks)
    two = json.loads(json.dumps(manifest))
    entry = two["engram_fp8"]["layers"][1]
    tensor, file = engram_fp8.mc_manifest.engram_part_names(entry["tensor"], 11, 1)
    entry["parts"].append(dict(entry["parts"][0], tensor=tensor, file=file))
    (out / "engram-fp8.json").write_text(json.dumps(two))
    with pytest.raises(ValueError, match="one file each; .*layers.11.* has 2"):
        engram_fp8.check(snapshot, out)
    manifest["source"]["repo"] = "some/Hy4.1-model"
    (out / "engram-fp8.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="made from .*Hy4.1-model"):
        engram_fp8.check(snapshot, out)


def test_a_table_of_another_size_than_the_config_is_refused(snapshot, tmp_path):
    config = json.loads((snapshot / "config.json").read_text())
    config["text_config"]["engram_layer_head_vocab_sizes"]["12"] = [[8]]
    (snapshot / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"layers.11.*\(7, 96\), the config expects BF16 \(8, 96\)"):
        engram_fp8.write(snapshot, tmp_path / "out")
    assert not (tmp_path / "out").exists()
