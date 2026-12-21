"""The EXL3 writer uses flat sign vectors and 128-wide rotations."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import cli, writer
from mcq.adapters import Module
import mcq_glm5_flash_tiny as tiny


def test_recipe_refuses_wide_rotation(tmp_path):
    path = tiny.write_recipe(tmp_path / "recipe.toml", tmp_path, tmp_path / "output", rotation="wide")
    with pytest.raises(ValueError, match="rotation 128"):
        cli.Recipe.load(path)


@pytest.mark.parametrize("name", ["mcg", "mul1"])
def test_compact_storage_has_flat_sign_vectors(name):
    module = Module("model.layers.0.mlp.experts.3.gate_proj", 2048, 512, (4,), expert=True)
    record = writer.storage_entry(tiny.Codebook(name), module, 4)
    assert "rotation" not in record
    assert record["stored_tensors"][module.name + ".suh"]["shape"] == [2048]
    assert record["stored_tensors"][module.name + ".svh"]["shape"] == [512]
