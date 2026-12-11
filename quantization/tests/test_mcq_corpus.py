"""The raw-text tokenizer directory a checkpoint without a top-level tokenizer.json names (CPU)."""
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel_corpus


def snapshot(root):
    (root / "compat").mkdir(parents=True)
    (root / "config.json").write_text('{"model_type": "toy"}')
    (root / "compat/tokenizer.json").write_text('{"model": "toy"}')
    (root / "compat/tokenizer_config.json").write_text("{}")
    (root / "tiktoken.model").write_text("toy")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("config.json", "compat/tokenizer.json", "tiktoken.model")}


def test_default_is_the_snapshot_and_its_tokenizer_json(tmp_path):
    identity = {"tokenizer.json": "a" * 64}
    assert panel_corpus._standard_tokenizer(tmp_path, tmp_path / "stage", identity, None) == (tmp_path, "a" * 64)


def test_a_named_directory_is_staged_with_the_config_and_its_pinned_hash(tmp_path):
    source, stage = tmp_path / "source", tmp_path / "stage"
    identity = snapshot(source)
    stage.mkdir()
    directory, digest = panel_corpus._standard_tokenizer(source, stage, identity, "compat")
    assert directory == stage / "standard-tokenizer" and digest == identity["compat/tokenizer.json"]
    assert sorted(path.name for path in directory.iterdir()) == ["config.json", "tokenizer.json", "tokenizer_config.json"]
    assert (directory / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert (directory / "tokenizer.json").read_bytes() == (source / "compat/tokenizer.json").read_bytes()


@pytest.mark.parametrize("missing", ["compat/tokenizer.json", "config.json"])
def test_the_directory_must_be_a_pinned_asset(tmp_path, missing):
    source, stage = tmp_path / "source", tmp_path / "stage"
    identity = snapshot(source)
    stage.mkdir()
    del identity[missing]
    with pytest.raises(ValueError, match="pinned corpus assets"):
        panel_corpus._standard_tokenizer(source, stage, identity, "compat")


def test_a_changed_tokenizer_is_refused(tmp_path):
    source, stage = tmp_path / "source", tmp_path / "stage"
    identity = snapshot(source)
    stage.mkdir()
    (source / "compat/tokenizer.json").write_text('{"model": "changed"}')
    with pytest.raises(ValueError, match="changed while preparing"):
        panel_corpus._standard_tokenizer(source, stage, identity, "compat")
