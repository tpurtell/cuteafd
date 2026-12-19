"""Storage codes shared by the pinned codebook and the Rust MC reader."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import fork  # noqa: E402


def test_extended_fitq_storage_matches_the_rust_reader():
    codebook = fork.codebook("fitq")
    contract = Path(__file__).resolve().parents[2] / "scripts/tests/fixtures/mc-fitq-widths.json"
    for row in json.loads(contract.read_text()):
        assert codebook.marker(row["bits"]) == ("fitq", row["marker"])
        assert codebook.tile_width(row["bits"]) == row["words"]
