"""The FITQ 2.0 codes' distortion constants (#1058): the checked-in table against the script that measured it.

The table (``mcq/fitq2_distortion.json``) was measured on a GPU by ``python3 -m mcq.distortion``. The fork's CUDA tile
encoders are bit-identical to its CPU search, so each code's first tile, encoded here on CPU at the run's beam,
reproduces the table's ``probe_nmse`` exactly. The whole table is measured again on a GPU by the dev-tier test
(``test_mcq_distortion_dev.py``)."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import allocate, distortion, encode, fitq2, fork  # noqa: E402

DOCUMENT = json.loads(distortion.TABLE.read_text())


def test_the_table_has_every_trellis_code_measured_at_the_runs_beam():
    codes = DOCUMENT["codes"]
    assert list(codes) == distortion.trellis_codes() and len(codes) == 15 and "plain8" not in codes
    measured = DOCUMENT["measured"]
    assert (measured["seed"], measured["inputs"], measured["blocks"], measured["keep"], measured["probe_tiles"]) == (
        distortion.SEED, distortion.INPUTS, distortion.BLOCKS, encode.FITQ_BEAM, distortion.PROBE_TILES)
    assert len(DOCUMENT["fork_revision"]) == 40 and DOCUMENT["schema"] == distortion.SCHEMA
    constants = [codes[code]["nmse"] for code in codes]
    assert constants == sorted(constants, reverse=True)                       # a wider code never loses more
    for code, row in codes.items():
        assert row["bits"] == fitq2.CODES[code]["bits"]
        # No code beats the Gaussian rate-distortion bound; the refit never adds error.
        assert 2.0 ** (-2 * row["bits"]) < row["nmse"] <= row["plain_nmse"] < 1
    assert distortion.load() == {code: row["nmse"] for code, row in codes.items()}
    assert allocate.distortion(1.25) == codes["fq1p25"]["nmse"] and allocate.distortion(4) == codes["fq4"]["nmse"]


@pytest.mark.parametrize("code", distortion.trellis_codes())
def test_the_first_tile_of_every_code_reproduces_on_cpu(code):
    assert distortion.probe(code, device="cpu") == DOCUMENT["codes"][code]["probe_nmse"]


def test_the_targets_are_one_fixed_stream():
    two = distortion.blocks(2)
    assert np.array_equal(two[:1], distortion.blocks(1)) and two.dtype == np.float32
    rms = np.sqrt(np.square(two.astype(np.float64)).mean(-1))
    assert np.allclose(rms, 1, atol=1e-6)
    assert np.array_equal(distortion.untile(distortion.tiles(two), 2), two)
    tile = distortion.tiles(two)[1]                                          # input tile 1 of block 0
    assert tile[16 * 3 + 5] == two[0, 3, 16 + 5]                              # value p = 16 n + k


def test_a_table_without_every_code_is_refused(tmp_path):
    document = json.loads(json.dumps(DOCUMENT))
    del document["codes"]["fq0p75"]
    (tmp_path / "t.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match=r"missing \['fq0p75'\]"):
        distortion.load(tmp_path / "t.json")
    document = json.loads(json.dumps(DOCUMENT))
    document["codes"]["fq2"]["nmse"] = math.inf
    (tmp_path / "t.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="in \\(0, 1\\)"):
        distortion.load(tmp_path / "t.json")


def test_the_table_was_measured_with_the_pinned_encoder():
    assert DOCUMENT["fork_revision"] == fork.pin()["revision"] and DOCUMENT["measured"]["keep"] == encode.FITQ_BEAM


def test_a_table_from_another_encoder_is_refused(tmp_path, monkeypatch):
    """Review #3808: another pinned fork revision or another beam than the run's refuses the table, naming the fix."""
    path = tmp_path / "t.json"
    path.write_text(distortion.TABLE.read_text())
    assert distortion.load(path) == distortion.load()
    monkeypatch.setattr(fork, "pin", lambda: dict(revision="f" * 40, source_tree_sha256="0" * 64))
    with pytest.raises(ValueError, match=rf"measured with GPTQModel {DOCUMENT['fork_revision']} at beam 1024, "
                                         r"but this checkout encodes with GPTQModel f{40} at beam 1024: "
                                         r"re-measure it with python3 -m mcq.distortion"):
        distortion.load(path)
    with pytest.raises(ValueError, match="re-measure"):
        allocate.distortion(2)
    monkeypatch.undo()
    monkeypatch.setattr(encode, "FITQ_BEAM", 512)
    with pytest.raises(ValueError, match=r"at beam 1024, but this checkout encodes with GPTQModel \w+ at beam 512"):
        distortion.load(path)


def test_a_table_below_the_production_sample_is_refused(tmp_path, monkeypatch, capsys):
    """Review #3811: a diagnostic run (``--blocks 1``) never drives allocation, and never overwrites the checked-in
    table; it still writes elsewhere."""
    for measured, match in ((dict(blocks=1, tiles=32), r"measured on 1 blocks of 512 inputs \(32 tiles a code\); "
                                                       r"allocation needs the production sample of at least 128 "
                                                       r"blocks of 512 inputs \(4096 tiles a code\): re-measure"),
                            (dict(inputs=256), "at least 128 blocks of 512 inputs"),
                            (dict(tiles=4095), "4095 tiles a code"), (dict(blocks=None), "measured on None blocks")):
        document = json.loads(distortion.TABLE.read_text())
        document["measured"].update(measured)
        (tmp_path / "t.json").write_text(json.dumps(document))
        with pytest.raises(ValueError, match=match):
            distortion.load(tmp_path / "t.json")
    document = json.loads(distortion.TABLE.read_text())
    document["measured"].update(blocks=256, tiles=8192)                       # a larger sample is fine
    (tmp_path / "t.json").write_text(json.dumps(document))
    assert distortion.load(tmp_path / "t.json") == distortion.load()
    monkeypatch.setattr(distortion, "table", lambda *args, **kwargs: pytest.fail("measured"))
    with pytest.raises(SystemExit) as stopped:
        distortion.main(["--device", "cpu", "--blocks", "1", "--out", str(distortion.TABLE)])
    assert stopped.value.code == 2 and "diagnostic run" in capsys.readouterr().err
    small = dict(json.loads(distortion.TABLE.read_text()), measured=dict(blocks=1))
    monkeypatch.setattr(distortion, "table", lambda device, count, codes: small)
    distortion.main(["--device", "cpu", "--blocks", "1", "--out", str(tmp_path / "small.json")])
    assert json.loads((tmp_path / "small.json").read_text())["measured"] == {"blocks": 1}


def test_a_count_that_is_not_positive_is_refused_before_any_encode(tmp_path, monkeypatch, capsys):
    """Review #3808: no empty sample, no NaN table, no backend error: an argument error first."""
    def never(*args, **kwargs):
        raise AssertionError("encoded")
    monkeypatch.setattr(distortion, "encode_tiles", never)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="number of blocks is a positive integer"):
            distortion.measure("fq2", count=bad)
        with pytest.raises(ValueError, match="number of blocks is a positive integer"):
            distortion.table("cpu", count=bad)
    with pytest.raises(ValueError, match="beam is a positive integer"):
        distortion.table("cpu", count=1, keep=0)
    out = tmp_path / "table.json"
    for argument in ("0", "-3", "x"):
        with pytest.raises(SystemExit) as stopped:
            distortion.main(["--device", "cpu", "--blocks", argument, "--out", str(out)])
        assert stopped.value.code == 2 and not out.exists()
    assert "--blocks" in capsys.readouterr().err


def test_the_codes_below_2_bits_have_held_out_bars_scaled_from_the_2_bit_bar():
    constants = distortion.load()
    for code in ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"):
        bits = fitq2.CODES[code]["bits"]
        scaled = encode.ERROR_BARS[2] * constants[code] / constants["fq2"]
        assert scaled <= encode.ERROR_BARS[bits] <= scaled * 1.1, code
