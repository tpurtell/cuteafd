"""Hy4-flash DFly drafter reference: which configs it accepts, and causality of the draft block."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from families.hy4_flash import dfly, dfly_replay
from families.hy4_flash.dfly_official import NEW, OLD, tiny_config, tiny_model


@pytest.mark.parametrize("release, rows, depth", [(OLD, 6, 5), (NEW, 7, 7)])
def test_shorter_blocks_give_the_same_first_drafts(release, rows, depth):
    raw, c = tiny_config(release)
    d = dfly.Drafter.parse(raw, c)
    assert (d.rows, d.depth) == (rows, depth)
    w, embed, head, hidden, records = tiny_model(c, d, 3)
    args = (5, 40, hidden, records, w, embed, head, c)
    tokens, logits, _ = dfly.propose(*args, d)
    for short in range(3, depth):
        some, some_logits, _ = dfly.propose(*args, replace(d, depth=short))
        assert some == tokens[:short]
        torch.testing.assert_close(some_logits, logits[:short], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("release, change, message", [
    (NEW, {"dfly_new_switch": 1}, "dfly_new_switch"),
    (NEW, {"dfly_attn_causal": False}, "dfly_attn_causal"),
    (NEW, {"dfly_mlp_type": "moe"}, "dfly_mlp_type"),
    (NEW, {"dfly_mtp_fusion": "slot0"}, "dfly_use_mtp_fuse012"),
    (NEW, {"dfly_enable_hidden_correction": True}, "dfly_enable_hidden_correction"),
    (NEW, {"dfly_logit_correction_num_slots": 6}, "dfly_logit_correction_num_slots"),
    (NEW, {"dfly_block_size": None}, "dfly_block_size"),
    (OLD, {"speculative_config": None}, "speculative_config"),
])
def test_unknown_settings_are_refused_by_name(release, change, message):
    raw, c = tiny_config({**release, **change})
    with pytest.raises(ValueError, match=message):
        dfly.Drafter.parse(raw, c)


def test_recalled_records_beside_the_candidate_limit():
    counts = [dfly_replay.recalled(position, 2048, 4) for position in (7, 2047, 2048, 2049, 2050, 2051, 2052, 2053)]
    assert counts == [7, 2047, 2048, 2045, 2046, 2047, 2048, 2045]


@pytest.mark.parametrize("release", [OLD, NEW])
def test_a_written_proposal_is_replayed(release, tmp_path):
    raw, c = tiny_config(release)
    d = dfly.Drafter.parse(raw, c)
    w, embed, head, hidden, records = tiny_model(c, d, 3)
    tokens, _, _ = dfly.propose(5, 40, hidden, records, w, embed, head, c, d)

    def write(name, values):
        values.bfloat16().contiguous().view(torch.int16).numpy().tofile(tmp_path / name)

    write("hidden.bf16", hidden)
    for stage, pair in enumerate(records):
        write(f"records.{stage}.bf16", torch.cat(pair, dim=-1))
    (tmp_path / "request.json").write_text(json.dumps({"bonus": 5, "position": 40, "rope_delta": 0, "drafts": tokens}))
    assert dfly_replay.replay(tmp_path, w, embed, head, c, d) == (tokens, tokens, [0.0] * d.depth)
    write("records.0.bf16", torch.cat(records[0], dim=-1)[1:])
    with pytest.raises(ValueError, match="expected 12 recalled records"):
        dfly_replay.load(tmp_path, c, d)
    # Position 13 of a 12-row recall: two whole groups and one row.
    for stage, pair in enumerate(records):
        write(f"records.{stage}.bf16", torch.cat(pair, dim=-1)[:9])
    (tmp_path / "request.json").write_text(json.dumps({"bonus": 5, "position": 13, "rope_delta": 0, "drafts": tokens}))
    assert [len(latents) for latents, _ in dfly_replay.load(tmp_path, c, d)[2]] == [9, 9]
