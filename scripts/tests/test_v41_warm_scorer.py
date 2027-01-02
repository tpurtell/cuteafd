"""Shape rules only. Hardware qualification still needs the live native-capture guard."""
import math
from pathlib import Path
import runpy

import pytest


warm = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench/deepseek_v41/warm-scorer.py'))


def test_selector_covers_every_length_through_two_tiles():
    for length in range(2 * 16384 + 2):
        width, tiles = warm['selector'](length)
        assert width == min(16384, max(512, math.ceil(length / 512) * 512))
        assert tiles == max(1, math.ceil(length / 16384))


def test_replay_and_continuation_are_independent():
    for prefix in range(1, 16385):
        replay, encoder, decoder = warm['shapes'](prefix, prefix + 2)
        assert replay == ('replay', min(128, prefix), *warm['selector'](prefix))
        assert encoder == ('encoder', 1, *warm['selector']((prefix + 1) // 2))
        assert decoder == ('decoder', 1, *warm['selector'](prefix + 1))


def test_steps_cover_all_tails_and_reject_invalid_frontiers():
    for count in range(1, 3 * 48 + 1):
        chunks = warm['chunks'](101, 101 + count)
        assert all(1 <= rows <= 48 for _, rows in chunks)
        assert [p for start, rows in chunks for p in range(start, start + rows)] == list(range(102, 101 + count))
    for prefix in (0, 17, 18):
        with pytest.raises(ValueError):
            warm['chunks'](prefix, 17)


def test_planner_deduplicates_shapes_without_skipping_new_tails():
    # Planning needs lengths only, never token contents or reference labels.
    windows = [dict(score_from=prefix, tokens=range(prefix + count))
               for prefix, count in [(3000, 53), (3001, 53), (3001, 54), (5400, 53)]]
    selected = list(warm['plan'](windows))
    assert [window for window, _ in selected] == [windows[0], windows[2], windows[3]]
    keys = [shape for _, new in selected for shape in new]
    assert len(keys) == len(set(keys))
    assert ('replay', 128, 3072, 1) in keys and ('replay', 128, 5632, 1) in keys


@pytest.mark.parametrize('charged,reserve,stop', [(0, 0, False), (101, 100, False), (50, 100, True)])
def test_no_preparation_on_unavailable_cache(charged, reserve, stop):
    cache = dict(device=0, charged=charged, reserve=reserve, hard_stopped=stop, update_sites={})
    with pytest.raises(RuntimeError, match='admission unavailable'):
        warm['snapshot'](dict(graph_cache=[cache], graph_captures=0))
