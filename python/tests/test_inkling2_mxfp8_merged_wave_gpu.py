"""Inkling 2 MXFP8 W8A8 merged Spark prefill waves (#665) against singleton unit launches.

A Spark prefill owner merges two staged units into one launch of the package's
row-addressed program (``m8192_segments``: the stream route reading per-row input
addresses and storing per-row output addresses). Each member's rows must equal its own
launch on the singleton program byte for byte. Scratch is sized exactly at the live
merged rows with the engine's segment formula (stream regions plus the MXFP8 route-weight
plane); a sentinel guard past it must survive every launch.

Run on a GB10 (or any SM12x) in the CUDA dev/expert image with the pinned SparkInfer on
PYTHONPATH. As a script, also prints warmed launch times (two unit launches vs one merged).
"""

import argparse
import json
from pathlib import Path
import sys

import pytest

FORK = Path(__file__).resolve().parents[2] / "third_party" / "sparkinfer"
SEGMENT_MAX_ROWS = 8192  # cuteafd_core::spark_executions::SEGMENT_MAX_ROWS (two merged units)
WORLD = 6  # The Inkling 2 MXFP8 1 RTX + 6 Spark min config: slice 384.
# (unit rows, the Spark FP8 export a singleton unit runs on).
PAIRS = ((1024, 1024), (2048, 4096), (2752, 4096), (4096, 4096))
GUARD = 1 << 20
SENTINEL = 0xA5


def _modules():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("needs an SM12x CUDA device")
    sys.path.insert(0, str(FORK))
    from b12x.integration.cuteafd import fp8_moe
    return torch, fp8_moe


def _align(n):
    return (n + 1023) // 1024 * 1024


def segment_scratch_bytes(g, rows, maximum=SEGMENT_MAX_ROWS):
    """The engine's MXFP8 segment formula (cuteafd_core segment_scratch_bytes, Mxfp8 arm)."""
    from b12x.integration.cuteafd._mxfp4_down_a8_plan import mxfp8_down_row_bytes
    from b12x.integration.cuteafd.fp8_moe import STREAM_TILE_M, meta_words, stream_max_tiles

    pairs = rows * g.top_k
    tiles = stream_max_tiles(g.experts, pairs)
    return (_align(4 * meta_words(g.experts, stream_max_tiles(g.experts, maximum * g.top_k)))
            + 2 * _align(4 * pairs) + _align(tiles * STREAM_TILE_M * mxfp8_down_row_bytes(g.slice))
            + _align(pairs * g.hidden * 2) + _align(4 * pairs))


class Case:
    """One TP6 rank slice's MXFP8 weights and the programs at each capacity, compiled once."""

    def __init__(self, torch, fp8_moe, seed=665):
        from b12x.integration.cuteafd._mxfp4_down_a8_plan import mxfp4_scale_row_bytes

        self.torch, self.fp8_moe = torch, fp8_moe
        self.g = g = fp8_moe.GEOMETRIES["inkling2_mxfp8"].with_tp(WORLD)
        assert g.slice == 384 and g.kind == "mxfp8"
        h, i, e = g.hidden, g.slice, g.experts
        dev = torch.device("cuda")
        self.gen = gen = torch.Generator(device=dev).manual_seed(seed)

        def codes(*shape):
            return (torch.randn(*shape, device=dev, generator=gen) * 0.5).to(torch.float8_e4m3fn)

        def scales(*shape):  # UE8M0 2^-8 .. 2^-5
            return torch.randint(119, 123, shape, dtype=torch.uint8, device=dev, generator=gen)

        self.weights = (codes(e, i, h), scales(e, i, h // 32), codes(e, i, h), scales(e, i, h // 32),
                        codes(e, h, i), scales(e, h, mxfp4_scale_row_bytes(i)))
        self.programs = {}

    @property
    def wire_stride(self):
        return self.g.hidden + self.g.hidden // 32

    def program(self, capacity, segmented=False):
        key = (capacity, segmented)
        if key not in self.programs:
            fp8_moe, torch = self.fp8_moe, self.torch
            if segmented:
                program = fp8_moe.compile_fp8_moe_aot(self.g, route="stream", max_rows=capacity, wire=True,
                                                      row_addresses=True)
                scratch = torch.empty(segment_scratch_bytes(self.g, capacity) + GUARD, dtype=torch.uint8,
                                      device="cuda")
            else:
                program = fp8_moe.compile_fp8_moe_aot(self.g, route="auto", max_rows=capacity, wire=True)
                scratch = torch.empty(fp8_moe.fp8_moe_scratch_bytes(self.g, "auto", capacity, True),
                                      dtype=torch.uint8, device="cuda")
            self.programs[key] = (program, scratch)
        return self.programs[key]

    def unit(self, rows):
        """FP8 K32 wire rows (E4M3 + UE8M0 per 32, the coordinator's rule), routes, route weights."""
        torch, g = self.torch, self.g
        x = torch.randn(rows, g.hidden, device="cuda", generator=self.gen).float()
        blocks = x.reshape(rows, -1, 32)
        raw = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4) * (1.0 / 448.0)
        exponent = ((raw.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
        scale = torch.ldexp(torch.ones_like(raw), exponent - 127)
        q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, g.hidden)
        wire = torch.cat([q.view(torch.uint8), exponent.to(torch.uint8).reshape(rows, -1)], 1).contiguous()
        scores = torch.rand(rows, g.experts, device="cuda", generator=self.gen)
        ids = scores.topk(g.top_k, -1).indices.int().contiguous()
        gammas = torch.rand(rows, g.top_k, device="cuda", generator=self.gen).contiguous()
        return wire, ids, gammas

    def launch(self, capacity, wire, ids, gammas, out=None):
        torch = self.torch
        program, scratch = self.program(capacity)
        rows = wire.shape[0]
        assert rows <= capacity
        if out is None:  # Checked launches poison the output and scratch; timed ones reuse planes.
            out = torch.full((rows, self.g.hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
            scratch.fill_(0xFF)
        program.launch(wire, ids, gammas, *self.weights, out, scratch, scalars=(rows,))
        return out

    def launch_merged(self, members, outs, checked=True):
        """One row-addressed launch over `members` (wire, ids, gammas), each writing its own `outs` rows."""
        torch = self.torch
        program, scratch = self.program(SEGMENT_MAX_ROWS, segmented=True)
        rows = sum(m[0].shape[0] for m in members)
        assert rows <= SEGMENT_MAX_ROWS
        x_addresses = torch.cat([m[0].data_ptr() + torch.arange(m[0].shape[0], device="cuda", dtype=torch.int64)
                                 * self.wire_stride for m in members])
        y_addresses = torch.cat([o.data_ptr() + torch.arange(o.shape[0], device="cuda", dtype=torch.int64)
                                 * self.g.hidden * 2 for o in outs])
        ids = torch.cat([m[1] for m in members]).contiguous()
        gammas = torch.cat([m[2] for m in members]).contiguous()
        live = segment_scratch_bytes(self.g, rows)
        if checked:
            # The fork's own stream region list at the compiled tile-table bound.
            assert live == self.fp8_moe.fp8_moe_scratch_bytes(self.g, "stream", rows, True,
                                                               max_rows=SEGMENT_MAX_ROWS)
            scratch.fill_(0xFF)
            scratch[live:live + GUARD].fill_(SENTINEL)
        program.launch(x_addresses, ids, gammas, *self.weights, y_addresses, scratch[:live], scalars=(rows,))
        return live


def _bits(torch, tensor):
    return tensor.contiguous().view(torch.int16)


def check_pair(case, unit_rows, capacity, first_rows):
    """Members of `first_rows` and `unit_rows` rows, in both orders: merged == singleton launches, bitwise."""
    torch, hidden = case.torch, case.g.hidden
    a, b = case.unit(first_rows), case.unit(unit_rows)
    single = [case.launch(capacity, *a), case.launch(capacity, *b)]
    torch.cuda.synchronize()
    for one in single:
        assert torch.isfinite(one.float()).all() and one.count_nonzero() > 0, "singleton launch wrote bad rows"
    for order in ((0, 1), (1, 0)):
        members = [(a, b)[k] for k in order]
        outs = [torch.full((m[0].shape[0], hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
                for m in members]
        live = case.launch_merged(members, outs)
        torch.cuda.synchronize()
        _, scratch = case.program(SEGMENT_MAX_ROWS, segmented=True)
        assert bool((scratch[live:live + GUARD] == SENTINEL).all()), "merged launch wrote past the segment scratch"
        for k, out in zip(order, outs):
            assert torch.equal(_bits(torch, out), _bits(torch, single[k])), (
                f"merged {first_rows}+{unit_rows} rows (order {order}) differ from m{capacity} singletons")


@pytest.mark.parametrize("unit_rows,capacity", PAIRS)
def test_merged_wave_equals_singleton_launches_bitwise(unit_rows, capacity):
    torch, fp8_moe = _modules()
    case = _case(torch, fp8_moe)
    for first_rows in (unit_rows, unit_rows - 37, 1):  # full pair, a short member, a one-row member
        check_pair(case, unit_rows, capacity, first_rows)


_CASE = []


def _case(torch, fp8_moe):
    if not _CASE:
        _CASE.append(Case(torch, fp8_moe))
    return _CASE[0]


def time_pairs(repeats=10):
    torch, fp8_moe = _modules()
    case = _case(torch, fp8_moe)
    hidden = case.g.hidden
    results = []
    for unit_rows, capacity in PAIRS:
        a, b = case.unit(unit_rows), case.unit(unit_rows)
        out = torch.empty(2 * unit_rows, hidden, dtype=torch.bfloat16, device="cuda")
        outs = [out[:unit_rows], out[unit_rows:]]
        stage = torch.empty_like(b[0])

        def timed(run):
            for _ in range(3):
                run()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                run()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) * 1000 / repeats

        singles = timed(lambda: (case.launch(capacity, *a, out=outs[0]), case.launch(capacity, *b, out=outs[1])))
        merged = timed(lambda: case.launch_merged([a, b], outs, checked=False))
        # The worker stages the second member's wire rows by one D2D copy before the merged launch.
        copy = timed(lambda: stage.copy_(b[0]))
        results.append({"unit_rows": unit_rows, "singleton_program": capacity, "slice": case.g.slice,
                        "two_singletons_us": round(singles, 1), "merged_us": round(merged, 1),
                        "stage_copy_us": round(copy, 1), "speedup": round(singles / merged, 3),
                        "speedup_with_copy": round(singles / (merged + copy), 3)})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = time_pairs()
    print(json.dumps(rows, indent=1))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
