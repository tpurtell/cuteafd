"""Qwen4 MoE W8A8 merged Spark prefill waves (#666) against singleton unit launches.

A Spark prefill owner merges two staged units into one launch of the covering routed
program (2048-row units on the 4096 program, 2752- and 4096-row units on the 8192 program).
The merged rows must equal each unit's own launch on its unit program byte for byte.

Run on a GB10 (or any SM12x) in the CUDA dev/expert image with the pinned SparkInfer on
PYTHONPATH. As a script, also prints warmed launch times (two unit launches vs one merged).
"""

import argparse
import json
from pathlib import Path
import sys

import pytest

FORK = Path(__file__).resolve().parents[2] / "third_party" / "sparkinfer"
# (unit rows, merged-wave program rows): the normal Spark shapes and their covering export.
PAIRS = ((2048, 4096), (2752, 8192), (4096, 8192))
WORLD = 6  # The Qwen4 FP8 1 RTX + 6 Spark config: one 128-column unit per expert slice.


def _modules():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("needs an SM12x CUDA device")
    sys.path.insert(0, str(FORK))
    from b12x.integration.cuteafd import qwen4moe_w8a8 as moe
    from b12x.integration.cuteafd._qwen4moe_topology import rank_layer_layout
    return torch, moe, rank_layer_layout


def _slice(rank_layer_layout, owned):
    for layer in range(40):
        for rank in range(WORLD):
            _, first, units, count = rank_layer_layout(WORLD, rank, layer)
            if (units, count) == (1, owned):
                return rank, layer, first
    raise AssertionError(f"no TP{WORLD} rank slice owns {owned} units")


class Case:
    """One rank slice's FP8 weights and the programs at each capacity, compiled once."""

    def __init__(self, torch, moe, rank_layer_layout, owned, seed=666):
        self.torch, self.moe = torch, moe
        self.owned = owned
        _, _, first = _slice(rank_layer_layout, owned)
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev).manual_seed(seed + owned)
        fp8 = torch.float8_e4m3fn

        def weight(*shape):
            return (torch.randn(*shape, device=dev, generator=gen) * 0.5).to(fp8)

        def scale(*shape):
            return torch.rand(*shape, device=dev, generator=gen) * 0.02 + 0.005

        self.first = torch.tensor(first, dtype=torch.int16, device=dev)
        self.gate, self.gate_scale = weight(owned, 128, 2048), scale(owned, 1, 16)
        self.up, self.up_scale = weight(owned, 128, 2048), scale(owned, 1, 16)
        self.down, self.down_scale = weight(owned, 2048, 128), scale(owned, 16, 1)
        self.gen = gen
        self.programs = {}

    def program(self, rows):
        if rows not in self.programs:
            program = self.moe.compile_qwen4moe_w8a8_aot(max_rows=rows, units_per_expert=1, owned_units=self.owned)
            scratch = self.torch.empty(program.scratch_bytes(rows)["scratch"], dtype=self.torch.uint8, device="cuda")
            self.programs[rows] = (program, scratch)
        return self.programs[rows]

    def unit(self, rows):
        torch = self.torch
        x = (torch.randn(rows, 2048, device="cuda", generator=self.gen) * 2).bfloat16()
        # Eight distinct global experts a row; many land outside this rank's slice (pair_pos -1).
        ids = torch.argsort(torch.rand(rows, 256, device="cuda", generator=self.gen), dim=1)[:, :8].int().contiguous()
        weights = torch.rand(rows, 8, device="cuda", generator=self.gen).bfloat16()
        return x, ids, weights

    def launch(self, capacity, x, ids, weights, out=None):
        torch = self.torch
        program, scratch = self.program(capacity)
        rows = x.shape[0]
        assert rows <= capacity
        if out is None:  # Checked launches poison the output and scratch; timed ones reuse planes.
            out = torch.full((rows, 2048), float("nan"), dtype=torch.bfloat16, device="cuda")
            scratch.fill_(0xFF)  # Stale scratch must never reach the output.
        program.launch(x, ids, weights, self.first, self.gate, self.gate_scale, self.up, self.up_scale,
                       self.down, self.down_scale, out, scratch, scalars=[rows])
        return out


def _bits(torch, tensor):
    return tensor.contiguous().view(torch.int16)


def check_pair(case, unit_rows, merged_rows, first_rows):
    """Members of `first_rows` and `unit_rows` rows: merged == both singleton launches, bitwise."""
    torch = case.torch
    a, b = case.unit(first_rows), case.unit(unit_rows)
    single = torch.cat([case.launch(unit_rows, *a), case.launch(unit_rows, *b)])
    merged = case.launch(merged_rows, *(torch.cat([p, q]) for p, q in zip(a, b)))
    torch.cuda.synchronize()
    assert torch.isfinite(single.float()).all(), "singleton launch wrote non-finite rows"
    assert torch.equal(_bits(torch, merged), _bits(torch, single)), (
        f"merged {first_rows}+{unit_rows} rows on r{merged_rows} differ from r{unit_rows} singletons")


@pytest.mark.parametrize("owned", [170, 171])
@pytest.mark.parametrize("unit_rows,merged_rows", PAIRS)
def test_merged_wave_equals_singleton_launches_bitwise(owned, unit_rows, merged_rows):
    torch, moe, rank_layer_layout = _modules()
    case = Case(torch, moe, rank_layer_layout, owned)
    for first_rows in (unit_rows, unit_rows - 37, 1):  # full pair, a short member, a one-row member
        check_pair(case, unit_rows, merged_rows, first_rows)


def time_pairs(owned=171, repeats=20):
    torch, moe, rank_layer_layout = _modules()
    case = Case(torch, moe, rank_layer_layout, owned)
    results = []
    for unit_rows, merged_rows in PAIRS:
        a, b = case.unit(unit_rows), case.unit(unit_rows)
        both = [torch.cat([p, q]) for p, q in zip(a, b)]
        out = torch.empty(2 * unit_rows, 2048, dtype=torch.bfloat16, device="cuda")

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

        singles = timed(lambda: (case.launch(unit_rows, *a, out=out[:unit_rows]),
                                 case.launch(unit_rows, *b, out=out[unit_rows:])))
        merged = timed(lambda: case.launch(merged_rows, *both, out=out))
        results.append({"unit_rows": unit_rows, "merged_program": merged_rows, "owned": owned,
                        "two_singletons_us": round(singles, 1), "merged_us": round(merged, 1),
                        "speedup": round(singles / merged, 3)})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = time_pairs()
    print(json.dumps(rows, indent=1))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
