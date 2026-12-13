"""Ergo merged Spark prefill waves (#664) against singleton unit launches.

EXL3 MUL1 (``ergo_exl3_rank_*``): the Spark rank worker groups routes by expert on
the host. A merged wave of two staged units decodes both members into consecutive
plane rows, gathers each member's expert rows (its own region and slots), runs each
expert's rank once over the members' concatenated rows (in chunks of at most the
compiled capacity), scatters each member's rows back into its own FC2 rows and runs
each member's own reply epilogue. The rank arithmetic is one fixed M16 route at every
row count, so every member's reply must equal its own singleton launch byte for byte.

MXFP4 (``ergo_mxfp4_a8_*``): the partials program maps every region row to an input
row (``row_map``), so a merged launch only needs a capacity covering both members.
This times two 2048-row launches against one 4096-row launch (the largest exported
capacity) and checks the merged rows bitwise, as the weight-read amortization a
segments program would get.

Run on a GB10 (or any SM12x) in the CUDA dev/expert image with the pinned SparkInfer on
PYTHONPATH. As a script, also prints warmed launch times.
"""

import argparse
import json
from pathlib import Path
import sys

import pytest

FORK = Path(__file__).resolve().parents[2] / "third_party" / "sparkinfer"
HIDDEN, EXPERTS, TOPK = 8192, 256, 8
CAPACITY = 4096  # The Spark package's compiled Ergo rank/route capacity.
UNIT = 2752  # Ergo's prefill unit rows (PrefillPlan 2752 x 3 waves).
EXL3_WIDTHS = (640, 768)  # TP6 H128 rank widths.
MXFP4_WIDTH = 704  # TP6 K32 head rank.
FORMAT = "i8"  # Ergo's default prefill reply.


def _modules():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("needs an SM12x CUDA device")
    sys.path.insert(0, str(FORK))
    return torch


def width_of(expert):
    """TP6 rank widths alternate by expert (about a third own the wide 768 block)."""
    return EXL3_WIDTHS[1] if expert % 3 == 0 else EXL3_WIDTHS[0]


def routes(torch, gen, rows, hot=False):
    scores = torch.rand(rows, EXPERTS, device="cuda", generator=gen)
    if hot:  # Expert 0 in every row: a merged group above the compiled capacity.
        scores[:, 0] = 2.0
    return scores.topk(TOPK, -1).indices.int().contiguous()


class Exl3Case:
    """One TP6 rank's 256 two-projection K4 MUL1 experts and the rank/route/reply programs."""

    def __init__(self, torch, seed=664):
        from b12x.integration.cuteafd import ergo_exl3_rank as rank

        self.torch = torch
        dev = torch.device("cuda")
        self.gen = gen = torch.Generator(device=dev).manual_seed(seed)
        self.cta = torch.cuda.get_device_properties(0).multi_processor_count * 4
        self.kernels = {w: rank.compile_ergo_exl3_rank_aot(width=w, max_rows=CAPACITY) for w in EXL3_WIDTHS}
        self.gather = rank.compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=CAPACITY)
        self.scatter = rank.compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=CAPACITY)
        self.partial = rank.compile_ergo_exl3_partial_aot(format=FORMAT)
        self.stride = self.partial.geometry["row_bytes"]

        def trellis(width):
            return torch.randint(-32768, 32767, (HIDDEN * width // 4,), dtype=torch.int16, device=dev,
                                 generator=gen).view(torch.uint8)

        def signs(n, scale):
            return ((torch.randint(0, 2, (n,), device=dev, generator=gen) * 2 - 1) * scale).half()

        self.experts = []
        for expert in range(EXPERTS):
            w = width_of(expert)
            self.experts.append((w, trellis(w), signs(HIDDEN, 0.02), signs(w, 1.0), trellis(w), signs(w, 0.02),
                                 signs(HIDDEN, 1.0)))
        self.svh = torch.stack([p[6] for p in self.experts]).contiguous()
        self.expert_map = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
        self.identity = torch.arange(2 * CAPACITY, dtype=torch.int32, device=dev).view(torch.uint32)
        sizes = self.kernels[max(EXL3_WIDTHS)].scratch_bytes(CAPACITY)
        self.scratch = [torch.empty(sizes[name], dtype=torch.uint8, device=dev) for name in (
            "up_rotated", "down_rotated", "rotation_table", "up_scales", "down_scales", "partial", "up_accum",
            "activation", "down_accum")]
        self.gathered = torch.empty(CAPACITY, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.restored = torch.empty(CAPACITY, HIDDEN, dtype=torch.float32, device=dev)

    def unit(self, rows, hot=False):
        torch = self.torch
        x = (torch.randn(rows, HIDDEN, device="cuda", generator=self.gen) * 0.5).bfloat16()
        return x, routes(torch, self.gen, rows, hot)

    def fc2(self, rows):
        return self.torch.empty(rows, TOPK, HIDDEN, dtype=torch_float(self.torch), device="cuda")

    def out(self, rows):
        return self.torch.empty(rows, TOPK, self.stride, dtype=self.torch.uint8, device="cuda")

    @staticmethod
    def groups(ids):
        """Stable per-expert slot groups (the worker's host RouteGroups)."""
        flat = ids.flatten().cpu()
        order = flat.argsort(stable=True)
        counts = flat.bincount(minlength=EXPERTS)
        return order.int(), counts.tolist()

    def _rank(self, expert, rows):
        w, ut, us, uv, dt, ds, dv = self.experts[expert]
        self.kernels[w].launch(self.gathered[:rows], ut, us, uv, dt, ds, dv, *self.scratch, self.restored[:rows],
                               scalars=(rows, self.cta))

    def _route(self, program, source, slots, output, rows, region):
        program.launch(source, slots, output, scalars=(rows, region, self.cta))

    def reply(self, fc2, ids, out, rows):
        self.partial.launch(fc2, self.svh, ids, self.expert_map, self.identity[:rows], out,
                            scalars=(rows, rows, EXPERTS, EXPERTS))

    def singleton(self, x, ids, fc2, out):
        rows = x.shape[0]
        order, counts = self.groups(ids)
        slots = order.cuda()
        first = 0
        for expert, n in enumerate(counts):
            if n:
                group = slots[first:first + n]
                self._route(self.gather, x, group, self.gathered, n, rows)
                self._rank(expert, n)
                self._route(self.scatter, self.restored, group, fc2, n, rows)
            first += n
        self.reply(fc2, ids, out, rows)

    def merged(self, members, fc2s, outs):
        """Gather each member, rank each expert once over the members' rows, scatter each member."""
        grouped = [self.groups(ids) for _, ids in members]
        slots = [order.cuda() for order, _ in grouped]
        firsts = [0] * len(members)
        for expert in range(EXPERTS):
            parts = []  # (member, its group slots, its gathered row) in member order
            row = 0
            for m, (_, counts) in enumerate(grouped):
                n = counts[expert]
                if n:
                    parts.append((m, slots[m][firsts[m]:firsts[m] + n], row))
                    row += n
                firsts[m] += n
            # Chunks of at most CAPACITY rows: the route is row-count invariant per row.
            pending = [(m, group, at) for m, group, at in parts]
            while pending:
                chunk, filled = [], 0
                while pending and filled < CAPACITY:
                    m, group, _ = pending.pop(0)
                    take = min(len(group), CAPACITY - filled)
                    chunk.append((m, group[:take], filled))
                    if take < len(group):
                        pending.insert(0, (m, group[take:], 0))
                    filled += take
                for m, group, at in chunk:
                    x, _ = members[m]
                    self._route(self.gather, x, group, self.gathered[at:], len(group), x.shape[0])
                self._rank(expert, filled)
                for m, group, at in chunk:
                    self._route(self.scatter, self.restored[at:], group, fc2s[m], len(group), members[m][0].shape[0])
        for (x, ids), fc2, out in zip(members, fc2s, outs):
            self.reply(fc2, ids, out, x.shape[0])


def torch_float(torch):
    return torch.float32


def check_exl3(case, first_rows, unit_rows, hot):
    torch = case.torch
    a, b = case.unit(first_rows, hot), case.unit(unit_rows, hot)
    single = []
    for x, ids in (a, b):
        fc2, out = case.fc2(x.shape[0]), case.out(x.shape[0])
        fc2.fill_(float("nan"))
        out.fill_(0xA5)
        case.singleton(x, ids, fc2, out)
        single.append((fc2, out))
    torch.cuda.synchronize()
    for fc2, out in single:
        assert torch.isfinite(fc2).all() and fc2.count_nonzero() > 0, "singleton rank wrote bad FC2 rows"
    for order in ((0, 1), (1, 0)):
        members = [(a, b)[k] for k in order]
        fc2s = [case.fc2(m[0].shape[0]).fill_(float("nan")) for m in members]
        outs = [case.out(m[0].shape[0]).fill_(0x5A) for m in members]
        case.merged(members, fc2s, outs)
        torch.cuda.synchronize()
        for k, fc2, out in zip(order, fc2s, outs):
            assert torch.equal(fc2.view(torch.int32), single[k][0].view(torch.int32)), (
                f"EXL3 merged FC2 {first_rows}+{unit_rows} (order {order}, hot {hot}) differs")
            assert torch.equal(out, single[k][1]), f"EXL3 merged reply {first_rows}+{unit_rows} differs"


_CASES = {}


def _exl3(torch):
    if "exl3" not in _CASES:
        _CASES["exl3"] = Exl3Case(torch)
    return _CASES["exl3"]


@pytest.mark.parametrize("first_rows,hot", [(UNIT, False), (UNIT - 37, False), (1, False), (UNIT, True)])
def test_exl3_merged_wave_equals_singletons_bitwise(first_rows, hot):
    torch = _modules()
    check_exl3(_exl3(torch), first_rows, UNIT, hot)


class Mxfp4Case:
    """One TP6 head rank's MXFP4 experts and the A8 partials program at the largest capacity."""

    def __init__(self, torch, seed=664):
        from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot

        self.torch = torch
        dev = torch.device("cuda")
        self.gen = gen = torch.Generator(device=dev).manual_seed(seed)
        w = MXFP4_WIDTH

        def packed(*shape):
            return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=gen)

        def scales(*shape):  # UE8M0 2^-8 .. 2^-5
            return torch.randint(119, 123, shape, dtype=torch.uint8, device=dev, generator=gen)

        self.weights = (packed(EXPERTS, w, HIDDEN // 2), scales(EXPERTS, w, HIDDEN // 32),
                        packed(EXPERTS, HIDDEN, w // 2), scales(EXPERTS, HIDDEN, w // 32))
        self.program = compile_ergo_mxfp4_a8_partials_aot(slice_width=w, input_format="fp8", format=FORMAT,
                                                         max_rows=CAPACITY)
        self.stride = self.program.geometry["row_bytes"]
        self.scratch = torch.empty(self.program.scratch_bytes(CAPACITY)["scratch"], dtype=torch.uint8, device=dev)
        self.row_map = torch.arange(CAPACITY, dtype=torch.int32, device=dev).view(torch.uint32)

    def unit(self, rows):
        torch = self.torch
        x = torch.randn(rows, HIDDEN, device="cuda", generator=self.gen).float()
        blocks = x.reshape(rows, -1, 32)
        raw = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4) * (1.0 / 448.0)
        exponent = ((raw.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
        scale = torch.ldexp(torch.ones_like(raw), exponent - 127)
        q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, HIDDEN)
        wire = torch.cat([q.view(torch.uint8), exponent.to(torch.uint8).reshape(rows, -1)], 1).contiguous()
        return wire, routes(torch, self.gen, rows)

    def out(self, rows):
        return self.torch.empty(rows, TOPK, self.stride, dtype=self.torch.uint8, device="cuda")

    def launch(self, wire, ids, out, region=None):
        rows = wire.shape[0]
        region = rows if region is None else region
        self.program.launch(wire, ids, *self.weights, self.row_map[:region], out, self.scratch,
                            scalars=(region, rows))


def test_mxfp4_largest_capacity_launch_equals_member_launches_bitwise():
    torch = _modules()
    case = _CASES.setdefault("mxfp4", Mxfp4Case(torch))
    half = CAPACITY // 2
    (a, ia), (b, ib) = case.unit(half), case.unit(half)
    single = []
    for wire, ids in ((a, ia), (b, ib)):
        out = case.out(half).fill_(0xA5)
        case.launch(wire, ids, out)
        single.append(out)
    merged = case.out(CAPACITY).fill_(0x5A)
    case.launch(torch.cat([a, b]), torch.cat([ia, ib]), merged)
    torch.cuda.synchronize()
    assert torch.equal(merged[:half], single[0]) and torch.equal(merged[half:], single[1])


def _timed(torch, run, repeats):
    for _ in range(2):
        run()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        run()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def time_pairs(repeats=5):
    torch = _modules()
    results = []
    case = _exl3(torch)
    for unit_rows in (1024, 2048, UNIT):
        a, b = case.unit(unit_rows), case.unit(unit_rows)
        fc2s, outs = [case.fc2(unit_rows) for _ in range(2)], [case.out(unit_rows) for _ in range(2)]
        plane = torch.empty(2 * unit_rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        singles = _timed(torch, lambda: (case.singleton(*a, fc2s[0], outs[0]), case.singleton(*b, fc2s[1], outs[1])),
                         repeats)
        merged = _timed(torch, lambda: case.merged([a, b], fc2s, outs), repeats)
        copy = _timed(torch, lambda: plane[unit_rows:].copy_(b[0]), repeats)
        results.append({"backend": "exl3_rank", "unit_rows": unit_rows, "widths": list(EXL3_WIDTHS),
                        "two_singletons_us": round(singles, 1), "merged_us": round(merged, 1),
                        "stage_copy_us": round(copy, 1), "speedup": round(singles / merged, 3)})
        print(json.dumps(results[-1]), flush=True)
    m = _CASES.setdefault("mxfp4", Mxfp4Case(torch))
    for unit_rows in (1024, CAPACITY // 2):
        (a, ia), (b, ib) = m.unit(unit_rows), m.unit(unit_rows)
        wire, ids = torch.cat([a, b]), torch.cat([ia, ib])
        outs = [m.out(unit_rows) for _ in range(2)]
        merged_out = m.out(2 * unit_rows)
        singles = _timed(torch, lambda: (m.launch(a, ia, outs[0]), m.launch(b, ib, outs[1])), repeats)
        merged = _timed(torch, lambda: m.launch(wire, ids, merged_out), repeats)
        # Without a row-addressed reply writer, merged members copy their records out.
        copy_out = _timed(torch, lambda: (outs[0].copy_(merged_out[:unit_rows]),
                                          outs[1].copy_(merged_out[unit_rows:])), repeats)
        results.append({"backend": "mxfp4_a8", "unit_rows": unit_rows, "width": MXFP4_WIDTH,
                        "two_singletons_us": round(singles, 1), "merged_us": round(merged, 1),
                        "copy_out_us": round(copy_out, 1), "speedup": round(singles / merged, 3),
                        "speedup_with_copy_out": round(singles / (merged + copy_out), 3)})
        print(json.dumps(results[-1]), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = time_pairs()
    print(json.dumps(rows, indent=1))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
