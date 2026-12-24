"""GLM-5.4's two-card programs, launched from the exported library at the model's shapes on two cards.

Every step hands its result to the next one as the engine does, across the cards: scored top-k, merge of the
candidates, index rows of both banks, half heads, combine; in prefill the gathers of the other card's pages and the
attention of a card's own heads. The references are calculated from the stored records in FP64. Every program also has to
give the same bits on both cards from the same input. A failed case is reported and the others still run; a program that
cannot be launched ends the test.
Usage: glm54_two_cards_selftest.py --kernels libcuteafd_kernels.so --manifest PROGRAMS.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import math
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/sparkinfer"), str(ROOT / "third_party/sparkinfer/tests")]
from _lib import glm54_reference as ref  # noqa: E402

FORMATS = {"fp8": "", "bf16": "_kvbf16", "i8:bf16": "_kvi8", "i8:i8": "_kvi8_i8", "i4:bf16": "_kvi4", "i4:i8": "_kvi4_i8",
           "i4m:bf16": "_kvi4m", "i4m:i8": "_kvi4m_i8"}
HEADS, HALF, K, WIDE, WINDOW, SCALE = 64, 32, 2048, 2176, 128, 0.0625
HIDDEN, INDEX_HEADS, SPLITS = 6144, 32, 12
MISTAKES = ("scored", "merge", "heads", "combine", "live", "gather", "prefill", "cards", "boundary")


class Library:
    """The exported library and its manifest: programs by name, operands checked against their recorded shapes."""

    def __init__(self, kernels, manifest):
        class Info(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char * 128), ("pointers", ctypes.c_uint32), ("scalars", ctypes.c_uint32),
                        ("kinds", ctypes.c_char * 16)]

        self.lib = ctypes.CDLL(str(kernels))
        self.lib.cuteafd_kernels_program_launch.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        self.at = {}
        for i in range(self.lib.cuteafd_kernels_program_count()):
            info = Info()
            assert self.lib.cuteafd_kernels_program_info(i, ctypes.byref(info)) == 0
            self.at[info.name.decode()] = i, info.pointers
        self.specs = {p["name"]: p for p in json.loads(Path(manifest).read_text())["programs"]}
        for name, spec in self.specs.items():
            assert name in self.at and self.at[name][1] == len(spec["pointers"]), f"{name}: the library and its manifest differ"
        self.names, self.loaded = set(), set()

    def device(self, gpu):
        return f"cuda:{gpu}"

    def sync(self):
        for gpu in (0, 1):
            torch.cuda.synchronize(gpu)

    def spec(self, gpu, name):
        """The program's manifest entry and scratch sizes on this card. The library has one entry per name and picks the
        variant for the card's core count itself; only the scratch sizes depend on it here."""
        spec = self.specs[name]
        if "card_plans" not in spec:
            return spec, spec["scratch_bytes_at_capacity"]
        plan, = [plan for plan in spec["card_plans"] if plan["sm_count"] == self.cores(gpu)]
        return spec, plan["scratch_bytes_at_capacity"]

    def cores(self, gpu):
        return torch.cuda.get_device_properties(gpu).multi_processor_count

    def scratch(self, gpu, name):
        return self.spec(gpu, name)[1]["scratch"]

    def launch(self, gpu, name, operands, scalars):
        spec, _ = self.spec(gpu, name)
        assert list(operands) == [p["name"] for p in spec["pointers"]], (name, list(operands))
        assert len(scalars) == len(spec["scalars"]), name
        types = {"float8_e4m3fn": torch.float8_e4m3fn, "bfloat16": torch.bfloat16, "float32": torch.float32,
                 "int32": torch.int32, "int64": torch.int64, "uint8": torch.uint8}
        for p in spec["pointers"]:
            value = operands[p["name"]]
            assert value is None or (value.dtype == types[p["dtype"]] and value.is_contiguous()), (name, p["name"])
        self.call(gpu, name, self.at[name][0], operands, scalars)
        self.names.add(name)

    def call(self, gpu, name, at, operands, scalars):
        pointers = (ctypes.c_void_p * len(operands))(*(None if v is None else v.data_ptr() for v in operands.values()))
        values = (ctypes.c_uint64 * len(scalars))(*(s & (2 ** 64 - 1) for s in scalars))
        with torch.cuda.device(gpu):
            status = 0 if (gpu, name) in self.loaded else self.lib.cuteafd_kernels_program_load(at)
            self.loaded.add((gpu, name))
            status = status or self.lib.cuteafd_kernels_program_launch(at, pointers, values,
                                                                       torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"{name} on card {gpu}: status {status}")


def error(got, want):
    return float((got.double().cpu() - want.double().cpu()).norm() / want.double().cpu().norm())


class Case:
    """One sequence of ``pages`` pages, alternating between the cards, in both banks; ``rows`` decode rows on it."""

    def __init__(self, lib, *, pages=100, rows=128, unit=1024, high=2 ** 31 // 23616 + 3, plant=""):
        self.lib, self.pages, self.rows, self.unit, self.plant = lib, pages, rows, unit, plant
        self.failed = []
        self.gen = gen = torch.Generator().manual_seed(1202)
        self.count = pages * 64
        # Slots of the KV and the index pool of each card; bank A's and bank B's pages lie scattered in the same pools.
        order = [torch.randperm(pages + 4, generator=gen) + high for _ in (0, 1)]
        self.slots = [[o[bank * (pages // 2):(bank + 1) * (pages // 2)].int() for bank in (0, 1)] for o in order]
        self.pool_pages = high + pages + 4
        self.positions = torch.randint(K, self.count, (rows,), generator=gen)
        self.positions[:9] = torch.tensor([0, 1, 63, 64, 127, 128, 200, K - 1, self.count - 1])
        # Integers make the index scores exact, and full of ties.
        self.keys = torch.randint(-3, 4, (self.count, 128), generator=gen).float()
        self.index_q = torch.randint(-2, 3, (rows, INDEX_HEADS, 128), generator=gen).float()
        scores = torch.einsum("rhd,nd->rhn", self.index_q, self.keys).relu().sum(1) / 32
        scores.masked_fill_(torch.arange(self.count)[None] > self.positions[:, None], -math.inf)
        self.score, self.order = best(scores)
        # The merge sorts again and drops most of a card's candidates, so each card's own list has its own reference.
        page = torch.arange(self.count) // 64
        self.own = [best(scores.masked_fill(page % 2 != gpu, -math.inf)) for gpu in (0, 1)]
        self.picks = [row[row >= 0].long().sort().values for row in self.order]
        # Queries that prefer the odd pages: a swapped or missing half has to show.
        lean = torch.randn(576, generator=gen)
        odd = (torch.arange(self.count) // 64 % 2).float()[:, None]
        base = torch.randn(self.count, 576, generator=gen) * 0.5 + odd * lean * 0.1
        self.banks = [(base + torch.randn(self.count, 576, generator=gen) * 0.25).bfloat16() for _ in (0, 1)]
        self.q = ((torch.randn(rows, HEADS, 576, generator=gen) + lean * 0.5) * 0.3).bfloat16()

    @contextmanager
    def part(self, what):
        """One comparison: a failure is reported and the test goes on, except with a planted mistake."""
        try:
            yield
        except AssertionError as found:
            if self.plant:
                raise
            print(f"FAILED {what}: {found}", flush=True)
            self.failed.append(what)

    def put(self, gpu, tensor):
        return tensor.to(self.lib.device(gpu)).contiguous()

    def full(self, gpu, shape, value, dtype):
        return torch.full(shape, value, dtype=dtype, device=self.lib.device(gpu))

    def pool(self, gpu, kv):
        """The card's KV pool with its pages of both banks."""
        page = self.raw[0].shape[1]
        pool = torch.empty((self.pool_pages, page), dtype=torch.uint8, device=self.lib.device(gpu))
        for bank in (0, 1):
            pool[self.put(gpu, self.slots[gpu][bank]).long()] = self.put(gpu, self.raw[bank][gpu::2])
        return pool

    def load(self, kv):
        packed = [ref.pack_pages(b[:, :512].contiguous(), b[:, 512:].contiguous(), kv) for b in self.banks]
        self.raw, self.records = [p[0] for p in packed], [self.put(0, p[1]) for p in packed]
        self.pools = [self.pool(gpu, kv) for gpu in (0, 1)]

    # ------------------------------------------------------------------------------------------------ references

    def attended(self, q, positions, picks, both, rounded=False):
        """FP64 attention of the stored records; ``rounded``: each card's half and then the sum in BF16, as the wire has it."""
        out = []
        a, b = (r.double() for r in self.records)
        for r, p in enumerate(positions.tolist()):
            near = torch.arange(max(0, p - WINDOW + 1), p + 1) if both else torch.arange(0)
            at = [self.put(0, t) for t in (picks[r], near)]
            keys, owner = torch.cat((a[at[0]], b[at[1]])), torch.cat(at) // 64 % 2
            logits = self.put(0, q[r]).double() @ keys.T * SCALE
            if not rounded:
                out.append(torch.softmax(logits, -1) @ keys[:, :512])
                continue
            total = 0
            for gpu in (0, 1):
                part = logits[:, owner == gpu]
                if part.shape[1]:
                    mass = (part.logsumexp(-1) - logits.logsumexp(-1)).exp()[:, None]
                    total = total + mass * (torch.softmax(part, -1) @ keys[owner == gpu, :512]).bfloat16().double()
            out.append(total.bfloat16().double())
        return torch.stack(out).cpu()

    # ------------------------------------------------------------------------------------------------ decode

    def twin(self, gpu, name, operands, scalars, rows, outputs):
        """The plain program, then its live twin with ``rows`` rows live in the same bucket: same bits, nothing behind them."""
        self.lib.launch(gpu, name, operands, (operands_rows(scalars, rows)))
        self.lib.sync()
        plain = {o: operands[o][:rows].clone() for o in outputs}
        if f"{name}_live" not in self.lib.specs:
            return
        for o in outputs:
            operands[o].fill_(7)
        live = self.full(gpu, (1,), rows + (self.plant == "live"), torch.int32)
        self.lib.launch(gpu, f"{name}_live", {**operands, "live_rows_ptr": live}, scalars)
        self.lib.sync()
        for o in outputs:
            same(operands[o][:rows], plain[o], f"{name}_live {o}")
            assert (operands[o][rows:] == 7).all(), f"{name}_live writes {o} behind the live rows"

    def topk(self, m, rows):
        """Scored top-k on both cards, the exchange, the merge on both: each card's own slots of the best 2048."""
        bucket, found = min(m, self.rows), []
        for gpu in (0, 1):
            cache = torch.zeros((self.pool_pages, 8448), dtype=torch.uint8, device=self.lib.device(gpu))
            mine = self.keys.view(self.pages, 64, 128)[gpu::2].to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, 8192)
            ones = torch.ones(len(mine), 64).view(torch.uint8)
            cache[self.put(gpu, self.slots[gpu][0]).long()] = self.put(gpu, torch.cat((mine, ones), 1))
            held = self.positions[:bucket] + 1
            lengths = held // 128 * 64 + (held % 128 - gpu * 64).clamp(0, 64)
            table = self.put(gpu, self.slots[gpu][0])[None].expand(bucket, -1).contiguous()
            name, width = f"glm54_scored_index_topk_decode_m{m}", self.pages // 2
            ops = dict(q=self.put(gpu, self.index_q[:bucket]).to(torch.float8_e4m3fn).contiguous(),
                       weights=self.full(gpu, (bucket, INDEX_HEADS), 1 / 32, torch.float32), cache=cache, table=table,
                       lengths=self.put(gpu, lengths.int()), indices=self.full(gpu, (bucket, K), 7, torch.int32),
                       scores=self.full(gpu, (bucket, K), 7, torch.float32),
                       scratch=self.full(gpu, (self.lib.scratch(gpu, name),), 255, torch.uint8))
            offset = 0 if self.plant == "scored" else gpu
            self.twin(gpu, name, ops, (bucket, width, width, 2, offset, width), rows, ("indices", "scores"))
            for what, want in zip(("scores", "indices"), self.own[gpu]):
                same(ops[what][:rows], want[:rows], f"card {gpu}'s own {what}")
            found.append((ops["scores"], ops["indices"], table))
            del cache, ops
        out = []
        for gpu in (0, 1):
            table = found[gpu][2]
            ops = dict(scores=torch.cat([self.put(gpu, f[0]) for f in found], 1),
                       indices=torch.cat([self.put(gpu, f[1]) for f in found], 1),
                       out_scores=self.full(gpu, (bucket, K), 7, torch.float32),
                       out_indices=self.full(gpu, (bucket, K), 7, torch.int32), table=table,
                       local_slots=self.full(gpu, (bucket, K), 7, torch.int32),
                       local_lengths=self.full(gpu, (bucket,), 7, torch.int32))
            rank = 1 - gpu if self.plant == "merge" else gpu
            self.twin(gpu, "glm54_dsa_candidate_merge", ops, (bucket, table.shape[1], rank), rows,
                      ("out_scores", "out_indices", "local_slots", "local_lengths"))
            same(ops["out_indices"][:rows].cpu(), self.order[:rows], "merged positions")
            same(ops["out_scores"][:rows].cpu(), self.score[:rows], "merged scores")
            for r in range(rows):
                mine = self.picks[r][self.picks[r] // 64 % 2 == gpu]
                want = torch.full((K,), -1, dtype=torch.int32)
                want[:len(mine)] = (self.slots[gpu][0][mine // 128] * 64 + mine % 64).int()
                same(ops["local_slots"][r].cpu(), want, f"card {gpu}'s slots of row {r}")
                assert int(ops["local_lengths"][r]) == len(mine)
            out.append((ops["local_slots"], ops["local_lengths"]))
        return out

    def window(self, positions, gpu, stride):
        """Bank B's pages by ``logical page % width``, -1 where the other card holds the page."""
        width, first = 8, positions // 64 - 2
        tables = torch.full((len(positions), width), -1, dtype=torch.int32)
        for r in range(len(positions)):
            for page in range(max(0, int(first[r])), int(positions[r]) // 64 + 1):
                if page % 2 == gpu:
                    tables[r, page % width] = self.slots[gpu][1][page // 2]
        return self.put(gpu, tables), width, width if stride else 0

    def decode(self, kv, m, rows, topk, both):
        tag, bank = FORMATS[kv], "loop_" if both else ""
        bucket, parts, positions = min(m, self.rows), {}, self.positions[:min(m, self.rows)]
        for gpu in (0, 1):
            slots, lengths = topk[gpu]
            if both:
                table, width, stride = self.window(positions, gpu, True)
                ops = dict(topk=slots, topk_lengths=lengths, positions=self.put(gpu, positions), window_pages=table,
                           indices=self.full(gpu, (bucket, WIDE), 7, torch.int32), lengths=self.full(gpu, (bucket,), 7, torch.int32))
                self.lib.launch(gpu, "glm54_loop_indices", ops, (rows, width, stride))
                slots, lengths = ops["indices"], ops["lengths"]
            for half in (0, 1):
                name = f"glm54_{bank}sparse_mla_partial_h{half * HALF}_s{SPLITS}{tag}_m{m}"
                ops = dict(q=self.put(gpu, self.q[:bucket]), cache=self.pools[gpu], indices=slots, lengths=lengths, extra_cache=None,
                           extra_indices=None, extra_lengths=None, out=self.full(gpu, (bucket, HALF, 512), 7, torch.bfloat16),
                           lse=self.full(gpu, (bucket, HALF), 7, torch.float32),
                           scratch=self.full(gpu, (self.lib.scratch(gpu, name),), 255, torch.uint8))
                self.twin(gpu, name, ops, (bucket,), rows, ("out", "lse"))
                parts[gpu, half] = ops["out"][:rows].clone(), ops["lse"][:rows].clone()
                for few in (1, 9):
                    self.lib.launch(gpu, name, ops, (few,))
                    self.lib.sync()
                    same(ops["out"][:few], parts[gpu, half][0][:few], f"{name} at {few} rows")
                    same(ops["lse"][:few], parts[gpu, half][1][:few], f"{name} at {few} rows")
                other = 1 - gpu
                ops = {k: None if v is None else self.put(other, self.pools[gpu] if k == "cache" else v) for k, v in ops.items()}
                ops["out"].fill_(7), ops["lse"].fill_(7)
                self.lib.launch(other, name, ops, (rows,))
                self.lib.sync()
                with self.part(f"{name}, card {gpu}'s pages on both cards"):
                    for what, want in zip(("out", "lse"), parts[gpu, half]):
                        same(ops[what][:rows], want, what)
        halves = []
        for half in (0, 1):  # card 0 owns the first 32 heads, and gets the other card's part of them
            source = 1 - half if self.plant == "heads" else half
            (o0, l0), (o1, l1) = ([self.put(half, t) for t in parts[gpu, source]] for gpu in (0, 1))
            if self.plant == "combine":
                l0, l1 = l1, l0
            pad = lambda t: torch.cat((t, self.full(half, (3, *t.shape[1:]), math.nan, t.dtype)))
            ops = dict(o0=pad(o0), l0=pad(l0), o1=pad(o1), l1=pad(l1), sink=None, out=self.full(half, (rows + 3, HALF, 512), 7, torch.bfloat16))
            self.twin(half, "glm54_lse_combine2", ops, (rows + 3,), rows, ("out",))
            halves.append(ops["out"][:rows].cpu())
            ops = {k: None if v is None else self.put(1 - half, v) for k, v in ops.items()}
            ops["out"].fill_(7)
            self.lib.launch(1 - half, "glm54_lse_combine2", ops, (rows,))
            self.lib.sync()
            with self.part(f"glm54_lse_combine2 {kv} on both cards"):
                same(ops["out"][:rows], halves[-1], "out")
        got, positions = torch.cat(halves, 1), positions[:rows]
        want = self.attended(self.q, positions, self.picks, both)
        self.judge(f"decode {kv} m{m} {'both banks' if both else 'one bank'}", got, want, self.one_card(kv, m, rows, both, "decode"),
                   error(self.attended(self.q, positions, self.picks, both, rounded=True), want))
        return got

    def one_card(self, kv, m, rows, both, route):
        """The error of the one-card program on the same rows; card 0 gets all pages in one small pool for it."""
        name = f"glm54_{'loop_' if both else ''}sparse_mla_{route}{FORMATS[kv]}_m{m}"
        q, positions, picks = ((self.q[:rows], self.positions[:rows], self.picks[:rows]) if route == "decode" else self.prefill_rows)
        pool = torch.cat([self.put(0, r) for r in self.raw])
        width = WIDE if both else K
        indices = torch.full((rows, width), -1, dtype=torch.int32)
        lengths = torch.empty(rows, dtype=torch.int32)
        for r, p in enumerate(positions.tolist()):
            row = torch.cat((picks[r], torch.arange(max(0, p - WINDOW + 1), p + 1) + self.count)) if both else picks[r]
            indices[r, :len(row)], lengths[r] = row.int(), len(row)
        ops = dict(zip([p["name"] for p in self.lib.specs[name]["pointers"]],
                       (self.put(0, q).contiguous(), pool, self.put(0, indices), self.put(0, lengths),
                        self.full(0, (rows, HEADS, 512), 7, torch.bfloat16),
                        self.full(0, (self.lib.scratch(0, name),), 255, torch.uint8))))
        output = list(ops)[4]
        if route == "decode":
            half = max(1, rows // 2)
            self.twin(0, name, ops, (rows, m), half, (output,))
            first = ops[output][:half].clone()
            self.lib.launch(0, name, ops, (rows, m))
            self.lib.sync()
            same(ops[output][:half], first, f"{name} at {half} and {rows} rows")
        else:
            self.lib.launch(0, name, ops, (rows,))
        self.lib.sync()
        return error(ops[output], self.attended(q, positions, picks, both))

    def judge(self, what, got, want, alone, rounding):
        """Two cards may add the rounding of the two halves to what one card has, and a quarter for other split counts."""
        found, limit = error(got, want), 1.25 * math.hypot(alone, rounding)
        print(f"{what}: error {found:.5f}, one card {alone:.5f}, rounding of the halves {rounding:.5f}, limit {limit:.5f}", flush=True)
        assert found < limit, f"{what}: error {found:.5f} is above {limit:.5f}"

    # ------------------------------------------------------------------------------------------------ prefill

    def prefill(self, kv):
        """A unit of rows in a row. Each card copies all pages to itself and attends for its own heads."""
        rows, tag, first = self.unit, FORMATS[kv], self.count - self.unit - 37
        positions = torch.arange(first, first + rows)
        gen = torch.Generator().manual_seed(7)
        picks = [torch.randperm(p + 1, generator=gen)[:K].sort().values for p in positions.tolist()]
        q = ((torch.randn(rows, HEADS, 576, generator=gen)) * 0.3).bfloat16()
        self.prefill_rows = q, positions, picks
        near = torch.arange((first - WINDOW + 1) // 64 // 2 * 2, self.pages)  # the ring's pages, from an even one on
        parts, chosen = {}, []
        for gpu in (0, 1):
            keys = torch.randint(0, 256, (self.pages, 8448), generator=gen, dtype=torch.uint8)
            got = self.full(gpu, keys.shape, 0xCD, torch.uint8)
            staged = self.full(gpu, (self.pages + len(near) + 2, self.raw[0].shape[1]), 0xFF, torch.uint8)
            for owner in (0, 1):
                place = 1 - owner if self.plant == "gather" else owner
                other = self.put(owner, keys[owner::2])
                ops = dict(pool=other, table=self.put(gpu, torch.arange(len(other), dtype=torch.int32)), staging=got)
                self.lib.launch(gpu, "glm54_paged_staging_gather_index", ops, (len(other) * 64, 2, place))
                for table, at in ((self.slots[owner][0], 0), (self.slots[owner][1][near[owner::2] // 2], self.pages)):
                    if self.plant == "prefill" and owner != gpu:
                        continue
                    ops = dict(pool=self.pools[owner], table=self.put(gpu, table), staging=staged[at:])
                    self.lib.launch(gpu, f"glm54_paged_staging_gather_kv{tag}", ops, (len(table) * 64, 2, place))
            self.lib.sync()
            if self.plant != "prefill":
                with self.part(f"prefill {kv}: pages gathered on card {gpu}"):
                    same(got, keys, "index pages")
                    same(staged[:self.pages], self.raw[0], "bank A")
                    same(staged[self.pages:self.pages + len(near)], self.raw[1][near], "window")
                    assert (staged[self.pages + len(near):] == 0xFF).all(), "a gather writes behind its pages"
            topk = torch.stack(picks).int()
            ring = torch.empty(len(near), dtype=torch.int32)
            ring[near % len(near)] = (torch.arange(len(near)) + self.pages).int()
            ops = dict(topk=self.put(gpu, topk), topk_lengths=self.full(gpu, (rows,), K, torch.int32), positions=self.put(gpu, positions),
                       window_pages=self.put(gpu, ring), indices=self.full(gpu, (rows, WIDE), 7, torch.int32),
                       lengths=self.full(gpu, (rows,), 7, torch.int32))
            self.lib.launch(gpu, "glm54_loop_indices", ops, (rows, len(near), 0))
            chosen.append((ops["indices"], ops["lengths"]))
            for both, slots, lengths in ((False, ops["topk"], ops["topk_lengths"]), (True, ops["indices"], ops["lengths"])):
                name = f"glm54_tp2_{'loop_' if both else ''}sparse_mla_prefill{tag}_m4096"
                for half in (0, 1):  # a card's own heads are half ``gpu``; the other half is for the comparison of the cards
                    heads = self.put(gpu, q[:, half * HALF:(half + 1) * HALF].contiguous())
                    if self.plant == "cards" and gpu:
                        heads[5, 3] = 0
                    run = dict(zip([p["name"] for p in self.lib.specs[name]["pointers"]],
                                   (heads, staged, slots, lengths, self.full(gpu, (rows, HALF, 512), 7, torch.bfloat16),
                                    self.full(gpu, (self.lib.scratch(gpu, name),), 255, torch.uint8))))
                    out = run[list(run)[4]]
                    self.lib.launch(gpu, name, run, (rows,))
                    self.lib.sync()
                    parts[both, gpu, half] = out.cpu()
                    out.fill_(7)
                    self.lib.launch(gpu, name, run, (rows,))
                    self.lib.sync()
                    with self.part(f"{name}, heads {half * HALF} on, twice on card {gpu}"):
                        same(out, parts[both, gpu, half], "out")
        with self.part(f"prefill {kv}: index rows on both cards"):
            for what, a, b in zip(("indices", "lengths"), *chosen):
                same(a, b, what)
        for both in (False, True):
            what = f"prefill {kv} {'both banks' if both else 'one bank'}"
            for half in (0, 1):
                with self.part(f"{what}: heads {half * HALF} on, on both cards"):
                    same(parts[both, 0, half], parts[both, 1, half], "out")
                    print(f"{what}: heads {half * HALF} on, same bits on both cards", flush=True)
            with self.part(what):
                self.judge(what, torch.cat([parts[both, gpu, gpu] for gpu in (0, 1)], 1), self.attended(q, positions, picks, both),
                           self.one_card(kv, 4096, rows, both, "prefill"), 0.0)

    # ------------------------------------------------------------------------------------------------ one card

    def boundary(self):
        """The loop boundary over the two halves of an MLP's output."""
        rows, live, gen = 9, 6, torch.Generator().manual_seed(4)
        rand = lambda *shape, scale=1.0: (torch.randn(shape, generator=gen) * scale).bfloat16()
        host = dict(residual=rand(rows, HIDDEN), delta0=rand(rows, HIDDEN, scale=.3), delta1=rand(rows, HIDDEN, scale=.3),
                    cycle_input=rand(rows, HIDDEN), beta=torch.rand(rows, generator=gen).bfloat16(), gate_w=rand(HIDDEN, scale=.02),
                    gate_b=torch.tensor([-0.4], dtype=torch.bfloat16))
        want = ref.blend(ref.merge_residual(host["residual"], host["delta0"], host["delta1"], 2, True), host["cycle_input"], host["beta"])
        got = {}
        for gpu, suffix, count in ((0, "", live), (0, "_live", rows), (1, "", live), (1, "_live", rows)):
            ops = {k: self.put(gpu, v.clone()) for k, v in host.items()}
            if suffix:
                ops["live_rows_ptr"] = self.full(gpu, (1,), live, torch.int32)
            self.lib.launch(gpu, f"glm54_loop_boundary_head_split{suffix}", ops, (count, 1 if self.plant == "boundary" else 2, 1))
            self.lib.sync()
            for name in ("residual", "cycle_input"):
                same(ops[name][:live].cpu().float(), want[:live], f"boundary{suffix} {name}")
            for name in ("residual", "cycle_input", "beta"):
                same(ops[name][live:].cpu(), host[name][live:], f"boundary{suffix} {name} behind the live rows")
            got[gpu, suffix] = ops["beta"][:live].cpu()
        for key, value in got.items():
            same(value, got[0, ""], f"gate values of card {key[0]}{key[1]}")
        near = ref.beta_candidates(ref.gate_logit(want[:live], host["gate_w"], host["gate_b"]))
        assert (near == got[0, ""]).any(0).all(), "gate values are more than one step off"


def best(scores):
    """The best 2048 as (score, position), equal scores by the lower position, padded with (-inf, -1)."""
    score, order = (t[:, :K] for t in scores.sort(dim=-1, descending=True, stable=True))
    return score, torch.where(score > -math.inf, order, -1).int()


def operands_rows(scalars, rows):
    return (rows, *scalars[1:])


def same(got, want, what):
    if not torch.equal(got.cpu(), want.cpu()):
        raise AssertionError(f"{what}: {int((got.cpu() != want.cpu()).sum())} of {got.numel()} values differ")


def run(lib, formats, mistakes=MISTAKES, **size):
    case = Case(lib, **size)
    for kv in formats:
        case.load(kv)
        case.prefill(kv)
    with case.part("loop boundary"):
        case.boundary()
    topk = {}
    for m, rows in ((64, 41), (128, 101)):
        with case.part(f"index, m{m}"):
            topk[m] = case.topk(m, rows)
            print(f"index m{m}: scored top-k and merge exact on both cards", flush=True)
    for kv in formats:
        case.load(kv)
        for both in (False, True):
            got = {}
            for m, rows in ((64, 41), (128, 101)):
                if m in topk and (m == 64 or not kv.startswith("i4m")):
                    with case.part(f"decode {kv} m{m} {'both banks' if both else 'one bank'}"):
                        got[m] = case.decode(kv, m, rows, topk[m], both)
            if len(got) == 2:
                with case.part(f"decode {kv}: the 128-row programs on the first 41 rows"):
                    same(got[128][:41], got[64], "out")
    if set(formats) == set(FORMATS):
        # What only two cards run, and the one-card decode that no other test has launched from the library.
        wanted = {name for name, spec in lib.specs.items() if spec["family"].startswith("glm54") and re.search(
            r"_partial_|_scored_|candidate_merge|lse_combine|staging_gather|tp2_.*sparse_mla|sparse_mla_decode|head_split", name)
            and "norm" not in name}
        with case.part("every two-card program launched"):
            assert wanted <= lib.names, f"missing: {sorted(wanted - lib.names)}"
    names = sorted(lib.names)
    if case.failed:
        raise SystemExit(f"{len(case.failed)} cases failed:\n" + "\n".join(case.failed))
    case.load("bf16")
    for mistake in mistakes:
        case.plant = mistake
        try:
            if mistake == "boundary":
                case.boundary()
            elif mistake in ("scored", "merge", "live"):
                case.topk(64, 41)
            elif mistake in ("gather", "prefill", "cards"):
                case.prefill("bf16")
            else:
                case.decode("bf16", 64, 41, topk[64], True)
        except AssertionError as found:
            print(f"planted mistake {mistake!r} found: {found}", flush=True)
        else:
            raise SystemExit(f"planted mistake {mistake!r} was not noticed")
    print(f"{len(names)} exported programs ran:\n" + "\n".join(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--kv", action="append", choices=FORMATS)
    args = parser.parse_args()
    lib = Library(args.kernels, args.manifest)
    assert torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)
    for gpu in (0, 1):  # the first copy lets the cards read each other's memory, as the gathers do
        torch.zeros(1 << 20, device=lib.device(gpu)).to(lib.device(1 - gpu))
    run(lib, args.kv or list(FORMATS))
    print("PASSED")


if __name__ == "__main__":
    main()
