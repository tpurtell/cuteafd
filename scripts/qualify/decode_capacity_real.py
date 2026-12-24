#!/usr/bin/env python3
"""Decode-capacity row independence of a released expert package on real checkpoint weights (#951).

A decode row must give the same bits whatever runs beside it. The engine launches the first
capacity that holds the wave (1, 16, 80, 128), so one row runs alone in m1 or among 127 others in
m128. This drives the package's ``libcuteafd_fp8moe.so`` through the engine's own ABI
(``cuteafd_fp8moe_launch``, ``native/shared/include/cuteafd_fp8_moe.h``) with one routed-expert
layer of a real checkpoint, sliced the way the engine loads a TP rank
(``Fp8ExpertTensors::read_slice_with``, ``rust/crates/cuteafd-loader-placement/src/formats/
fp8_experts.rs``), and compares BF16 bits per row:

  reference  each row alone through m1;
  runs       batches of 2..128 rows in the first capacity that fits (every bucket edge), the
             first row alone in every larger decode capacity, 16 rows in every larger one, 17
             rows in the widest, and all rows in reverse order.

Routing ``spread`` (random experts), ``same`` (every row on one expert set) and ``mixed`` (two
crowded experts beside sparse ones); route weights ``full`` (all top-k) and ``one`` (one route
carries the weight, so no other route can mask a difference). Inputs ``plain`` (block-spread BF16)
and ``outlier`` (a few hidden channels 30x larger), sent as BF16 rows or FP8 K32 wire rows as the
package states.

What makes the comparison meaningful: a float oracle on 8 rows (the slicing, the scales and the
gate/up order are what the kernel reads), which must also reject gate/up swapped and, for fused
w13 storage, rows read as halves; one flipped output bit and one route weight changed by 2^-4 must
be seen. Reversed K blocks (the same products summed in another order) are reported, not required:
for NVFP4 W4A4 real data sum exactly in FP32 and show no order. SparkInfer's synthetic
``tests/integration/test_cuteafd_decode_capacities.py`` (``cancel`` data) covers that.

Formats: FP8 128x128 (GLM, GLM Flash), MXFP4 (MiMo Pro, MiMo Flash), MXFP8 and dynamic NVFP4
(Inkling 2, fused w13), ModelOpt NVFP4 (multiplier: GLM, GLM Flash, Qwen4) and compressed-tensors
NVFP4 (divisor: MiniMax). Run on a Spark under its GPU lock, inside the Spark image that ships the
packages, for example::

  docker run --rm --gpus all --network none -v $HUB:$HUB:ro -v $OUT:$OUT IMAGE \\
    python3 -I decode_capacity_real.py --package /opt/cuteafd/lib/fp8/fp8-glm/tp4 \\
    --snapshot $HUB/models--zai-org--GLM-5.3/snapshots/REV --layer 40 --out $OUT/glm.jsonl

For V4.1 ModelOpt NVFP4 mount the source tree, use --package /opt/cuteafd/lib and
--v41-role spark, spark_tp3 or spark_tp6. --first selects the rank by its first intermediate
row. The native manifest supplies the logical width, padding and decode capacities.

Exit status 0 when every row matches and every check is seen; 4 when the qualification ran and
failed (a row differs, the oracle or one of its controls fails, a control is missed, degenerate
reference rows), each after a ``FAIL`` event in the log; 1 (or 2 for bad arguments) when it could
not run (package, checkpoint, CUDA).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

DECODE_MAX_ROWS = 128  # FP8_MOE_DECODE_ROWS, rust/crates/cuteafd-ffi/src/shared/fp8_moe.rs
RUNTIME = "/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so"
# Storage byte of info word 0 (cuteafd_fp8_moe.h).
KINDS = {1: "fp8", 2: "mxfp4", 4: "nvfp4", 5: "bf16", 6: "mxfp8", 7: "nvfp4dyn", 8: "nvfp4div"}
SUPPORTED = ("fp8", "mxfp4", "mxfp8", "nvfp4", "nvfp4dyn", "nvfp4div")
BATCHES = (2, 3, 4, 8, 15, 16, 17, 32, 63, 64, 79, 80, 81, 100, 127, 128)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ORACLE_ROWS = 8
FAILED = 4  # the qualification ran and failed; infrastructure errors exit 1


class QualificationFailed(Exception):
    """A verification failure: the package or the comparison does not hold."""


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", required=True, help="directory holding libcuteafd_fp8moe.so or libcuteafd_native.so")
    p.add_argument("--v41-role", choices=("spark", "spark_tp3", "spark_tp6"), help="native V4.1 NVFP4 Spark export")
    p.add_argument("--snapshot", required=True, help="Hugging Face snapshot directory of the checkpoint")
    p.add_argument("--layer", type=int, required=True, help="absolute id of a routed-expert layer")
    p.add_argument("--first", type=int, default=0, help="first intermediate row of the rank's slice")
    p.add_argument("--width", type=int, default=0, help="rows the rank owns (default: the package's stored slice)")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--out", required=True, help="JSON lines log (appended)")
    p.add_argument("--memory-fraction", type=float, default=0.3,
                   help="torch per-process CUDA fraction (GB10: the container cap does not cover CUDA memory)")
    args = p.parse_args(argv)
    if args.layer < 0 or args.first < 0 or args.width < 0 or args.seeds < 1:
        p.error("--layer, --first and --width must be >= 0 and --seeds >= 1")
    if not 0 < args.memory_fraction <= 1:
        p.error("--memory-fraction must be in (0, 1]")
    return args


@dataclass(frozen=True)
class Geometry:
    """What the package states about itself (info words of ``cuteafd_fp8moe_info``)."""
    kind: str
    hidden: int
    slice: int
    experts: int
    topk: int
    wire: bool
    capacities: tuple
    swiglu_limit: float = 0.0
    v41_role: str = ""

    @classmethod
    def from_words(cls, words):
        kind = KINDS.get((words[0] >> 8) & 255, "unknown")
        limit = ctypes.c_float.from_buffer_copy(ctypes.c_uint32(words[8])).value
        return cls(kind, words[1], words[2], words[3], words[4], words[7] == 7,
                   tuple(words[10 + i] for i in range(words[9])), limit)

    @property
    def fused(self):
        """Inkling 2: fused w13 storage, SiTU, route weight before FC2."""
        return self.kind in ("nvfp4dyn", "mxfp8")

    @property
    def fp4(self):
        return self.kind in ("mxfp4", "nvfp4", "nvfp4dyn", "nvfp4div")

    @property
    def group(self):
        return {"fp8": 128, "mxfp4": 32, "mxfp8": 32}.get(self.kind, 16)

    def decode_capacities(self):
        """Native V4.1 uses its manifest decode set. Generic packages cover 1..128 rows."""
        if self.v41_role:
            return self.capacities
        caps = sorted(self.capacities)
        reach = [c for c in caps if c < DECODE_MAX_ROWS] + [c for c in caps if c >= DECODE_MAX_ROWS][:1]
        return tuple(reach)

    def rows(self):
        """Rows of the widest decode wave."""
        decode = self.decode_capacities()
        if not decode:
            raise ValueError(f"package reports no decode capacity (capacities {list(self.capacities)})")
        return max(decode) if self.v41_role else min(DECODE_MAX_ROWS, max(decode))


def first_fit(capacities, rows):
    """The capacity the engine launches ``rows`` rows in: the first that holds them."""
    fit = [c for c in sorted(capacities) if c >= rows]
    if not fit:
        raise ValueError(f"no capacity holds {rows} rows (package capacities {sorted(capacities)})")
    return fit[0]


# ---------------------------------------------------------------- checkpoint reading (engine slicing)

class Checkpoint:
    def __init__(self, snapshot):
        from safetensors import safe_open
        self.root, self.open = Path(snapshot), safe_open
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}

    def has(self, name):
        return name in self.map

    def handle(self, name):
        shard = self.map[name]
        if shard not in self.handles:
            self.handles[shard] = self.open(str(self.root / shard), framework="pt", device="cpu")
        return self.handles[shard]

    def slice(self, name):
        return self.handle(name).get_slice(name)

    def tensor(self, name):
        return self.handle(name).get_tensor(name)  # also 0-dim scalars (ModelOpt weight_scale_2, input_scale)


def u8(t):
    return t.contiguous().view(torch.uint8)


def u32_pitch(cols, group):
    """Scale bytes per row rounded up to whole 32-bit words (MXFP4/MXFP8, fp8_experts.rs mxfp4_scale_cols)."""
    return -(-(cols // group) // 4) * 4


def expert_names(ckpt, layer):
    """(per-expert name function, fused prefix) of one layer, from the checkpoint's naming."""
    for prefix in ("model.", "model.language_model.", "model.llm.", ""):
        stem = f"{prefix}layers.{layer}."
        if ckpt.has(f"{stem}mlp.experts.w13_weight"):
            return None, f"{stem}mlp.experts."
        if ckpt.has(f"{stem}mlp.experts.0.gate_proj.weight"):
            return (lambda e, p, leaf: f"{stem}mlp.experts.{e}.{p}_proj.{leaf}"), None
        if ckpt.has(f"{stem}block_sparse_moe.experts.0.w1.weight_packed"):
            stems = {"gate": "w1", "up": "w3", "down": "w2"}
            leaves = {"weight": "weight_packed", "weight_scale": "weight_scale", "weight_scale_2": "weight_global_scale",
                      "input_scale": "input_global_scale"}
            return (lambda e, p, leaf: f"{stem}block_sparse_moe.experts.{e}.{stems[p]}.{leaves[leaf]}"), None
    raise SystemExit(f"layer {layer} has no routed experts under a known name")


def load_layer(ckpt, layer, g, first=0, width=0):
    """[w1, s1, w3, s3, w2, s2] as the engine uploads rows ``first .. first + width`` of one rank.

    Stored widths come from the package (``g.slice``); rows past ``width`` stay zero, like the
    engine's padding. Scale regions follow the package ABI: FP32 128x128 grids (FP8), UE8M0 rows on
    u32 words (MXFP4, MXFP8), E4M3 grids then FP32 alpha and input scale per expert (NVFP4), E4M3
    grids then FP32 amax per expert and one denominator (dynamic NVFP4).
    """
    width = width or g.slice
    lo, hi, E, H, I = first, first + width, g.experts, g.hidden, g.slice
    # The engine slices at whole scale blocks; elsewhere weights would pair with the wrong scale
    # block, and the oracle (reading the same slice) would agree with it.
    align = 128 if g.kind == "fp8" else g.group
    if lo % align or width % align:
        raise ValueError(f"--first and --width must be multiples of {align} for {g.kind} (got first={lo}, width={width})")
    if not 0 < width <= I or hi > lo + I:
        raise ValueError(f"rank rows {lo}..{hi} do not fit the stored slice {I}")
    if g.v41_role:
        projections = {"gate": "w1", "up": "w3", "down": "w2"}
        def name(e, p, leaf):
            return f"layers.{layer}.ffn.experts.{e}.{projections[p]}.{leaf}"
        # Reject a different checkpoint geometry even when the requested slice fits.
        full = width * {"spark": 4, "spark_tp3": 3, "spark_tp6": 6}[g.v41_role]
        for e in range(E):
            for p in projections:
                rows, cols = (H, full) if p == "down" else (full, H)
                for leaf, divisor in (("weight", 2), ("weight_scale", 16)):
                    key = name(e, p, leaf)
                    if tuple(ckpt.slice(key).get_shape()) != (rows, cols // divisor):
                        raise ValueError(f"unexpected V4.1 tensor extent for {key}")
                for leaf in ("weight_scale_2", "input_scale"):
                    key = name(e, p, leaf)
                    scalar = ckpt.slice(key)
                    if scalar.get_dtype() != "F32" or math.prod(scalar.get_shape()) != 1:
                        raise ValueError(f"expected one FP32 value for {key}")
        fused = None
    else:
        name, fused = expert_names(ckpt, layer)
    if g.fused != (fused is not None):
        raise ValueError(f"package {g.kind} and checkpoint storage (fused={fused is not None}) disagree")
    pack = 2 if g.fp4 else 1
    if g.fused:
        # w13 rows interleave gate (even) and up (odd), fp8_experts.rs fused_native_projection reader.
        w13 = u8(ckpt.slice(fused + "w13_weight")[:, 2 * lo:2 * hi, :])
        s13 = u8(ckpt.slice(fused + "w13_weight_scale")[:, 2 * lo:2 * hi, :])
        w2 = u8(ckpt.tensor(fused + "w2_weight")[:, :, lo // pack:hi // pack])
        s2 = u8(ckpt.tensor(fused + "w2_weight_scale")[:, :, lo // g.group:hi // g.group])
        tails = {}
        if g.kind == "nvfp4dyn":  # dynamic_globals: per-expert amax, then one denominator
            for stem in ("w13", "w2"):
                amax = ckpt.tensor(fused + f"{stem}_weight_amax").float().reshape(E)
                denominator = ckpt.tensor(fused + f"{stem}_weight_outer_scale_denominator").float().reshape(1)
                tails[stem] = torch.cat([u8(amax), u8(denominator)])
        up_cols = H // g.group if g.kind == "nvfp4dyn" else u32_pitch(H, g.group)
        down_cols = I // g.group if g.kind == "nvfp4dyn" else u32_pitch(I, g.group)
        out = []
        for part in (0, 1):
            w = torch.zeros((E, I, H // pack), dtype=torch.uint8)
            s = torch.zeros((E, I, up_cols), dtype=torch.uint8)
            w[:, :width], s[:, :width, :H // g.group] = w13[:, part::2], s13[:, part::2]
            out += [w, torch.cat([s.flatten(), tails["w13"]]) if tails else s]
        wd = torch.zeros((E, H, I // pack), dtype=torch.uint8)
        sd = torch.zeros((E, H, down_cols), dtype=torch.uint8)
        wd[:, :, :width // pack], sd[:, :, :width // g.group] = w2, s2
        return out + [wd, torch.cat([sd.flatten(), tails["w2"]]) if tails else sd]
    if g.kind == "fp8":
        # read_slice_with: gate/up rows and their scale rows; down columns and scale columns.
        out = []
        for p in ("gate", "up"):
            w = torch.zeros((E, I, H), dtype=torch.uint8)
            s = torch.zeros((E, I // 128, H // 128), dtype=torch.float32)
            for e in range(E):
                w[e, :width] = u8(ckpt.slice(name(e, p, "weight"))[lo:hi])
                s[e, :width // 128] = ckpt.slice(name(e, p, "weight_scale_inv"))[lo // 128:hi // 128].float()
            out += [w, s]
        wd = torch.zeros((E, H, I), dtype=torch.uint8)
        sd = torch.zeros((E, H // 128, I // 128), dtype=torch.float32)
        for e in range(E):
            wd[e, :, :width] = u8(ckpt.tensor(name(e, "down", "weight"))[:, lo:hi])
            sd[e, :, :width // 128] = ckpt.tensor(name(e, "down", "weight_scale_inv"))[:, lo // 128:hi // 128].float()
        return out + [wd, sd]
    # Packed E2M1 per expert: MXFP4 (UE8M0 per 32, rows on u32 words) or NVFP4 (E4M3 per 16, linear,
    # then the experts' FP32 weight_scale_2 and input_scale), read_mxfp4_slice.
    nvfp4 = g.kind in ("nvfp4", "nvfp4div")
    pitch = (lambda cols: cols // 16) if nvfp4 else (lambda cols: u32_pitch(cols, 32))
    out = []
    for p in ("gate", "up", "down"):
        rows, cols = (H, I) if p == "down" else (I, H)
        w = torch.zeros((E, rows, cols // 2), dtype=torch.uint8)
        s = torch.zeros((E, rows, pitch(cols)), dtype=torch.uint8)
        alpha, inputs = torch.zeros(E), torch.zeros(E)
        for e in range(E):
            if p == "down":
                w[e, :, :width // 2] = u8(ckpt.tensor(name(e, p, "weight"))[:, lo // 2:hi // 2])
                s[e, :, :width // g.group] = u8(ckpt.tensor(name(e, p, "weight_scale"))[:, lo // g.group:hi // g.group])
            else:
                w[e, :width] = u8(ckpt.slice(name(e, p, "weight"))[lo:hi])
                s[e, :width, :H // g.group] = u8(ckpt.slice(name(e, p, "weight_scale"))[lo:hi])
            if nvfp4:
                alpha[e] = ckpt.tensor(name(e, p, "weight_scale_2")).float().reshape(())
                inputs[e] = ckpt.tensor(name(e, p, "input_scale")).float().reshape(())
        out += [w, torch.cat([s.flatten(), u8(alpha), u8(inputs)]) if nvfp4 else s]
    return out


# ---------------------------------------------------------------- float oracle (layout sanity)

def fp4_values(packed):
    table = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=packed.device)
    p = packed.long()
    return table[torch.stack([p & 15, p >> 4], -1).flatten(-2)]


def dequant(W, slot, e, g):
    """F32 [rows, cols] of projection ``slot`` (0 gate, 1 up, 2 down) of expert ``e`` as stored."""
    w, s = W[2 * slot], W[2 * slot + 1]
    rows, cols = (g.hidden, g.slice) if slot == 2 else (g.slice, g.hidden)
    if g.kind == "fp8":
        grid = s[e].float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :cols]
        return w[e].view(torch.float8_e4m3fn).float() * grid
    if g.kind in ("mxfp4", "mxfp8"):
        scale = torch.exp2(s[e][:, :cols // 32].float() - 127).repeat_interleave(32, 1)
        values = fp4_values(w[e]) if g.kind == "mxfp4" else w[e].view(torch.float8_e4m3fn).float()
        return values * scale
    grid_bytes = g.experts * rows * (cols // 16)
    flat = s.flatten()
    grid = flat[:grid_bytes].view(g.experts, rows, cols // 16)[e].view(torch.float8_e4m3fn).float()
    first = flat[grid_bytes:grid_bytes + 4 * g.experts].view(torch.float32)[e]
    second = flat[grid_bytes + 4 * g.experts:].view(torch.float32)
    factor = {"nvfp4": first, "nvfp4div": 1 / first, "nvfp4dyn": first / second[0]}[g.kind]
    return fp4_values(w[e]) * grid.repeat_interleave(16, 1) * factor


def wire_values(x, g):
    if not g.wire:
        return x.float()
    payload = x[:, :g.hidden].contiguous().view(torch.float8_e4m3fn).float().view(-1, g.hidden // 32, 32)
    exp = x[:, g.hidden:g.hidden + g.hidden // 32].float() - 127
    return (payload * torch.exp2(exp)[..., None]).view(-1, g.hidden)


def e2m1_nearest(v):
    """Nearest E2M1 value, ties to the even code (cvt.rn.satfinite.e2m1x2), saturating at 6."""
    table = torch.tensor(E2M1, device=v.device)
    distance = (v.abs().clamp(max=6)[..., None] - table).abs()
    best = distance.min(-1, keepdim=True).values
    near = distance <= best
    even = torch.tensor([True, False] * 4, device=v.device)
    pick = (near & (near.sum(-1, keepdim=True) == 1)) | (near & even)
    return torch.sign(v) * table[pick.float().argmax(-1)]


def static_input_scale(W, slot, e, g):
    """The activation global scale of projection ``slot`` of expert ``e``: 1 / input_scale (multiplier
    convention) or the stored input_global_scale (divisor convention)."""
    value = float(W[2 * slot + 1][-4 * g.experts:].view(torch.float32)[e])
    return 1 / value if g.kind == "nvfp4" else value


def nvfp4_activation(v, global_scale):
    """W4A4 activation as the static recipe quantizes it: E4M3 scale per 16, E2M1 values."""
    blocks = v.reshape(-1, 16) * global_scale
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = e2m1_nearest(torch.where(scale > 0, blocks / scale, torch.zeros_like(blocks)))
    return (q * scale / global_scale).reshape(v.shape)


def oracle(x, ids, gamma, W, g):
    """F32 experts with the kernel's BF16 rounding points. Static NVFP4 quantizes the activations with
    the checkpoint's calibrated scales as the kernel does; the other formats keep them unquantized."""
    static = g.kind in ("nvfp4", "nvfp4div")
    xf, out = wire_values(x, g), torch.zeros((x.shape[0], g.hidden), device=x.device)
    for r in range(x.shape[0]):
        for k in range(g.topk):
            e = int(ids[r, k])
            xe = nvfp4_activation(xf[r], static_input_scale(W, 0, e, g)) if static else xf[r]
            gate = (xe @ dequant(W, 0, e, g).T).bfloat16().float()
            up = (xe @ dequant(W, 1, e, g).T).bfloat16().float()
            if g.fused:  # SiTU 4 / 25, route weight before FC2 (SparkInfer b12x/_lib/activation.py situ_vendor)
                act = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25) * gamma[r, k]
                out[r] += (act.bfloat16().float() @ dequant(W, 2, e, g).T).bfloat16().float()
                continue
            if g.swiglu_limit:
                gate, up = gate.clamp(max=g.swiglu_limit), up.clamp(-g.swiglu_limit, g.swiglu_limit)
            act = (torch.nn.functional.silu(gate).bfloat16().float() * up).bfloat16().float()
            if static:
                act = nvfp4_activation(act, static_input_scale(W, 2, e, g))
            out[r] += gamma[r, k] * (act @ dequant(W, 2, e, g).T).bfloat16().float()
    return out


def oracle_floor(g):
    """Cosine the kernel must reach against the oracle (W4A4 dynamic and W8A8 keep activations unquantized there)."""
    return {"nvfp4dyn": 0.97, "mxfp8": 0.995}.get(g.kind, 0.999)


def wrong_readings(W, g):
    """Readings the oracle must reject: gate/up swapped and, for fused w13, rows read as halves."""
    wrong = {"gate/up swapped": [W[2], W[3], W[0], W[1], W[4], W[5]]}
    if g.fused:
        E, I = g.experts, g.slice
        cols = g.hidden // 16 if g.kind == "nvfp4dyn" else W[1].shape[-1]
        grid = E * I * cols
        s0, s2 = W[1].flatten()[:grid].view(E, I, cols), W[3].flatten()[:grid].view(E, I, cols)
        halves = []
        for rows in (slice(0, I // 2), slice(I // 2, I)):
            w = torch.stack([W[0][:, rows], W[2][:, rows]], 2).reshape(W[0].shape)
            s = torch.stack([s0[:, rows], s2[:, rows]], 2).reshape(E, I, cols)
            halves += [w.contiguous(), torch.cat([s.flatten(), W[1].flatten()[grid:]]).reshape(W[1].shape).contiguous()]
        wrong["w13 as halves"] = halves + [W[4], W[5]]
    return wrong


# ---------------------------------------------------------------- comparison

def bits(t):
    return t.contiguous().view(torch.int16).int()


def ordered(t):
    b = bits(t)
    return torch.where(b < 0, -(b & 0x7fff), b)


def compare(got, ref):
    """BF16 bit comparison per element: counts, the first differing rows and the largest ulp distance."""
    if got.shape != ref.shape or got.dtype != torch.bfloat16 or ref.dtype != torch.bfloat16:
        raise ValueError(f"compare needs equal BF16 shapes, got {got.dtype}{tuple(got.shape)} {ref.dtype}{tuple(ref.shape)}")
    d = bits(got) != bits(ref)
    n = int(d.sum())
    r = dict(elements=d.numel(), differ=n)
    if n:
        rows = d.any(1).nonzero().flatten().tolist()
        r.update(rows=rows[:40], rows_differ=len(rows), max_ulp=int((ordered(got) - ordered(ref)).abs().max()))
    return r


def runs(g):
    """(label, rows, capacity or None for first fit, reversed) of every batch compared with m1."""
    decode, rows = g.decode_capacities(), g.rows()
    batches = set(BATCHES)
    if g.v41_role:
        batches.update(c + delta for c in decode for delta in (-1, 0, 1))
    out = [(f"n={n}", n, None, False) for n in sorted(batches) if 2 <= n <= rows]
    out += [(f"first row alone in m{c}", 1, c, False) for c in decode if c > 1]
    out += [(f"n=16 in m{c}", 16, c, False) for c in decode if c > 16 and rows >= 16]
    out += [(f"n=17 in m{c}", 17, c, False) for c in decode if c == max(decode) and c > 17 and rows >= 17]
    out += [(f"n={rows} reversed rows", rows, None, True)]
    return out


def reverse_k(x, W, g):
    """Same products, the K blocks of 128 of gate/up in reverse order: the exact sums are unchanged."""
    nb, E, I = g.hidden // 128, g.experts, g.slice
    if g.wire:
        v, s = x[:, :g.hidden], x[:, g.hidden:]
        x = torch.cat([v.reshape(-1, nb, 128).flip(1).flatten(1), s.reshape(-1, nb, 4).flip(1).flatten(1)], 1)
    else:
        x = x.reshape(-1, nb, 128).flip(1).flatten(1)
    W = list(W)
    for i in (0, 2):
        W[i] = W[i].reshape(E * I, nb, -1).flip(1).reshape(W[i].shape).contiguous()
    for i in (1, 3):
        if g.kind == "fp8":
            W[i] = W[i].flip(2).contiguous()
            continue
        per = 128 // g.group
        n = E * I * nb * per
        s = W[i].flatten()
        W[i] = torch.cat([s[:n].reshape(-1, nb, per).flip(1).flatten(), s[n:]]).reshape(W[i].shape).contiguous()
    return x.contiguous(), W


# ---------------------------------------------------------------- inputs, routes

def generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def calibrated_amax(W, g):
    """Static W4A4 NVFP4 quantizes activations with the checkpoint's calibrated input scale, so rows
    beyond its range saturate (input_scale * 448 * 6; the divisor convention stores the reciprocal).
    Inputs are sized to half of the smallest range of the gate projections; None for other formats."""
    if g.kind not in ("nvfp4", "nvfp4div"):
        return None
    scales = W[1][-4 * g.experts:].view(torch.float32)
    largest = 2688.0 * (scales if g.kind == "nvfp4" else 1 / scales)
    return 0.5 * float(largest.min())


def inputs(rows, seed, data, g, device, amax=None):
    gen = generator(seed, device)

    def spread(shape, sigma):
        return torch.exp(torch.randn(shape, device=device, generator=gen) * sigma)

    H = g.hidden
    x = (torch.randn((rows, H // 16, 16), device=device, generator=gen) * spread((rows, H // 16, 1), 0.8)
         * spread((rows, 1, 1), 0.4)).view(rows, H)
    if data == "outlier":
        x[:, torch.randperm(H, device=device, generator=gen)[:max(4, H // 512)]] *= 30
    if amax is not None:
        x = x * (amax / x.abs().amax(1, keepdim=True))
    x = x.bfloat16()
    if not g.wire:
        return x
    b = x.float().view(rows, H // 32, 32)
    p = torch.ceil(torch.log2(b.abs().amax(-1).clamp_min(1e-4) / 448)).clamp(-127, 127)
    q = (b / torch.exp2(p)[..., None]).to(torch.float8_e4m3fn)
    return torch.cat([q.view(rows, H).view(torch.uint8), (p + 127).to(torch.uint8)], 1).contiguous()


def routing(rows, seed, mode, g, device):
    gen = generator(seed + 77, device)
    score = torch.rand((rows, g.experts), device=device, generator=gen)
    if mode == "same":
        score = score[:1].expand(rows, g.experts).clone()
    if mode == "mixed":
        score[:, :2] += 2
    ids = score.topk(g.topk, -1).indices.int().contiguous()
    if mode == "mixed":
        ids = ids.gather(1, torch.rand((rows, g.topk), device=device, generator=gen).argsort(1)).contiguous()
    gamma = torch.rand((rows, g.topk), device=device, generator=gen) + 1e-3
    return ids, (gamma / gamma.sum(1, keepdim=True)).contiguous()


def one_route(gamma, seed, g):
    """Only one route per row carries weight (its real weight when it enters before FC2)."""
    rows = torch.arange(gamma.shape[0], device=gamma.device)
    slot = (rows + seed) % g.topk
    one = torch.zeros_like(gamma)
    one[rows, slot] = gamma[rows, slot] if g.fused else 1.0
    return one


# ---------------------------------------------------------------- package

class Package:
    """The released package's decode programs, launched through the engine ABI."""

    POISON = (0xFF, 0x00, 0x5A)  # programs may not read scratch they did not write

    def __init__(self, directory, runtime=RUNTIME):
        ctypes.CDLL(runtime, mode=ctypes.RTLD_GLOBAL)
        self.lib = ctypes.CDLL(str(Path(directory) / "libcuteafd_fp8moe.so"))
        words = (ctypes.c_uint32 * 20)()
        if self.lib.cuteafd_fp8moe_info(words, 20) != 0:
            raise RuntimeError("package info query failed")
        self.g = Geometry.from_words(list(words))
        self.ctx = ctypes.c_void_p()
        if self.lib.cuteafd_fp8moe_create(ctypes.byref(self.ctx)) != 0:
            raise RuntimeError("package create failed")
        self.scratch, self.launches = {}, 0

    def _scratch(self, capacity):
        if capacity not in self.scratch:
            n = ctypes.c_uint64()
            if self.lib.cuteafd_fp8moe_scratch_bytes(capacity, ctypes.byref(n)) != 0:
                raise RuntimeError(f"scratch query m{capacity}")
            self.scratch[capacity] = torch.empty(n.value, dtype=torch.uint8, device="cuda")
        return self.scratch[capacity]

    def launch(self, x, ids, gamma, W, capacity=None):
        rows, H = x.shape[0], self.g.hidden
        capacity = capacity or first_fit(self.g.capacities, rows)
        x, ids, gamma = x.contiguous(), ids.contiguous(), gamma.contiguous()
        out = torch.full((rows + 2, H), 11, dtype=torch.bfloat16, device="cuda")
        scratch = self._scratch(capacity).fill_(self.POISON[self.launches % 3])
        self.launches += 1
        ptr = (ctypes.c_void_p * 11)(*[t.data_ptr() for t in (x, ids, gamma, *W, out[1:], scratch)])
        r = self.lib.cuteafd_fp8moe_launch(self.ctx, capacity, ptr, rows,
                                           ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if r != 0:
            raise RuntimeError(f"launch {rows} rows in m{capacity}: {r}")
        torch.cuda.synchronize()
        if not bool((out[[0, -1]] == 11).all()):
            raise RuntimeError("the program wrote outside its output rows")
        return out[1:-1]

    def close(self):
        self.lib.cuteafd_fp8moe_destroy(self.ctx)


# ---------------------------------------------------------------- run

def qualify(args, package=None, weights=None, device="cuda"):
    """Run the qualification; returns 0, or FAILED after a FAIL event. ``package`` and ``weights``
    stand in for the released library and the checkpoint layer (CPU tests)."""
    with open(args.out, "a") as log:
        def say(**kw):
            line = json.dumps(dict(package=args.package, layer=args.layer, **kw))
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        try:
            return _qualify(args, package, weights, device, say)
        except QualificationFailed as failure:
            say(event="FAIL", reason=str(failure))
            print("FAILED", args.package, "layer", args.layer, failure, flush=True)
            return FAILED


def _qualify(args, pk, weights, dev, say):
    if pk is None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        torch.zeros(1, device=dev)
        if args.v41_role:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from decode_capacity_v41 import NativePackage
            sys.path.pop(0)
            pk = NativePackage(args, Geometry)
        else:
            pk = Package(args.package)
    g = pk.g
    if g.kind not in SUPPORTED:
        raise SystemExit(f"{g.kind} packages are not covered by this qualification")
    t0 = time.time()
    if weights is None:
        weights = load_layer(Checkpoint(args.snapshot), args.layer, g, args.first, args.width)
    W = [t.to(dev).contiguous() for t in weights]
    if dev == "cuda":
        torch.cuda.synchronize()
    say(event="start", kind=g.kind, **({"v41_role": g.v41_role} if g.v41_role else {}), hidden=g.hidden, slice=g.slice, rank_rows=[args.first, args.first + (args.width or g.slice)],
        experts=g.experts, topk=g.topk, wire=g.wire, input_amax=calibrated_amax(W, g), capacities=list(g.capacities),
        decode_capacities=list(g.decode_capacities()), seeds=args.seeds, snapshot=args.snapshot,
        weight_gb=round(sum(w.numel() * w.element_size() for w in W) / 1e9, 2), load_s=round(time.time() - t0, 1))

    amax = calibrated_amax(W, g)
    x = inputs(ORACLE_ROWS, 999, "plain", g, dev, amax)
    ids, gamma = routing(ORACLE_ROWS, 999, "spread", g, dev)
    want, floor = oracle(x, ids, gamma, W, g), oracle_floor(g)

    def cosine(a):
        a = a.float()
        return float((a * want).sum() / (a.norm() * want.norm()))

    # A zero or non-finite output makes the cosine NaN, for which both c >= floor and c < floor are
    # false: every check passes only on a finite score, so NaN fails it instead of slipping through.
    got = pk.launch(x, ids, gamma, W)
    c = cosine(got)
    ok = math.isfinite(c) and c >= floor
    say(event="oracle", rows=ORACLE_ROWS, cosine=c, relative_l2=float((got.float() - want).norm() / want.norm()),
        floor=floor, ok=ok)
    if not ok:
        raise QualificationFailed(f"oracle cosine {c} not finite or below {floor}: the kernel does not compute the "
                                  "checkpoint's experts (slicing, scales or gate/up order)")
    for label, wrong in wrong_readings(W, g).items():
        c = cosine(pk.launch(x, ids, gamma, wrong))
        ok = math.isfinite(c) and c < floor
        say(event="oracle control", reading=label, cosine=c, ok=ok)
        if not ok:
            raise QualificationFailed(f"the oracle does not notice {label} (cosine {c}, finite and below {floor} required)")

    R, plan = g.rows(), runs(g)
    total, controls_ok = [0, 0], True
    for data in ("plain", "outlier"):
        bad = checked = done = 0
        t1 = time.time()
        for seed in range(args.seeds):
            x = inputs(R, 1000 + seed, data, g, dev, amax)
            for mode in ("spread", "same", "mixed"):
                ids, gamma = routing(R, 2000 + seed, mode, g, dev)
                for weight in ("full", "one"):
                    gw = gamma if weight == "full" else one_route(gamma, seed, g)
                    ref = torch.cat([pk.launch(x[i:i + 1], ids[i:i + 1], gw[i:i + 1], W, 1) for i in range(R)])
                    if not bool(ref.isfinite().all()) or float((ref == 0).float().mean()) >= 0.7:
                        raise QualificationFailed(f"degenerate reference rows ({data}, seed {seed}, {mode}, {weight})")
                    for label, n, cap, rev in plan:
                        sel = torch.arange(n, device=dev)
                        sel = sel.flip(0) if rev else sel
                        r = compare(pk.launch(x[sel], ids[sel], gw[sel], W, cap), ref[sel])
                        checked, bad, done = checked + r["elements"], bad + r["differ"], done + 1
                        if r["differ"]:
                            say(event="DIFF", data=data, seed=seed, mode=mode, weight=weight, run=label,
                                capacity=cap or first_fit(g.capacities, n), **r)
        say(event="result", data=data, differ=bad, elements=checked, batches=done, seconds=round(time.time() - t1, 1))
        total = [total[0] + bad, total[1] + checked]

        x = inputs(R, 1000, data, g, dev, amax)
        ids, gamma = routing(R, 2000, "spread", g, dev)
        for n in sorted({min(16, R), min(80, R), R}):
            got = pk.launch(x[:n], ids[:n], gamma[:n], W)
            flip = got.clone()
            flip.view(torch.int16)[n - 1, 5] ^= 1
            c1 = compare(flip, got)
            ok1 = c1["differ"] == 1 and c1["rows"] == [n - 1]
            gg = gamma[:n].clone()
            gg[n // 2, min(3, g.topk - 1)] *= 1 + 2.0 ** -4
            c2 = compare(pk.launch(x[:n], ids[:n], gg, W), got)
            ok2 = c2["differ"] > 0 and c2["rows"] == [n // 2]
            controls_ok &= ok1 and ok2
            say(event="controls", data=data, n=n, one_bit=ok1, route_weight=ok2, route_weight_rows=c2.get("rows"))
        xr, WR = reverse_k(x, W, g)
        for n in sorted({1, min(16, R), R}):
            c3 = compare(pk.launch(xr[:n], ids[:n], gamma[:n], WR), pk.launch(x[:n], ids[:n], gamma[:n], W))
            say(event="info K order reversed", data=data, n=n, **{k: v for k, v in c3.items() if k != "rows"})
        del WR
    pk.close()
    say(event="summary", differ=total[0], elements=total[1], controls_ok=bool(controls_ok), seconds=round(time.time() - t0, 1))
    print("SUMMARY", args.package, "layer", args.layer, "differ", total[0], "of", total[1],
          "controls", "ok" if controls_ok else "FAILED", flush=True)
    if total[0] or not controls_ok:
        raise QualificationFailed(f"{total[0]} of {total[1]} values differ from m1" if total[0]
                                  else "a control was not seen: the comparison cannot tell a difference")
    return 0


def main(argv=None):
    return qualify(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
