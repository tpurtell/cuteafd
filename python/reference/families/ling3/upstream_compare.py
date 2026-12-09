#!/usr/bin/env python3
"""L1b (#514): compare the Ling-3.2-flash reference against tensors captured from the pinned vLLM image.

Our side only: reads the capture directory written by ``python/tools/upstream_capture`` and the
checkpoint; no upstream code is imported.

Three kinds of evidence, all teacher-forced from upstream's own tensors:

* operator replays: one reference operator applied to the *upstream inputs of that operator*, once per
  candidate value of a ``sources.Numerics`` switch, against the upstream output of the same operator
  (upstream's FP8 activation quantization never enters, so rounding points can be read bit-exactly);
* block replays: the reference attention / MLP / whole layer on the upstream layer input;
* a free-running reference chain over all layers from upstream's embeddings, ending in logits KL/top-1.

The pinned backend does not evaluate the checkpoint's FP8 linears as stored: on its DeepGEMM path it
re-quantizes every FP8 weight to power-of-two 128x128 block scales at load and quantizes each linear's
input to FP8 with per-token power-of-two scales over 128 columns. ``UpstreamFp8`` reproduces exactly that
arithmetic (bit-level on single linears) so block and chain replays can also run as the ``upstream_fp8``
arm: the reference with only its FP8 linears evaluated the upstream way. That arm is a measurement tool,
never a reference default.

    upstream_compare.py --capture DIR --snapshot DIR --out DIR [--layers 0-71] [--numerics KEY=VALUE]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT / "python/reference", ROOT / "third_party/sparkinfer", ROOT / "python/tools/upstream_capture"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import compare
from compare import Tolerance
from families.ling3 import model, sources, vision

IMAGE_PAD = 157157
BF16_NOISE = "one BF16 rounding of an F32 result (relative spacing 2^-8..2^-7)"
FP8_PATH = "upstream re-quantizes FP8 weights to power-of-two scales and quantizes activations to FP8"
FP8_CHAIN = ("upstream FP8 linears reproduced; a BF16-level difference entering a later FP8 input quantization "
             "(3 mantissa bits) flips roundings, so multi-stage blocks agree to about 1-2%, single linears bit for bit")
TOLERANCES = {
    # operator replays on upstream operator inputs
    "kda.conv": Tolerance("SiLU(conv) computed in F32 and stored once in BF16", rel_l2_max=5e-4, exact_min=0.999),
    "kda.g": Tolerance("F32 gate, single-precision libm differences only", rel_l2_max=1e-5),
    "kda.beta": Tolerance("F32 sigmoid, single-precision libm differences only", rel_l2_max=1e-5),
    "kda.l2norm": Tolerance("F32 L2 norm stored once in BF16", rel_l2_max=1e-4, exact_min=0.99),
    "kda.kernel_o": Tolerance("upstream chunk kernel keeps BF16 intermediates (fla Triton)", rel_l2_max=1e-2),
    "kda.kernel_state": Tolerance("upstream chunk kernel keeps BF16 intermediates (fla Triton)", rel_l2_max=1e-2),
    "kda.gated": Tolerance("FusedRMSNormGated in F32, stored in BF16", rel_l2_max=5e-3),
    "mla.q_latent": Tolerance(BF16_NOISE, rel_l2_max=5e-3),
    "mla.kv_latent": Tolerance(BF16_NOISE, rel_l2_max=5e-3),
    "mla.rope_q": Tolerance("BF16 cos/sin table and BF16 products in upstream's rotation", rel_l2_max=1e-2),
    "mla.rope_k": Tolerance("BF16 cos/sin table and BF16 products in upstream's rotation", rel_l2_max=1e-2),
    "mla.rope_products": Tolerance("rotation reproduced with upstream's BF16 product rounding", rel_l2_max=5e-3, exact_min=0.99),
    "mla.attn": Tolerance("BF16 softmax attention kernel upstream", rel_l2_max=2e-2),
    "mla.gated": Tolerance("BF16 product of the attention output and the BF16 gate", rel_l2_max=5e-3),
    "mla.gate_input": Tolerance("identity", exact_min=1.0),
    "moe.router_logits": Tolerance("BF16 router weight evaluated in F32 on both sides", rel_l2_max=1e-4),
    "moe.route_set": Tolerance("same expert set per token; F32 near-ties may fall either way", exact_min=0.97),
    "moe.route_weights": Tolerance("F32 normalized sigmoid scores", rel_l2_max=1e-5),
    "mlp.act": Tolerance("SwiGLU with the kernel's own rounding (BF16 arithmetic, or F32 rounded once in limited "
                         "layers)", rel_l2_max=1e-4, exact_min=0.999),
    "norm.attn_x": Tolerance("RMSNorm in F32 on the residual sum, stored in BF16", rel_l2_max=5e-3),
    "norm.mlp_x": Tolerance("RMSNorm in F32 on the residual sum, stored in BF16", rel_l2_max=5e-3),
    "positions": Tolerance("integer positions", exact_min=1.0),
    "block.mtp": Tolerance(FP8_PATH + "; whole MTP layer", rel_l2_max=1.5e-1),
    "emulated.mtp": Tolerance(FP8_CHAIN, rel_l2_max=4e-2),
    "mtp.mixed": Tolerance("two RMSNorms in F32 stored in BF16", rel_l2_max=5e-3),
    "mtp.main_hidden": Tolerance("identity", exact_min=1.0),
    "linear.fp8": Tolerance("one FP8 linear; the reference arm differs by upstream's weight re-quantization and "
                            "FP8 activations, the upstream_fp8 arm by one BF16 rounding", rel_l2_max=4e-2),
    # block replays. reference arm: checkpoint FP8 weights and F32 activations against upstream's lossy FP8
    # path (about 2.5% per linear); upstream_fp8 arm: same linears as upstream, BF16 intermediates remain.
    "block.attn": Tolerance(FP8_PATH, rel_l2_max=8e-2),
    "block.mlp": Tolerance(FP8_PATH, rel_l2_max=1e-1),
    "block.layer": Tolerance(FP8_PATH, rel_l2_max=4e-2),
    "block.shared": Tolerance(FP8_PATH, rel_l2_max=1e-1),
    "emulated.attn": Tolerance(FP8_CHAIN, rel_l2_max=4e-2),
    "emulated.mlp": Tolerance(FP8_CHAIN, rel_l2_max=4e-2),
    "emulated.layer": Tolerance(FP8_CHAIN, rel_l2_max=2e-2),
    "emulated.shared": Tolerance(FP8_CHAIN, rel_l2_max=4e-2),
    "emulated.shared_exact": Tolerance("shared expert with every upstream rounding point reproduced", rel_l2_max=5e-3,
                                       exact_min=0.99),
    # control (a): sublayers with the backend's full precision flow on upstream's own sublayer inputs
    "exact.attn_pre": Tolerance("operands handed to the attention kernel; BF16 storage upstream", rel_l2_max=5e-3),
    "exact.attn_post": Tolerance("gate, norm and output projection on upstream's kernel output", rel_l2_max=5e-3),
    "exact.attn_kernel": Tolerance("our F32 kernel on upstream's kernel operands, then the output path: the kernel's "
                                   "internal rounding after one FP8 input quantization", rel_l2_max=2e-2),
    "exact.attn": Tolerance("whole attention; upstream's KDA / softmax kernels round inside, ours are F32, and "
                            "that difference passes one FP8 input quantization", rel_l2_max=2e-2),
    "exact.mlp": Tolerance("whole MLP; BF16 accumulation of routed experts upstream", rel_l2_max=5e-3),
    "exact.layer": Tolerance("whole layer; dominated by exact.attn", rel_l2_max=2e-2),
    "final.hidden": Tolerance("model.norm in F32, stored in BF16", rel_l2_max=5e-3),
    "final.logits": Tolerance("BF16 head on both sides", rel_l2_max=5e-3),
    "vision.tower": Tolerance("free-running: 27 BF16 blocks upstream against the F32 reference (drift adds up)",
                              rel_l2_max=1.5e-1),
    "vision.block_chain": Tolerance("free-running: BF16 blocks upstream against the F32 reference (drift adds up)",
                                    rel_l2_max=1.5e-1),
    "vision.patch": Tolerance("BF16 patch embedding upstream against the F32 reference", rel_l2_max=5e-3),
    "vision.block": Tolerance("one block on upstream's previous block output; BF16 intermediates upstream",
                              rel_l2_max=1e-2),
    "vision.merger": Tolerance("LayerNorm on upstream's last block output, stored in BF16", rel_l2_max=5e-3),
    "vision.projector": Tolerance("BF16 projector upstream against the F32 reference", rel_l2_max=2e-2),
    "chain.hidden": Tolerance("free-running over all layers; the reference arm accumulates upstream's FP8 path error",
                              rel_l2_max=0.5),
}
KL_LIMITS = {"head": 1e-4, "last_layer": 5e-3, "chain:upstream_fp8": 2e-2, "chain:reference": 0.2}


def fp8_activations(x):
    """Upstream's dynamic input quantization: per token and 128 columns, FP8 E4M3 at a power-of-two scale
    2^ceil(log2(max(amax, 1e-10) / 448)) (vLLM per_token_group_quant_fp8 with UE8M0 scales)."""
    import torch
    import torch.nn.functional as F
    rows, columns = x.shape
    groups = F.pad(x.float(), (0, -columns % 128)).reshape(rows, -1, 128)
    scale = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)))
    quantized = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return quantized.reshape(rows, -1)[:, :columns]


def requantize_pow2_parts(weight):
    """Upstream's load-time weight re-quantization (vLLM requant_weight_ue8m0_inplace): per 128x128 block,
    FP8 E4M3 at scale 2^ceil(log2(max(amax, 1e-4) / 448)). ``weight`` is the dequantized F32 matrix;
    returns (FP8 matrix, block scales) in the checkpoint's own layout."""
    import torch
    rows, columns = weight.shape
    padded = weight.new_zeros(-(-rows // 128) * 128, -(-columns // 128) * 128)
    padded[:rows, :columns] = weight
    view = padded.view(-1, 128, padded.shape[1] // 128, 128)
    scale = torch.exp2(torch.ceil(torch.log2(view.abs().amax(dim=(1, 3), keepdim=True).clamp(1e-4) / 448.0)))
    quantized = (view * (1.0 / scale)).to(torch.float8_e4m3fn)
    return quantized.view_as(padded)[:rows, :columns].contiguous(), scale.reshape(view.shape[0], view.shape[2])


def requantize_pow2(weight):
    """F32 value of ``requantize_pow2_parts``."""
    return model.dequant_fp8(*requantize_pow2_parts(weight))


class UpstreamFp8:
    """``model.linear`` replacement evaluating marked FP8 matrices the way the pinned backend does.

    A matrix is marked on the tensor object itself (``upstream_fp8``: its re-quantized value, or True when
    it already is one), so nothing outlives the matrix: one layer's routed experts are 32 GB in F32."""

    def __init__(self, base_linear):
        self.base = base_linear

    @staticmethod
    def register(weight, *, already=False):
        weight.upstream_fp8 = True if already else requantize_pow2(weight)
        return weight

    @staticmethod
    def requantized(weight):
        """The re-quantized value of a marked matrix, else None."""
        mark = getattr(weight, "upstream_fp8", None)
        return weight if mark is True else mark

    def __call__(self, x, weight, bias=None):
        import torch.nn.functional as F
        requantized = self.requantized(weight)
        if requantized is None:
            return self.base(x, weight, bias)
        return F.linear(fp8_activations(x), requantized, bias)

    def experts(self, store):
        """The layer's routed experts with re-quantized weights."""
        return RequantizedExperts(store)


class RequantizedExperts:
    """Expert store whose matrices are re-quantized the upstream way and marked for ``UpstreamFp8``.

    A packed FP8 store is re-quantized once and kept in FP8 with its new scales (about 8 GB a layer);
    other stores are re-quantized per call. A module-level class on purpose: a class defined per call
    is cyclic garbage that would keep both stores alive until the collector happens to run."""

    def __init__(self, store):
        self.store, self.packed = store, None
        if hasattr(store, "parts"):
            import torch
            parts = []
            for weights, scales in store.parts:
                new_weights, new_scales = torch.empty_like(weights), torch.empty_like(scales)
                for expert in range(len(weights)):
                    new_weights[expert], new_scales[expert] = requantize_pow2_parts(
                        model.dequant_fp8(weights[expert], scales[expert]))
                parts += [new_weights, new_scales]
            self.packed = model.FP8ExpertStore(parts[0], parts[2], parts[4], parts[1], parts[3], parts[5])

    def get(self, expert, device):
        if self.packed is not None:
            matrices = self.packed.get(expert, device)
        else:
            matrices = tuple(requantize_pow2(w) for w in self.store.get(expert, device))
        return tuple(UpstreamFp8.register(w, already=True) for w in matrices)


def upstream_swiglu(gate, up, limit, configured: bool):
    """SwiGLU on BF16 gate/up the way the pinned backend's kernels round. Without a configured limit the
    plain kernel works in BF16 arithmetic (SiLU rounded, then the product); a layer with a limit runs the
    step kernel, which computes in F32 and rounds once."""
    if configured:
        return model.swiglu(gate.float(), up.float(), limit).to(gate.dtype)
    return model.swiglu(gate, up, limit)


class UpstreamExact(UpstreamFp8):
    """``UpstreamFp8`` with the backend's rounding points as well: every linear reads a BF16 tensor and
    stores a BF16 result, except a matrix marked ``upstream_f32`` (the router, which the backend
    evaluates and keeps in F32)."""

    def __call__(self, x, weight, bias=None):
        import torch.nn.functional as F
        if not getattr(x, "upstream_f32", False):      # a fused activation hands over F32 (see exact_arithmetic)
            x = model.bf16(x.float())
        requantized = self.requantized(weight)
        if requantized is None:
            out = self.base(x, weight, bias)
            return out if getattr(weight, "upstream_f32", False) else model.bf16(out)
        return model.bf16(F.linear(fp8_activations(x), requantized, bias))


# The routed experts' fused kernel computes SwiGLU in F32 and rounds once, with or without a limit (measured
# on layers 4-7 of the release: whole-MLP rel 2.3e-3 against 1.0e-2 for the plain kernel's BF16 arithmetic
# and 1.5e-2 for an unrounded hand-over). The dense MLPs and the shared expert use the plain kernel.
ROUTED_SWIGLU = "f32_once"


class exact_arithmetic:
    """Context: the reference evaluated with the pinned backend's full precision flow, for the control
    that separates rounding from semantics. FP8 linears as ``UpstreamExact``, SwiGLU and the interleaved
    rotation with their kernels' rounding. Operators the backend runs in F32 (norms, gates, the KDA and attention kernels' outer
    arithmetic) stay F32; their BF16 storage is the next linear's input rounding."""

    def __init__(self, *, swiglu: str = "kernel"):
        """``swiglu`` selects the rounding of every SwiGLU in the context, to measure which one the routed
        experts' fused kernel uses: "kernel" (the plain kernel's BF16 arithmetic, or the step kernel's F32
        rounded once when a limit is configured), "f32_once" (the step kernel's rounding always), or
        "fused_fp8" (an unlimited SwiGLU stays F32 and goes straight into the next linear's FP8 input
        quantization, with no BF16 storage in between)."""
        if swiglu not in ("kernel", "f32_once", "fused_fp8"):
            raise ValueError(f"unknown SwiGLU rounding {swiglu!r}")
        self.style = swiglu

    def __enter__(self):
        import torch
        self.previous = model.linear, model.swiglu, model.rotate
        # nested contexts (a rounding variant inside the control) must reach the reference formula itself
        plain, style = getattr(model.swiglu, "reference", model.swiglu), self.style

        def swiglu(gate, up, limit):
            model.swiglu = plain          # ``upstream_swiglu`` calls the reference formula itself
            try:
                gate, up = gate.to(torch.bfloat16), up.to(torch.bfloat16)
                if style == "fused_fp8" and limit is None:
                    out = plain(gate.float(), up.float(), None)
                    out.upstream_f32 = True       # the next linear quantizes this F32 value directly
                    return out
                return upstream_swiglu(gate, up, limit, style == "f32_once" or limit is not None).float()
            finally:
                model.swiglu = swiglu
        swiglu.reference = plain
        model.linear, model.swiglu = UpstreamExact(getattr(model.linear, "reference", model.linear)), swiglu
        model.linear.reference = self.previous[0] if not hasattr(self.previous[0], "reference") else self.previous[0].reference
        # the interleaved rotation with upstream's product rounding, stored in BF16
        model.rotate = lambda x, cos, sin: model.bf16(rotate_bf16_products(x, cos, sin))
        return self

    def __exit__(self, *exc):
        model.linear, model.swiglu, model.rotate = self.previous
        return False


class Arm:
    """Context for one replay arm: the layer weights, with ``model.linear`` switched to upstream's FP8
    arithmetic for the ``upstream_fp8`` arm."""

    def __init__(self, runner, emulate: bool):
        self.runner, self.emulate = runner, emulate

    def __enter__(self):
        self.previous = model.linear
        if self.emulate:
            model.linear = self.runner.emulation
        return self.runner.emulated_weights if self.emulate else self.runner.weights

    def __exit__(self, *exc):
        model.linear = self.previous
        return False


def rotate_bf16_products(x, cos, sin):
    """Interleaved rotation with each product rounded to BF16 before the add (upstream's kernel order)."""
    import torch
    even, odd, c, s = x[..., ::2], x[..., 1::2], cos[..., ::2], sin[..., ::2]
    return torch.stack((model.bf16(even * c) - model.bf16(odd * s), model.bf16(odd * c) + model.bf16(even * s)), -1).flatten(-2)


class Capture:
    """Read access to a capture directory (plan, window manifests, per-probe tap files)."""

    def __init__(self, root):
        self.root = Path(root)
        self.plan = json.loads((self.root / "plan.json").read_text())
        self.windows = self.plan["windows"]
        self._open = {}

    def window(self, layer: int) -> dict:
        for window in self.windows:
            if window["layers"][0] <= layer < window["layers"][1] and window.get("mtp_layer") is None:
                return window
        raise KeyError(f"no window holds layer {layer}")

    def has(self, window_id: str) -> bool:
        return (self.root / "windows" / f"{window_id}.json").exists()

    def manifest(self, window_id: str) -> dict:
        return json.loads((self.root / "windows" / f"{window_id}.json").read_text())

    def description(self, probe: str, window_id: str) -> dict:
        return json.loads((self.root / "taps" / probe / f"{window_id}.json").read_text())

    def file(self, probe: str, window_id: str):
        from safetensors import safe_open
        key = (probe, window_id)
        if key not in self._open:
            self._open.clear()
            self._open[key] = safe_open(str(self.root / "taps" / probe / f"{window_id}.safetensors"), "pt")
        return self._open[key]

    def taps(self, probe: str, window_id: str, prefix: str) -> "Taps":
        handle = self.file(probe, window_id)
        names = [name for name in handle.keys() if name.startswith(prefix) and name[len(prefix):len(prefix) + 1] in ".:/"]
        return Taps(handle, prefix, names)

    def layer(self, probe: str, index: int, *, prefix="model.layers.") -> "Taps":
        return self.taps(probe, self.window(index)["id"], f"{prefix}{index}")


class Taps:
    """One module subtree's taps, addressed without the subtree prefix (".self_attn.o_norm:out")."""

    def __init__(self, handle, prefix, names):
        self.handle, self.prefix, self.names = handle, prefix, {name[len(prefix):] for name in names}

    def __contains__(self, name):
        return name in self.names

    def get(self, name, device=None):
        if name not in self.names:
            raise KeyError(f"capture has no tap {self.prefix}{name}")
        tensor = self.handle.get_tensor(self.prefix + name)
        return tensor if device is None else tensor.to(device)

    def first(self, *names, device=None):
        for name in names:
            if name in self.names:
                return self.get(name, device)
        raise KeyError(f"capture has none of {[self.prefix + n for n in names]}")

    def joined(self, name, device=None):
        """A tap recorded once per forward as one tensor over all rows (chunked prefill: name, name#1, ...)."""
        import torch
        pieces = [self.get(name, device)]
        while f"{name}#{len(pieces)}" in self.names:
            pieces.append(self.get(f"{name}#{len(pieces)}", device))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def probe_images(plan: dict, probe: dict) -> list[str]:
    return [part["path"] for message in probe.get("messages", ()) for part in message["content"] if part["type"] == "image"]


def image_grids(capture: Capture) -> dict:
    """{probe id: [(t, h, w) per image]} from the vision tower calls of the first window.

    The engine encodes an image once per process and caches it, so a probe records only the images no
    earlier probe has shown; the grids are assigned in that order and checked against the placeholder runs."""
    first = capture.windows[0]["id"]
    seen, result = {}, {}
    for probe in capture.plan["probes"]:
        images = probe_images(capture.plan, probe)
        if not images:
            continue
        outer = capture.taps(probe["id"], first, "vl")
        fresh = [name for name in dict.fromkeys(images) if name not in seen]
        grids = []
        for call in range(len(outer.names)):
            key = ".visual:in.grid_thw" + (f"#{call}" if call else "")
            if key not in outer:
                break
            grids += [tuple(int(v) for v in row) for row in outer.get(key).tolist()]
        if len(grids) != len(fresh):
            raise ValueError(f"probe {probe['id']}: {len(grids)} encoded grids for {len(fresh)} new images")
        seen.update(zip(fresh, grids))
        result[probe["id"]] = [seen[name] for name in images]
    return result


def token_types(token_ids) -> list[int]:
    return [1 if token == IMAGE_PAD else 0 for token in token_ids]


def variants(base: sources.Numerics, switch: str, values) -> dict:
    """{value: Numerics} for the candidate values of one switch around ``base``."""
    return {value: replace(base, **{switch: value}) for value in values}


class Runner:
    def __init__(self, capture: Capture, checkpoint, config, base: sources.Numerics, device):
        self.capture, self.checkpoint, self.c, self.base, self.device = capture, checkpoint, config, base, device
        self.report = compare.Report(TOLERANCES)
        self.identities: list = []
        self.clamp: list = []
        self.dtypes: dict = {}
        self.chain: dict = {}
        self.route_ties: list = []
        self.findings: list = []
        self.weights = self.emulated_weights = self.emulation = None
        self.logits: dict = {}

    # -- helpers ---------------------------------------------------------------------------------
    def prepare_layer(self, layer, w):
        """Register this layer's FP8 matrices for the ``upstream_fp8`` arm."""
        self.emulation = UpstreamFp8(model.linear)
        prefix = f"model.layers.{layer}."
        for name, (_, dtype) in model.tensor_contract(self.c, layer, include_experts=False).items():
            if dtype == "F8_E4M3":
                self.emulation.register(w[name.removeprefix(prefix)])
        if "mlp.gate.weight" in w:
            w["mlp.gate.weight"].upstream_f32 = True
        self.emulated_weights = dict(w)
        if "experts" in w:
            self.emulated_weights["experts"] = self.emulation.experts(w["experts"])

    def arm(self, emulate: bool) -> Arm:
        return Arm(self, emulate)

    def add(self, tap, probe, layer, variant, reference, upstream):
        return self.report.add(tap=tap, probe=probe, layer=layer, variant=variant,
                               values=compare.metrics(reference, upstream))

    def identity(self, name, probe, layer, left, right):
        import torch
        self.identities.append({"check": name, "probe": probe, "layer": layer,
                                "equal": bool(left.shape == right.shape and torch.equal(left, right))})

    def note_dtype(self, name, tensor):
        self.dtypes.setdefault(name, set()).add(str(tensor.dtype).removeprefix("torch."))

    # -- KDA -------------------------------------------------------------------------------------
    def kda_ops(self, probe, layer, t: Taps, w):
        import torch
        c, base, dev = self.c, self.base, self.device
        heads, dim = c.num_attention_heads, c.head_dim
        rows = t.get(":in.0").shape[0]
        qkv = t.get(".self_attn.qkv_proj:out.0")
        for index, name in enumerate("qkv"):
            call = "" if index == 0 else f"#{index}"
            x = t.get("/causal_conv1d_fn:in.0" + call, dev)
            weight = t.get("/causal_conv1d_fn:in.1" + call, dev)
            out = t.get("/causal_conv1d_fn:out" + call, dev).t()
            self.identity(f"kda.{name}_proj feeds the conv", probe, layer, x.t().cpu(), qkv[:, index * heads * dim:(index + 1) * heads * dim])
            self.identity(f"kda.{name}_conv feeds the kernel unchanged", probe, layer, out.cpu(),
                          t.get(f"/chunk_kda:in.{name}")[0].reshape(rows, heads * dim))
            y, _ = model.short_conv(x.t().float(), weight.reshape(heads * dim, 1, -1).float())
            for value in sources.NUMERICS_DOC["kda_conv_round"][1]:
                self.add("kda.conv", probe, layer, f"kda_conv_round={value}", model._round(y, value), out)
            self.note_dtype("kda.conv_out", out), self.note_dtype("kda.conv_weight", weight)

        raw = t.get("/fused_kda_gate:in.0", dev).float().reshape(rows, heads, dim)
        a_log = t.get("/fused_kda_gate:in.1", dev).reshape(heads)
        bias = t.get("/fused_kda_gate:in.g_bias", dev).reshape(heads, dim)
        g_up = t.get("/fused_kda_gate:out", dev)
        for value, numerics in variants(base, "kda_gate", sources.NUMERICS_DOC["kda_gate"][1]).items():
            self.add("kda.g", probe, layer, f"kda_gate={value}", model.kda_decay(raw, bias, a_log, c, numerics), g_up)
        self.identity("kda gate feeds the kernel unchanged", probe, layer, g_up.cpu(), t.get("/chunk_kda:in.g")[0])
        self.note_dtype("kda.g", g_up)

        beta_up = t.get("/chunk_kda:in.beta", dev)[0]
        logits = t.get(".self_attn.b_proj:out.0", dev)
        for value, numerics in variants(base, "kda_beta", sources.NUMERICS_DOC["kda_beta"][1]).items():
            self.add("kda.beta", probe, layer, f"kda_beta={value}", model.kda_beta_gate(logits, numerics), beta_up)
        self.note_dtype("kda.beta", beta_up)

        q, k, v = (t.get(f"/chunk_kda:in.{name}", dev)[0].float() for name in "qkv")
        if "/l2norm_fwd:out" in t:   # chunk_kda's own normalization of q, then k
            for call, x in (("", q), ("#1", k)):
                out = t.get("/l2norm_fwd:out" + call, dev).reshape(rows, heads, dim)
                self.note_dtype("kda.l2norm_out", out)
                for eps in (1e-6, 1e-5, 1e-12):     # compared at the stored precision
                    self.add("kda.l2norm", probe, layer, f"kda_l2_eps={eps:g}",
                             model.l2_normalize(x, eps).to(out.dtype).float(), out)
                for value in sources.NUMERICS_DOC["kda_qk_round"][1]:
                    self.add("kda.l2norm", probe, layer, f"kda_qk_round={value}",
                             model._round(model.l2_normalize(x, base.kda_l2_eps), value), out)
        g = g_up.float()
        state_up = t.get("/chunk_kda:out.1", dev)[0]
        self.identity("kda initial state is zero", probe, layer, t.get("/chunk_kda:in.initial_state"),
                      torch.zeros_like(t.get("/chunk_kda:in.initial_state")))
        self.note_dtype("kda.state", state_up)
        o_up = t.get("/chunk_kda:out.0", dev)[0]
        for value, numerics in variants(base, "kda_qk_round", sources.NUMERICS_DOC["kda_qk_round"][1]).items():
            qn, kn = model.kda_normalize(q, k, c, numerics)
            o, state = model.kda_chunked(qn, kn, v, g, beta_up.float())
            self.add("kda.kernel_o", probe, layer, f"kda_qk_round={value}", o, o_up)
            # upstream keeps the state as [heads, value, key]
            self.add("kda.kernel_state", probe, layer, f"kda_qk_round={value}", state.transpose(1, 2), state_up)

        core = t.get(".self_attn.o_norm:in.0", dev)[0].float()
        gate_logits = t.get(".self_attn.o_norm:in.1", dev).float()
        gated_up = t.get(".self_attn.o_norm:out", dev)[0]
        weight = w["attention.o_norm.weight"]
        for value in ("config", 1e-5):
            numerics = replace(base, kda_onorm_eps=value)
            self.add("kda.gated", probe, layer, f"kda_onorm_eps={value}",
                     model.kda_gated_norm(core, gate_logits, weight, c, numerics), gated_up)
        for value, numerics in variants(base, "kda_onorm_gate", sources.NUMERICS_DOC["kda_onorm_gate"][1]).items():
            self.add("kda.gated", probe, layer, f"kda_onorm_gate={value}",
                     model.kda_gated_norm(core, gate_logits, weight, c, numerics), gated_up)
        self.fp8_linear(probe, layer, "kda.g_proj", t.get(".self_attn.g_proj:in.0", dev), w["attention.g_proj.weight"],
                        t.get(".self_attn.g_proj:out.0", dev))
        self.fp8_linear(probe, layer, "kda.o_proj", t.get(".self_attn.o_proj:in.0", dev), w["attention.o_proj.weight"],
                        t.get(".self_attn.o_proj:out.0", dev))
        self.identity("kda output gate reads the normed input", probe, layer, t.get(".self_attn.g_proj:in.0"),
                      t.first(".input_layernorm:out.0", ".input_layernorm:out"))
        self.identity("kda o_proj reads the gated norm", probe, layer, t.get(".self_attn.o_proj:in.0"),
                      gated_up.reshape(rows, heads * dim).cpu())

    # -- MLA -------------------------------------------------------------------------------------
    def mla_ops(self, probe, layer, t: Taps, w, *, media: bool, prefix=".self_attn"):
        import torch
        c, base, dev = self.c, self.base, self.device
        heads, eps = c.num_attention_heads, c.rms_norm_eps
        for name, weight in (("q", w["attention.q_a_layernorm.weight"]), ("kv", w["attention.kv_a_layernorm.weight"])):
            x = t.get(f"{prefix}.{name}_a_layernorm:in.0", dev).float()
            out = t.get(f"{prefix}.{name}_a_layernorm:out", dev)
            for value, numerics in variants(base, "mla_norm_round", sources.NUMERICS_DOC["mla_norm_round"][1]).items():
                self.add(f"mla.{name}_latent", probe, layer, f"mla_norm_round={value}",
                         model.latent_norm(x, weight, eps, numerics), out)

        positions = t.get(f"{prefix}.rotary_emb:in.0", dev)
        q_in, k_in = t.get(f"{prefix}.rotary_emb:in.1", dev).float(), t.get(f"{prefix}.rotary_emb:in.2", dev).float()
        q_out, k_out = t.get(f"{prefix}.rotary_emb:out.0", dev), t.get(f"{prefix}.rotary_emb:out.1", dev)
        choices = [("rope_pairing", sources.NUMERICS_DOC["rope_pairing"][1])]
        if media:   # the layouts differ only where T, H and W differ
            choices.append(("mrope_layout", sources.NUMERICS_DOC["mrope_layout"][1]))
        for switch, values in choices:
            for value, numerics in variants(base, switch, values).items():
                cos, sin = model.mrope_phase(positions, c, numerics)
                turn = model.rotate if numerics.rope_pairing == "interleaved" else model.rotate_split_half
                self.add("mla.rope_q", probe, layer, f"{switch}={value}", turn(q_in, cos, sin), q_out)
                self.add("mla.rope_k", probe, layer, f"{switch}={value}", turn(k_in, cos, sin), k_out)
        # The cos/sin precision is only visible with upstream's own product rounding (bailing_mrope.py:
        # each of the four products is rounded to BF16 before the add), which this replay reproduces.
        for value, numerics in variants(base, "rope_phase_round", sources.NUMERICS_DOC["rope_phase_round"][1]).items():
            cos, sin = model.mrope_phase(positions, c, replace(numerics, rope_pairing="interleaved"))
            self.add("mla.rope_products", probe, layer, f"rope_phase_round={value}", rotate_bf16_products(q_in, cos, sin), q_out)
            self.add("mla.rope_products", probe, layer, f"rope_phase_round={value}", rotate_bf16_products(k_in, cos, sin), k_out)

        q = t.get(f"{prefix}.mla_attn.mla_attn:in.0", dev).float()
        k_pe = t.get(f"{prefix}.mla_attn.mla_attn:in.2", dev).float()
        self.identity("mla attention reads the rotated q", probe, layer,
                      t.get(f"{prefix}.mla_attn.mla_attn:in.0")[..., c.qk_nope_head_dim:], q_out.cpu())
        kv = t.get(f"{prefix}.kv_b_proj:out.0", dev).float().reshape(len(q), heads, c.qk_nope_head_dim + c.v_head_dim)
        k_nope, v = kv.split([c.qk_nope_head_dim, c.v_head_dim], -1)
        k = torch.cat((k_nope, k_pe.expand(-1, heads, -1)), -1)
        attn_up = t.get(f"{prefix}.mla_attn.mla_attn:out", dev)
        ones = torch.ones(len(q), heads, 1, device=dev)
        for value in ("qk_head_dim", c.qk_nope_head_dim ** -0.5, c.qk_rope_head_dim ** -0.5):
            scale = model.mla_softmax_scale(c, replace(base, mla_softmax_scale=value))
            label = value if isinstance(value, str) else f"{value:.6g}"
            self.add("mla.attn", probe, layer, f"mla_softmax_scale={label}", model.causal_attention(q, k, v, ones, scale), attn_up)

        logits = t.get(f"{prefix}.g_proj:out.0", dev).float()
        gated_up = t.get(f"{prefix}.dense:in.0", dev)
        attn = attn_up.float().reshape(len(q), heads, c.v_head_dim)
        for value, numerics in variants(base, "mla_gate_round", sources.NUMERICS_DOC["mla_gate_round"][1]).items():
            self.add("mla.gated", probe, layer, f"mla_gate_round={value}",
                     (attn * model.mla_gate(logits, numerics)[:, :, None]).reshape(len(q), -1), gated_up)
        self.fp8_linear(probe, layer, "mla.dense", gated_up, w["attention.dense.weight"], t.get(f"{prefix}.dense:out.0", dev))
        self.fp8_linear(probe, layer, "mla.q_b_proj", t.get(f"{prefix}.q_a_layernorm:out", dev), w["attention.q_b_proj.weight"],
                        t.get(f"{prefix}.q_b_proj:out.0", dev))
        gate_in = t.get(f"{prefix}.g_proj:in.0")
        normed = t.first(".input_layernorm:out.0", ".input_layernorm:out")
        if layer == c.mtp_index:    # the MTP layer's stream starts at eh_proj's output
            residual = t.get(".input_layernorm:in.0").float()
        else:
            residual = (t.get(":in.0").float() + t.get(":in.2").float()) if ":in.2" in t else t.get(":in.0").float()
        self.add("mla.gate_input", probe, layer, "mla_gate_input=normed", normed, gate_in)
        self.add("mla.gate_input", probe, layer, "mla_gate_input=residual", residual, gate_in)

    # -- MLP / MoE -------------------------------------------------------------------------------
    def fp8_linear(self, probe, layer, name, x, weight, upstream):
        """One FP8 linear on upstream's own input: as the reference evaluates it, and the upstream way."""
        import torch.nn.functional as F
        self.add("linear.fp8", probe, layer, f"{name}:reference", F.linear(x.float(), weight), upstream)
        known = self.emulation.requantized(weight)     # a matrix the checkpoint keeps in BF16 is not marked
        self.add("linear.fp8", probe, layer, f"{name}:upstream_fp8",
                 F.linear(fp8_activations(x), requantize_pow2(weight) if known is None else known), upstream)

    def swiglu_act(self, probe, layer, t: Taps, name: str, limit):
        """SwiGLU on upstream's own gate/up, with and without the limit, compared bit for bit."""
        import torch.nn.functional as F
        dev = self.device
        gate, up = t.get(f"{name}.act_fn:in.0", dev).chunk(2, dim=-1)       # BF16 tensors
        out = t.get(f"{name}.act_fn:out", dev)
        configured = limit is not None
        self.add("mlp.act", probe, layer, "swiglu_limit=vllm", upstream_swiglu(gate, up, limit, configured), out)
        self.add("mlp.act", probe, layer, "swiglu_limit=none", upstream_swiglu(gate, up, None, configured), out)
        if configured:
            binds = (F.silu(gate.float()) > limit) | (up.float().abs() > limit)
            self.clamp.append({"probe": probe, "layer": layer, "module": name, "limit": limit,
                               "elements_clamped": int(binds.sum()),
                               "fraction_clamped": binds.float().mean().item(),
                               "rows_with_a_clamp": binds.any(-1).float().mean().item()})

    def moe_ops(self, probe, layer, t: Taps, w):
        import torch
        c, dev = self.c, self.device
        x = t.first(".post_attention_layernorm:out.0", ".post_attention_layernorm:out", device=dev).float()
        logits_up = t.get(".mlp.gate:out.0", dev)
        self.note_dtype("moe.router_logits", logits_up)
        self.add("moe.router_logits", probe, layer, "default", model.linear(x, w["mlp.gate.weight"]), logits_up)
        ids, weights = model.route_logits(logits_up.float(), w["mlp.gate.expert_bias"], c)
        weights_up, ids_up = t.get("/select_experts:out.0", dev), t.get("/select_experts:out.1", dev).long()
        order, order_up = ids.argsort(-1), ids_up.argsort(-1)
        same = (ids.gather(1, order) == ids_up.gather(1, order_up)).all(-1)
        self.report.add(tap="moe.route_set", probe=probe, layer=layer, variant="default",
                        values={"exact": same.float().mean().item(), "elements": len(same)})
        if not same.all():
            # A differing set must be an F32 near-tie: the 4th/5th group scores or the 8th/9th expert choices.
            choice = logits_up.float().sigmoid() + w["mlp.gate.expert_bias"]
            groups = choice.reshape(len(choice), c.n_group, -1).topk(2, dim=-1).values.sum(-1).topk(c.topk_group + 1, -1).values
            valid = torch.zeros(len(choice), c.num_experts, dtype=torch.bool, device=dev)
            valid.scatter_(1, torch.cat((ids, ids_up), 1), True)
            picked = choice.masked_fill(~valid, float("-inf")).topk(c.num_experts_per_tok + 1, -1).values
            margin = torch.minimum(groups[:, -2] - groups[:, -1], picked[:, -2] - picked[:, -1])[~same]
            self.route_ties.append({"probe": probe, "layer": layer, "tokens": int((~same).sum()),
                                    "largest_margin": margin.max().item()})
        if same.any():
            self.add("moe.route_weights", probe, layer, "default", weights.gather(1, order)[same],
                     weights_up.gather(1, order_up)[same])
        self.fp8_linear(probe, layer, "moe.shared_down", t.get(".mlp.shared_experts.act_fn:out", dev),
                        w["mlp.shared_experts.down_proj.weight"], t.get(".mlp.shared_experts.down_proj:out.0", dev))
        # The whole shared expert with every upstream rounding point reproduced (FP8 linears, BF16 after each
        # stage): shows that what is left in the emulated.* block rows is intermediate rounding only.
        p, fp8 = "mlp.shared_experts.", self.emulation
        gate_up = torch.cat((fp8(x, w[p + "gate_proj.weight"]), fp8(x, w[p + "up_proj.weight"])), -1).to(torch.bfloat16)
        shared_limit = c.swiglu_limits(layer, "vllm")[1]
        act = upstream_swiglu(*gate_up.chunk(2, dim=-1), shared_limit, shared_limit is not None)
        self.add("emulated.shared_exact", probe, layer, "default",
                 fp8(act.float(), w[p + "down_proj.weight"]).to(torch.bfloat16), t.get(".mlp.shared_experts:out", dev))
        self.swiglu_act(probe, layer, t, ".mlp.shared_experts", shared_limit)
        if ".mlp.shared_experts:out" in t and ".mlp.experts:out" in t:
            self.identity("experts output is the MLP output", probe, layer, t.get(".mlp.experts:out"), t.get(".mlp:out"))

    # -- blocks and chain ------------------------------------------------------------------------
    def block(self, probe, layer, t: Taps, positions):
        """Attention, MLP and whole-layer replays on upstream's layer input, in both arms."""
        c, dev, base = self.c, self.device, self.base
        hidden = t.get(":in.0", dev).float()
        if ":in.2" in t:
            hidden = hidden + t.get(":in.2", dev).float()
        normed_up = t.first(".input_layernorm:out.0", ".input_layernorm:out", device=dev)
        attn_up = t.get(".post_attention_layernorm:in.0", dev)
        mlp_x_up = t.get(".post_attention_layernorm:out.0", dev)
        mlp_up = t.get(".mlp:out", dev)
        out_up = t.get(":out.0", dev).float() + t.get(":out.1", dev).float()
        w = self.weights
        # Upstream keeps the residual stream in BF16: each add is rounded before the next norm reads it.
        rounded_hidden = model.bf16(hidden)
        sums = {"default": (hidden, hidden + attn_up.float()),
                "bf16_residual": (rounded_hidden, model.bf16(rounded_hidden + attn_up.float()))}
        for variant, (first, second) in sums.items():
            self.add("norm.attn_x", probe, layer, variant, model.norm(first, w["input_layernorm.weight"], c.rms_norm_eps), normed_up)
            self.add("norm.mlp_x", probe, layer, variant,
                     model.norm(second, w["post_attention_layernorm.weight"], c.rms_norm_eps), mlp_x_up)

        x, x2 = normed_up.float(), mlp_x_up.float()
        limited = any(c.swiglu_limits(layer, "vllm"))
        modes = sources.NUMERICS_DOC["swiglu_limit"][1] if limited else (base.swiglu_limit,)
        for emulate, family in ((False, "block"), (True, "emulated")):
            with self.arm(emulate) as weights:
                if c.is_mla(layer):
                    attended = model.mla_attention(x, weights, c, positions, hidden, base)
                else:
                    attended, _ = model.kda_attention(x, weights, c, numerics=base)
                self.add(f"{family}.attn", probe, layer, "default", attended, attn_up)
                for mode in modes:
                    numerics = replace(base, swiglu_limit=mode)
                    with model.observing() as taps:
                        update = (model.moe(x2, weights, c, layer, numerics) if c.is_moe(layer)
                                  else model.mlp(x2, weights, "mlp."))
                    variant = f"swiglu_limit={mode}" if limited else "default"
                    self.add(f"{family}.mlp", probe, layer, variant, update, mlp_up)
                    if "moe.shared" in taps and ".mlp.shared_experts:out" in t:
                        self.add(f"{family}.shared", probe, layer, variant, taps["moe.shared"].to(dev),
                                 t.get(".mlp.shared_experts:out", dev))
                self.add(f"{family}.layer", probe, layer, "default",
                         model.block_forward(hidden, weights, c, layer, positions, numerics=base)[0], out_up)

    def exact_ops(self, probe, layer, t: Taps):
        """Control: each sublayer on upstream's own sublayer input, with the backend's full precision flow
        (``exact_arithmetic``). With FP8 linears, BF16 storage and the kernels' rounding reproduced, what
        is left is the arithmetic inside upstream's KDA and attention kernels; a semantic difference would
        stay far above that. Rows: the operands handed to the kernel (attn_pre), everything after the
        kernel from upstream's kernel output (attn_post), the whole attention with our F32 kernel inside
        (attn), the whole MLP (mlp) and the whole layer."""
        import torch
        c, dev, n, w = self.c, self.device, self.base, self.emulated_weights
        heads = c.num_attention_heads
        hidden = t.get(":in.0", dev).float()
        if ":in.2" in t:
            hidden = hidden + t.get(":in.2", dev).float()
        x = t.first(".input_layernorm:out.0", ".input_layernorm:out", device=dev).float()
        attn_up = t.get(".post_attention_layernorm:in.0", dev)
        x2 = t.first(".post_attention_layernorm:out.0", ".post_attention_layernorm:out", device=dev).float()
        mlp_up = t.get(".mlp:out", dev)
        out_up = t.get(":out.0", dev).float() + t.get(":out.1", dev).float()

        def add(tap, variant, ours, upstream):
            self.add(tap, probe, layer, variant, ours.to(dev).reshape(upstream.shape), upstream)

        def attention(normed):
            """The reference attention with its kernel output stored in BF16, as upstream stores it."""
            if c.is_mla(layer):
                cos, sin = model.mrope_phase(t.get(".self_attn.rotary_emb:in.0", dev), c, n)
                q, k, v, gate = model.mla_qkv(normed, w, c, cos, sin, None, n)
                core = model.bf16(model.causal_attention(q, k, v, torch.ones_like(gate), model.mla_softmax_scale(c, n)))
                return model.linear((core.reshape(len(normed), heads, c.v_head_dim) * gate).reshape(len(normed), -1),
                                    w["attention.dense.weight"])
            q, k, v, g, beta, _ = model.kda_inputs(normed, w, c, None, n)
            return model.kda_output(model.bf16(model.kda_chunked(q, k, v, g, beta)[0]), normed, w, c, n)

        def feed_forward(normed, routed_swiglu=ROUTED_SWIGLU):
            if not c.is_moe(layer):
                return model.mlp(normed, w, "mlp.")
            routed_limit, shared_limit = c.swiglu_limits(layer, n.swiglu_limit)
            ids, probs = model.route(normed, w, c)
            shared = model.mlp(normed, w, "mlp.shared_experts.", shared_limit)
            with exact_arithmetic(swiglu=routed_swiglu):
                return model.routed_experts(normed, ids, probs, w["experts"], c, routed_limit) + shared

        def kernel_then_post():
            """Our F32 kernel on upstream's own kernel operands, then everything after it: the attention
            output when only the kernel differs. Its distance from attn_post is the kernel's internal
            rounding after the output projection's FP8 input quantization."""
            if c.is_mla(layer):
                p = ".self_attn"
                q_up = t.get(f"{p}.mla_attn.mla_attn:in.0", dev).float()
                kv = t.get(f"{p}.kv_b_proj:out.0", dev).float().reshape(len(x), heads, c.qk_nope_head_dim + c.v_head_dim)
                k_nope, v_up = kv.split([c.qk_nope_head_dim, c.v_head_dim], -1)
                k_up = torch.cat((k_nope, t.get(f"{p}.mla_attn.mla_attn:in.2", dev).float().expand(-1, heads, -1)), -1)
                ones = torch.ones(len(x), heads, 1, device=dev)
                core = model.bf16(model.causal_attention(q_up, k_up, v_up, ones, model.mla_softmax_scale(c, n)))
                gate = model.mla_gate(model.linear(x, w["attention.g_proj.weight"]), n)[:, :, None]
                return model.linear((core.reshape(len(x), heads, c.v_head_dim) * gate).reshape(len(x), -1),
                                    w["attention.dense.weight"])
            q_up, k_up, v_up = (t.get(f"/chunk_kda:in.{name}", dev)[0].float() for name in "qkv")
            qn, kn = model.kda_normalize(q_up, k_up, c, n)
            o, _ = model.kda_chunked(qn, kn, v_up, t.get("/chunk_kda:in.g", dev)[0].float(),
                                     t.get("/chunk_kda:in.beta", dev)[0].float())
            return model.kda_output(model.bf16(o), x, w, c, n)

        with exact_arithmetic():
            if c.is_mla(layer):
                p = ".self_attn"
                cos, sin = model.mrope_phase(t.get(f"{p}.rotary_emb:in.0", dev), c, n)
                q, k, v, gate = model.mla_qkv(x, w, c, cos, sin, None, n)
                kv_up = t.get(f"{p}.kv_b_proj:out.0", dev).reshape(len(x), heads, c.qk_nope_head_dim + c.v_head_dim)
                add("exact.attn_pre", "q", q, t.get(f"{p}.mla_attn.mla_attn:in.0", dev))
                add("exact.attn_pre", "k_nope", k[..., :c.qk_nope_head_dim], kv_up[..., :c.qk_nope_head_dim])
                add("exact.attn_pre", "k_rope", k[:, :1, c.qk_nope_head_dim:], t.get(f"{p}.mla_attn.mla_attn:in.2", dev))
                add("exact.attn_pre", "v", v, kv_up[..., c.qk_nope_head_dim:])
                core = t.get(f"{p}.mla_attn.mla_attn:out", dev).float().reshape(len(x), heads, c.v_head_dim)
                post = model.linear((core * gate).reshape(len(x), -1), w["attention.dense.weight"])
            else:
                dim = c.head_dim
                with model.observing() as taps:
                    q, k, _, _, _, _ = model.kda_inputs(x, w, c, None, n)
                for name in "qkv":
                    add("exact.attn_pre", f"{name}_conv", taps[f"kda.{name}_conv"], t.get(f"/chunk_kda:in.{name}", dev)[0])
                add("exact.attn_pre", "g", taps["kda.g"], t.get("/chunk_kda:in.g", dev)[0])
                add("exact.attn_pre", "beta", taps["kda.beta"], t.get("/chunk_kda:in.beta", dev)[0])
                if "/l2norm_fwd:out" in t:
                    add("exact.attn_pre", "q_normalized", q * dim ** 0.5, t.get("/l2norm_fwd:out", dev))
                    add("exact.attn_pre", "k_normalized", k, t.get("/l2norm_fwd:out#1", dev))
                post = model.kda_output(t.get("/chunk_kda:out.0", dev)[0].float(), x, w, c, n)
            add("exact.attn_post", "default", post, attn_up)
            add("exact.attn_kernel", "default", kernel_then_post(), attn_up)
            add("exact.attn", "default", attention(x), attn_up)
            add("exact.mlp", "default", feed_forward(x2), mlp_up)
            if c.is_moe(layer):
                for style in ("kernel", "fused_fp8"):       # the roundings the measurement ruled out
                    add("exact.mlp", f"routed_swiglu={style}", feed_forward(x2, style), mlp_up)
            # the whole layer: upstream keeps the residual stream in BF16 and its norms read the rounded sums
            total = model.bf16(hidden)
            mid = model.bf16(total + model.bf16(attention(model.bf16(
                model.norm(total, w["input_layernorm.weight"], c.rms_norm_eps)))))
            update = feed_forward(model.bf16(model.norm(mid, w["post_attention_layernorm.weight"], c.rms_norm_eps)))
            add("exact.layer", "default", mid + model.bf16(update), out_up)

    def mtp_ops(self, probe, t: Taps, target: Taps, outer):
        """MTP layer 72 on the rows upstream's drafter ran (after a prefill: the last prompt row with the
        sampled token), with the same operator replays as a decoder MLA layer."""
        import torch
        import torch.nn.functional as F
        c, dev, base, w = self.c, self.device, self.base, self.weights
        layer = c.mtp_index
        hidden_up, embedded_up = t.get(".hnorm:in.0", dev), t.get(".enorm:in.0", dev)
        rows = len(hidden_up)
        # mtp_main_hidden: what the drafter is given, against the target's own last rows of this request.
        normed = target.first(".norm:out.0", ".norm:out", device=dev)[-rows:]
        before = model.bf16(target.get(".norm:in.0", dev).float() + target.get(".norm:in.1", dev).float())[-rows:]
        self.add("mtp.main_hidden", probe, layer, "mtp_main_hidden=final_norm", normed, hidden_up)
        self.add("mtp.main_hidden", probe, layer, "mtp_main_hidden=pre_norm", before, hidden_up)
        mixed_up = t.get(".eh_proj:in.0", dev)
        for value, numerics in variants(base, "mtp_concat", sources.NUMERICS_DOC["mtp_concat"][1]).items():
            self.add("mtp.mixed", probe, layer, f"mtp_concat={value}",
                     model.mtp_mix(embedded_up.float(), hidden_up.float(), w, c, numerics), mixed_up)
        eh_up = t.first(".eh_proj:out", ".eh_proj:out.0", device=dev)
        bad = ~torch.isfinite(eh_up.float())
        if bad.any():
            # Observed at the pin: the release stores eh_proj (and the MTP router) in BF16 without a scale
            # while the backend builds them as FP8 linears, so the layer body runs on NaN. The wiring rows
            # above read tensors upstream of that and stand; nothing after eh_proj is comparable.
            self.findings.append({"probe": probe, "layer": layer, "tap": "mtp.eh_proj:out",
                                  "finding": "upstream output is not finite; the MTP layer body is not compared",
                                  "non_finite_fraction": bad.float().mean().item()})
            return
        # The release keeps eh_proj in BF16 without a scale; the two rows show which path upstream takes.
        self.fp8_linear(probe, layer, "mtp.eh_proj", mixed_up, w["eh_proj.weight"], eh_up)
        self.identity("MTP layer input norm reads eh_proj's output", probe, layer, eh_up.cpu(),
                      t.get(".input_layernorm:in.0"))
        self.mla_ops(probe, layer, t, w, media=False)
        self.moe_ops(probe, layer, t, w)
        tokens, positions = t.get(":in.0", dev).long(), t.get(":in.1", dev)
        self.identity("MTP embeds the drafted-from token with the target's table", probe, layer,
                      F.embedding(tokens, outer[model.OUTER_NAMES[0]].to(dev)).to(embedded_up.dtype).cpu(), embedded_up.cpu())
        features_up = t.get(".final_layernorm:out", dev)
        given = replace(base, mtp_main_hidden="pre_norm")       # ``hidden_up`` is already what hnorm reads
        for emulate, family in ((False, "block"), (True, "emulated")):
            with self.arm(emulate) as weights:
                features, _ = model.mtp_forward(hidden_up.float(), tokens, weights, outer, c, positions, numerics=given)
            self.add(f"{family}.mtp", probe, layer, "default", features, features_up)

    def chain_step(self, probe, layer, t: Taps, arms: dict):
        """Advance every free-running arm one layer. ``arms``: name -> (numerics, positions, emulate, parent).

        A new arm starts from its parent's state; arms whose input, numerics, linears and (on MLA layers)
        positions agree share one computation, so an arm costs nothing before it can differ."""
        dev = self.device
        state = self.chain.setdefault(probe, {})
        start = t.get(":in.0", dev).float() if not state else None
        for name, (_, _, _, parent) in arms.items():
            if name not in state:
                state[name] = start if parent is None else state[parent]
        out_up = t.get(":out.0", dev).float() + t.get(":out.1", dev).float()
        done = {}
        for name, (numerics, positions, emulate, _) in arms.items():
            key = (id(state[name]), numerics, emulate, id(positions) if self.c.is_mla(layer) else None)
            if key not in done:
                with self.arm(emulate) as weights:
                    done[key] = model.block_forward(state[name], weights, self.c, layer, positions, numerics=numerics)[0]
        for name, (numerics, positions, emulate, _) in arms.items():
            key = (id(state[name]), numerics, emulate, id(positions) if self.c.is_mla(layer) else None)
            state[name] = done[key]
            self.add("chain.hidden", probe, layer, name, state[name], out_up)

    def finish(self, probe, outer_weights, final: Taps, logits_up, text_rows=None):
        """Final norm and logits: head only, last layer teacher-forced, and each free-running arm.
        ``text_rows`` (bool per row) adds the same statistics over the non-image rows of a media probe."""
        import torch
        c, dev = self.c, self.device
        pre = final.get(".norm:in.0", dev).float() + final.get(".norm:in.1", dev).float()
        hidden_up = final.get(".norm:out.0", dev)
        self.add("final.hidden", probe, c.num_hidden_layers, "default", model.final_hidden(pre, outer_weights, c), hidden_up)
        up = logits_up.to(dev).float()
        self.add("final.logits", probe, c.num_hidden_layers, "default",
                 model.lm_head_logits(hidden_up.float(), outer_weights, tiled=False), logits_up.to(dev))
        sources_ = {"head": hidden_up.float(), "last_layer": model.final_hidden(pre, outer_weights, c)}
        sources_.update({f"chain:{name}": model.final_hidden(hidden, outer_weights, c)
                         for name, hidden in self.chain.get(probe, {}).items()})
        result = {}
        log_up = up.log_softmax(-1)
        for name, features in sources_.items():
            log_ref = model.lm_head_logits(features, outer_weights, tiled=False).log_softmax(-1)
            result[name] = logits_agreement(log_ref, log_up)
            if text_rows is not None:
                result[name]["text_rows"] = logits_agreement(log_ref, log_up, text_rows.to(log_up.device))
        self.logits[probe] = result


def decide(runner: Runner, media_probes) -> dict:
    """Per-switch verdicts from the collected rows (see compare.Report.decide for the rule)."""
    r, doc = runner.report, sources.NUMERICS_DOC

    def choice(switch, tap, values=None, **kwargs):
        values = doc[switch][1] if values is None else values
        return r.decide(switch, tap=tap, candidates={str(v): f"{switch}={v}" for v in values}, **kwargs)

    choice("kda_conv_round", "kda.conv")
    choice("kda_gate", "kda.g")
    choice("kda_beta", "kda.beta")
    choice("kda_l2_eps", "kda.l2norm", values=("1e-06", "1e-05", "1e-12"), metric="exact", margin=1.5)
    choice("kda_qk_round", "kda.l2norm", note="chunk_kda's own l2norm output; kda.kernel_* rows show the effect")
    choice("kda_onorm_eps", "kda.gated", values=("config", "1e-05"))
    choice("kda_onorm_gate", "kda.gated")
    choice("mla_norm_round", "mla.q_latent", metric="exact", margin=1.5)
    choice("rope_pairing", "mla.rope_q")
    choice("rope_phase_round", "mla.rope_products", metric="exact",
           note="replayed with upstream's BF16 product rounding, which exposes the table precision")
    r.decide("mrope_layout", tap="mla.rope_q", candidates={v: f"mrope_layout={v}" for v in doc["mrope_layout"][1]},
             note=f"image probes only ({sorted(media_probes)}); text rows are identical under both layouts")
    scales = sorted({row["variant"] for row in r.rows if row["tap"] == "mla.attn"})
    r.decide("mla_softmax_scale", tap="mla.attn", candidates={v.split("=", 1)[1]: v for v in scales})
    choice("mla_gate_input", "mla.gate_input", metric="exact")
    choice("mla_gate_round", "mla.gated", metric="exact", margin=1.5)
    limited = [layer for layer in range(runner.c.num_hidden_layers) if any(runner.c.swiglu_limits(layer, "vllm"))]
    choice("swiglu_limit", "mlp.act", layers=limited, metric="exact", margin=1.5,
           note="D2: shared-expert SwiGLU on upstream's own gate/up in the layers with a configured limit (few "
                "elements reach it: see clamp); emulated_mlp_rel_l2 is the whole MoE (routed + shared) in the "
                "upstream_fp8 arm")
    r.decisions["swiglu_limit"]["emulated_mlp_rel_l2"] = {
        mode: r.worst("emulated.mlp", f"swiglu_limit={mode}", layers=limited) for mode in doc["swiglu_limit"][1]}
    r.decide("positions", tap="positions", candidates={mode: f"positions={mode}" for mode in sources.POSITION_MODES},
             metric="exact", note="D3: image probes; text-only probes are identical under both")
    if any(row["tap"] == "mtp.mixed" for row in r.rows):
        choice("mtp_concat", "mtp.mixed")
        choice("mtp_main_hidden", "mtp.main_hidden", metric="exact")
    return r.decisions


def parse_layers(text: str, total: int) -> list[int]:
    if text == "all":
        return list(range(total))
    if text == "none":
        return []
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def logits_agreement(log_other, log_base, keep=None) -> dict:
    """KL(base || other) and top-1 agreement per row, optionally over a subset of rows."""
    kl = (log_base.exp() * (log_base - log_other)).sum(-1)
    same = (log_other.argmax(-1) == log_base.argmax(-1)).float()
    if keep is not None:
        kl, same = kl[keep], same[keep]
    return {"kl_mean": kl.mean().item(), "kl_max": kl.max().item(), "top1": same.mean().item(), "rows": len(kl)}


def self_noise(base: Capture, other: Capture) -> dict:
    """Control (b): the pinned backend against itself. ``other`` is a capture of the same probes that differs
    only in how the engine ran them (chunked prefill); the result is the backend's own drift per window
    boundary and its end-to-end logits KL / top-1, the floor any free-running comparison sits on."""
    import torch
    result = {"base": str(base.root), "other": str(other.root), "other_prefill": other.plan.get("prefill"),
              "other_engine": other.plan.get("engine"), "probes": {}}
    windows = [w for w in base.windows if w.get("mtp_layer") is None]
    for probe in base.plan["probes"]:
        pid, entry = probe["id"], {"boundaries": {}}
        ids = base.description(pid, windows[0]["id"])["prompt_token_ids"]
        if other.description(pid, windows[0]["id"])["prompt_token_ids"] != ids:
            raise SystemExit(f"probe {pid}: the two captures ran different prompts")
        entry["prefill_rows"] = other.description(pid, windows[0]["id"]).get("prefill_rows")
        for window in windows:
            last = window["layers"][1] - 1
            pair = []
            for capture in (base, other):
                taps = capture.layer(pid, last)
                pair.append(taps.joined(":out.0").float() + taps.joined(":out.1").float())
            entry["boundaries"][str(last)] = ((pair[1] - pair[0]).norm() / pair[0].norm()).item()
        final = windows[-1]["id"]
        logs = [capture.taps(pid, final, "lm").joined(":logits").float().log_softmax(-1) for capture in (base, other)]
        entry["logits"] = logits_agreement(logs[1], logs[0])
        types = torch.tensor(token_types(ids))
        if types.any():
            entry["logits"]["text_rows"] = logits_agreement(logs[1], logs[0], types == 0)
        result["probes"][pid] = entry
    return result


def select_layers(capture, text: str, total: int) -> list[int]:
    """The requested layers. A requested layer whose capture window is missing is a failure, never a
    skip: verdicts must not quietly rest on fewer layers than were asked for (review #1491 I1)."""
    layers = parse_layers(text, total)
    missing = sorted({capture.window(layer)["id"] for layer in layers if not capture.has(capture.window(layer)["id"])})
    if missing:
        raise SystemExit(f"capture has no manifest for window(s) {missing} needed by --layers {text}")
    return layers


def chain_possible(layers) -> bool:
    """The free-running chain feeds each layer the previous one's output, so it needs every layer from 0
    on with no gap."""
    return bool(layers) and list(layers) == list(range(len(layers)))


def run(a) -> dict:
    import torch
    capture = Capture(a.capture)
    config = model.load_config(a.snapshot)
    device = torch.device(a.device)
    checkpoint = model.Checkpoint(a.snapshot, device)
    base = sources.Numerics.parse(a.numerics)
    model.configure_f32()
    model.ATTENTION_TILED = False
    if device.type == "cuda":
        # A Spark's GPU memory is the host's memory: fail in torch before the host runs out.
        index = torch.cuda.current_device() if device.index is None else device.index
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_memory_gib * 2**30 / total), index)
    runner = Runner(capture, checkpoint, config, base, device)
    layers = select_layers(capture, a.layers, config.num_hidden_layers)
    probes = [probe for probe in capture.plan["probes"] if a.probes is None or probe["id"] in a.probes.split(",")]
    grids = image_grids(capture)
    media = {probe["id"] for probe in probes if probe["id"] in grids}
    first_window = capture.windows[0]["id"]

    # D3: positions from the token types and image grids under both modes, against upstream's positions
    positions = {}
    for probe in probes:
        description = capture.description(probe["id"], first_window)
        up = capture.taps(probe["id"], first_window, "model").get(":positions")
        positions[probe["id"]] = {"upstream": up.to(device)}
        types = token_types(description["prompt_token_ids"])
        for mode in sources.POSITION_MODES:
            ours = model.mrope_positions(mode, types, grids.get(probe["id"], ()), merge=config.vision["spatial_merge_size"])
            positions[probe["id"]][mode] = ours.to(device)
            if probe["id"] in media:
                runner.add("positions", probe["id"], None, f"positions={mode}", ours, up)
            elif mode == "vllm":
                runner.identity("text positions are 0..T-1 on all three axes", probe["id"], None, ours, up)

    def write(stage):
        return write_results(Path(a.out), runner, media, base, layers, probes, stage)

    chain = a.chain and chain_possible(layers)
    first_limited = min((i for i in range(config.num_hidden_layers) if any(config.swiglu_limits(i, "vllm"))),
                        default=config.num_hidden_layers)
    other_limit = next(mode for mode in sources.NUMERICS_DOC["swiglu_limit"][1] if mode != base.swiglu_limit)
    for layer in layers:
        weights = checkpoint.layer(config, layer, experts_on_device=device.type == "cuda")
        checkpoint.close()
        runner.weights = weights
        runner.prepare_layer(layer, weights)
        for probe in probes:
            pid = probe["id"]
            t = capture.layer(pid, layer)
            up_positions = positions[pid]["upstream"]
            with torch.no_grad():
                if config.is_mla(layer):
                    runner.mla_ops(pid, layer, t, weights, media=pid in media)
                else:
                    runner.kda_ops(pid, layer, t, weights)
                if config.is_moe(layer):
                    runner.moe_ops(pid, layer, t, weights)
                else:
                    runner.swiglu_act(pid, layer, t, ".mlp", None)
                runner.block(pid, layer, t, up_positions)
                if a.exact:
                    runner.exact_ops(pid, layer, t)
                if chain:
                    arms = {"reference": (base, up_positions, False, None), "upstream_fp8": (base, up_positions, True, None)}
                    if layer >= first_limited:
                        arms[f"upstream_fp8,swiglu_limit={other_limit}"] = (
                            replace(base, swiglu_limit=other_limit), up_positions, True, "upstream_fp8")
                    if pid in media:
                        arms["upstream_fp8,positions=hf"] = (base, positions[pid]["hf"], True, "upstream_fp8")
                    runner.chain_step(pid, layer, t, arms)
        runner.weights = runner.emulated_weights = runner.emulation = None
        weights.clear()
        del weights
        gc.collect()        # a layer's expert stores are tens of GiB: never wait for the collector
        peak = ""
        if device.type == "cuda":
            torch.cuda.empty_cache()
            peak = (f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                    f"held {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
            torch.cuda.reset_peak_memory_stats()
        print(f"layer {layer}: {len(runner.report.rows)} rows{peak}", flush=True)

    last = config.num_hidden_layers - 1
    if layers and layers[-1] == last:
        outer = {name: checkpoint.weight(name) for name in model.OUTER_NAMES}
        window = capture.window(last)["id"]
        for probe in probes:
            pid = probe["id"]
            with torch.no_grad():
                types = torch.tensor(token_types(capture.description(pid, first_window)["prompt_token_ids"]))
                runner.finish(pid, outer, capture.taps(pid, window, "model"),
                              capture.taps(pid, window, "lm").get(":logits"), (types == 0) if pid in media else None)
        del outer

    write("decoder")    # an hour of replays is on disk before the later stages start

    drafter = next((w for w in capture.windows if w.get("mtp_layer") is not None and capture.has(w["id"])), None)
    if a.mtp and drafter is not None:
        layer = drafter["mtp_layer"]
        outer = {name: checkpoint.weight(name) for name in model.OUTER_NAMES}
        weights = checkpoint.layer(config, layer, experts_on_device=device.type == "cuda")
        checkpoint.close()
        runner.weights = weights
        runner.prepare_layer(layer, weights)
        for probe in probes:
            pid = probe["id"]
            with torch.no_grad():
                runner.mtp_ops(pid, capture.taps(pid, drafter["id"], f"mtp.model.layers.{layer}"),
                               capture.taps(pid, drafter["id"], "model"), outer)
        print(f"mtp layer {layer}: {len(runner.report.rows)} rows", flush=True)
        runner.weights = runner.emulated_weights = runner.emulation = None
        del weights, outer
        gc.collect()

    if a.vision and media:
        vision_weights = {name: checkpoint.weight(name) for name in vision.contract(config.vision, config.hidden_size)}
        for probe in probes:
            outer = capture.taps(probe["id"], first_window, "vl")
            if ".visual:in.0" not in outer:
                continue
            with torch.no_grad():
                pixels, grid = outer.get(".visual:in.0", device).float(), outer.get(".visual:in.grid_thw")
                with model.observing() as taps:
                    features = vision.encode(vision_weights, pixels, grid, config.vision)
                runner.add("vision.tower", probe["id"], None, "default", features, outer.get(".visual:out", device))
                # Upstream's tower runs in BF16 end to end. Each reference block on upstream's own previous
                # block output isolates the block; the free-running rows show the BF16 drift adding up.
                if ".visual.patch_embed:out" in outer:
                    runner.add("vision.patch", probe["id"], None, "default", taps["vision.patch"].to(device),
                               outer.get(".visual.patch_embed:out", device))
                    cos, sin, frames = vision.block_inputs(grid, config.vision, device)
                    depth = config.vision["depth"]
                    for index in range(depth):
                        block_up = outer.get(f".visual.blocks.{index}:out", device).squeeze(1)
                        runner.add("vision.block_chain", probe["id"], index, "default",
                                   taps[f"vision.block.{index}"].to(device), block_up)
                        if index:
                            previous = outer.get(f".visual.blocks.{index - 1}:out", device).squeeze(1).float()
                            runner.add("vision.block", probe["id"], index, "default",
                                       vision.block(previous, vision_weights, index, config.vision, cos, sin, frames), block_up)
                    runner.add("vision.merger", probe["id"], None, "default",
                               vision.merge(block_up.float(), vision_weights, config.vision), outer.get(".visual:out", device))
                runner.add("vision.projector", probe["id"], None, "default",
                           vision.project(vision_weights, outer.get(".linear_proj:in.0", device).float()),
                           outer.get(".linear_proj:out", device))

    result = write("complete")
    for switch, decision in sorted(result["decisions"].items()):
        print(f"{switch}: {decision['verdict']} (decisive={decision['decisive']}) {decision['scores']}", flush=True)
    return result


def write_results(out: Path, runner: Runner, media, base, layers, probes, stage: str) -> dict:
    """compare.json (every row) and verdicts.json (decisions and summaries) for the stages run so far."""
    decisions = decide(runner, media)
    dtypes = {name: sorted(values) for name, values in sorted(runner.dtypes.items())}
    extra = {
        "item": 514, "checkpoint": sources.CHECKPOINT, "revision": sources.REVISION, "image": sources.VLLM_IMAGE,
        "stage": stage, "base_numerics": base.as_dict(), "layers": layers, "probes": [probe["id"] for probe in probes],
        "identities": runner.identities, "clamp": runner.clamp, "logits": runner.logits, "kl_limits": KL_LIMITS,
        "route_ties": runner.route_ties, "findings": runner.findings, "dtypes": dtypes,
    }
    by_layer: dict = {}
    for row in runner.report.rows:      # worst probe per layer and sublayer, for the control table
        family = row["tap"].split(".")[0]
        if family in ("exact", "emulated", "block") and "rel_l2" in row and row["variant"] != "swiglu_limit=none":
            cell = by_layer.setdefault(str(row["layer"]), {})
            cell[row["tap"]] = max(cell.get(row["tap"], 0.0), row["rel_l2"])
    extra["by_layer"] = by_layer
    result = runner.report.write(out / "compare.json", extra=extra)
    (out / "verdicts.json").write_text(json.dumps({
        "stage": stage, "decisions": decisions, "logits": runner.logits, "dtypes": dtypes, "clamp": runner.clamp,
        "route_ties": runner.route_ties, "findings": runner.findings,
        "identities_failed": [row for row in runner.identities if not row["equal"]],
        "identities": len(runner.identities), "by_layer": by_layer, "summary": result["summary"]},
        indent=1, sort_keys=True) + "\n")
    return {**result, "decisions": decisions}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--self-noise", type=Path, metavar="CAPTURE",
                        help="only compare --capture with this second capture of the same probes (the backend "
                             "against itself); writes self_noise.json and needs no snapshot")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu-memory-gib", type=float, default=48.0,
                        help="torch refuses GPU allocations beyond this (unified-memory hosts)")
    parser.add_argument("--layers", default="all", help="'all', 'none' (MTP and vision only) or FIRST-LAST")
    parser.add_argument("--probes", help="comma-separated probe ids (default all)")
    parser.add_argument("--numerics", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--no-chain", dest="chain", action="store_false", help="skip the free-running chain")
    parser.add_argument("--no-vision", dest="vision", action="store_false")
    parser.add_argument("--no-mtp", dest="mtp", action="store_false")
    parser.add_argument("--no-exact", dest="exact", action="store_false", help="skip the full-precision control")
    a = parser.parse_args(argv)
    if a.self_noise:
        result = self_noise(Capture(a.capture), Capture(a.self_noise))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "self_noise.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        for pid, entry in result["probes"].items():
            print(f"{pid}: {entry['logits']} boundaries {entry['boundaries']}", flush=True)
        return 0
    if a.snapshot is None:
        parser.error("--snapshot is required")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
