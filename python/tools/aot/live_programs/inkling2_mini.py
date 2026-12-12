"""Zero-waste ``*_live`` decode programs for Inkling 2 Mini (#650).

Namespace ``inkling2_mini`` (``--live-rows inkling2_mini``; opt-in, not in the default
``CUTEAFD_LIVE_ROW_FAMILIES`` until Inkling 2 Mini qualifies): without it Mini exports are
unchanged. Never Inkling 2 Small (geometry ``inkling2``, namespace ``inkling2``).

The twins of every program the monolithic 48-visit bucketed decode/verify graph launches
(``cuteafd-daemon`` ``families/inkling2_mini/live.rs``), already in the worklist from
``export_b12x_dsv4_aot``'s Mini programs, at the ``DECODE_ROWS <= 64`` decode capacity:

- decode attention ``m64`` for every non-BMS record: local ``bf16``/``i8`` and global
  ``bf16``/``fp8``/``i8``/``i8:i4``/``i4`` (the integer entries come from
  ``export_b12x_p3d_k3``), never a prefill route and never ``m128`` (wide decode stays exact);
- the fused per-visit glue: fast norm, AttnRes + norm, fast loop blend norm, residual pair
  norm, attention cross-pass pair norm, the loop controller (down, up), the fused
  attention-input projections, ``attn_prep`` (local ``bf16``, global ``fp8``/``bf16``,
  replay and strided), the post-attention and post-MLP FIR residuals, the ``rows <= 64``
  router and the BF16 output gate;
- the integer-KV attention input (records ``attn_prep`` does not fuse: SWA ``i8`` and
  global ``i8``/``i8:i4``/``i4``): BF16 clips, the BF16 value norm, the BF16-input KV
  writers and the ``h1024`` strided and replay FIR (family ``inkling2``);
- the expert input quantizer;
- the shared BF16 projection twins (``_shared.append_live_twins``): the output projection
  ``k3072_n2304`` and the router logits ``k2304_n128_f32``, never the relative-bias
  ``k64_n1024`` projection (its documented exception keeps the exact program).

Not twinned, because the bucketed graph never launches them: the stock ``loop_pair_norm``,
``loop_blend_norm`` and ``residual_*`` producers, the ``h2304`` FIR (post-attention and
post-MLP FIR are fused), F32 producers, the BF16/FP8 KV writers (``attn_prep`` packs those),
``fast_router`` (above 64 rows) and every BMS writer, reader or seal (``on`` refuses BMS).

A twin is the exact entry's own ``functools.partial`` with ``live_rows=True``: the exact
operands plus a trailing ``live_rows_ptr`` and the same scalars; the bucket ``rows`` still
picks every route, ``*live_rows_ptr`` only bounds trip counts, row skips and masked stores.
"""

from __future__ import annotations

from functools import partial
import re

from live_programs import LiveExportContext
from live_programs._shared import append_live_twins

FAMILY = "inkling2_mini"
# Non-BMS record tags (``kv_format.replace(":", "_")``); BMS ``i4m`` / ``i8_i4m`` never match.
GLOBAL_TAGS = "bf16|fp8|i8|i8_i4|i4"
LOCAL_TAGS = "bf16|i8"
INTEGER_TAGS = "i8|i8_i4|i4"
ATTENTION = re.compile(
    rf"^(local_attention_decode_({LOCAL_TAGS})|global_attention_decode_({GLOBAL_TAGS}))_v2_m64$")
PRODUCERS = re.compile(
    r"^(fast_norm_h2304_bf16|residual_norm_q[13]_c5|loop_blend_norm_fast_s(1|3|3_bcast)|residual_pair_norm_s1"
    r"|attn_cross_pair_norm(_bcast)?|controller_(down|up)|attn_in_proj_(local|global)"
    r"|attn_prep_(local_bf16|global_fp8|global_bf16)_(replay|strided)"
    r"|post_attn_conv_(start|cont)_(replay|strided)|post_mlp_conv_residual_(replay|strided)"
    r"|router_e128_k8|gate_h3072_bf16"
    r"|clip_(local|global)_[qr]_bf16|clip_local_k_bf16|norm_v_h8_d128_bf16"
    rf"|kv_pack_({INTEGER_TAGS})_bf16_v2)$")
# The integer-KV K/V convolutions: static (local) and dynamic (global) ``h1024`` FIR.
FIR = re.compile(r"^conv_(static|dynamic)_h1024_f32_(strided|replay)$")
QUANT = "expert_input_quant"
# Shared BF16 projections the graph launches at bucket rows: ``(K, N, output)``.
BF16_SHAPES = frozenset({(3072, 2304, "bf16"), (2304, 128, "f32")})


def decode_entry(family: str, suffix: str, op: str, params: dict) -> bool:
    """Whether an exact worklist entry has an Inkling 2 Mini family live twin."""
    if params.get("live_rows") or suffix.endswith("_live"):
        return False
    if family == "inkling2":
        return op in ("convolution_strided", "convolution_replay") and FIR.fullmatch(suffix) is not None
    if family != FAMILY:
        return False
    if op == "attention":
        return params.get("route") == "decode" and ATTENTION.fullmatch(suffix) is not None
    if op == QUANT:
        return suffix == QUANT
    return PRODUCERS.fullmatch(suffix) is not None


def is_section_projection(entry) -> bool:
    """Whether a shared worklist entry is one of the Mini graph's BF16 projections."""
    family, suffix, op, _params, _factory = entry
    if op != "bf16_projection" or family != "draft_bf16":
        return False
    match = re.fullmatch(r"k(\d+)_n(\d+)(_f32)?", suffix)
    return match is not None and (int(match.group(1)), int(match.group(2)),
                                  "f32" if match.group(3) else "bf16") in BF16_SHAPES


def _twin_factory(name: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **{**factory.keywords, "live_rows": True})


def inkling2_mini_live_twins(work) -> list:
    """The family ``*_live`` twins of the exact Inkling 2 Mini entries in ``work``, deduplicated."""
    present = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if not decode_entry(family, suffix, op, params) or (family, f"{suffix}_live") in present:
            continue
        present.add((family, f"{suffix}_live"))
        out.append((family, f"{suffix}_live", op, {**params, "live_rows": True},
                    _twin_factory(f"{family}_{suffix}", factory)))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append the Inkling 2 Mini graph twins when the export carries the ``inkling2_mini`` geometry."""
    if FAMILY not in ctx.geometries:
        return
    work += inkling2_mini_live_twins(work)
    append_live_twins(work, is_section_projection)
