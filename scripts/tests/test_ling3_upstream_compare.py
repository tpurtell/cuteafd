"""L1b adapter self-test: a teacher built from the reference under known numerics, written under the
upstream tap names and layouts, must be read back by ``upstream_compare`` as exactly those numerics."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from families.ling3 import sources

try:
    import torch
    import torch.nn.functional as F
    from families.ling3 import model, upstream_compare as uc
    from test_ling3_reference import _tiny, _weights
except ImportError:  # pragma: no cover - host gate venv without torch
    torch = None

container = pytest.mark.container_torch
ROWS = 70


def bf(x):
    return x.to(torch.bfloat16)


class Handle:
    def __init__(self, tensors):
        self.tensors = tensors

    def keys(self):
        return list(self.tensors)

    def get_tensor(self, name):
        return self.tensors[name]


def teacher(c, w, layer, hidden, residual, positions, n: sources.Numerics, fp8: "uc.UpstreamFp8"):
    """One layer as the pinned backend stores it: BF16 tensors, upstream layouts and its FP8 linears."""
    t, heads = {}, c.num_attention_heads
    lin = lambda x, name: fp8(x.float(), w[name])        # registered FP8 matrices go the upstream way
    t[":in.0"], t[":in.1"] = hidden, positions
    total = hidden if residual is None else bf(hidden.float() + residual.float())
    x = bf(model.norm(total.float(), w["input_layernorm.weight"], c.rms_norm_eps))
    if residual is None:
        t[".input_layernorm:out"] = x
    else:
        t[":in.2"], t[".input_layernorm:out.0"], t[".input_layernorm:out.1"] = residual, x, total
    rows = len(x)
    if c.is_mla(layer):
        p = ".self_attn"
        eps = c.rms_norm_eps
        qa = bf(lin(x, "attention.q_a_proj.weight"))
        kv_c, k_pe = bf(lin(x, "attention.kv_a_proj_with_mqa.weight")).split([c.kv_lora_rank, c.qk_rope_head_dim], -1)
        q_latent = bf(model.latent_norm(qa.float(), w["attention.q_a_layernorm.weight"], eps, n))
        kv_latent = bf(model.latent_norm(kv_c.float(), w["attention.kv_a_layernorm.weight"], eps, n))
        t[p + ".q_a_layernorm:in.0"], t[p + ".q_a_layernorm:out"] = qa, q_latent
        t[p + ".kv_a_layernorm:in.0"], t[p + ".kv_a_layernorm:out"] = kv_c, kv_latent
        qb = bf(lin(q_latent, "attention.q_b_proj.weight"))
        t[p + ".q_b_proj:out.0"] = qb
        q = qb.reshape(rows, heads, c.qk_head_dim).clone()
        q_pe, k_pe = q[..., c.qk_nope_head_dim:].clone(), k_pe[:, None].clone()
        cos, sin = model.mrope_phase(positions, c, n)
        if n.rope_pairing == "interleaved":
            q_rot, k_rot = (bf(uc.rotate_bf16_products(v.float(), cos, sin)) for v in (q_pe, k_pe))
        else:
            q_rot, k_rot = (bf(model.rotate_split_half(v.float(), cos, sin)) for v in (q_pe, k_pe))
        t[p + ".rotary_emb:in.0"], t[p + ".rotary_emb:in.1"], t[p + ".rotary_emb:in.2"] = positions, q_pe, k_pe
        t[p + ".rotary_emb:out.0"], t[p + ".rotary_emb:out.1"] = q_rot, k_rot
        q[..., c.qk_nope_head_dim:] = q_rot
        kvb = bf(lin(kv_latent, "attention.kv_b_proj.weight"))
        t[p + ".kv_b_proj:out.0"] = kvb
        t[p + ".mla_attn.mla_attn:in.0"], t[p + ".mla_attn.mla_attn:in.1"], t[p + ".mla_attn.mla_attn:in.2"] = q, kv_latent, k_rot
        k_nope, v = kvb.float().reshape(rows, heads, -1).split([c.qk_nope_head_dim, c.v_head_dim], -1)
        k = torch.cat((k_nope, k_rot.float().expand(-1, heads, -1)), -1)
        attn = bf(model.causal_attention(q.float(), k, v, torch.ones(rows, heads, 1), model.mla_softmax_scale(c, n)))
        t[p + ".mla_attn.mla_attn:out"] = attn
        gate_in = x if n.mla_gate_input == "normed" else total
        logits = bf(lin(gate_in, "attention.g_proj.weight"))
        t[p + ".g_proj:in.0"], t[p + ".g_proj:out.0"] = gate_in, logits
        gate = model.mla_gate(logits.float(), n)
        gated = bf(attn.float().reshape(rows, heads, -1) * gate[:, :, None]).reshape(rows, -1)
        attn_out = bf(lin(gated, "attention.dense.weight"))
        t[p + ".dense:in.0"], t[p + ".dense:out.0"] = gated, attn_out
    else:
        dim, width = c.head_dim, heads * c.head_dim
        qkv = bf(torch.cat([lin(x, f"attention.{name}_proj.weight") for name in "qkv"], -1))
        t[".self_attn.qkv_proj:out.0"] = qkv
        conv = []
        for index, name in enumerate("qkv"):
            call = "" if index == 0 else f"#{index}"
            source = qkv[:, index * width:(index + 1) * width]
            weight = w[f"attention.{name}_conv1d.weight"].reshape(width, -1)
            y, _ = model.short_conv(source.float(), weight.reshape(width, 1, -1))
            y = bf(y) if n.kda_conv_round == "bf16" else y
            conv.append(y)
            t["/causal_conv1d_fn:in.0" + call], t["/causal_conv1d_fn:in.1" + call] = source.t().contiguous(), weight
            t["/causal_conv1d_fn:out" + call] = y.t().contiguous()
            t[f"/chunk_kda:in.{name}"] = y.reshape(1, rows, heads, dim)
        raw = bf(lin(x, "attention.f_proj.weight"))
        g = model.kda_decay(raw.float().reshape(rows, heads, dim), w["attention.dt_bias"].reshape(heads, dim),
                            w["attention.A_log"], c, n)
        t["/fused_kda_gate:in.0"], t["/fused_kda_gate:in.1"] = raw, w["attention.A_log"].reshape(1, 1, heads, 1)
        t["/fused_kda_gate:in.g_bias"], t["/fused_kda_gate:out"], t["/chunk_kda:in.g"] = w["attention.dt_bias"], g, g[None]
        logits = bf(F.linear(x.float(), w["attention.b_proj.weight"]))
        beta = model.kda_beta_gate(logits, n)
        t[".self_attn.b_proj:out.0"], t["/chunk_kda:in.beta"] = logits, beta[None]
        q, k, v = (y.float().reshape(rows, heads, dim) for y in conv)
        normalized = []
        for call, value in (("", q), ("#1", k)):
            out = model._round(model.l2_normalize(value, n.kda_l2_eps), n.kda_qk_round)
            normalized.append(out)
            t["/l2norm_fwd:in.x" + call] = bf(value)
            t["/l2norm_fwd:out" + call] = bf(out) if n.kda_qk_round == "bf16" else out
        o, state = model.kda_chunked(normalized[0] * dim ** -0.5, normalized[1], v, g, beta)
        t["/chunk_kda:in.initial_state"] = torch.zeros(1, heads, dim, dim) + 0.0
        t["/chunk_kda:out.0"], t["/chunk_kda:out.1"] = bf(o)[None], state.transpose(1, 2)[None]
        gate_logits = bf(lin(x, "attention.g_proj.weight"))
        gated = bf(model.kda_gated_norm(bf(o).float(), gate_logits.float().reshape(rows, heads, dim),
                                        w["attention.o_norm.weight"], c, n))
        t[".self_attn.g_proj:in.0"], t[".self_attn.g_proj:out.0"] = x, gate_logits
        t[".self_attn.o_norm:in.0"], t[".self_attn.o_norm:in.1"] = bf(o)[None], gate_logits.reshape(rows, heads, dim)
        t[".self_attn.o_norm:out"] = gated[None]
        attn_out = bf(lin(gated.reshape(rows, width), "attention.o_proj.weight"))
        t[".self_attn.o_proj:in.0"], t[".self_attn.o_proj:out.0"] = gated.reshape(rows, width), attn_out
    mid = bf(total.float() + attn_out.float())
    mlp_x = bf(model.norm(mid.float(), w["post_attention_layernorm.weight"], c.rms_norm_eps))
    t[".post_attention_layernorm:in.0"], t[".post_attention_layernorm:in.1"] = attn_out, total
    t[".post_attention_layernorm:out.0"], t[".post_attention_layernorm:out.1"] = mlp_x, mid
    routed_limit, shared_limit = c.swiglu_limits(layer, n.swiglu_limit)

    def swiglu_mlp(prefix, tap, limit):
        gate_up = bf(torch.cat((lin(mlp_x, prefix + "gate_proj.weight"), lin(mlp_x, prefix + "up_proj.weight")), -1))
        act = uc.upstream_swiglu(*gate_up.chunk(2, -1), limit, c.swiglu_limits(layer, "vllm")[1] is not None
                                        and tap.endswith("shared_experts"))
        down = bf(lin(act, prefix + "down_proj.weight"))
        t[tap + ".act_fn:in.0"], t[tap + ".act_fn:out"], t[tap + ".down_proj:out.0"] = gate_up, act, down
        return down

    if c.is_moe(layer):
        logits = F.linear(mlp_x.float(), w["mlp.gate.weight"])
        ids, weights = model.route_logits(logits, w["mlp.gate.expert_bias"], c)
        t[".mlp.gate:out.0"], t["/select_experts:out.0"], t["/select_experts:out.1"] = logits, weights, ids.int()
        shared = swiglu_mlp("mlp.shared_experts.", ".mlp.shared_experts", shared_limit)
        t[".mlp.shared_experts:in.0"], t[".mlp.shared_experts:out"] = mlp_x, shared
        # FP8 linears, BF16 storage and the routed kernel's rounding, as upstream
        with uc.exact_arithmetic(swiglu=uc.ROUTED_SWIGLU):
            routed = model.routed_experts(mlp_x.float(), ids, weights, fp8.experts(w["experts"]), c, routed_limit)
        update = bf(routed + shared.float())
        t[".mlp.experts:out"] = update
    else:
        update = swiglu_mlp("mlp.", ".mlp", None)
    t[".mlp:out"], t[":out.0"], t[":out.1"] = update, update, mid
    return t


def replay(numerics, layers=(4, 5, 6, 7), seed=21, base=None):
    """Run the adapter's per-layer replays against a teacher chain and return its decisions."""
    c = _tiny()
    runner = uc.Runner(None, None, c, base or sources.Numerics(), torch.device("cpu"))
    generator = torch.Generator().manual_seed(seed)
    hidden, residual = bf(torch.randn(ROWS, c.hidden_size, generator=generator) * 2), None
    positions = model.mrope_positions("vllm", [0] * 6 + [1] * 32 + [0] * (ROWS - 38), image_grids=[(1, 8, 16)])
    previous = model.ATTENTION_TILED
    model.ATTENTION_TILED = False
    try:
        for layer in layers:
            w = _weights(c, layer)
            runner.weights = w
            runner.prepare_layer(layer, w)
            tensors = teacher(c, w, layer, hidden, residual, positions, numerics, runner.emulation)
            taps = uc.Taps(Handle({f"model.layers.{layer}{name}": value for name, value in tensors.items()}),
                           f"model.layers.{layer}", [f"model.layers.{layer}{name}" for name in tensors])
            if c.is_mla(layer):
                runner.mla_ops("probe", layer, taps, w, media=True)
            else:
                runner.kda_ops("probe", layer, taps, w)
            if c.is_moe(layer):
                runner.moe_ops("probe", layer, taps, w)
            else:
                runner.swiglu_act("probe", layer, taps, ".mlp", None)
            runner.block("probe", layer, taps, positions)
            runner.exact_ops("probe", layer, taps)
            hidden, residual = tensors[":out.0"], tensors[":out.1"]
    finally:
        model.ATTENTION_TILED = previous
    return runner, uc.decide(runner, {"probe"})


UPSTREAM_LIKE = dict(kda_conv_round="bf16", kda_qk_round="bf16", mla_gate_round="bf16", rope_phase_round="bf16")
OPPOSITE = dict(swiglu_limit="none", kda_gate="softplus", kda_beta="bf16", kda_onorm_gate="silu",
                mla_norm_round="bf16", mla_gate_input="residual", rope_pairing="half", mrope_layout="sections",
                mla_softmax_scale=8 ** -0.5)
# Replays vary one switch around the base numerics, so a switch sharing a tap with another is tested alone.
EPSILONS = dict(kda_l2_eps=1e-5, kda_qk_round="bf16", kda_onorm_eps=1e-5)


# kda_l2_eps at its default: 1e-6 and 1e-12 only differ on near-zero vectors, which this small chain may lack.
SHARED_TAP = {id(EPSILONS): ("kda_qk_round",), id(OPPOSITE): ("rope_pairing", "mrope_layout", "kda_l2_eps"),
              id(UPSTREAM_LIKE): ("kda_l2_eps",)}


@container
@pytest.mark.parametrize("settings", [UPSTREAM_LIKE, OPPOSITE, EPSILONS], ids=["upstream-like", "opposite", "epsilons"])
def test_adapter_reads_back_the_teachers_numerics(settings):
    numerics = sources.Numerics(**settings)
    runner, decisions = replay(numerics)
    expected = {**numerics.as_dict(), "kda_onorm_eps": str(numerics.kda_onorm_eps), "kda_l2_eps": f"{numerics.kda_l2_eps:g}"}
    expected["mla_softmax_scale"] = ("qk_head_dim" if numerics.mla_softmax_scale == "qk_head_dim"
                                     else f"{numerics.mla_softmax_scale:.6g}")
    skip = {"mtp_main_hidden", "mtp_concat"}                       # no MTP layer in this chain
    if numerics.rope_pairing == "half":
        skip.add("rope_phase_round")                               # the product replay is the interleaved kernel
    if numerics.kda_l2_eps != 1e-6:
        skip.add("kda_qk_round")                                   # its rows use the base epsilon
    for switch, value in expected.items():
        if switch in skip:
            continue
        decision = decisions[switch]
        # A replay varies one switch around the base numerics. A verdict is decisive only when its best
        # candidate is within the tap's tolerance, which fails (correctly: "not distinguishable") when
        # another switch on the same tap is off its base value. A decisive verdict is never wrong.
        if decision["decisive"]:
            assert decision["verdict"] == str(value), (switch, decision)
        if (settings is UPSTREAM_LIKE or switch in settings) and switch not in SHARED_TAP.get(id(settings), ()):
            assert decision["decisive"], (switch, decision)
    assert all(row["equal"] for row in runner.identities)
    assert not runner.route_ties and {entry["layer"] for entry in runner.clamp} == {6, 7}


@container
def test_upstream_fp8_arm_explains_the_block_difference():
    # a base that keeps F32 where upstream rounds (the defaults before the L1b freeze)
    runner, _ = replay(sources.Numerics(**UPSTREAM_LIKE), base=sources.Numerics(**{name: "f32" for name in UPSTREAM_LIKE}))
    report = runner.report
    for name in ("kda.g_proj", "kda.o_proj", "mla.dense", "moe.shared_down"):
        assert report.worst("linear.fp8", f"{name}:upstream_fp8", "exact") > 0.99
        assert report.worst("linear.fp8", f"{name}:reference") > 10 * report.worst("linear.fp8", f"{name}:upstream_fp8")
    # the reference arm sees upstream's weight re-quantization and FP8 activations; the upstream_fp8 arm does not
    for tap, variant in (("attn", "default"), ("mlp", "swiglu_limit=vllm"), ("layer", "default")):
        assert report.worst(f"emulated.{tap}", variant) < report.worst(f"block.{tap}", variant)
    assert report.worst("block.layer", "default") > 2 * report.worst("emulated.layer", "default")
    # The control, run with the upstream-matched switches as base: with the full precision flow every
    # sublayer is at BF16 noise, far below the emulated arm. With a base that rounds elsewhere it is not.
    matched = replay(sources.Numerics(**UPSTREAM_LIKE), base=sources.Numerics(**UPSTREAM_LIKE))[0].report
    for tap in ("exact.attn_pre", "exact.attn_post", "exact.attn_kernel", "exact.attn", "exact.mlp", "exact.layer"):
        assert max(row["rel_l2"] for row in matched.rows
                   if row["tap"] == tap and not row["variant"].startswith("routed_swiglu=")) < 4e-3, tap
    # the teacher's routed experts round once from F32 (as measured upstream): the other roundings stand out
    for style in ("kernel", "fused_fp8"):
        assert matched.worst("exact.mlp", f"routed_swiglu={style}") > 4e-3, style
    assert matched.worst("exact.layer", "default") < 0.5 * matched.worst("emulated.layer", "default")
    assert report.worst("exact.attn", "default") > 2 * matched.worst("exact.attn", "default")
    # with every rounding point reproduced, the shared expert is bit-identical: what remains above is rounding
    assert report.worst("emulated.shared_exact", "default", "exact") == 1.0 > report.worst("emulated.shared", "default", "exact")
    assert report.worst("norm.attn_x", "bf16_residual", "exact") == 1.0 > report.worst("norm.attn_x", "default", "exact")


@container
def test_fp8_arithmetic_helpers():
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(3, 200, generator=generator) * 7
    q = uc.fp8_activations(x)
    assert q.shape == x.shape and (q - x).abs().max() <= x.abs().max() / 8      # three mantissa bits
    assert torch.equal(uc.fp8_activations(q), q)                                # idempotent
    weight = torch.randn(130, 200, generator=generator)
    again = uc.requantize_pow2(weight)
    assert again.shape == weight.shape and torch.equal(uc.requantize_pow2(again), again)
    assert 0 < ((again - weight).norm() / weight.norm()) < 0.05
    fp8 = uc.UpstreamFp8(F.linear)
    fp8.register(weight)
    torch.testing.assert_close(fp8(x, weight), F.linear(q, again))
    other = torch.randn(4, 200, generator=generator)
    assert torch.equal(fp8(x, other), F.linear(x, other))                       # unregistered: untouched
    # a packed FP8 expert store is re-quantized once and gives the same matrices as the per-call path
    packed = [torch.stack([uc.requantize_pow2_parts(torch.randn(130, 200, generator=generator) * 1.7)[i] for _ in range(3)])
              for _ in range(3) for i in (0, 1)]
    scales = [p * 1.3 if p.dtype == torch.float32 else p for p in packed]       # scales that are not powers of two
    store = model.FP8ExpertStore(scales[0], scales[2], scales[4], scales[1], scales[3], scales[5])
    fast = fp8.experts(store).get(1, "cpu")
    slow = tuple(uc.requantize_pow2(w) for w in store.get(1, "cpu"))
    assert all(torch.equal(a, b) for a, b in zip(fast, slow)) and not torch.equal(fast[0], store.get(1, "cpu")[0])
    # the re-quantized copy (about 8 GB a layer on the real model) dies with its wrapper, without the collector
    import gc
    import weakref
    wrapped = fp8.experts(store)
    alive = weakref.ref(wrapped.packed)
    gc.disable()
    try:
        del wrapped
        assert alive() is None
    finally:
        gc.enable()


@container
def test_reference_taps_are_off_by_default_and_collect_when_observing():
    c = _tiny()
    w = _weights(c, 4)
    x = torch.randn(9, c.hidden_size, generator=torch.Generator().manual_seed(2))
    assert model.TAPS is None
    plain = model.block_forward(x, w, c, 4, None)[0]
    with model.observing() as taps:
        observed = model.block_forward(x, w, c, 4, None)[0]
        assert model.TAPS is not None
    assert model.TAPS is None and torch.equal(plain, observed)
    assert {"kda.gated", "moe.ids", "moe.shared", "layer.out"} <= set(taps)
    assert torch.equal(taps["layer.out"], plain)


@container
@pytest.mark.parametrize("concat,main", [("embed_first", "final_norm"), ("hidden_first", "pre_norm")])
def test_adapter_reads_back_the_mtp_wiring(concat, main):
    from test_ling3_reference import _outer
    c = _tiny()
    layer, numerics = c.mtp_index, sources.Numerics(mtp_concat=concat, mtp_main_hidden=main, **UPSTREAM_LIKE)
    w, outer = _weights(c, layer), _outer(c)
    runner = uc.Runner(None, None, c, sources.Numerics(**UPSTREAM_LIKE), torch.device("cpu"))
    runner.weights = w
    runner.prepare_layer(layer, w)
    generator = torch.Generator().manual_seed(8)
    hidden, residual = (bf(torch.randn(ROWS, c.hidden_size, generator=generator)) for _ in range(2))
    before = bf(hidden.float() + residual.float())
    normed = bf(model.final_hidden(before.float(), outer, c))
    target = {"model.norm:in.0": hidden, "model.norm:in.1": residual, "model.norm:out.0": normed, "model.norm:out.1": before}
    given = (normed if main == "final_norm" else before)[-1:]
    tokens = torch.tensor([5])
    embedded = bf(outer[model.OUTER_NAMES[0]][tokens])
    mixed = bf(model.mtp_mix(embedded.float(), given.float(), w, c, numerics))
    eh = bf(runner.emulation(mixed.float(), w["eh_proj.weight"]))
    positions = torch.full((3, 1), ROWS - 1)
    previous, model.ATTENTION_TILED = model.ATTENTION_TILED, False
    try:
        tensors = teacher(c, w, layer, eh, None, positions, numerics, runner.emulation)
        features = bf(model.norm(tensors[":out.0"].float() + tensors[":out.1"].float(), w["final_layernorm.weight"], c.rms_norm_eps))
        tensors.update({":in.0": tokens, ".enorm:in.0": embedded, ".hnorm:in.0": given, ".eh_proj:in.0": mixed,
                        ".eh_proj:out": eh, ".input_layernorm:in.0": eh, ".final_layernorm:out": features})
        prefix = f"mtp.model.layers.{layer}"
        runner.mtp_ops("probe", uc.Taps(Handle({prefix + k: v for k, v in tensors.items()}), prefix,
                                        [prefix + k for k in tensors]),
                       uc.Taps(Handle(target), "model", list(target)), outer)
    finally:
        model.ATTENTION_TILED = previous
    decisions = uc.decide(runner, {"probe"})
    for switch, value in (("mtp_concat", concat), ("mtp_main_hidden", main)):
        assert decisions[switch]["verdict"] == value and decisions[switch]["decisive"], decisions[switch]
    assert all(row["equal"] for row in runner.identities)
    assert runner.findings == []
    if concat == "embed_first":
        # A drafter whose eh_proj output is not finite (the pinned backend on this release) keeps its wiring
        # rows and contributes nothing else.
        broken = uc.Runner(None, None, c, sources.Numerics(**UPSTREAM_LIKE), torch.device("cpu"))
        broken.weights = w
        broken.prepare_layer(layer, w)
        poisoned = {**tensors, ".eh_proj:out": torch.full_like(eh, float("nan"))}
        broken.mtp_ops("probe", uc.Taps(Handle({prefix + k: v for k, v in poisoned.items()}), prefix,
                                        [prefix + k for k in poisoned]),
                       uc.Taps(Handle(target), "model", list(target)), outer)
        assert [f["tap"] for f in broken.findings] == ["mtp.eh_proj:out"]
        assert {row["tap"] for row in broken.report.rows} == {"mtp.main_hidden", "mtp.mixed"}
        assert uc.decide(broken, {"probe"})["mtp_concat"]["verdict"] == "embed_first"
    if concat == "embed_first":     # the whole-layer replay runs the base numerics
        assert runner.report.worst("emulated.mtp", "default") < runner.report.worst("block.mtp", "default") < 0.2


# --- review #1491 findings ---------------------------------------------------------------------------

class _Windows:
    """Capture stand-in: windows of two layers, some without a manifest."""

    def __init__(self, present):
        self.present = set(present)

    def window(self, layer):
        return {"id": f"w{layer // 2 * 2:02d}"}

    def has(self, window_id):
        return window_id in self.present


@container
def test_review_1491_i1_a_missing_capture_window_is_a_failure_not_a_skip():
    assert uc.select_layers(_Windows({"w00", "w02"}), "0-3", 8) == [0, 1, 2, 3]
    with pytest.raises(SystemExit, match=r"no manifest for window\(s\) \['w02'\] needed by --layers all"):
        uc.select_layers(_Windows({"w00", "w04", "w06"}), "all", 8)
    assert uc.select_layers(_Windows(set()), "none", 8) == []


@container
def test_review_1491_i1_the_chain_needs_every_layer_from_zero():
    assert uc.chain_possible([0, 1, 2]) and not uc.chain_possible([])
    assert not uc.chain_possible([0, 1, 4, 5]) and not uc.chain_possible([2, 3])


@container
def test_review_1491_n1_shared_limit_is_looked_up_once_per_layer():
    import inspect
    assert inspect.getsource(uc.Runner.moe_ops).count("swiglu_limits(") == 1


def _write_capture(root, plan, taps):
    """A capture directory with the given {probe: {window: {name: tensor}}} taps."""
    import json
    from safetensors.torch import save_file
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "windows").mkdir()
    for window in plan["windows"]:
        (root / "windows" / f"{window['id']}.json").write_text("{}")
    for probe, by_window in taps.items():
        for window, tensors in by_window.items():
            path = root / "taps" / probe / f"{window}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file({name: tensor.clone() for name, tensor in tensors.items()}, str(path))
            path.with_suffix(".json").write_text(json.dumps({
                "prompt_token_ids": [1, uc.IMAGE_PAD, uc.IMAGE_PAD, 4, 5], "prefill_rows": [len(t) for n, t in tensors.items()
                                                                                       if n.split("#")[0].endswith(":out.0")]}))


@container
def test_self_noise_compares_a_chunked_capture_with_the_single_forward_one(tmp_path):
    generator = torch.Generator().manual_seed(4)
    plan = {"windows": [{"id": "w00", "layers": [0, 2]}, {"id": "w02", "layers": [2, 4]},
                        {"id": "mtp", "layers": [2, 4], "mtp_layer": 4}], "probes": [{"id": "p"}]}
    hidden = {layer: torch.randn(5, 8, generator=generator) for layer in (1, 3)}
    logits = torch.randn(5, 16, generator=generator)
    single = {"p": {"w00": {"model.layers.1:out.0": hidden[1], "model.layers.1:out.1": hidden[1]},
                    "w02": {"model.layers.3:out.0": hidden[3], "model.layers.3:out.1": hidden[3], "lm:logits": logits}}}
    drift = 0.01 * torch.randn(5, 8, generator=generator)
    moved = logits.clone()
    moved[4, logits[4].argmax()] -= 100.0                       # one text row changes its top-1
    chunked = {"p": {"w00": {"model.layers.1:out.0": hidden[1][:3], "model.layers.1:out.0#1": hidden[1][3:],
                             "model.layers.1:out.1": hidden[1][:3], "model.layers.1:out.1#1": hidden[1][3:]},
                     "w02": {"model.layers.3:out.0": (hidden[3] + drift)[:3], "model.layers.3:out.0#1": (hidden[3] + drift)[3:],
                             "model.layers.3:out.1": hidden[3][:3], "model.layers.3:out.1#1": hidden[3][3:],
                             "lm:logits": moved[:3], "lm:logits#1": moved[3:]}}}
    _write_capture(tmp_path / "a", plan, single)
    _write_capture(tmp_path / "b", {**plan, "prefill": "chunked", "windows": plan["windows"][:2]}, chunked)
    result = uc.self_noise(uc.Capture(tmp_path / "a"), uc.Capture(tmp_path / "b"))["probes"]["p"]
    assert result["boundaries"]["1"] == 0.0 and 0.001 < result["boundaries"]["3"] < 0.01
    assert result["prefill_rows"] == [3, 2] and result["logits"]["rows"] == 5
    assert result["logits"]["top1"] == pytest.approx(0.8) and result["logits"]["text_rows"]["top1"] == pytest.approx(2 / 3)
    assert uc.self_noise(uc.Capture(tmp_path / "a"), uc.Capture(tmp_path / "a"))["probes"]["p"]["logits"]["kl_max"] == 0.0


@container
def test_a_nested_rounding_variant_replaces_the_outer_control_rounding():
    """A SwiGLU rounding variant opened inside the control must not fall through to the outer rounding."""
    generator = torch.Generator().manual_seed(9)
    gate, up = (torch.randn(4096, generator=generator).to(torch.bfloat16).float() for _ in range(2))
    plain, linear = model.swiglu, model.linear
    with uc.exact_arithmetic():
        kernel = model.swiglu(gate, up, None)
        with uc.exact_arithmetic(swiglu="f32_once"):
            once = model.swiglu(gate, up, None)
        with uc.exact_arithmetic(swiglu="fused_fp8"):
            fused = model.swiglu(gate, up, None)
            assert not isinstance(model.linear.base, uc.UpstreamExact)       # no wrapper around a wrapper
        assert torch.equal(model.swiglu(gate, up, None), kernel)             # the outer rounding is restored
    assert model.swiglu is plain and model.linear is linear
    assert torch.equal(fused, plain(gate, up, None)) and getattr(fused, "upstream_f32", False)
    assert torch.equal(once, model.bf16(plain(gate, up, None)))
    assert not torch.equal(kernel, once) and not torch.equal(once, fused)
    with pytest.raises(ValueError, match="unknown SwiGLU rounding"):
        uc.exact_arithmetic(swiglu="other")
