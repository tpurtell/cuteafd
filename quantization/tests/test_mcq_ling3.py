"""The Ling-3.2-flash adapter on a small FP8 snapshot with the real config shape (CPU).

A plain recipe: routed experts in EXL3 from their dequantized FP8 value, every other tensor
native. The block arithmetic is checked against independent forms (a token recurrence for KDA,
one untiled softmax for MLA), the staged calibration path against the whole-layer forward, and
one complete run through the CLI against a kill-mid-layer restart.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import (calibrate, cli, encode, fork, grouped, journal as journaling, ling3_ops as ops, naming, plain,
                 preflight, profiles, source as sourcing, verify, writer)
from mcq.adapters import _template, ling3, load
import mcq_glm5_flash_tiny as glm_tiny
import mcq_ling3_tiny as tiny
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

P = "model.layers."


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("ling3")))


@pytest.fixture(scope="module")
def adapter(snapshot):
    return ling3.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())


@pytest.fixture(scope="module")
def blocks(snapshot):
    """Every decoder layer's FP32 core and stored experts, as the adapter builds them."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = ling3.Adapter(source, [])
    context = calibrate.UnitContext("", torch.device("cpu"), None, None)
    built = {}
    plan = [group for index in range(tiny.LAYERS) for group in adapter.read_plan(f"layer-{index:02d}")]
    with source.open(plan, snapshot.parent / "blocks-prefetch") as prefetcher:
        for index in range(tiny.LAYERS):
            groups = adapter.read_plan(f"layer-{index:02d}")
            with prefetcher.take(groups[0].id) as lease:
                built[index] = adapter.build(f"layer-{index:02d}", lease.tensors, context)
            for group in groups[1:]:
                with prefetcher.take(group.id) as lease:
                    adapter.load_experts(built[index], lease.tensors)
    return adapter.config, built


def hidden(tokens, seed=5):
    return torch.randn(tokens, tiny.WIDTH, generator=torch.Generator().manual_seed(seed))


def test_units_roles_and_modules_follow_the_config(adapter):
    assert load("ling3") is ling3.Adapter
    assert adapter.units() == ["embed", *[f"layer-{i:02d}" for i in range(6)], "head", "layer-06"]
    c = adapter.config
    assert [c.is_mla(i) for i in range(7)] == [False, False, True, False, False, True, True]
    assert [c.is_moe(i) for i in range(7)] == [False] + [True] * 6
    assert adapter.modules("embed") == adapter.modules("layer-00") == adapter.modules("head") == []
    assert adapter.modules("layer-06") == []                       # the MTP layer stays native
    routed = adapter.modules("layer-02")
    assert len(routed) == 3 * tiny.EXPERTS and all(m.expert and m.bits == (4,) for m in routed)
    assert [m.name.removeprefix(P + "2.mlp.experts.") for m in routed[:4]] == [
        "0.gate_proj", "0.up_proj", "0.down_proj", "1.gate_proj"]
    assert (routed[0].in_features, routed[0].out_features, routed[2].in_features) == (128, 128, 128)
    # A routed expert's weight and its FP8 scales are ``expert``; everything else is native.
    assert adapter.role(P + "3.mlp.experts.7.up_proj.weight") == "expert"
    assert adapter.role(P + "3.mlp.experts.7.up_proj.weight_scale_inv") == "expert"
    for name in (P + "3.mlp.shared_experts.up_proj.weight", P + "3.mlp.shared_experts.up_proj.weight_scale_inv",
                 P + "3.mlp.gate.weight", P + "3.attention.q_proj.weight_scale_inv",
                 P + "6.mlp.experts.7.up_proj.weight", P + "6.mlp.experts.7.up_proj.weight_scale_inv",
                 P + "6.eh_proj.weight", "model.visual.blocks.0.attn.qkv.bias", "linear_proj.2.bias",
                 "model.word_embeddings.weight", "lm_head.weight", "model.norm.weight"):
        assert adapter.role(name) == "native", name
    assert set(adapter._roles.values()) == {"native", "expert"}
    assert adapter.tokens("layer-03") == sum(tiny.PROMPTS)
    assert adapter.expert_patterns() == [
        r"^model\.layers\.(?:1|2|3|4|5)\.mlp\.experts\.(?:" + "|".join(map(str, range(32)))
        + r")\.(?:gate_proj|up_proj|down_proj)$"]
    with pytest.raises(ValueError, match="plain package"):
        ling3.Adapter(adapter.source, [], core_widths=(8, 6))
    with pytest.raises(ValueError, match="causal prefix"):
        ling3.Adapter(adapter.source, [], units=["layer-00"])
    with pytest.raises(ValueError, match="no MC views"):
        adapter.view_config("original", {}, "model.safetensors.index.json")


def test_read_plan_reads_every_tensor_once_and_expert_scales_with_their_weights(adapter):
    names = [extent.name for unit in adapter.units() for group in adapter.read_plan(unit) for extent in group.extents]
    assert sorted(names) == sorted(adapter.inventory)
    plan = adapter.read_plan("layer-04")
    assert [group.id for group in plan] == ["layer-04/core", "layer-04/experts-000", "layer-04/experts-016"]
    assert not any(".mlp.experts." in extent.name for extent in plan[0].extents)
    first = [extent.name.removeprefix(P + "4.mlp.experts.") for extent in plan[1].extents[:4]]
    assert first == ["0.gate_proj.weight", "0.gate_proj.weight_scale_inv", "0.up_proj.weight",
                     "0.up_proj.weight_scale_inv"]
    assert len(plan[1].extents) == 16 * 3 * 2
    # The MTP layer is one native unit, its experts and their scales included.
    mtp = adapter.read_plan("layer-06")
    assert len(mtp) == 1 and sum(".mlp.experts." in extent.name for extent in mtp[0].extents) == 32 * 3 * 2
    assert adapter.expert_groups("layer-00") is None and adapter.expert_groups("layer-06") is None
    spec = adapter.expert_groups("layer-05")
    assert (spec.count, spec.top_k, spec.stages, spec.input_dtype) == (
        32, 4, (("gate_proj", "up_proj"), ("down_proj",)), torch.float32)
    assert adapter.candidate_gamma_contract == "group-eligible-last-ranked-topk-substitution-renormalized-v1"
    owners = adapter.working_set(2)
    tokens = sum(tiny.PROMPTS)
    assert owners["device"]["input_bank"] == owners["device"]["output_sum"] == tokens * 128 * 4
    assert owners["disk"] == dict(edge=2 * tokens * 128 * 4, scratch=tokens * 128 * 4)
    assert owners["device"]["core"] > 0 and owners["device"]["weights"] == 2 * 16 * 3 * 128 * 128 * 4


def test_the_contract_states_the_release_inventory():
    """Facts of the published checkpoint the contract must reproduce (ARCH.md sections 1-6)."""
    c = ops.Geometry(tiny.document())
    kda_layer, mla_layer, mtp = (ling3.tensor_contract(c, index) for index in (1, 2, 6))
    assert kda_layer[P + "1.attention.q_proj.weight"] == ((256, 128), "F8_E4M3")
    assert kda_layer[P + "1.attention.q_proj.weight_scale_inv"] == ((2, 1), "F32")
    assert kda_layer[P + "1.attention.b_proj.weight"] == ((2, 128), "BF16")           # modules_to_not_convert
    assert P + "1.attention.b_proj.weight_scale_inv" not in kda_layer
    assert kda_layer[P + "1.attention.A_log"] == ((2,), "F32") and kda_layer[P + "1.attention.dt_bias"][1] == "F32"
    assert kda_layer[P + "1.attention.k_conv1d.weight"] == ((256, 1, 4), "BF16")
    assert kda_layer[P + "1.mlp.gate.weight"] == ((32, 128), "BF16") and kda_layer[P + "1.mlp.gate.expert_bias"][1] == "F32"
    assert mla_layer[P + "2.attention.g_proj.weight"] == ((2, 128), "BF16")
    assert mla_layer[P + "2.attention.kv_a_proj_with_mqa.weight_scale_inv"] == ((2, 1), "F32")   # 144 rows: an edge block
    assert mla_layer[P + "2.attention.q_b_proj.weight"] == ((2 * 32, 128), "F8_E4M3")
    # The MTP layer: BF16 eh_proj and router without scales, although the list names neither; its
    # head gate is FP8, because the list names the decoder layers only.
    assert mtp[P + "6.eh_proj.weight"] == ((128, 256), "BF16") and P + "6.eh_proj.weight_scale_inv" not in mtp
    assert mtp[P + "6.mlp.gate.weight"][1] == "BF16" and P + "6.mlp.gate.weight_scale_inv" not in mtp
    assert mtp[P + "6.attention.g_proj.weight"][1] == "F8_E4M3" and P + "6.attention.g_proj.weight_scale_inv" in mtp
    assert {name.removeprefix(P + "6.") for name in mtp if "norm" in name and ".attention." not in name} == {
        "input_layernorm.weight", "post_attention_layernorm.weight", "enorm.weight", "hnorm.weight",
        "final_layernorm.weight"}
    assert len(ling3.tensor_contract(c, 0)) == 2 + 5 * 2 + 3 + 2 + 1 + 1 + 2 + 3 * 2
    vision = ling3.vision_contract(c)
    assert vision["linear_proj.0.weight"] == ((128, 32 * 4), "BF16") and len(vision) == 9 + 12
    for change in (dict(model_type="glm5_next"), dict(quantization_config=None)):
        with pytest.raises(ValueError, match="unreviewed Ling-3.2-flash"):
            ops.Geometry(dict(tiny.document(), **change))
    for change in (dict(n_group=3), dict(kda_lower_bound=-6), dict(no_kda_lora=False),
                   dict(quantization_config=dict(quant_method="fp8")), dict(mrope_section=[2, 3, 4])):
        document = tiny.document()
        document["text_config"].update(change)
        with pytest.raises(ValueError, match="unreviewed Ling-3.2-flash config"):
            ops.Geometry(document)


def test_audit_holds_the_inventory_to_the_contract(snapshot, tmp_path):
    report = ling3.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts()).audit()
    assert report["tensors"]["expert"] == 5 * tiny.EXPERTS * 3 * 2
    assert sum(report["tensors"].values()) == len(sourcing.SnapshotSource(snapshot).inventory())
    assert report["numerics"] == ops.Numerics().as_dict() and report["mtp_layer"] == 6
    stored = tiny.tensors()
    scale = P + "3.mlp.experts.4.down_proj.weight_scale_inv"
    cases = [
        (dict(extra={P + "2.attention.surprise.weight": torch.ones(4, dtype=torch.bfloat16)}), "extra="),
        (dict(extra={"model.visual.blocks.3.norm1.weight": torch.ones(32, dtype=torch.bfloat16)}), "extra="),
        (dict(extra={"model.other.weight": torch.ones(4, dtype=torch.bfloat16)}), "no role"),
        (dict(extra={P + "9.x.weight": torch.ones(4, dtype=torch.bfloat16)}), "outside the layer"),
        # A BF16 tensor where the release stores FP8, and an FP8 scale of the wrong block grid.
        (dict(extra={P + "0.attention.o_proj.weight": torch.ones(128, 256, dtype=torch.bfloat16)}), "differs="),
        (dict(extra={scale: torch.ones(2, 1)}), "differs="),
    ]
    for index, (arguments, message) in enumerate(cases):
        other = tiny.write_snapshot(tmp_path / str(index), **arguments)
        with pytest.raises(ValueError, match=message):
            ling3.Adapter(sourcing.SnapshotSource(other), tiny.prompts()).audit()
    assert stored[scale].shape == (1, 1)


def test_fp8_tensors_are_leased_as_stored_and_dequantized_for_calibration_only(adapter, tmp_path):
    stored = tiny.tensors()
    group = adapter.read_plan("layer-02")[1]
    name = P + "2.mlp.experts.3.up_proj.weight"
    with adapter.source.open([group], tmp_path / "prefetch") as prefetcher:
        with prefetcher.take(group.id) as lease:
            leased = lease.tensors[name]
            assert leased.dtype == torch.float8_e4m3fn
            assert torch.equal(leased.view(torch.uint8), stored[name].view(torch.uint8))
            assert bytes(lease.raw(name)) == stored[name].view(torch.uint8).numpy().tobytes()
            weights = ling3._Experts(P + "2.", 128, 128, None, torch.device("cpu")).weights(lease.tensors, 3)
    assert weights.keys() == {"gate_proj", "up_proj", "down_proj"}
    expected = stored[name].float() * stored[name + "_scale_inv"]
    assert weights["up_proj"].dtype == torch.float32 and torch.equal(weights["up_proj"], expected)
    # Partial edge blocks take their own block's scale.
    g = torch.Generator().manual_seed(1)
    wide, scale = tiny.fp8(torch.randn(144, 300, generator=g))
    value = sourcing.dequantize_fp8(wide, scale)
    assert scale.shape == (2, 3)
    assert torch.equal(value[130, 260], wide[130, 260].float() * scale[1, 2])
    for rows, columns in ((144, 300), (128, 256), (100, 256), (256, 60), (50, 70), (129, 128)):
        matrix, blocks = tiny.fp8(torch.randn(rows, columns, generator=g))
        assert torch.equal(sourcing.dequantize_fp8(matrix, blocks), expanded_dequant(matrix, blocks)), (rows, columns)
    bf16 = torch.randn(4, 4, generator=g).to(torch.bfloat16)
    assert torch.equal(sourcing.dequantized(dict(x=bf16), "x"), bf16.float())
    with pytest.raises(ValueError, match="block scale shape"):
        sourcing.dequantize_fp8(wide, scale[:1])
    with pytest.raises(ValueError, match="has no w_scale_inv in its read unit"):
        sourcing.dequantized(dict(w=wide), "w")
    with pytest.raises(ValueError, match="nonfinite FP8"):
        sourcing.dequantize_fp8(wide, torch.full((2, 3), float("inf")))


def expanded_dequant(weight, scale):
    """The plain form: the scales expanded to a full matrix beside the FP32 weight."""
    rows, columns = weight.shape
    return weight.float() * scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :columns]


PEAK_PROBE = """
import sys, torch
sys.path.insert(0, sys.argv[1])
from mcq import source as sourcing
rows, columns, form = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(1)
weight = torch.empty((rows, columns), dtype=torch.uint8).random_(0, 127).view(torch.float8_e4m3fn)
scale = torch.rand(-(-rows // 128), -(-columns // 128)) / 50 + 1e-3
def expanded(weight, scale):
    return weight.float() * scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :columns]
function = sourcing.dequantize_fp8 if form == "in-place" else expanded
function(weight[:256, :256].contiguous(), scale[:2, :2].contiguous())      # code paths warm, small
def status(field):
    line = next(row for row in open("/proc/self/status") if row.startswith(field + ":"))
    return int(line.split()[1]) * 1024
open("/proc/self/clear_refs", "w").write("5")      # reset the resident high-water mark to the present
base = status("VmRSS")
value = function(weight, scale)
print(status("VmHWM") - base, float(value.abs().sum()))
"""


def peak_bytes(rows, columns, form):
    """Growth of the resident high-water mark across one dequantization, in a fresh process
    (the mark is reset first: a child otherwise inherits its parent's)."""
    out = subprocess.run([sys.executable, "-c", PEAK_PROBE, str(Path(__file__).resolve().parents[1]), str(rows),
                          str(columns), form], capture_output=True, text=True, check=True).stdout.split()
    return int(out[0])


@pytest.mark.parametrize("rows,columns", [(4096, 8192), (4100, 8000)])     # whole blocks; both edges partial
def test_fp8_dequantization_peaks_at_one_fp32_matrix(rows, columns):
    """Scales are applied in place: the peak is the FP32 result, not the plain form's result plus a
    full matrix of expanded scales and their product."""
    matrix = rows * columns * 4
    before, after = peak_bytes(rows, columns, "expanded"), peak_bytes(rows, columns, "in-place")
    assert before >= 2 * matrix, (before, matrix)
    assert 0.9 * matrix <= after <= 1.2 * matrix, (after, matrix)
    print(f"FP8 dequant peak {rows}x{columns}: expanded {before / matrix:.2f}x, in place {after / matrix:.2f}x of the FP32 matrix")


def test_numerics_switches_carry_the_reference_names_and_defaults():
    """The choices frozen by L1b (#514), named as the L1 reference names them (``sources.NUMERICS_DOC``)."""
    assert ops.Numerics().as_dict() == dict(
        swiglu_limit="vllm", kda_gate="lower_bound", kda_beta="f32", kda_conv_round="bf16", kda_l2_eps=1e-6,
        kda_qk_round="bf16", kda_onorm_eps="config", kda_onorm_gate="sigmoid", mla_norm_round="f32",
        rope_pairing="interleaved", rope_phase_round="bf16", mla_softmax_scale="qk_head_dim",
        mla_gate_input="normed", mla_gate_round="bf16")
    choices = {name: row[1] for name, row in ops.NUMERICS_DOC.items()}
    assert choices == dict(
        swiglu_limit=("vllm", "none"), kda_gate=("lower_bound", "softplus"), kda_beta=("f32", "bf16"),
        kda_conv_round=("f32", "bf16"), kda_l2_eps=None, kda_qk_round=("f32", "bf16"), kda_onorm_eps=None,
        kda_onorm_gate=("sigmoid", "silu"), mla_norm_round=("f32", "bf16"), rope_pairing=("interleaved", "half"),
        rope_phase_round=("f32", "bf16"), mla_softmax_scale=None,
        mla_gate_input=("normed", "residual"), mla_gate_round=("f32", "bf16"))
    for bad in (dict(swiglu_limit="hf"), dict(kda_l2_eps=0), dict(kda_beta="fp32"), dict(mla_softmax_scale=True)):
        with pytest.raises(ValueError, match="numerics"):
            ops.Numerics(**bad)
    with pytest.raises(TypeError):
        ops.Numerics(mrope_layout="sections")          # not reached by the text calibration forward


def test_numerics_switches_agree_with_the_l1_reference_once_it_is_importable():
    reference = pytest.importorskip("families.ling3.sources", reason="the L1 reference (#497) is not on this base")
    for name, row in ops.NUMERICS_DOC.items():
        assert reference.NUMERICS_DOC[name][:2] == row[:2], name
    assert reference.NUMERICS_DOC.keys() - ops.NUMERICS_DOC.keys() == {"mrope_layout", "mtp_main_hidden", "mtp_concat"}
    assert reference.NUMERICS_FROZEN.startswith("L1b #514")
    assert ops.Numerics().as_dict() == {name: value for name, value in reference.Numerics().as_dict().items()
                                        if name in ops.NUMERICS_DOC}


# The formula oracles below are plain float64: they are compared with every rounding point left in F32.
# (The frozen defaults round four values to BF16 as the upstream backend does.)
UNROUNDED = dict(kda_conv_round="f32", kda_qk_round="f32", rope_phase_round="f32", mla_gate_round="f32")


KDA_SWITCHES = [dict(kda_gate="softplus"), dict(kda_beta="bf16"), dict(kda_conv_round="f32"), dict(kda_l2_eps=1e-2),
                dict(kda_qk_round="f32"), dict(kda_onorm_eps=1e-2), dict(kda_onorm_gate="silu")]
MLA_SWITCHES = [dict(mla_norm_round="bf16"), dict(rope_pairing="half"), dict(rope_phase_round="f32"),
                dict(mla_softmax_scale=0.5), dict(mla_gate_input="residual"), dict(mla_gate_round="f32")]


def test_every_switch_changes_only_the_operator_it_names(blocks):
    c, built = blocks
    x, default = hidden(90), ops.Numerics()
    kda_out = ops.attend(x, built[1].w, c, 1, default)
    mla_out = ops.attend(x, built[2].w, c, 2, default)
    for change in KDA_SWITCHES:
        assert not torch.equal(ops.attend(x, built[1].w, c, 1, ops.Numerics(**change)), kda_out), change
        assert torch.equal(ops.attend(x, built[2].w, c, 2, ops.Numerics(**change)), mla_out), change
    for change in MLA_SWITCHES:
        assert not torch.equal(ops.attend(x, built[2].w, c, 2, ops.Numerics(**change)), mla_out), change
        assert torch.equal(ops.attend(x, built[1].w, c, 1, ops.Numerics(**change)), kda_out), change
    # D2: the limit acts only on the layers whose config limit is set, on routed and shared experts.
    off = ops.Numerics(swiglu_limit="none")
    assert c.swiglu_limits(3, "vllm") == (None, None) and c.swiglu_limits(4, "vllm") == (tiny.LIMIT, tiny.LIMIT)
    assert c.swiglu_limits(4, "none") == (None, None) and c.swiglu_limits(6, "vllm") == (None, None)
    for index, differs in ((3, False), (4, True), (5, True)):
        ours = ops.block_forward(x, built[index].w, c, index, default, built[index].expert)
        theirs = ops.block_forward(x, built[index].w, c, index, off, built[index].expert)
        assert torch.equal(ours, theirs) != differs, index
    gate, up = torch.tensor([-3.0, 0.5, 40.0, 40.0]), torch.tensor([50.0, -50.0, 2.0, -30.0])
    assert torch.equal(ops.swiglu(gate, up, 10.0), F.silu(gate).clamp(max=10.0) * up.clamp(-10.0, 10.0))
    assert ops.swiglu(gate, up, 10.0).tolist()[2:] == [20.0, -100.0]
    assert torch.equal(ops.swiglu(gate, up, None), F.silu(gate) * up)


def recurrent_kda(q, k, v, g, beta):
    """The token-by-token delta rule with a per-key-channel decay: ground truth for the chunk kernel."""
    heads, dim = q.shape[1], q.shape[2]
    state, out = torch.zeros(heads, dim, v.shape[2], dtype=torch.float64), []
    for t in range(len(q)):
        state = state * g[t].exp()[:, :, None]
        delta = v[t] - torch.einsum("hk,hkv->hv", k[t], state)
        state = state + (beta[t][:, None] * k[t])[:, :, None] * delta[:, None, :]
        out.append(torch.einsum("hk,hkv->hv", q[t], state))
    return torch.stack(out)


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 150])
def test_kda_block_is_the_lower_bound_gated_delta_rule(blocks, tokens):
    c, built = blocks
    w, x = built[1].w, ops.rms_norm(hidden(tokens), built[1].w["input_layernorm.weight"], 1e-6)
    heads, dim, a = 2, 128, "attention."
    raw = (x @ w[a + "f_proj.weight"].T).reshape(tokens, heads, dim)
    g = ops.lower_bound_decay(raw, w[a + "dt_bias"].reshape(heads, dim), w[a + "A_log"], -5)
    assert float(g.min()) >= -5 and float(g.max()) < 0
    torch.testing.assert_close(g, -5 * torch.sigmoid(w[a + "A_log"].exp()[:, None] * (raw + w[a + "dt_bias"].reshape(heads, dim))))
    soft = ops.softplus_decay(raw, w[a + "dt_bias"].reshape(heads, dim), w[a + "A_log"])
    torch.testing.assert_close(soft, -w[a + "A_log"].exp()[:, None] * F.softplus(raw + w[a + "dt_bias"].reshape(heads, dim)))

    def conv(name):
        projected = x @ w[f"{a}{name}_proj.weight"].T
        taps = w[f"{a}{name}_conv1d.weight"]
        causal = F.conv1d(F.pad(projected.T[None], (3, 0)), taps, groups=taps.shape[0])[0].T
        ours = ops.short_conv(projected, taps)
        torch.testing.assert_close(ours, F.silu(causal), rtol=1e-5, atol=1e-6)
        return ours.reshape(tokens, heads, dim).double()
    q, k, v = conv("q"), conv("k"), conv("v")
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() * dim ** -0.5
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    beta = (x @ w[a + "b_proj.weight"].T).sigmoid().double()
    o = recurrent_kda(q, k, v, g.double(), beta)
    o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-6) * w[a + "o_norm.weight"].double()
    o = o * (x @ w[a + "g_proj.weight"].T).reshape(tokens, heads, dim).sigmoid().double()
    expected = o.reshape(tokens, heads * dim) @ w[a + "o_proj.weight"].double().T
    actual = ops.kda_attention(x, w, c, ops.Numerics(**UNROUNDED))
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=2e-3, atol=2e-4)
    # Causal: a prefix gives the prefix of the output.
    if tokens > 64:
        torch.testing.assert_close(ops.kda_attention(x[:70], w, c, ops.Numerics(**UNROUNDED)), actual[:70], rtol=1e-4, atol=1e-5)


def test_mla_block_is_gated_causal_softmax_attention_with_rotary_on_the_rope_dims(blocks, monkeypatch):
    c, built = blocks
    w, raw = built[2].w, hidden(300)
    x = ops.rms_norm(raw, w["input_layernorm.weight"], 1e-6)
    actual = ops.mla_attention(x, w, c, ops.Numerics(**UNROUNDED), raw)
    a, tokens, heads = "attention.", 300, 2
    q = ops.rms_norm(x @ w[a + "q_a_proj.weight"].T, w[a + "q_a_layernorm.weight"], 1e-6) @ w[a + "q_b_proj.weight"].T
    q = q.reshape(tokens, heads, 32).double()
    latent, k_rope = (x @ w[a + "kv_a_proj_with_mqa.weight"].T).split([128, 16], -1)
    kv = (ops.rms_norm(latent, w[a + "kv_a_layernorm.weight"], 1e-6) @ w[a + "kv_b_proj.weight"].T).reshape(tokens, heads, 32)
    k_nope, v = kv.double().split([16, 16], -1)
    # Complex rotation of the interleaved pairs (2k, 2k+1) by position * theta^(-2k/16).
    angle = torch.arange(tokens).double()[:, None] * (6e6 ** (-torch.arange(0, 16, 2).double() / 16))
    turn = torch.polar(torch.ones_like(angle), angle)

    def rotary(t):
        pairs = torch.view_as_complex(t.reshape(*t.shape[:-1], 8, 2).contiguous())
        return torch.view_as_real(pairs * turn.reshape(tokens, *[1] * (t.ndim - 2), 8)).flatten(-2)
    q = torch.cat((q[..., :16], rotary(q[..., 16:])), -1)
    k = torch.cat((k_nope, rotary(k_rope.double()[:, None]).expand(-1, heads, -1)), -1)
    scores = torch.einsum("thd,shd->hts", q, k) * 32 ** -0.5
    future = torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), diagonal=1)
    out = torch.einsum("hts,shd->thd", scores.masked_fill(future, float("-inf")).softmax(-1), v)
    out = out * (x @ w[a + "g_proj.weight"].T).sigmoid().double()[:, :, None]
    expected = out.reshape(tokens, heads * 16) @ w[a + "dense.weight"].double().T
    torch.testing.assert_close(actual.double(), expected, rtol=1e-3, atol=1e-5)
    # The row tile is orchestration of independent rows; causality holds across tiles.
    monkeypatch.setattr(ops, "ATTENTION_ROWS", 7)
    torch.testing.assert_close(ops.mla_attention(x, w, c, ops.Numerics(**UNROUNDED), raw), actual, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(ops.mla_attention(x[:40], w, c, ops.Numerics(**UNROUNDED), raw[:40]), actual[:40], rtol=1e-4, atol=1e-6)


def test_router_is_group_limited_and_the_candidates_stay_in_the_tokens_groups(blocks):
    c, built = blocks
    w = built[3].w
    x = ops.mlp_input(hidden(200), w, c)
    scores, choice, ids, gamma = ops.route(x, w, c)
    torch.testing.assert_close(scores, torch.sigmoid(x @ w["mlp.gate.weight"].T))
    assert torch.equal(choice, scores + w["mlp.gate.expert_bias"])
    # Four groups of eight; a group's score is the sum of its two best ranking scores; two groups kept.
    best = choice.reshape(200, 4, 8).topk(2, dim=-1).values.sum(-1).topk(2, dim=-1).indices.sort(-1).values
    native_groups = (ids // 8).sort(-1).values
    assert all(set(row.tolist()) <= set(kept.tolist()) for row, kept in zip(native_groups, best))
    for token in range(200):
        allowed = torch.cat([torch.arange(group * 8, group * 8 + 8) for group in best[token].tolist()])
        expected = allowed[choice[token, allowed].topk(4).indices]
        assert sorted(ids[token].tolist()) == sorted(expected.tolist())
    picked = scores.gather(1, ids)
    torch.testing.assert_close(gamma, picked / picked.sum(-1, keepdim=True) * 2.5)
    torch.testing.assert_close(gamma.sum(-1), torch.full((200,), 2.5))
    # Some token's global top-4 leaves its groups: an ungrouped router would route differently.
    assert any(sorted(ids[t].tolist()) != sorted(choice[t].topk(4).indices.tolist()) for t in range(200))
    near, near_gamma = grouped.grouped_candidate_routes(scores, choice, ids, groups=4, topk_group=2, group_top=2,
                                                          norm_topk_prob=True, scale=2.5)
    assert near.shape == (200, 4) and all(
        set((near[t] // 8).tolist()) <= set(best[t].tolist()) for t in range(200))


class Recorder:
    """A sink that keeps the digest of every packed tensor, the names written natively and the metrics."""

    def __init__(self):
        self.packed, self.native, self.metrics = {}, [], []

    def original(self, unit, lease):
        self.native += [extent.name for extent in lease.unit.extents]

    def core(self, unit, name, packed, metrics):
        raise AssertionError("a plain package has no core module")

    def experts(self, unit, group, packed, metrics):
        self.metrics += metrics
        for name, tensors in packed.items():
            for suffix, tensor in tensors.items():
                self.packed[f"{name}.{suffix}"] = journaling.tensor_digest(tensor)


def run(root, snapshot, *, units=None, workers=1, minimum=64, adapter_class=ling3.Adapter):
    source = sourcing.SnapshotSource(snapshot)
    adapter = adapter_class(source, tiny.prompts(), units=units)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=minimum)
    identity = journaling.numeric_identity(source=source.identity(), corpus="tiny", recipe=dict(adapter="ling3"),
                                           fork_pin=dict(revision="test"), numeric_files=[ling3.__file__],
                                           contract=contract.identity())
    journal = journaling.Journal(root / "journal", root / "output", identity, [])
    sink, boundaries = Recorder(), {}

    def keep():
        if journal.edge_unit is not None:
            boundaries[journal.edge_unit] = [record for _, record in journal.edge().records()]

    plan = [unit for name in adapter.units() for unit in adapter.read_plan(name)]
    with source.open(plan, root / "prefetch") as prefetcher:
        calibrate.CausalPass(adapter, prefetcher, journal, [calibrate.Output(encode.ForkCodec("mul1"), sink)],
                             contract=contract, profile=profiles.profile("gb10"), device="cpu", workers=workers,
                             witness=True, hooks=dict(seal=lambda unit: keep())).run()
    keep()
    evidence = {unit: journal.evidence(unit) for unit in journal.sealed}
    journal.close()
    return adapter, sink, evidence, boundaries


def test_worker_count_and_a_repeat_give_the_same_bytes_through_head_and_mtp(snapshot, tmp_path, monkeypatch):
    glm_tiny.install(monkeypatch.setattr)
    adapter, first, evidence, boundaries = run(tmp_path / "one", snapshot, workers=1)
    _, second, repeat, _ = run(tmp_path / "three", snapshot, workers=3)
    for row in (*evidence.values(), *repeat.values()):
        row.pop("prefetch")
    assert first.packed == second.packed and evidence == repeat and list(evidence) == adapter.units()
    expected = {f"{module.name}.{suffix}" for unit in adapter.units() for module in adapter.modules(unit)
                for suffix in ("trellis", "suh", "svh", "mul1")}
    assert set(first.packed) == expected and len(expected) == 4 * 5 * 3 * tiny.EXPERTS
    # Every native tensor is written once, in its own unit; no routed weight or scale is.
    assert sorted(first.native) == sorted(name for name in adapter.inventory if adapter.role(name) == "native")
    # FP32 boundaries, one record per prompt; head and the MTP layer compute nothing.
    for unit in adapter.units()[:7]:
        assert [tuple(r["hidden"].shape) for r in boundaries[unit]] == [(n, tiny.WIDTH) for n in tiny.PROMPTS]
        assert all(r["hidden"].dtype == torch.float32 for r in boundaries[unit])
    assert boundaries["head"] == [] == boundaries["layer-06"]
    assert not evidence["layer-00"]["modules"] and not evidence["layer-06"]["modules"] and "routes" not in evidence["layer-06"]
    # Low-row recovery ran under the grouped contract: candidates, then identity rows up to the minimum.
    rows = evidence["layer-03"]["route_rows"]
    assert len(rows) == tiny.EXPERTS and sum(natural for natural, _, _ in rows) == sum(tiny.PROMPTS) * tiny.TOP_K
    assert any(augmented for _, augmented, _ in rows) and any(identity for _, _, identity in rows)
    assert all(sum(row) >= 64 for row in rows)
    # A provisional switch that reaches a layer changes its bytes from that layer on.
    class Unclamped(ling3.Adapter):
        numerics = ops.Numerics(swiglu_limit="none")
    _, third, changed, _ = run(tmp_path / "unclamped", snapshot, adapter_class=Unclamped)
    same = lambda unit: changed[unit]["frontier"] == evidence[unit]["frontier"]
    assert all(same(unit) for unit in adapter.units()[:5]) and not same("layer-04") and not same("layer-05")
    differing = {name.split(".")[2] for name in first.packed if first.packed[name] != third.packed[name]}
    assert differing and differing <= {"4", "5"}


def probes():
    return tiny.prompts(tiny.HELDOUT, seed=8)


def test_reference_forward_preflight_passes_and_keeps_the_heldout_boundaries(snapshot, tmp_path):
    source = sourcing.SnapshotSource(snapshot)
    report = preflight.run(ling3.Adapter, source, probes(), tmp_path, device="cpu")
    # Through the first clamped KDA layer (4) and the first clamped MLA layer (5): every kind.
    assert report["status"] == "passed" and report["units"] == ["embed", *[f"layer-{i:02d}" for i in range(6)]]
    checks = {row["unit"]: row for row in report["checks"]}
    assert checks.keys() == {f"layer-{i:02d}" for i in range(6)}
    assert checks["layer-00"]["exact"] and checks["layer-00"]["equal"] and checks["layer-00"]["records"] == 3
    for unit in ("layer-01", "layer-02", "layer-03", "layer-04", "layer-05"):
        assert not checks[unit]["exact"] and 0 <= checks[unit]["nmse"] <= ling3.REFERENCE_BAR

    class Unclamped(ling3.Adapter):
        numerics = ops.Numerics(swiglu_limit="none")
    assert Unclamped(source, []).preflight_units() == ["embed", "layer-00", "layer-01", "layer-02"]
    # The whole-prefix preflight reaches every clamped kind itself: nothing is left to a standalone probe.
    assert report["standalone"] == []
    for unit in report["units"][1:]:
        assert len(journaling.RecordStore.load(tmp_path / "heldout" / unit)) == 3


def test_a_sparse_or_reordered_scope_is_refused_not_widened(snapshot, tmp_path):
    """(#1469 1) ``embed, layer-00, layer-04`` once became a preflight over layers 0-4, outside the scope."""
    source = sourcing.SnapshotSource(snapshot)
    for units in (["embed", "layer-00", "layer-04"], ["embed", "layer-01"], ["embed", "layer-01", "layer-00"],
                  ["embed", "layer-00", "head"], ["layer-00", "layer-01"], []):
        with pytest.raises(ValueError, match="causal prefix of the checkpoint's units"):
            ling3.Adapter(source, [], units=units)
        with pytest.raises(ValueError, match="causal prefix of the checkpoint's units"):
            preflight.run(ling3.Adapter, source, probes(), tmp_path / "-".join(units or ["none"]), device="cpu",
                          scope=units)
        assert not (tmp_path / "-".join(units or ["none"]) / "preflight.json").exists()
    everything = ling3.Adapter(source, []).units()
    for length in range(1, len(everything) + 1):
        prefix = ling3.Adapter(source, [], units=everything[:length])
        assert prefix.units() == everything[:length] and set(prefix.preflight_units()) <= set(everything[:length])


def test_the_clamped_probe_takes_each_configured_limit_on_its_own(snapshot, tmp_path, monkeypatch):
    """(#1469 2) The config sets the routed and the shared limit independently: a one-sided clamp is valid."""
    source = sourcing.SnapshotSource(snapshot)
    one_sided = {4: (None, tiny.LIMIT), 5: (tiny.LIMIT, None)}
    monkeypatch.setattr(ops.Geometry, "swiglu_limits",
                        lambda self, index, mode: one_sided.get(index, (None, None)) if mode == "vllm" else (None, None))
    pilot = ling3.Adapter(source, [], units=["embed", "layer-00", "layer-01"])
    assert pilot._kind(4) == (False, True, False, True) and pilot._kind(5) == (True, True, True, False)
    shared_only, routed_only = pilot.standalone_checks(tmp_path / "one-sided", "cpu")
    assert (shared_only["unit"], routed_only["unit"]) == ("layer-04", "layer-05")
    assert shared_only["routed_clamp_active"] is None and shared_only["shared_clamp_active"] > 0
    assert routed_only["routed_clamp_active"] > 0 and routed_only["shared_clamp_active"] is None
    for row in (shared_only, routed_only):
        assert 0 <= row["nmse"] <= row["bar"] and row["clamp_effect_nmse"] > 0
    # Staged math is still held to the reference on the one-sided routed clamp.
    activate = ling3._Workspace.activate
    monkeypatch.setattr(ling3._Workspace, "activate",
                        lambda self, chunk, restored, limit: activate(self, chunk, restored, None))
    with pytest.raises(ValueError, match="layer-05: the clamped probe's staged path differs from the reference"):
        pilot.standalone_checks(tmp_path / "staged", "cpu")
    # Fail closed only for a configured limit that never acts: here the shared one of layer 4.
    monkeypatch.setattr(ling3._Workspace, "activate", activate)
    one_sided[4] = (None, 1e30)
    monkeypatch.setattr(ling3, "CLAMP_PROBE_DOUBLINGS", 0)
    with pytest.raises(ValueError, match=r"layer-04: .*every configured SwiGLU limit act .*routed None, shared 0"):
        pilot.standalone_checks(tmp_path / "never", "cpu")


def test_a_pilot_scoped_preflight_probes_the_clamped_layers_standalone(snapshot, tmp_path, monkeypatch):
    """The early pilot's prerequisite: its own prefix, plus one bounded probe per clamped kind past it."""
    source = sourcing.SnapshotSource(snapshot)
    pilot = ["embed", "layer-00", "layer-01"]
    report = preflight.run(ling3.Adapter, source, probes(), tmp_path / "pilot", device="cpu", scope=pilot)
    assert report["units"] == pilot and [row["unit"] for row in report["checks"]] == ["layer-00", "layer-01"]
    rows = report["standalone"]
    assert [(row["unit"], row["kind"]) for row in rows] == [("layer-04", "kda"), ("layer-05", "mla")]
    for row in rows:
        # The constructed input provably triggers both limits, and staged math meets the reference on it.
        assert row["routed_clamp_active"] > 0 and row["shared_clamp_active"] > 0 and row["clamp_effect_nmse"] > 0
        assert 0 <= row["nmse"] <= row["bar"] == ling3.REFERENCE_BAR
        assert row["tokens"] == 32 and 1 <= row["expert_groups_read"] <= 2 and row["input_scale"] >= 1
    assert not (tmp_path / "pilot/preflight").exists()            # the probe's scratch goes with the preflight's
    # A wider pilot that reaches the clamped KDA layer leaves only the clamped MLA layer to a probe.
    wide = ling3.Adapter(source, [], units=["embed", *[f"layer-{i:02d}" for i in range(5)]])
    assert wide.preflight_units() == ["embed", *[f"layer-{i:02d}" for i in range(5)]]
    assert [row["unit"] for row in wide.standalone_checks(tmp_path / "wide", "cpu")] == ["layer-05"]
    # Fail closed: a staged activation that skips the limit, and an input that cannot reach it.
    activate = ling3._Workspace.activate
    monkeypatch.setattr(ling3._Workspace, "activate",
                        lambda self, chunk, restored, limit: activate(self, chunk, restored, None))
    with pytest.raises(ValueError, match="layer-04: the clamped probe's staged path differs from the reference"):
        preflight.run(ling3.Adapter, source, probes(), tmp_path / "unclamped", device="cpu", scope=pilot)
    assert not (tmp_path / "unclamped/preflight.json").exists()
    monkeypatch.undo()
    monkeypatch.setattr(ling3, "CLAMP_PROBE_DOUBLINGS", 0)
    monkeypatch.setattr(ops.Geometry, "swiglu_limits", lambda self, index, mode: (1e30, 1e30) if index >= 4 else (None, None))
    with pytest.raises(ValueError, match="could not make every configured SwiGLU limit act"):
        ling3.Adapter(source, [], units=pilot).standalone_checks(tmp_path / "unreachable", "cpu")


def test_preflight_fails_closed_when_the_staged_path_leaves_the_whole_layer_forward(snapshot, tmp_path, monkeypatch):
    source = sourcing.SnapshotSource(snapshot)
    down = ling3._Experts.down
    monkeypatch.setattr(ling3._Experts, "down",
                        lambda self, activation, restored, workspace: down(self, activation, restored, workspace) * 1.01)
    with pytest.raises(ValueError, match="layer-01 differs from the vendor forward"):
        preflight.run(ling3.Adapter, source, probes(), tmp_path / "routed", device="cpu")
    monkeypatch.undo()
    mlp = ops.mlp
    calls = []

    def once(x, w, prefix, limit=None):
        calls.append(prefix)
        return mlp(x, w, prefix, limit) * (1 + 2 ** -20 if len(calls) == 1 else 1)
    monkeypatch.setattr(ops, "mlp", once)
    with pytest.raises(ValueError, match="layer-00 differs from the vendor forward"):
        preflight.run(ling3.Adapter, source, probes(), tmp_path / "dense", device="cpu")
    monkeypatch.undo()
    # The clamped path: a staged activation that skips the limit leaves the reference at layer 4.
    activate = ling3._Workspace.activate
    monkeypatch.setattr(ling3._Workspace, "activate",
                        lambda self, chunk, restored, limit: activate(self, chunk, restored, None))
    with pytest.raises(ValueError, match="layer-04 differs from the vendor forward"):
        preflight.run(ling3.Adapter, source, probes(), tmp_path / "clamped", device="cpu")


def test_adapter_keeps_the_template_contract_and_pins_what_it_executes(adapter, monkeypatch, tmp_path):
    import inspect
    public = lambda cls: {name: member for name, member in vars(cls).items() if not name.startswith("_")}
    ours, template = public(ling3.Adapter), public(_template.Adapter)
    assert ours.keys() - template.keys() == {"numerics", "candidate_gamma_contract", "standalone_checks"} and template.keys() <= ours.keys()
    for name, member in template.items():
        if inspect.isfunction(member):
            assert list(inspect.signature(member).parameters) == list(inspect.signature(ours[name]).parameters), name
    assert list(inspect.signature(ling3.Adapter.__init__).parameters) == list(
        inspect.signature(_template.Adapter.__init__).parameters)
    assert [Path(path).name for path in adapter.numeric_files] == [
        "ling3.py", "ling3_ops.py", "grouped.py", "kda.py", "source.py", "modeling_glm5_next.py"]
    lock = json.loads((fork.REPOSITORY / "third_party/transformers.lock.json").read_text())
    assert adapter.pins() == dict(
        transformers=dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"]),
        numerics=ops.Numerics().as_dict(),
        candidate_gamma_contract="group-eligible-last-ranked-topk-substitution-renormalized-v1")

    class Rounded(ling3.Adapter):
        numerics = ops.Numerics(kda_beta="bf16")
    assert Rounded(adapter.source, []).pins() != adapter.pins()
    from transformers.models.glm5_next import modeling_glm5_next
    copy = tmp_path / "modeling_glm5_next.py"
    copy.write_text(Path(modeling_glm5_next.__file__).read_text())
    monkeypatch.setattr(modeling_glm5_next, "__file__", str(copy))
    with pytest.raises(ValueError, match="not imported from the pinned Transformers source"):
        adapter.pins()


# One complete plain package through the CLI, and the checks the real pilot makes on it.

def package_name(snapshot):
    """The one package a single-codebook MUL1 recipe writes under its ``output``."""
    return naming.package_name(sourcing.SnapshotSource(snapshot).repo, "mul1", 4, mc=False)


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    """``(recipe, run root, package directory, the package's finalize result)``."""
    base = tmp_path_factory.mktemp("reference")
    root, output = base / "root", base / "output"
    recipe = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, output))
    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(root, patch.setattr)
        cli.preflight(recipe, root, device="cpu")
        result = cli.run(recipe, root, device="cpu", workers=1, witness=True, budgets=tiny.BUDGETS)
    name = package_name(snapshot)
    assert result["status"] == "complete" and list(result["packages"]) == [name]
    assert result["packages"][name]["output"] == str(output / name)
    assert not (root / "reply-ref").exists()        # a plain package has no reply-reference sidecar
    return recipe, root, output / name, result["packages"][name]


class Decode(glm_tiny.Codebook):
    """A plugin decode in the engine reference's own tile layout."""

    def decode_tiles(self, packed, bits):
        import numpy as np
        tiles = verify.engine_reference(self).decode_tiles(packed.numpy().tobytes(), bits)
        return torch.from_numpy(tiles.transpose(1, 0, 2).reshape(16, 128).astype(np.float16))


def package_files(output):
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


def test_the_package_keeps_every_native_byte_and_drops_the_routed_fp8_scales(reference, snapshot, monkeypatch):
    recipe, root, output, result = reference
    tiny.prepare(root, monkeypatch.setattr)
    adapter = ling3.Adapter(sourcing.SnapshotSource(snapshot), [])
    plan = writer.Plan(adapter, glm_tiny.Codebook("mul1"))
    assert result["kind"] == "plain" and plan.plain and not (output / "cuteafd-mc.json").exists()
    checked = verify.plain_package(adapter, plan, glm_tiny.Codebook("mul1"), output)
    native = sum(extent.nbytes for name, extent in adapter.inventory.items() if adapter.role(name) == "native")
    assert checked["source"]["native_bytes_compared"] == native and checked["source"]["comparison"] == "exhaustive"
    assert checked["source"]["dropped_expert_weights"] == checked["source"]["dropped_expert_scales"] == 5 * 32 * 3
    discovered = plain.discover(output)
    stored = set(discovered.native)
    assert P + "6.mlp.experts.0.up_proj.weight_scale_inv" in stored and P + "6.eh_proj.weight" in stored
    assert P + "2.attention.q_a_proj.weight_scale_inv" in stored
    assert not any(name.startswith(P + "2.mlp.experts.") for name in stored)
    config = json.loads((output / "config.json").read_text())
    declaration = config.pop("quantization_config")
    source_config = tiny.document()
    assert declaration["native_quantization_config"] == source_config.pop("quantization_config")
    assert config == source_config and declaration["bits"] == 4 and "core_bits" not in declaration
    # Every expert's selection is recorded under the grouped recovery contract.
    import csv
    rows = list(csv.DictReader((output / "per-module-errors.csv").read_text().splitlines()))
    assert len(rows) == 5 * 32 * 3 and {row["candidate_gamma_contract"] for row in rows} == {
        grouped.CANDIDATE_GAMMA_CONTRACT}
    assert sorted(path.name for path in output.iterdir() if path.suffix != ".safetensors") == sorted(
        [*tiny.ASSETS, "config.json", "model.safetensors.index.json", "quantize_config.json", "per-module-errors.csv"])
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    report = cli.verify(recipe, root, device="cpu")
    assert report["status"] == "loader-pending" and report["package"]["kind"] == "plain"
    assert json.loads((root / "packages" / output.name / "verification.json").read_text()) == report
    assert [row["module"] for row in report["golden_decode"]] == [P + "1.mlp.experts.0.gate_proj"]
    measured = {row["module"].rsplit(".", 1)[1] for row in report["heldout"]}
    assert measured == {"gate_proj", "up_proj", "down_proj"} and len(report["heldout"]) == 5 * 3
    assert all(0 < row["heldout_nmse"] <= row["heldout_bar"] for row in report["heldout"])


@pytest.mark.parametrize("unit,groups,workers", [("layer-02", 1, 1), ("layer-05", 1, 2)])
def test_kill_mid_layer_then_restart_is_byte_identical(reference, snapshot, tmp_path, unit, groups, workers):
    _, reference_root, reference_output, _ = reference
    name = reference_output.name
    recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output")
    command = [sys.executable, str(Path(tiny.__file__)), "--recipe", str(recipe), "--root", str(tmp_path / "root"),
               "--workers", str(workers)]
    environment = dict(minimal_env(), PYTHONPATH=os.pathsep.join(sys.path))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True,
                            env=environment)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "root/journal/frontier.json").read_text())
    units = ling3.Adapter(sourcing.SnapshotSource(snapshot), []).units()
    assert frontier["units"] == units[:units.index(unit)]
    assert not (tmp_path / "output" / name / "quantize_config.json").exists()
    assert not (tmp_path / "root/run.json").exists()
    resumed = subprocess.run(command, capture_output=True, env=environment)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert package_files(tmp_path / "output" / name) == package_files(reference_output)
    layers = lambda root: [json.loads(path.read_text()) | dict(evidence=None)
                           for path in sorted((root / "journal/layers").iterdir())]
    assert layers(tmp_path / "root") == layers(reference_root)
    # Provenance across the restart: every persisted selection record (the journal's per-unit metrics,
    # read back on resume, and the package CSV built from them) names the grouped contract, for the
    # layers sealed before the kill and after it alike. The pass's default label is persisted nowhere:
    # not in the journal's layer manifests, events, frontier or metrics, nor in the package.
    default, ours = calibrate.CANDIDATE_GAMMA_CONTRACT.encode(), grouped.CANDIDATE_GAMMA_CONTRACT
    for run_root, run_output in ((tmp_path / "root", tmp_path / "output" / name), (reference_root, reference_output)):
        metrics = {path.stem: json.loads(path.read_text()) for path in (run_root / "journal/metrics" / name).iterdir()}
        routed = [f"layer-{index:02d}" for index in range(1, 6)]
        assert all(len(metrics[name]) == 3 * 32 for name in routed) and unit in routed
        assert {row["candidate_gamma_contract"] for name in routed for row in metrics[name]} == {ours}
        assert ours in (run_output / "per-module-errors.csv").read_text()
        persisted = [path for base in (run_root, run_output) for path in base.rglob("*")
                     if path.is_file() and path.suffix != ".safetensors"]
        assert len(persisted) > 20 and not any(default in path.read_bytes() for path in persisted)


def test_a_pilot_over_the_leading_layers_is_not_a_package_and_an_mc_recipe_is_refused(reference, snapshot, tmp_path,
                                                                                      monkeypatch):
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output"))
    root = tmp_path / "root"
    tiny.prepare(root, monkeypatch.setattr)
    cli.preflight(recipe, root, device="cpu")
    result = cli.run(recipe, root, device="cpu", layers=2, budgets=tiny.BUDGETS)
    name = package_name(snapshot)
    assert result["status"] == "pilot" and result["units"] == ["embed", "layer-00", "layer-01"]
    assert list(result["packages"]) == [name]
    assert not (tmp_path / "output" / name / "config.json").exists()
    audit = cli.audit(recipe, root, layers=2)
    assert audit["kind"] == "plain" and audit["views"] == []
    assert list(audit["packages"]) == [name] and set(audit["packages"][name]["stacks"]) == {"native", "experts"}
    # A pilot-scoped preflight admits that pilot (and a shorter one), never a longer pass.
    scoped_recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "scoped.toml", snapshot, tmp_path / "scoped-output"))
    scoped = tmp_path / "scoped"
    tiny.prepare(scoped, monkeypatch.setattr)
    receipt = cli.preflight(scoped_recipe, scoped, device="cpu", layers=2)
    assert receipt["units"] == receipt["scope"] == ["embed", "layer-00", "layer-01"] and len(receipt["standalone"]) == 2
    assert cli.run(scoped_recipe, scoped, device="cpu", layers=2, budgets=tiny.BUDGETS)["status"] == "pilot"
    for longer in (dict(layers=4), dict()):
        with pytest.raises(ValueError, match="scoped to a shorter pass"):
            cli.run(scoped_recipe, scoped, device="cpu", budgets=tiny.BUDGETS, **longer)
    # (#1469 3) Pilots of 3 and 4 layers share the representative prefix embed + layers 0-2 (layer 3 is
    # layer 1's kind), so the prefix alone cannot tell them apart: the receipt's recorded scope does.
    source = sourcing.SnapshotSource(snapshot)
    three, four = (ling3.Adapter(source, [], units=["embed", *[f"layer-{i:02d}" for i in range(n)]]) for n in (3, 4))
    assert three.preflight_units() == four.preflight_units() == ["embed", "layer-00", "layer-01", "layer-02"]
    same_recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "same.toml", snapshot, tmp_path / "same-output"))
    same = tmp_path / "same"
    tiny.prepare(same, monkeypatch.setattr)
    receipt = cli.preflight(same_recipe, same, device="cpu", layers=3)
    assert receipt["units"] == three.preflight_units() and receipt["scope"] == three.units()
    with pytest.raises(ValueError, match=r"scoped to a shorter pass: it lacks \['layer-03'\]"):
        cli.run(same_recipe, same, device="cpu", layers=4, budgets=tiny.BUDGETS)
    with pytest.raises(ValueError, match="scoped to a shorter pass"):
        cli.verify(same_recipe, same, device="cpu", layers=4)
    assert not (tmp_path / "same-output").exists() or not list((tmp_path / "same-output").iterdir())
    assert cli.run(same_recipe, same, device="cpu", layers=3, budgets=tiny.BUDGETS)["units"] == three.units()
    # An unscoped (whole-prefix) receipt carries no scope and admits any pilot, as before.
    assert "scope" not in json.loads((root / "preflight.json").read_text())
    mc = cli.Recipe.load(tiny.write_recipe(tmp_path / "mc.toml", snapshot, tmp_path / "mc", core_widths="[8, 6]"))
    with pytest.raises(ValueError, match="plain package"):
        cli.audit(mc, root)
