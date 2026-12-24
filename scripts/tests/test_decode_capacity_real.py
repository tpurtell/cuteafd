"""CPU checks of the real-weight decode-capacity qualification (#951).

The card run needs a Spark and a released package; these check without one that the script parses
its arguments, plans the batches the engine admits, compares bits, and slices a checkpoint the
way the engine loads a TP rank, for every storage it reads. The checkpoints are tiny safetensors
files written here with counting payloads, so every byte's origin can be checked.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("decode_capacity_real", ROOT / "scripts/qualify/decode_capacity_real.py")
dcr = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dcr  # dataclasses resolve annotations through the module
spec.loader.exec_module(dcr)

H, I_FULL, E = 256, 512, 3


def geometry(kind, slice_=128, wire=False, capacities=(1, 16, 80, 128, 256, 1024, 4096)):
    return dcr.Geometry(kind, H, slice_, E, 2, wire, tuple(capacities))


def counting(shape, dtype=torch.uint8, salt=0):
    n = 1
    for d in shape:
        n *= d
    values = (torch.arange(n, dtype=torch.int64) * 7 + salt) % 251
    return values.to(torch.uint8).view(shape).view(dtype) if dtype != torch.float32 else \
        (values.float() / 64 + 1).view(shape)


def write(tmp_path, tensors):
    safetensors_torch.save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in tensors}}))
    return dcr.Checkpoint(tmp_path)


def test_arguments_and_their_limits():
    args = dcr.parse_args(["--package", "p", "--snapshot", "s", "--layer", "3", "--out", "o"])
    assert (args.first, args.width, args.seeds, args.memory_fraction) == (0, 0, 4, 0.3)
    for bad in (["--layer", "-1"], ["--layer", "1", "--seeds", "0"], ["--layer", "1", "--memory-fraction", "0"]):
        with pytest.raises(SystemExit):
            dcr.parse_args(["--package", "p", "--snapshot", "s", "--out", "o", *bad])
    with pytest.raises(SystemExit):
        dcr.parse_args(["--package", "p", "--layer", "1", "--out", "o"])


def test_info_words_and_decode_plan():
    words = [0] * 20
    words[0] = 7 | (7 << 8) | (4 << 16) | (1 << 24)
    words[1:8] = [4608, 576, 384, 8, 2304, 4, 1]
    words[8] = int.from_bytes(torch.tensor([10.0]).numpy().tobytes(), "little")
    words[9:17] = [7, 1, 16, 80, 128, 256, 1024, 4096]
    g = dcr.Geometry.from_words(words)
    assert (g.kind, g.hidden, g.slice, g.experts, g.topk, g.wire, g.swiglu_limit) == \
        ("nvfp4dyn", 4608, 576, 384, 8, False, 10.0)
    assert g.fused and g.fp4 and g.group == 16
    assert g.decode_capacities() == (1, 16, 80, 128) and g.rows() == 128
    # Without m128 the first wider capacity takes waves of 81..128 rows and is compared too.
    assert geometry("fp8", capacities=(1, 16, 80, 256)).decode_capacities() == (1, 16, 80, 256)
    plan = dcr.runs(g)
    labels = [label for label, *_ in plan]
    assert {"n=16", "n=17", "n=80", "n=81", "n=128", "first row alone in m128", "n=16 in m80",
            "n=17 in m128", "n=128 reversed rows"} <= set(labels)
    assert all(rows <= 128 and (cap is None or cap >= rows) for _, rows, cap, _ in plan)
    assert dcr.first_fit(g.capacities, 17) == 80 and dcr.first_fit(g.capacities, 1) == 1


def test_compare_counts_bits_and_names_rows():
    ref = torch.randn(5, 8).bfloat16()
    assert dcr.compare(ref.clone(), ref) == {"elements": 40, "differ": 0}
    got = ref.clone()
    got.view(torch.int16)[3, 2] ^= 1
    r = dcr.compare(got, ref)
    assert (r["differ"], r["rows"], r["rows_differ"], r["max_ulp"]) == (1, [3], 1, 1)
    # +0 and -0 differ in bits, and the comparison is on bits.
    zeros = torch.zeros(1, 2).bfloat16()
    assert dcr.compare(-zeros, zeros)["differ"] == 2
    with pytest.raises(ValueError):
        dcr.compare(ref.float(), ref)


def per_expert(prefix, layer, kind):
    tensors = {}
    for e in range(E):
        for p, (rows, cols) in (("gate", (I_FULL, H)), ("up", (I_FULL, H)), ("down", (H, I_FULL))):
            salt = e * 10 + {"gate": 1, "up": 2, "down": 3}[p]
            stem = f"{prefix}layers.{layer}.mlp.experts.{e}.{p}_proj"
            if kind == "fp8":
                tensors[f"{stem}.weight"] = counting((rows, cols), torch.float8_e4m3fn, salt)
                tensors[f"{stem}.weight_scale_inv"] = counting((rows // 128, cols // 128), torch.float32, salt)
            else:
                group = 32 if kind == "mxfp4" else 16
                tensors[f"{stem}.weight"] = counting((rows, cols // 2), salt=salt)
                tensors[f"{stem}.weight_scale"] = counting((rows, cols // group),
                                                           torch.uint8 if kind == "mxfp4" else torch.float8_e4m3fn, salt)
                if kind == "nvfp4":
                    tensors[f"{stem}.weight_scale_2"] = torch.tensor(0.5 + salt, dtype=torch.float32)
                    tensors[f"{stem}.input_scale"] = torch.tensor(0.25 + salt, dtype=torch.float32)
    return tensors


def test_fp8_rank_slice_matches_the_engine(tmp_path):
    src = per_expert("model.", 4, "fp8")
    ckpt = write(tmp_path, src)
    g = geometry("fp8")
    W = dcr.load_layer(ckpt, 4, g, first=128, width=128)
    assert [tuple(w.shape) for w in W] == [(E, 128, H), (E, 1, 2), (E, 128, H), (E, 1, 2), (E, H, 128), (E, 2, 1)]
    for e in range(E):
        stem = f"model.layers.4.mlp.experts.{e}"
        assert torch.equal(W[2][e], src[f"{stem}.up_proj.weight"][128:256].view(torch.uint8))
        assert torch.equal(W[3][e], src[f"{stem}.up_proj.weight_scale_inv"][1:2])
        assert torch.equal(W[4][e], src[f"{stem}.down_proj.weight"][:, 128:256].view(torch.uint8))
        assert torch.equal(W[5][e], src[f"{stem}.down_proj.weight_scale_inv"][:, 1:2])


def test_mxfp4_rows_pad_to_the_stored_width_and_u32_scale_rows(tmp_path):
    src = per_expert("model.language_model.", 2, "mxfp4")
    ckpt = write(tmp_path, src)
    g = geometry("mxfp4", slice_=128)
    W = dcr.load_layer(ckpt, 2, g, first=0, width=96)  # 3 K32 blocks of a 128-row stored slice
    stem = "model.language_model.layers.2.mlp.experts.1"
    assert tuple(W[0].shape) == (E, 128, H // 2) and tuple(W[1].shape) == (E, 128, H // 32)
    assert torch.equal(W[0][1, :96], src[f"{stem}.gate_proj.weight"][:96]) and not W[0][:, 96:].any()
    # Down: 96 columns = 48 packed bytes and 3 scale bytes per row, scale rows padded to 4 bytes.
    assert tuple(W[5].shape) == (E, H, 4)
    assert torch.equal(W[4][1, :, :48], src[f"{stem}.down_proj.weight"][:, :48]) and not W[4][:, :, 48:].any()
    assert torch.equal(W[5][1, :, :3], src[f"{stem}.down_proj.weight_scale"][:, :3]) and not W[5][:, :, 3:].any()


@pytest.mark.parametrize("divisor", [False, True])
def test_nvfp4_scale_region_holds_grids_then_alphas_then_input_scales(tmp_path, divisor):
    src = per_expert("model.", 1, "nvfp4")
    if divisor:  # compressed-tensors names (MiniMax): w1/w3/w2 under block_sparse_moe
        rename = {"gate_proj.weight": "w1.weight_packed", "up_proj.weight": "w3.weight_packed",
                  "down_proj.weight": "w2.weight_packed"}
        renamed = {}
        for name, t in src.items():
            name = name.replace(".mlp.experts.", ".block_sparse_moe.experts.")
            for p, w in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
                name = name.replace(f"{p}.weight_scale_2", f"{w}.weight_global_scale") \
                    .replace(f"{p}.input_scale", f"{w}.input_global_scale") \
                    .replace(f"{p}.weight_scale", f"{w}.weight_scale")
            for old, new in rename.items():
                name = name.replace(old, new)
            renamed[name] = t
        src = renamed
    ckpt = write(tmp_path, src)
    g = geometry("nvfp4div" if divisor else "nvfp4", slice_=128)
    W = dcr.load_layer(ckpt, 1, g, first=128, width=128)
    grid = E * 128 * (H // 16)
    up = W[3]
    assert up.numel() == grid + 8 * E
    alphas, inputs = up[grid:grid + 4 * E].view(torch.float32), up[grid + 4 * E:].view(torch.float32)
    assert alphas.tolist() == [0.5 + e * 10 + 2 for e in range(E)]
    assert inputs.tolist() == [0.25 + e * 10 + 2 for e in range(E)]
    stem = "model.layers.1.block_sparse_moe.experts.2.w3" if divisor else "model.layers.1.mlp.experts.2.up_proj"
    leaf = "weight_packed" if divisor else "weight"
    assert torch.equal(W[2][2], src[f"{stem}.{leaf}"][128:256])
    assert torch.equal(up[:grid].view(E, 128, H // 16)[2], src[f"{stem}.weight_scale"][128:256].view(torch.uint8))
    # The oracle's dequantization applies alpha as a multiplier, or its reciprocal for the divisor convention.
    q = dcr.dequant(W, 1, 2, g)
    factor = alphas[2] if not divisor else 1 / alphas[2]
    plain = dcr.fp4_values(W[2][2]) * up[:grid].view(E, 128, H // 16)[2].view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    assert torch.allclose(q, plain * factor, equal_nan=True)  # counting bytes include E4M3 NaN codes


def fused(prefix, layer, dynamic):
    tensors = {}
    pack, group = (2, 16) if dynamic else (1, 32)
    weight = torch.uint8 if dynamic else torch.float8_e4m3fn
    scale = torch.float8_e4m3fn if dynamic else torch.uint8
    tensors[f"{prefix}layers.{layer}.mlp.experts.w13_weight"] = counting((E, 2 * I_FULL, H // pack), weight, 1)
    tensors[f"{prefix}layers.{layer}.mlp.experts.w13_weight_scale"] = counting((E, 2 * I_FULL, H // group), scale, 2)
    tensors[f"{prefix}layers.{layer}.mlp.experts.w2_weight"] = counting((E, H, I_FULL // pack), weight, 3)
    tensors[f"{prefix}layers.{layer}.mlp.experts.w2_weight_scale"] = counting((E, H, I_FULL // group), scale, 4)
    if dynamic:
        for stem, base in (("w13", 2.0), ("w2", 3.0)):
            tensors[f"{prefix}layers.{layer}.mlp.experts.{stem}_weight_amax"] = torch.arange(E, dtype=torch.float32) + base
            tensors[f"{prefix}layers.{layer}.mlp.experts.{stem}_weight_outer_scale_denominator"] = torch.tensor([2688.0])
    return tensors


@pytest.mark.parametrize("dynamic", [True, False])
def test_fused_w13_interleaves_gate_and_up_rows(tmp_path, dynamic):
    src = fused("model.llm.", 0, dynamic)
    ckpt = write(tmp_path, src)
    g = geometry("nvfp4dyn" if dynamic else "mxfp8", slice_=128)
    W = dcr.load_layer(ckpt, 0, g, first=128, width=128)
    w13 = src["model.llm.layers.0.mlp.experts.w13_weight"].view(torch.uint8)
    s13 = src["model.llm.layers.0.mlp.experts.w13_weight_scale"].view(torch.uint8)
    assert torch.equal(W[0], w13[:, 256:512:2]) and torch.equal(W[2], w13[:, 257:512:2])
    group = 16 if dynamic else 32
    gate_scales = W[1][:E * 128 * (H // group)].view(E, 128, H // group) if dynamic else W[1][:, :, :H // group]
    assert torch.equal(gate_scales, s13[:, 256:512:2])
    if dynamic:
        tail = W[1][E * 128 * (H // 16):].view(torch.float32)
        assert tail.tolist() == [2.0, 3.0, 4.0, 2688.0]
        assert W[5][E * H * 8:].view(torch.float32).tolist() == [3.0, 4.0, 5.0, 2688.0]
    else:
        assert tuple(W[5].shape) == (E, H, 4)  # 128 / 32 scale bytes per row, on whole words
    # The halves reading the oracle has to reject really differs from the stored order.
    wrong = dcr.wrong_readings(W, g)["w13 as halves"]
    assert not torch.equal(wrong[0], W[0]) and wrong[0].shape == W[0].shape and wrong[1].shape == W[1].shape


def test_package_and_checkpoint_storage_must_agree(tmp_path):
    ckpt = write(tmp_path, per_expert("model.", 1, "fp8"))
    with pytest.raises(ValueError):
        dcr.load_layer(ckpt, 1, geometry("mxfp8"))
    with pytest.raises(ValueError):
        dcr.load_layer(ckpt, 1, geometry("fp8"), first=0, width=256)


@pytest.mark.parametrize("kind,wire", [("fp8", True), ("mxfp4", True), ("nvfp4", False), ("nvfp4dyn", False)])
def test_reversed_k_blocks_keep_every_product(kind, wire):
    g = geometry(kind, wire=wire)
    pack = 2 if g.fp4 else 1
    W = [counting((E, 128, H // pack), salt=1)]
    if kind == "fp8":
        W.append(counting((E, 1, H // 128), torch.float32, 2))
    else:
        grid = counting((E, 128, H // g.group), salt=2)
        W.append(torch.cat([grid.flatten(), counting((8,), salt=9)]) if kind.startswith("nvfp4") else grid)
    W += [w.clone() for w in W] + [torch.zeros(1), torch.zeros(1)]
    x = dcr.inputs(4, 0, "plain", g, "cpu")
    xr, WR = dcr.reverse_k(x, W, g)
    xrr, WRR = dcr.reverse_k(xr, WR, g)
    assert torch.equal(xrr, x) and all(torch.equal(a, b) for a, b in zip(WRR, W))
    assert not torch.equal(xr, x) and not torch.equal(WR[0], W[0])
    if kind.startswith("nvfp4"):  # the per-expert scalars after the grids stay where they are
        assert torch.equal(WR[1][-8:], W[1][-8:])


def test_routes_and_one_route_weights():
    g = geometry("mxfp8")
    ids, gamma = dcr.routing(8, 0, "same", g, "cpu")
    assert (ids == ids[:1]).all() and torch.allclose(gamma.sum(1), torch.ones(8))
    one = dcr.one_route(gamma, 1, g)
    assert ((one != 0).sum(1) == 1).all() and torch.equal(one[one != 0], gamma[one != 0])
    assert (dcr.one_route(gamma, 1, geometry("fp8")).sum(1) == 1).all()
    mixed, _ = dcr.routing(8, 0, "mixed", geometry("fp8"), "cpu")
    assert all({0, 1} <= set(row.tolist()) for row in mixed)


def test_static_nvfp4_inputs_fit_the_calibrated_range():
    scales = torch.tensor([0.5, 0.25, 1.0])
    region = torch.cat([torch.zeros(16, dtype=torch.uint8), scales.view(torch.uint8), scales.view(torch.uint8)])
    W = [None, region]
    assert dcr.calibrated_amax(W, geometry("nvfp4")) == 0.5 * 2688 * 0.25
    assert dcr.calibrated_amax(W, geometry("nvfp4div")) == 0.5 * 2688 / 1.0
    assert dcr.calibrated_amax(W, geometry("nvfp4dyn")) is None and dcr.calibrated_amax(W, geometry("fp8")) is None
    x = dcr.inputs(4, 0, "outlier", geometry("nvfp4"), "cpu", amax=336.0)
    assert torch.allclose(x.float().abs().amax(1), torch.full((4,), 336.0), rtol=1e-2)


def test_static_nvfp4_activation_rounding():
    v = torch.tensor([0.25, 0.75, 1.25, 2.5, 5.0, 7.0, -0.75, -2.6])
    assert dcr.e2m1_nearest(v).tolist() == [0.0, 1.0, 1.0, 2.0, 4.0, 6.0, -1.0, -3.0]
    # One block of 16 whose largest value is 6 at global scale 1: scale 1, the values are E2M1 already.
    block = torch.tensor([6.0, -4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0] * 2)
    assert torch.equal(dcr.nvfp4_activation(block, 1.0), block)
    # A global scale of 2 halves the representable range: values are quantized in the scaled domain.
    assert torch.equal(dcr.nvfp4_activation(block / 2, 2.0), block / 2)


def test_misaligned_rank_rows_are_refused(tmp_path):
    ckpt = write(tmp_path, per_expert("model.", 1, "fp8"))
    with pytest.raises(ValueError, match="multiples of 128"):
        dcr.load_layer(ckpt, 1, geometry("fp8"), first=4, width=124)
    with pytest.raises(ValueError, match="multiples of 128"):
        dcr.load_layer(ckpt, 1, geometry("fp8"), first=0, width=96)
    (tmp_path / "mx").mkdir()
    mx = write(tmp_path / "mx", per_expert("model.", 1, "mxfp4"))
    with pytest.raises(ValueError, match="multiples of 32"):
        dcr.load_layer(mx, 1, geometry("mxfp4"), first=16, width=96)


def test_capacity_errors_name_the_package_capacities():
    with pytest.raises(ValueError, match=r"no capacity holds 17 rows \(package capacities \[1, 16\]\)"):
        dcr.first_fit((16, 1), 17)
    with pytest.raises(ValueError, match=r"no decode capacity \(capacities \[\]\)"):
        geometry("fp8", capacities=()).rows()


class OraclePackage:
    """Stands in for a released package on the CPU: every launch returns the oracle's rows, and
    ``skew`` flips one bit of the first row of every batch of more than one row."""

    def __init__(self, g, skew):
        self.g, self.skew = g, skew

    def launch(self, x, ids, gamma, W, capacity=None):
        out = dcr.oracle(x, ids, gamma, W, self.g).bfloat16()
        if self.skew and x.shape[0] > 1:
            out.view(torch.int16)[0, 0] ^= 1
        return out

    def close(self):
        pass


def fp8_layer(g):
    gen = torch.Generator().manual_seed(5)
    W = []
    for rows, cols in ((g.slice, g.hidden), (g.slice, g.hidden), (g.hidden, g.slice)):
        codes = (torch.randn((g.experts, rows, cols), generator=gen) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
        W += [codes.view(torch.uint8), torch.rand((g.experts, rows // 128, cols // 128), generator=gen) * 0.01 + 0.005]
    return W


@pytest.mark.parametrize("skew,status", [(False, 0), (True, dcr.FAILED)])
def test_a_differing_row_fails_the_qualification_with_status_4(tmp_path, skew, status):
    g = geometry("fp8", wire=True, capacities=(1, 16))
    out = tmp_path / "q.jsonl"
    args = dcr.parse_args(["--package", "fake", "--snapshot", "none", "--layer", "0", "--seeds", "1", "--out", str(out)])
    assert dcr.qualify(args, package=OraclePackage(g, skew), weights=fp8_layer(g), device="cpu") == status
    events = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds.count("oracle control") == 1 and "summary" in kinds
    if skew:
        assert "DIFF" in kinds and kinds[-1] == "FAIL" and "differ from m1" in events[-1]["reason"]
    else:
        assert "DIFF" not in kinds and "FAIL" not in kinds and events[-1]["differ"] == 0


class NaNPackage(OraclePackage):
    """Returns NaN from the oracle launch (call 1) or from the oracle control's launch (call 2)."""

    def __init__(self, g, nan_call):
        super().__init__(g, False)
        self.nan_call, self.calls = nan_call, 0

    def launch(self, x, ids, gamma, W, capacity=None):
        self.calls += 1
        out = super().launch(x, ids, gamma, W, capacity)
        return torch.full_like(out, float("nan")) if self.calls == self.nan_call else out


@pytest.mark.parametrize("nan_call,check", [(1, "oracle"), (2, "oracle control")])
def test_a_nan_score_fails_the_oracle_and_its_control_with_status_4(tmp_path, nan_call, check):
    g = geometry("fp8", wire=True, capacities=(1, 16))
    out = tmp_path / "q.jsonl"
    args = dcr.parse_args(["--package", "fake", "--snapshot", "none", "--layer", "0", "--seeds", "1", "--out", str(out)])
    assert dcr.qualify(args, package=NaNPackage(g, nan_call), weights=fp8_layer(g), device="cpu") == dcr.FAILED
    events = [json.loads(line) for line in out.read_text().splitlines()]
    scored = [e for e in events if e["event"] == check]
    assert scored and scored[-1]["ok"] is False
    assert events[-1]["event"] == "FAIL" and "summary" not in [e["event"] for e in events]


@pytest.fixture(scope="module")
def native():
    spec = importlib.util.spec_from_file_location("v41", ROOT / "scripts/qualify/decode_capacity_v41.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def test_v41_library_binding(native):
    library = Path(native.__file__)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    native.verify_library(library, digest)
    for bad in (None, "", digest[::-1]):
        with pytest.raises(ValueError, match="native_library_sha256"):
            native.verify_library(library, bad)


@pytest.mark.parametrize("role,decode", [("spark", [1, 16, 64, 256]), ("spark_tp3", [1, 16, 64])])
def test_v41_reference_width_excludes_prefill(native, role, decode):
    package = dict(role=role, quant_mode="nvfp4", share_input=False, decode_capacities=decode,
                   variants=[{"capacity_rows": n} for n in (1, 16, 64, 256, 1024, 4096)],
                   geometry=dict(hidden=5120, topk=6, intermediate=768, kernel_intermediate=768, experts=384))
    g = native.geometry(package, role, dcr.Geometry)
    assert g.rows() == decode[-1]
    assert max(n for _, n, *_ in dcr.runs(g)) == decode[-1]


def v41_tensors():
    source = {}
    for name, tensor in per_expert("", 1, "nvfp4").items():
        name = name.replace(".mlp.", ".ffn.").replace("gate_proj", "w1").replace("up_proj", "w3").replace("down_proj", "w2")
        source[name] = tensor
    return source


@pytest.mark.parametrize("leaf", ["weight_scale_2", "input_scale"])
@pytest.mark.parametrize("wrong_dtype", [False, True])
def test_v41_global_scale_header_rejected_before_payload(tmp_path, leaf, wrong_dtype, monkeypatch):
    source = v41_tensors()
    key = f"layers.1.ffn.experts.{E - 1}.w2.{leaf}"
    source[key] = source[key].half() if wrong_dtype else source[key].repeat(2)
    ckpt = write(tmp_path, source)
    monkeypatch.setattr(ckpt, "tensor", lambda name: pytest.fail(f"read payload {name}"))
    g = dcr.Geometry("nvfp4", H, 256, E, 2, False, (1, 16, 64, 256), 10, "spark")
    with pytest.raises(ValueError, match=f"expected one FP32 value for {key}"):
        dcr.load_layer(ckpt, 1, g, first=128, width=128)


def test_v41_native_nvfp4_slice_and_launch_planes(tmp_path, native):
    source = v41_tensors()
    for leaf in ("weight_scale_2", "input_scale"):
        key = "layers.1.ffn.experts.0.w2." + leaf
        source[key] = source[key].reshape(1)
    g = dcr.Geometry("nvfp4", H, 256, E, 2, False, (1, 16, 64, 256), 10, "spark")
    assert g.rows() == 256 and {65, 255, 256} <= {n for _, n, *_ in dcr.runs(g)}
    weights = dcr.load_layer(write(tmp_path, source), 1, g, first=128, width=128)
    with pytest.raises(ValueError, match="gate and up"):
        native.pack(weights, g)
    weights[3][-8 * E:] = weights[1][-8 * E:]
    slots = native.pack(weights, g)
    stem = "layers.1.ffn.experts.1."
    for p, first in (("w3", 0), ("w1", 256)):
        assert torch.equal(slots[22][1, first:first + 128], source[stem + p + ".weight"][128:256])
        assert not slots[22][1, first + 128:first + 256].any()
        # Independent byte offset from cuteafd_nvfp4_scale_offset.
        for row, col in ((0, 0), (31, 4), (32, 11), (63, 15)):
            offset = first * 16 + (col // 4) * 512 + (row % 32) * 16 + (row // 32) * 4 + col % 4
            assert slots[23][1].flatten()[offset] == source[stem + p + ".weight_scale"].view(torch.uint8)[128 + row, col]
    assert torch.equal(slots[24][1, :, :64], source[stem + "w2.weight"][:, 64:128])
    assert not slots[24][1, :, 64:].any()
    assert slots[25][1].flatten()[1027] == 0
    for p, scale, alpha in (("w1", 37, 38), ("w2", 40, 39)):
        value = source[stem + p + ".input_scale"]
        assert slots[scale][1] == 1 / value
        assert slots[alpha][1] == value * source[stem + p + ".weight_scale_2"]
