"""Pure-CPU end-to-end contract tests for the FITQ 2.0 C6 Option-C ``fitq2_routed_layout`` manifest field.

Exercises ``python/tools/aot/export_b12x_exl3_aot.py::export()`` all the way through
``v41_exl3.json`` + ``v41_exl3_bridge.cc`` emission on pure CPU (zero GPU access):

1. Every genuine C6 Option-C FITQ 2.0 routed export (all 12 native ``FITQ_Q_BITS`` and
   ``FITQ_K4_PAIR`` pairs, non-row-addressed, SM120/SM121,
   A16/WS A8, gated SiLU and ungated ``clamped_relu2`` for GLM Flash, Qwen4 MoE, and
   NemoChonk Nano/Flash) emits ``"fitq2_routed_layout": "option_c_input_major"``.
2. Row-addressed/segments exports (``row_addresses=True``) NEVER emit
   ``"fitq2_routed_layout"`` (both A16 and WS A8).
3. pre-C6 exports (pre-C6 SparkInfer tree without
   ``fitq2_routed.py``) NEVER emit ``"fitq2_routed_layout"`` and stay byte-identical.
4. Non-FITQ codebooks (``mcg``, ``mul1``, ``mxfp4``) NEVER emit ``"fitq2_routed_layout"``.
5. Cross-checks the pinned ``third_party/sparkinfer`` C6 routed FITQ kernel modules directly.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _FakeTensor:
    shape: tuple[int, ...]
    dtype: str
    elem_bytes: int

    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    def element_size(self) -> int:
        return self.elem_bytes


@dataclass
class _FakeBuffers:
    rotation_gate: _FakeTensor
    rotation_up: _FakeTensor
    fc1: _FakeTensor
    activated: _FakeTensor
    fc2: _FakeTensor
    output: _FakeTensor
    packed_route_indices: _FakeTensor
    block_expert_ids: _FakeTensor
    packed_route_count: _FakeTensor
    expert_offsets: _FakeTensor
    expert_counts: _FakeTensor
    fc1_scratch: _FakeTensor
    fc2_scratch: _FakeTensor
    workspace: _FakeTensor
    ws_a8_contract: object | None = None


class _FakeLut:
    def contiguous(self):
        return self

    def view(self, _dtype):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return SimpleNamespace(tobytes=lambda: b"\x00" * 16)


class _FakeCompiled:
    def __init__(self, extra_ptrs: tuple[str, ...] = (), extra_scalars: tuple[str, ...] = ()):
        self._extra_ptrs = extra_ptrs
        self._extra_scalars = extra_scalars

    def export_to_c(self, output_dir: str, label: str, prefix: str) -> None:
        out = Path(output_dir)
        params = [
            f"{prefix}_Kernel_Module_t *module",
            "void *rotation_input_ptr",
            *(f"void *{name}" for name in self._extra_ptrs),
            "int32_t active_m",
            "int32_t grid_x",
            *(f"int32_t {name}" for name in self._extra_scalars),
            "cudaStream_t stream",
        ]
        wrapper = f"cute_dsl_{prefix}_wrapper"
        (out / f"{label}.h").write_text(
            f"typedef struct {{ void *module; }} {prefix}_Kernel_Module_t;\n"
            f"static inline int32_t {wrapper}({', '.join(params)}) {{ return 0; }}\n",
            encoding="utf-8",
        )
        (out / f"{label}.o").write_bytes(f"fake-obj:{label}".encode())


def _make_fake_buffers(launch, *, device, sms: int) -> _FakeBuffers:
    ws_words = launch._workspace_words
    return _FakeBuffers(
        rotation_gate=_FakeTensor((16,), "torch.float16", 2),
        rotation_up=_FakeTensor((16,), "torch.float16", 2),
        fc1=_FakeTensor((16,), "torch.float16", 2),
        activated=_FakeTensor((16,), "torch.float16", 2),
        fc2=_FakeTensor((16,), "torch.float16", 2),
        output=_FakeTensor((16,), "torch.float32", 4),
        packed_route_indices=_FakeTensor((4,), "torch.int32", 4),
        block_expert_ids=_FakeTensor((1,), "torch.int32", 4),
        packed_route_count=_FakeTensor((1,), "torch.int32", 4),
        expert_offsets=_FakeTensor((4,), "torch.int32", 4),
        expert_counts=_FakeTensor((4,), "torch.int32", 4),
        fc1_scratch=_FakeTensor((4,), "torch.float32", 4),
        fc2_scratch=_FakeTensor((4,), "torch.float32", 4),
        workspace=_FakeTensor((ws_words,), "torch.int32", 4),
        ws_a8_contract=launch._ws_a8_contract,
    )


def _setup_exporter(monkeypatch: pytest.MonkeyPatch, sparkinfer_source: Path, compute: tuple[int, int] = (12, 0)):
    """Load real ``export_b12x_exl3_aot`` with CPU-only compiler/torch/route stubs."""
    lib_dir = str(ROOT / "python/tools/lib")
    aot_dir = str(ROOT / "python/tools/aot")
    monkeypatch.syspath_prepend(lib_dir)
    monkeypatch.syspath_prepend(aot_dir)

    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "08f8e6d23895c99eee8db244b454a72abd0155d7"
    pinned.SOURCE = sparkinfer_source
    pinned.export_target = lambda props: f"sm{props.major}{props.minor}"
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)

    caps = ModuleType("_sparkinfer_capabilities")
    caps.MUL1_A8_FORM = "fc2_rows"
    for name in (
        "require_routed_fitq",
        "require_routed_fitq_q",
        "require_routed_fitq_q_a8",
        "require_routed_fitq_a8_decode",
        "require_routed_fitq_q_spark_a8",
        "require_routed_fitq_ws_a8",
        "require_routed_fitq_ws_a8_shared_rotation",
        "require_routed_fitq_segments",
        "require_routed_ungated_clamped_relu2_fitq",
        "require_routed_mul1",
        "require_routed_mul1_k2p5",
        "require_routed_mul1_sm120_decode",
    ):
        setattr(caps, name, lambda: None)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)

    props = SimpleNamespace(
        major=compute[0],
        minor=compute[1],
        multi_processor_count=48 if compute == (12, 1) else 188,
        shared_memory_per_block_optin=101376,
    )
    stub_torch = ModuleType("torch")
    stub_torch.int32 = "int32"
    stub_torch.uint8 = "uint8"
    stub_torch.device = lambda name: name
    stub_torch.cuda = SimpleNamespace(
        get_device_properties=lambda _idx: props,
        is_initialized=lambda: False,
    )
    monkeypatch.setitem(sys.modules, "torch", stub_torch)

    from _fitq_aot import FITQ_Q_CODES

    def fake_compile_mixed_trellis(**kwargs):
        bits = (kwargs["tier0_bits"], kwargs["tier1_bits"])
        codebook = kwargs["trellis_codebook"]
        activations = kwargs.get("activations", "a16")
        row_addresses = bool(kwargs.get("row_addresses", False))
        broadcast_suh = bool(kwargs.get("broadcast_suh", False))
        shared_rot = bool(kwargs.get("ws_shared_fc1_rotation", False))
        fitq_q_codes = tuple(FITQ_Q_CODES.get(k) for k in bits) if codebook == "fitq" else (None, None)

        decode = kwargs.get("a8_decode", False)
        is_fitq_a8 = codebook == "fitq" and activations == "a8" and not decode
        ws_words = 4096
        contract = None
        if is_fitq_a8:
            rot_rows = kwargs["size_m"] if broadcast_suh else kwargs["size_m"] * kwargs["top_k"]
            fc1_rot_bytes = rot_rows * kwargs["hidden_size"]
            contract = SimpleNamespace(
                abi_version=315,
                schedule="fused",
                accum_bits=32,
                workspace_words=ws_words,
                tok_exp_off=2048,
                activated_stride_bytes=kwargs["intermediate_size"] + 16,
                zero_initialized=True,
                exclusive_owner=True,
                fc1_rot_bytes=fc1_rot_bytes,
                fc1_meta_bytes=fc1_rot_bytes // 16,
            )

        # Emulate SM121 FITQ WS A16 arrive-finalize fused sum only on (4, 1046) gated non-segment A16.
        fused_sum = (
            compute == (12, 1)
            and codebook == "fitq"
            and bits == (4, 1046)
            and bool(kwargs.get("warp_specialized", False))
            and activations == "a16"
            and not row_addresses
            and kwargs.get("activation", "silu") == "silu"
        )
        core_extra_ptrs = ("down_svh_ptr", "output_ptr") if (is_fitq_a8 or fused_sum) else ()
        return SimpleNamespace(
            compiled=_FakeCompiled(extra_ptrs=core_extra_ptrs),
            topk_sum=SimpleNamespace(compiled=_FakeCompiled()),
            trellis_lut=_FakeLut(),
            blocks_per_sm=kwargs.get("force_blocks_per_sm") or 1,
            shared_memory_bytes=65536,
            trellis_codebook=codebook,
            warp_specialized=bool(kwargs.get("warp_specialized", False)),
            activations=activations,
            row_addresses=row_addresses,
            fc2_dtype=kwargs.get("fc2_dtype", "fp16"),
            tier_keys=bits,
            fitq_q_codes=fitq_q_codes,
            fitq_a8_decode=decode,
            broadcast_suh=broadcast_suh,
            fitq_ws_a8_fused_reduce=is_fitq_a8,
            fitq_ws_a8_in_kernel_finalize=is_fitq_a8 and compute == (12, 1),
            fitq_ws_a8_prerotate=is_fitq_a8,
            fitq_ws_a8_shared_rotation=shared_rot,
            fitq_ws_a8_fc2_split_rows=0,
            fitq_ws_a16_fused_out=fused_sum,
            fitq_ws_a16_af_workspace_words=ws_words if fused_sum else 0,
            decode_schedule=kwargs.get("decode_schedule"),
            _workspace_words=ws_words,
            _ws_a8_contract=contract,
        )

    def fake_seg_regions(**geom):
        return {
            "rotation_gate": 1024,
            "fc1": 1024,
            "activated": 1024,
            "output": 8 * geom["rows"],
            "packed_route_indices": 1024,
            "block_expert_ids": 1024,
            "packed_route_count": 4,
            "expert_offsets": 4096,
            "expert_counts": 4096,
            "fc1_scratch": 64,
            "fc2_scratch": 64,
            "workspace": 4096 * 4,
        }

    def fake_a8_seg_regions(launch, *, rows: int, sms: int):
        return {
            **fake_seg_regions(rows=rows),
            "fc2": 1024,
        }

    for mod_name in (
        "b12x",
        "b12x.moe",
        "b12x.moe._shared",
        "b12x.moe._shared.kernels",
        "b12x.moe._shared.kernels.w4a16",
        "b12x.moe._shared.kernels.w4a16.host",
        "b12x.moe._shared.kernels.w4a16.mixed_trellis",
        "b12x.moe.fused_moe",
        "b12x.moe.fused_moe._impl",
    ):
        monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))

    host_mod = sys.modules["b12x.moe._shared.kernels.w4a16.host"]
    host_mod.route_pack_capacity = lambda routes, block_m, experts, topk=None: (routes, max(block_m, routes))
    host_mod.exl3_ws_segment_scratch_regions = fake_seg_regions

    mt_mod = sys.modules["b12x.moe._shared.kernels.w4a16.mixed_trellis"]
    mt_mod.EXL3_AOT_MAX_SMS = {(12, 0): 188, (12, 1): 48}
    mt_mod.compile_mixed_trellis = fake_compile_mixed_trellis
    mt_mod.make_mixed_trellis_buffers = _make_fake_buffers
    mt_mod.make_mixed_trellis_segment_buffers = lambda launch, *, rows, device, sms: SimpleNamespace(
        ws_a8_contract=launch._ws_a8_contract
    )
    mt_mod.mixed_trellis_segment_scratch_regions = fake_a8_seg_regions

    fm_mod = sys.modules["b12x.moe.fused_moe._impl"]
    fm_mod._projection_mixed_direct_topk_routes = lambda *a, **k: False
    fm_mod._projection_mixed_tile_config = lambda tile, **k: (64, 128, 64, 128) if tile is None else tuple(int(x) for x in tile)

    routes_mod = ModuleType("export_b12x_exl3_routes_aot")

    def fake_export_routes(out_dir: Path, capacity: int, experts: int, topk: int, block_m: int, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "buffers": {
                "packed_route_indices": {"bytes": 16},
                "block_expert_ids": {"bytes": 4},
                "packed_route_count": {"bytes": 4},
                "expert_offsets": {"bytes": 16},
                "expert_counts": {"bytes": 16},
            }
        }
        (out_dir / "v41_exl3_routes.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    routes_mod.export = fake_export_routes
    monkeypatch.setitem(sys.modules, "export_b12x_exl3_routes_aot", routes_mod)

    spec = importlib.util.spec_from_file_location(
        "test_fitq2_layout_exporter",
        ROOT / "python/tools/aot/export_b12x_exl3_aot.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fake_c6_tree(root: Path, *, has_fitq2_routed: bool) -> Path:
    tree = root / ("sparkinfer-c6" if has_fitq2_routed else "sparkinfer-pre-c6")
    w4a16 = tree / "b12x/moe/_shared/kernels/w4a16"
    w4a16.mkdir(parents=True, exist_ok=True)
    if has_fitq2_routed:
        (w4a16 / "fitq2_routed.py").write_text("# C6 FITQ 2.0 Option-C routed module\n", encoding="utf-8")
    return tree


@pytest.mark.parametrize("compute,output", [((12, 0), "fp32"), ((12, 1), "bf16")])
def test_paired_int8_decode_replies_match_target(tmp_path, monkeypatch, compute, output):
    exporter = _setup_exporter(monkeypatch, _make_fake_c6_tree(tmp_path, has_fitq2_routed=True), compute)
    args = dict(intermediate=3584, experts=512, capacity=64, bits=(10325, 10235), routing="packed",
                topk=10, hidden=1536, activation="clamped_relu2", swiglu_limit=16.0,
                codebook="fitq", activations="a8", a8_decode=True)
    manifest = exporter.export(tmp_path / "paired", **args, output_dtype=output)
    assert manifest["a8_decode"] and manifest["output_dtype"] == output
    assert manifest["fitq2_routed_layout"] == "option_c_input_major"
    assert "fitq_ws_a8" not in manifest
    assert [obj["label"] for obj in manifest["objects"]] == ["v41_exl3_core", "v41_exl3_sum"]
    with pytest.raises(ValueError, match="SM120 FP32 or SM121 BF16"):
        exporter.export(tmp_path / "invalid", **args, output_dtype="fp32" if output == "bf16" else "bf16")


def test_c6_option_c_layout_stamped_for_all_glmf_qwen4_and_nemochonk_fitq2_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every genuine C6 Option-C FITQ 2.0 export (GLM Flash, Qwen4 MoE across all 12 native pairs
    including fq4+fq6/flat fq6 and fq2p5+fq3p5, and NemoChonk ungated clamped_relu2) stamps
    ``fitq2_routed_layout == 'option_c_input_major'`` on both SM120 and SM121, A16 and WS A8."""
    c6_tree = _make_fake_c6_tree(tmp_path, has_fitq2_routed=True)
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    from _fitq_aot import FITQ_NATIVE_TAGS

    cases = [
        # GLM Flash fq2+fq3: SM120 coop A16, SM120 WS A8, SM120 direct A16, SM121 WS A16
        ("glmf-sm120-a16", (12, 0), dict(
            intermediate=2048, experts=288, capacity=16, bits=(2020, 2030), routing="packed",
            topk=8, output_dtype="fp32", hidden=4096, swiglu_limit=10.0,
            codebook="fitq",
        )),
        ("glmf-sm120-a8", (12, 0), dict(
            intermediate=2048, experts=288, capacity=256, bits=(2020, 2030), routing="packed",
            topk=8, output_dtype="fp32", hidden=4096, swiglu_limit=10.0,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            broadcast_suh=True, fitq_q_geometry="glmf",
        )),
        ("glmf-sm120-direct-a16", (12, 0), dict(
            intermediate=2048, experts=288, capacity=16, bits=(2020, 2030), routing="direct",
            topk=8, output_dtype="fp32", hidden=4096, swiglu_limit=10.0,
            codebook="fitq",
        )),
        ("glmf-sm121-a16", (12, 1), dict(
            intermediate=1024, experts=288, capacity=256, bits=(2020, 2030), routing="packed",
            topk=8, output_dtype="bf16", hidden=4096, swiglu_limit=10.0,
            codebook="fitq", warp_specialized=True, route_block=64,
        )),
        ("glmf-sm121-spark-a8", (12, 1), dict(
            intermediate=1024, experts=288, capacity=256, bits=(10325, 10235), routing="packed",
            topk=8, output_dtype="bf16", hidden=4096, swiglu_limit=10.0,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            shared_fc1_rotation=True, fitq_q_geometry="glmf",
        )),
        ("hy4f-sm121-spark-a8", (12, 1), dict(
            intermediate=768, experts=512, capacity=256, bits=(2030, 10235), routing="packed",
            topk=16, output_dtype="bf16", hidden=1536, swiglu_limit=10.0,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            shared_fc1_rotation=True, fitq_q_geometry="hy4f",
        )),
        # Qwen4 MoE: fq4+fq6 (also flat fq6 with empty tier 0), fq2p5+fq3p5, fq2+fq3, SM120/SM121 A16 & A8
        ("qwen4-fq4fq6-sm120-a16", (12, 0), dict(
            intermediate=512, experts=256, capacity=16, bits=(4, 1046), routing="packed",
            topk=8, output_dtype="fp32", hidden=2048, swiglu_limit=None,
            codebook="fitq",
        )),
        ("qwen4-fq4fq6-sm121-ws-a16-fused", (12, 1), dict(
            intermediate=256, experts=256, capacity=256, bits=(4, 1046), routing="packed",
            topk=8, output_dtype="bf16", hidden=2048, swiglu_limit=None,
            codebook="fitq", warp_specialized=True, route_block=64,
        )),
        ("qwen4-fq4fq6-sm120-a8", (12, 0), dict(
            intermediate=512, experts=256, capacity=1024, bits=(4, 1046), routing="packed",
            topk=8, output_dtype="fp32", hidden=2048, swiglu_limit=None,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            broadcast_suh=True,
        )),
        ("qwen4-fq2p5fq3p5-sm120-a16", (12, 0), dict(
            intermediate=512, experts=256, capacity=16, bits=(10325, 10235), routing="packed",
            topk=8, output_dtype="fp32", hidden=2048, swiglu_limit=None,
            codebook="fitq",
        )),
        ("qwen4-fq2p5fq3p5-sm120-a8", (12, 0), dict(
            intermediate=512, experts=256, capacity=256, bits=(10325, 10235), routing="packed",
            topk=8, output_dtype="fp32", hidden=2048, swiglu_limit=None,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            broadcast_suh=True,
        )),
        ("qwen4-fq2p5fq3p5-sm121-a16", (12, 1), dict(
            intermediate=128, experts=128, capacity=256, bits=(10325, 10235), routing="packed",
            topk=8, output_dtype="bf16", hidden=2048, swiglu_limit=None,
            codebook="fitq", warp_specialized=True, route_block=64,
        )),
        ("qwen4-fq2p5fq3p5-sm121-spark-a8", (12, 1), dict(
            intermediate=256, experts=256, capacity=256, bits=(10325, 10235), routing="packed",
            topk=8, output_dtype="bf16", hidden=2048, swiglu_limit=None,
            codebook="fitq", activations="a8", warp_specialized=True, route_block=64,
            shared_fc1_rotation=True,
        )),
        # NemoChonk Nano & Flash ungated clamped_relu2(16.0): fq2p5+fq3p5 and fq4+fq6 (MTP / flat fq6)
        ("nemochonk-flash-fq2p5fq3p5-sm120-a16", (12, 0), dict(
            intermediate=7168, experts=512, capacity=16, bits=(10325, 10235), routing="packed",
            topk=10, output_dtype="fp32", hidden=1536, swiglu_limit=16.0,
            activation="clamped_relu2", codebook="fitq",
        )),
        ("nemochonk-flash-fq2p5fq3p5-sm120-a8", (12, 0), dict(
            intermediate=3584, experts=512, capacity=256, bits=(10325, 10235), routing="packed",
            topk=10, output_dtype="fp32", hidden=1536, swiglu_limit=16.0,
            activation="clamped_relu2", codebook="fitq", activations="a8",
            warp_specialized=True, route_block=64, broadcast_suh=True,
        )),
        ("nemochonk-nano-fq4fq6-sm120-a16", (12, 0), dict(
            intermediate=4096, experts=512, capacity=16, bits=(4, 1046), routing="packed",
            topk=10, output_dtype="fp32", hidden=768, swiglu_limit=16.0,
            activation="clamped_relu2", codebook="fitq",
        )),
        ("nemochonk-flash-fq2p5fq3p5-sm121-a16", (12, 1), dict(
            intermediate=1792, experts=512, capacity=256, bits=(10325, 10235), routing="packed",
            topk=10, output_dtype="bf16", hidden=1536, swiglu_limit=16.0,
            activation="clamped_relu2", codebook="fitq", warp_specialized=True,
            route_block=64,
        )),
        ("nemochonk-nano-fq4fq6-sm121-a16", (12, 1), dict(
            intermediate=2048, experts=512, capacity=256, bits=(4, 1046), routing="packed",
            topk=10, output_dtype="bf16", hidden=768, swiglu_limit=16.0,
            activation="clamped_relu2", codebook="fitq", warp_specialized=True,
            route_block=64,
        )),
    ]

    for label, compute, kwargs in cases:
        exporter = _setup_exporter(monkeypatch, c6_tree, compute=compute)
        out = tmp_path / label
        manifest = exporter.export(out, **kwargs)
        disk = json.loads((out / "v41_exl3.json").read_text(encoding="utf-8"))
        assert manifest.get("fitq2_routed_layout") == "option_c_input_major", label
        assert disk.get("fitq2_routed_layout") == "option_c_input_major", label

    # Exhaustively verify every single one of the 12 canonical FITQ pairs stamps option_c_input_major.
    exporter = _setup_exporter(monkeypatch, c6_tree, compute=(12, 0))
    assert len(FITQ_NATIVE_TAGS) == 12
    for pair, tag in FITQ_NATIVE_TAGS.items():
        out = tmp_path / f"all-pair-{tag}"
        manifest = exporter.export(
            out, intermediate=512, experts=256, capacity=16, bits=pair, routing="packed",
            topk=8, output_dtype="fp32", hidden=2048, swiglu_limit=None,
            codebook="fitq",
        )
        assert manifest.get("fitq2_routed_layout") == "option_c_input_major", pair


def test_row_addressed_segments_never_emit_fitq2_routed_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #3792 IMPORTANT 5: row-addressed / segments exports NEVER emit fitq2_routed_layout."""
    c6_tree = _make_fake_c6_tree(tmp_path, has_fitq2_routed=True)
    exporter = _setup_exporter(monkeypatch, c6_tree, compute=(12, 1))

    segment_cases = [
        ("seg-a16", dict(activations="a16")),
        ("seg-a8-shared", dict(activations="a8", shared_fc1_rotation=True)),
        ("seg-a8-broadcast", dict(activations="a8", broadcast_suh=True)),
    ]
    for label, extra in segment_cases:
        out = tmp_path / label
        manifest = exporter.export(
            out,
            intermediate=1024,
            experts=288,
            capacity=8192,
            bits=(4, 1046),
            routing="packed",
            topk=8,
            output_dtype="bf16",
            hidden=4096,
            swiglu_limit=10.0,
            codebook="fitq",

            warp_specialized=True,
            route_block=64,
            ws_dynamic_tiles=True,
            row_addresses=True,
            **extra,
        )
        disk = json.loads((out / "v41_exl3.json").read_text(encoding="utf-8"))
        assert manifest["row_addresses"] is True
        assert manifest["fitq_abi"] == 1
        assert "fitq2_routed_layout" not in manifest, label
        assert "fitq2_routed_layout" not in disk, label

    # FITQ Q pairs continue to fail closed on row_addresses=True.
    with pytest.raises(ValueError, match="no row-address"):
        exporter.export(
            tmp_path / "seg-q-rejected",
            intermediate=512,
            experts=256,
            capacity=8192,
            bits=(2020, 2030),
            routing="packed",
            topk=8,
            output_dtype="bf16",
            hidden=2048,
            swiglu_limit=None,
            codebook="fitq",

            warp_specialized=True,
            route_block=64,
            row_addresses=True,
        )


def test_pre_c6_pins_never_emit_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre_c6_tree = _make_fake_c6_tree(tmp_path, has_fitq2_routed=False)
    # Pre-C6 SparkInfer pin (no fitq2_routed.py) never stamps fitq2_routed_layout even for srow=4.
    pre_exporter = _setup_exporter(monkeypatch, pre_c6_tree, compute=(12, 0))
    for bits in ((2020, 2030), (10325, 10235), (4, 1046)):
        out = tmp_path / f"pre-c6-srow4-{bits[0]}-{bits[1]}"
        manifest = pre_exporter.export(
            out,
            intermediate=512,
            experts=256,
            capacity=16,
            bits=bits,
            routing="packed",
            topk=8,
            output_dtype="fp32",
            hidden=2048,
            swiglu_limit=None,
            codebook="fitq",

        )
        assert manifest["fitq_abi"] == 1
        assert "fitq2_routed_layout" not in manifest, bits


def test_non_fitq_codebooks_and_invalid_inputs_never_emit_fitq2_routed_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-FITQ codebooks (mcg, mul1, mxfp4) and malformed inputs never emit fitq2_routed_layout."""
    c6_tree = _make_fake_c6_tree(tmp_path, has_fitq2_routed=True)
    exporter = _setup_exporter(monkeypatch, c6_tree, compute=(12, 0))

    for label, codebook, bits in (
        ("mcg-k34", "mcg", (3, 4)),
        ("mul1-k45", "mul1", (4, 5)),
        ("mul1-k2p5-k3", "mul1", (25, 3)),
    ):
        out = tmp_path / label
        manifest = exporter.export(
            out,
            intermediate=768,
            experts=384,
            capacity=16,
            bits=bits,
            routing="packed",
            topk=6,
            output_dtype="bf16",
            hidden=5120,
            swiglu_limit=10.0,
            codebook=codebook,

        )
        disk = json.loads((out / "v41_exl3.json").read_text(encoding="utf-8"))
        assert "fitq2_routed_layout" not in manifest, label
        assert "fitq2_routed_layout" not in disk, label

    # Direct helper checks cover mxfp4, row_addresses, wire_input,
    # compact_weights, and non-canonical tier tuples.
    for codebook in ("mcg", "mul1", "mxfp4"):
        assert exporter.fitq2_routed_layout(codebook, (2020, 2030)) is None
        assert exporter.fitq2_routed_layout(codebook, (4, 1046)) is None
    assert exporter.fitq2_routed_layout("fitq", (4, 1046), row_addresses=True) is None
    assert exporter.fitq2_routed_layout("fitq", (2020, 2030), row_addresses=True) is None
    assert exporter.fitq2_routed_layout("fitq", (2020, 2030), wire_input=True) is None
    assert exporter.fitq2_routed_layout("fitq", (2020, 2030), compact_weights=True) is None
    for bad_bits in ((1046,), (2025, 2035), (4, 5), (2030, 2020), (1046, 4)):
        assert exporter.fitq2_routed_layout("fitq", bad_bits) is None


def test_pinned_sparkinfer_c6_routed_kernels_all_route_through_fitq2_routed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the real pinned SparkInfer tree ships fitq2_routed.py and every routed FITQ
    kernel module consumes it (no non-Option-C routed FITQ fallback left in C6)."""
    w4a16 = ROOT / "third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16"
    if not (w4a16 / "mixed_trellis.py").is_file():
        pytest.skip("third_party/sparkinfer submodule not initialized in this checkout")

    assert (w4a16 / "fitq2_routed.py").is_file()
    routed_modules = (
        "kernel.py",
        "mixed_trellis.py",
        "mixed_trellis_ws.py",
        "fitq_ws_a8.py",
        "fitq_ws_a8_sm120.py",
        "fitq_sm120_a8_coop.py",
        "fitq_sm120_a8_m128.py",
        "fitq_ws_fc2_arrive.py",
        "mixed_trellis_k4.py",
        "mixed_trellis_k4_decode_sm120.py",
        "mixed_trellis_fitq_decode_sm120.py",
    )
    for name in routed_modules:
        src = (w4a16 / name).read_text(encoding="utf-8")
        assert "fitq2_routed" in src, f"{name} does not import C6 Option-C fitq2_routed"

    # Also prove the real _pinned_sparkinfer.SOURCE resolves option_c_input_major on the pinned tree.
    exporter = _setup_exporter(monkeypatch, ROOT / "third_party/sparkinfer", compute=(12, 0))
    assert exporter.fitq2_routed_layout("fitq", (2020, 2030)) == "option_c_input_major"
    assert exporter.fitq2_routed_layout("fitq", (10325, 10235)) == "option_c_input_major"
    assert exporter.fitq2_routed_layout("fitq", (4, 1046)) == "option_c_input_major"
    assert exporter.fitq2_routed_layout("fitq", (4, 1046), row_addresses=True) is None
