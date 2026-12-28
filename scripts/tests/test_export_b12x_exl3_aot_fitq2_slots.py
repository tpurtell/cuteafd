"""#1053: the FITQ 2.0 slot-class exports of the four routed paths, on CPU.

Runs ``python/tools/aot/export_b12x_exl3_aot.py::export_slots`` through the real manifest and
bridge writers with CPU compiler fakes:

1. A class binary records its ``fitq2_slots`` record (class, its own menu and bitmask, tile order, ABI,
   path, A16 decode kernel) and native info version 4, and its bridge writes the slot info words. Its
   ``bits`` name the package's class, whatever the program's own menu is.
2. The slot mode refuses unknown classes, paths, tile orders, row counts, options of another path and
   pins without it; the two-tier export refuses the FITQ codebook.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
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


def _make_fake_buffers(launch, *, device, sms: int) -> _FakeBuffers:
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
        workspace=_FakeTensor((launch._workspace_words,), "torch.int32", 4),
        ws_a8_contract=launch._ws_a8_contract,
    )


def _setup_exporter(monkeypatch: pytest.MonkeyPatch, compute: tuple[int, int] = (12, 0)):
    """Load the real ``export_b12x_exl3_aot`` with CPU-only torch, planner and route stubs."""
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))

    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "08f8e6d23895c99eee8db244b454a72abd0155d7"
    pinned.export_target = lambda props: f"sm{props.major}{props.minor}"
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", ModuleType("_sparkinfer_capabilities"))

    props = SimpleNamespace(major=compute[0], minor=compute[1], multi_processor_count=48 if compute == (12, 1) else 188,
                            shared_memory_per_block_optin=101376)
    stub_torch = ModuleType("torch")
    stub_torch.int32 = "int32"
    stub_torch.uint8 = "uint8"
    stub_torch.device = lambda name: name
    stub_torch.cuda = SimpleNamespace(get_device_properties=lambda _idx: props, is_initialized=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", stub_torch)

    for mod_name in ("b12x", "b12x.moe", "b12x.moe._shared", "b12x.moe._shared.kernels",
                     "b12x.moe._shared.kernels.w4a16", "b12x.moe._shared.kernels.w4a16.host",
                     "b12x.moe._shared.kernels.w4a16.mixed_trellis", "b12x.moe.fused_moe", "b12x.moe.fused_moe._impl"):
        monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))
    sys.modules["b12x.moe._shared.kernels.w4a16.host"].route_pack_capacity = (
        lambda routes, block_m, experts, topk=None: (routes, max(block_m, routes)))
    sys.modules["b12x.moe._shared.kernels.w4a16.mixed_trellis"].EXL3_AOT_MAX_SMS = {(12, 0): 188, (12, 1): 48}
    sys.modules["b12x.moe.fused_moe._impl"]._projection_mixed_tile_config = (
        lambda tile, **k: (64, 128, 64, 128) if tile is None else tuple(int(x) for x in tile))

    def fake_export_routes(out_dir: Path, capacity: int, experts: int, topk: int, block_m: int, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"buffers": {"packed_route_indices": {"bytes": 16}, "block_expert_ids": {"bytes": 4},
                                "packed_route_count": {"bytes": 4}, "expert_offsets": {"bytes": 16},
                                "expert_counts": {"bytes": 16}}}
        (out_dir / "v41_exl3_routes.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    routes_mod = ModuleType("export_b12x_exl3_routes_aot")
    routes_mod.export = fake_export_routes
    monkeypatch.setitem(sys.modules, "export_b12x_exl3_routes_aot", routes_mod)

    spec = importlib.util.spec_from_file_location("test_fitq2_slots_exporter",
                                                  ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# The slot core's 44 pointers and 20 scalars, in call order (SparkInfer compile_fitq2_slots).
_SLOT_POINTERS = ("rotation_input_ptr", "rotation_gate", "rotation_up",
                  *(f"t{s}_{part}_ptr" for s in range(4)
                    for part in ("w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global")),
                  "fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids", "block_expert_ids",
                  "packed_route_count", "descriptor_map_ptr", "global_to_combined_ptr", "topk_weights_ptr",
                  "fc1_scratch", "fc2_scratch", "workspace", "intermediate_rotations_ptr", "gate_suh_ptr",
                  "up_suh_ptr", "trellis_lut_ptr")
_SLOT_SCALARS = ("total_experts", "active_m", "grid_x", *(f"tier{s}_code" for s in range(4)),
                 *(f"tier{s}_{p}_experts" for p in ("gate", "up", "fc2") for s in range(4)), "route_num_experts")
_MENUS = {"L": (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325),
          "M": (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235),
          "H": (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235, 4, 10345, 1046),
          "X": (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235, 4, 10345, 1035, 10355, 1046)}
_MASKS = {"L": 0xFF, "M": 0x3FF, "H": 0x3FF | 1 << 10 | 1 << 11 | 1 << 14, "X": 0x7FFF}


_EXL3 = {"mul1": (2, 25, 3, 4, 5, 6), "mcg": (2, 3, 4, 5, 6)}


class _SlotCompiled:
    """A compiled program with these runtime arguments, in this order."""

    def __init__(self, pointers, scalars):
        self.arguments = [*(f"void *{name}" for name in pointers), *(f"int32_t {name}" for name in scalars)]

    def export_to_c(self, output_dir: str, label: str, prefix: str) -> None:
        params = ", ".join((f"{prefix}_Kernel_Module_t *module", *self.arguments, "cudaStream_t stream"))
        (Path(output_dir) / f"{label}.h").write_text(
            f"typedef struct {{ void *module; }} {prefix}_Kernel_Module_t;\n"
            f"static inline int32_t cute_dsl_{prefix}_wrapper({params}) {{ return 0; }}\n", encoding="utf-8")
        (Path(output_dir) / f"{label}.o").write_bytes(f"fake-obj:{label}".encode())


def _slot_exporter(monkeypatch: pytest.MonkeyPatch, compute=(12, 0), *, pin_has_slots=True, pointers=_SLOT_POINTERS):
    module = _setup_exporter(monkeypatch, compute)
    caps = sys.modules["_sparkinfer_capabilities"]

    def require():
        if not pin_has_slots:
            raise ValueError("EXL3 FITQ 2.0 slot-class exports require a newer SparkInfer pin")

    caps.require_routed_fitq2_slots = require
    from _fitq_aot import FITQ_SLOT_CLASSES
    assert _MENUS == FITQ_SLOT_CLASSES
    calls = []

    def compile_fitq2_slots(**kwargs):
        calls.append(kwargs)
        cls = kwargs["slot_class"]
        tile = kwargs["tile_order"]
        a8, prefill = kwargs["activations"] == "a8", kwargs.get("warp_specialized", False)
        menu, mask = (_EXL3[cls], 0) if cls in _EXL3 else (_MENUS[cls], _MASKS[cls])
        if kwargs.get("slot_kernel") == "c6":
            menu, mask = menu[:7], mask & 0x7F
        reduce = a8 and prefill
        contract = SimpleNamespace(
            abi_version=315, schedule="fused", accum_bits=32, workspace_words=4096, tok_exp_off=64,
            activated_stride_bytes=1024, zero_initialized=True, exclusive_owner=True) if reduce else None
        return SimpleNamespace(
            compiled=_SlotCompiled(pointers + (("down_svh_ptr", "output_ptr") if reduce else ()),
                                   _SLOT_SCALARS + (("accum_shift",) if reduce else ())),
            topk_sum=SimpleNamespace(compiled=_SlotCompiled(
                ("fc2_ptr", "output_ptr", "topk_weights_ptr", "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"),
                ("weight_num_experts", "route_num_experts", "active_m") + (("accum_shift",) if reduce else ()))),
            trellis_lut=_FakeLut(), blocks_per_sm=1, shared_memory_bytes=40960,
            slot_class=cls, slot_count=4, slot_abi_version=1, activations=kwargs["activations"],
            path=("a8_" if a8 else "a16_") + ("prefill" if prefill else "decode"),
            slot_kernel=kwargs.get("slot_kernel", "a8"),
            total_experts=kwargs["route_num_experts"], route_num_experts=kwargs["route_num_experts"],
            tile_order=tile, code_menu=menu, fitq_code_menu=mask,
            trellis_codebook=kwargs["trellis_codebook"],
            fitq2_routed_layout=None if cls in _EXL3 else (
                "option_c_input_major" if tile == "input_major" else "option_c_n64_major"),
            broadcast_suh=kwargs.get("broadcast_suh", False), row_addresses=False,
            fitq_ws_a8_fused_reduce=reduce, fitq_ws_a8_in_kernel_finalize=False, fitq_ws_a8_prerotate=True,
            fitq_ws_a8_shared_rotation=kwargs.get("ws_shared_fc1_rotation", False),
            _workspace_words=4096, _ws_a8_contract=contract)

    slots_mod = ModuleType("b12x.moe._shared.kernels.w4a16.fitq2_slots")
    slots_mod.compile_fitq2_slots = compile_fitq2_slots
    slots_mod.make_slot_buffers = _make_fake_buffers
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.fitq2_slots", slots_mod)
    return module, calls


def _info_words(output: Path) -> list[int]:
    bridge = (output / "v41_exl3_bridge.cc").read_text(encoding="utf-8")
    return [int(w) for w in re.search(r"const uint32_t info\[16\] = \{([^}]*)\};", bridge)[1].split(",")]


@pytest.mark.parametrize("compute,cls,tile,geometry", [
    ((12, 1), "H", "input_major", dict(hidden=2048, intermediate=128, experts=128, capacity=64, topk=8)),
    ((12, 1), "L", "input_major", dict(hidden=1536, intermediate=3584, experts=512, capacity=16, topk=10,
                                       activation="clamped_relu2", swiglu_limit=16.0)),
    ((12, 0), "H", "input_major", dict(hidden=2048, intermediate=512, experts=256, capacity=64, topk=8)),
    ((12, 0), "M", "n64_major", dict(hidden=4096, intermediate=1024, experts=288, capacity=1, topk=8)),
    ((12, 0), "L", "input_major", dict(hidden=1536, intermediate=3584, experts=768, capacity=16, topk=10,
                                       activation="clamped_relu2", swiglu_limit=16.0)),
])
def test_slot_class_export_records_its_class_and_writes_slot_info_words(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compute, cls, tile, geometry) -> None:
    exporter, calls = _slot_exporter(monkeypatch, compute)
    out = tmp_path / "slots"
    g = dict(geometry)
    manifest = exporter.export_slots(out, g.pop("intermediate"), g.pop("experts"), g.pop("capacity"), cls, "a8_decode",
                                     output_dtype="bf16" if compute == (12, 1) else "fp32", tile_order=tile, **g)
    (call,) = calls
    assert call["full_rotation_output_dtype"] == manifest["output_dtype"]
    assert "fitq_srow_bytes" not in call
    assert (call["slot_class"], call["route_num_experts"], call["tile_order"],
            call["moe_block_size"]) == (cls, manifest["experts"], tile, 8)
    assert manifest["fitq2_slots"] == {"abi_version": 1, "slot_count": 4, "slot_class": cls,
                                       "menu": list(_MENUS[cls]), "fitq_code_menu": _MASKS[cls],
                                       "tile_order": tile, "path": "a8_decode"}
    assert manifest["bits"] == list(_MENUS[cls]) and manifest["native_info_version"] == 4
    assert (manifest["codebook"], manifest["fitq_abi"], manifest["activations"], manifest["direct"],
            manifest["decode_capacity"]) == ("fitq", 1, "a8", False, True)
    assert manifest["a8_decode"] is True
    assert not {"fitq_ws_a8", "warp_specialized", "route_block"} & set(manifest)
    assert manifest.get("descriptor_bits") == (10 if manifest["experts"] > 512 else None)
    assert [o["label"] for o in manifest["objects"]] == ["v41_exl3_core", "v41_exl3_sum"]
    core, total = manifest["objects"]
    assert (len(core["pointer_slots"]), len(core["scalar_slots"])) == (44, 20)
    assert "route_preparation" in manifest
    words = _info_words(out)
    assert words[:7] == [4, manifest["hidden"], manifest["intermediate"], manifest["experts"],
                         manifest["capacity"], manifest["top_k"], 4]
    assert words[7:11] == [44, 20, len(total["pointer_slots"]), len(total["scalar_slots"])]
    assert words[11:15] == [{"L": 1, "M": 2, "H": 3}[cls], _MASKS[cls], 0 if tile == "input_major" else 1, 1]
    assert words[15] == (2 if compute == (12, 1) else 4)


@pytest.mark.parametrize("hidden,intermediate,experts,topk", [(1536, 768, 512, 16), (4096, 2048, 512, 8)])
@pytest.mark.parametrize("capacity", [1, 16, 64])
def test_class_x_decodes_in_int8_in_the_buffers_of_class_h(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden, intermediate, experts, topk, capacity) -> None:
    """Class X's INT8 decode also serves class H packages of Hy4-flash and GLM Flash, in the workspace those reserve:
    both classes compile and size their buffers from the same values."""
    exporter, calls = _slot_exporter(monkeypatch)
    sized = []

    def make_slot_buffers(launch, *, device, sms):
        sized.append(sms)
        return _make_fake_buffers(launch, device=device, sms=sms)

    monkeypatch.setattr(sys.modules["b12x.moe._shared.kernels.w4a16.fitq2_slots"], "make_slot_buffers", make_slot_buffers)
    x, h = (exporter.export_slots(tmp_path / cls, intermediate, experts, capacity, cls, "a8_decode", hidden=hidden, topk=topk)
            for cls in "XH")
    assert [call.pop("slot_class") for call in calls] == ["X", "H"]
    assert calls[0] == calls[1] and sized[0] == sized[1] and x["buffers"] == h["buffers"]
    assert (x["fitq2_slots"]["slot_class"], x["fitq2_slots"]["fitq_code_menu"]) == ("X", _MASKS["X"])


@pytest.mark.parametrize("compute,path,capacity,options,compiled", [
    ((12, 0), "a16_decode", 80, dict(slot_kernel="c6"), dict(activations="a16", slot_kernel="c6")),
    ((12, 1), "a16_decode", 128, dict(slot_kernel="generic"), dict(activations="a16", slot_kernel="generic")),
    ((12, 0), "a16_prefill", 1024, dict(ws_dynamic_tiles=True), dict(activations="a16", ws_dynamic_tiles=True)),
    ((12, 0), "a8_prefill", 1024, dict(ws_dynamic_tiles=True),
     dict(activations="a8", a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=False)),
    ((12, 1), "a8_prefill", 256, dict(ws_dynamic_tiles=True, shared_fc1_rotation=True),
     dict(activations="a8", a8_schedule="fused", broadcast_suh=True, ws_shared_fc1_rotation=True)),
])
def test_every_path_records_its_own_menu_and_the_keys_of_its_form(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compute, path, capacity, options, compiled) -> None:
    exporter, calls = _slot_exporter(monkeypatch, compute)
    out = tmp_path / "slots"
    manifest = exporter.export_slots(out, 512, 256, capacity, "L", path, topk=8, hidden=2048, **options)
    (call,) = calls
    prefill = path.endswith("_prefill")
    assert {key: call[key] for key in compiled} == compiled
    assert (call["a8_decode"], call.get("warp_specialized", False), call["moe_block_size"]) == (
        False, prefill, 64 if prefill else 8)
    slots = manifest["fitq2_slots"]
    menu = list(_MENUS["L"])[:7] if options.get("slot_kernel") == "c6" else list(_MENUS["L"])
    assert (slots["path"], slots["menu"], slots.get("kernel")) == (path, menu, options.get("slot_kernel"))
    assert manifest["bits"] == list(_MENUS["L"]), "the package's class"
    assert _info_words(out)[11:] == [1, 0x7F if len(menu) == 7 else 0xFF, 0, 1, 4]
    form = {key: manifest[key] for key in ("activations", "a8_decode", "warp_specialized", "route_block",
                                           "ws_dynamic_tiles") if key in manifest}
    expected = {"activations": "a8"} if path.startswith("a8_") else {}
    if prefill:
        expected.update(warp_specialized=True, route_block=64, ws_dynamic_tiles=True)
    assert form == expected and manifest["decode_capacity"] is not prefill
    rotation = manifest.get("fitq_ws_a8")
    assert (rotation is not None) == (path == "a8_prefill")
    if rotation:
        shared = bool(options.get("shared_fc1_rotation"))
        assert (rotation.get("shared_fc1_rotation"), rotation.get("broadcast_suh")) == (
            (True, None) if shared else (None, True))


def test_slot_mode_refuses_unknown_classes_orders_prefill_and_old_pins(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter, _ = _slot_exporter(monkeypatch)
    base = dict(topk=8, hidden=2048)
    for args, kwargs, message in [
        ((512, 256, 16, "Y", "a8_decode"), {}, "slot class"),
        ((512, 256, 16, "X", "a8_decode"), dict(package_class="M"), "class M hold no a8_decode program of class X"),
        ((512, 256, 8, "X", "a16_decode"), dict(package_class="H", slot_kernel="generic"), "class H hold no a16_decode"),
        ((512, 256, 8, "H", "decode"), {}, "slot path"),
        ((512, 256, 16, "H", "a8_decode"), dict(tile_order="k64"), "tile order"),
        ((512, 256, 80, "H", "a8_decode"), {}, "INT8 decode requires capacities"),
        ((512, 256, 16, "H", "a8_decode"), dict(output_dtype="bf16"), "INT8 decode requires SM120 FP32"),
        ((512, 4, 16, "H", "a16_decode"), dict(slot_kernel="generic"), "1..128 rows"),
        ((512, 256, 129, "H", "a16_decode"), dict(slot_kernel="generic"), "1..128 rows"),
        ((512, 256, 128, "H", "a16_prefill"), {}, "129..4096 rows"),
        ((512, 256, 8, "H", "a16_decode"), {}, "names its kernel"),
        ((512, 256, 256, "H", "a16_prefill"), dict(slot_kernel="c6"), "names its kernel"),
        ((512, 256, 256, "H", "a16_prefill"), dict(shared_fc1_rotation=True), "INT8 prefill option"),
        ((512, 256, 8, "H", "a16_decode"), dict(slot_kernel="c6", ws_dynamic_tiles=True), "prefill option"),
    ]:
        with pytest.raises(ValueError, match=message):
            exporter.export_slots(tmp_path / "x", *args, **base, **kwargs)
    # A slot manifest without version 4 or with bits other than its menu never reaches the bridge.
    manifest = exporter.export_slots(tmp_path / "z", 512, 256, 16, "H", "a8_decode", **base)
    for bad in ({"native_info_version": 2}, {"bits": [4, 1046]}):
        with pytest.raises(ValueError, match="native info version 4"):
            exporter.write_bridge(tmp_path / "z", {**manifest, **bad})
    # The INT8 decode of class X in a class H package (#1193) records the package's bits.
    manifest = exporter.export_slots(tmp_path / "xh", 512, 256, 16, "X", "a8_decode", package_class="H", **base)
    from _fitq_aot import FITQ_SLOT_CLASSES
    assert manifest["bits"] == list(FITQ_SLOT_CLASSES["H"]) and manifest["fitq2_slots"]["slot_class"] == "X"
    spark, _ = _slot_exporter(monkeypatch, (12, 1))
    with pytest.raises(ValueError, match="SM121 BF16"):
        spark.export_slots(tmp_path / "w", 512, 256, 16, "L", "a8_decode", **base)
    with pytest.raises(ValueError, match="SM120 coordinator programs"):
        spark.export_slots(tmp_path / "w", 512, 256, 16, "L", "a16_decode", slot_kernel="c6", **base)
    # A pin whose programs take their arguments in another order never reaches a package.
    other, _ = _slot_exporter(monkeypatch, pointers=(*_SLOT_POINTERS[1::-1], *_SLOT_POINTERS[2:]))
    with pytest.raises(ValueError, match="takes other runtime arguments"):
        other.export_slots(tmp_path / "v", 512, 256, 16, "H", "a8_decode", **base)
    old, _ = _slot_exporter(monkeypatch, pin_has_slots=False)
    with pytest.raises(ValueError, match="newer SparkInfer pin"):
        old.export_slots(tmp_path / "y", 512, 256, 16, "H", "a8_decode", **base)
    # Routed FITQ 2.0 experts have no two-tier export.
    with pytest.raises(ValueError, match="export as slot programs only"):
        exporter.export(tmp_path / "pair", 512, 256, 16, (4, 1046), "packed", codebook="fitq", **base)


def _capabilities(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    path = ROOT / "python/tools/lib/_sparkinfer_capabilities.py"
    spec = importlib.util.spec_from_file_location("sparkinfer_capabilities_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_menus_are_read_from_the_pinned_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # package_exl3_aot.verify compares every program's recorded menu with these.
    monkeypatch.syspath_prepend(ROOT / "python/tools/lib")
    caps = _capabilities(monkeypatch)
    w4a16 = tmp_path / "b12x/moe/_shared/kernels/w4a16"
    w4a16.mkdir(parents=True)
    for name, text in {
        "fitq2_slots.py": 'FITQ2_CODE_LADDER = ("fq1", "fq2", "fq3", "fq6")',
        "fitq2_routed_a8_decode.py": 'A8R_CODES = ("fq1", "fq2")',
        "fitq2_slots_a8_decode.py": 'A8S_CLASSES: dict = {"L": A8R_CODES[:1], "H": A8R_CODES}',
        "fitq2_slots_a16_decode.py": 'A16G_MARKERS: dict = {"fq1": 20100, "fq2": 2020, "fq3": 2030, "fq6": 1046}\n'
                                     'A16G_CLASSES: dict = {"L": A16G_CODES[:2]}',
        "fitq2_slots_c6_decode.py": '_LOW_KINDS = ("fq1",)\nC6S_CLASSES = {"L": _LOW_KINDS + ("fq3", "fq2")}',
        "fitq2_slots_ws_a8.py": 'WS8S_CLASSES = {"L": ("fq1", "fq6")}',
        "fitq2_slots_ws_a16.py": 'WS16S_CLASSES = {"L": ("fq2",)}',
    }.items():
        (w4a16 / name).write_text(text + "\n")
    assert caps.routed_fitq2_slot_menus(tmp_path) == {
        ("a8_decode", None): {"L": ([20100], 1), "H": ([20100, 2020], 3)},
        ("a16_decode", "c6"): {"L": ([20100, 2030, 2020], 7)},
        ("a16_decode", "generic"): {"L": ([20100, 2020], 3)},
        ("a8_prefill", None): {"L": ([20100, 1046], 9)},
        ("a16_prefill", None): {"L": ([2020], 2)},
    }

    pinned = ROOT / "third_party/sparkinfer"
    if not caps.supports_routed_fitq2_slots(pinned):
        pytest.skip("the pinned SparkInfer tree predates the slot kernels of all four paths")
    menus = caps.routed_fitq2_slot_menus(pinned)
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    from _fitq_aot import FITQ_SLOT_A8_DECODE_CLASSES, FITQ_SLOT_CLASSES
    # The INT8 decode's menu names the class. It and C6 have no fq5 in class H; every other program has.
    int8 = menus["a8_decode", None]
    assert tuple(int8) == FITQ_SLOT_A8_DECODE_CLASSES
    assert {name: tuple(menu) for name, (menu, _) in int8.items()} == FITQ_SLOT_CLASSES
    for kernel, classes in menus.items():
        narrow = kernel[0] == "a8_decode" or kernel[1] == "c6"
        assert list(classes) == ["L", "M", "H"] + ([] if kernel[1] == "c6" else ["X"])
        assert all(mask.bit_count() == len(set(menu)) for menu, mask in classes.values())
        assert (1035 in classes["H"][0]) != narrow and 10355 not in classes["H"][0]
        assert "X" not in classes or tuple(classes["X"][0]) == FITQ_SLOT_CLASSES["X"]


@pytest.mark.parametrize("cls,class_id", [("mul1", 5), ("mcg", 6)])
@pytest.mark.parametrize("path,rows,kernel", [("a16_decode", 16, "generic"), ("a16_prefill", 512, None)])
def test_native_slots(tmp_path, monkeypatch, cls, class_id, path, rows, kernel):
    exporter, calls = _slot_exporter(monkeypatch)
    out = tmp_path / "slots"
    manifest = exporter.export_slots(out, 512, 256, rows, cls, path, slot_kernel=kernel)
    assert calls[0]["trellis_codebook"] == manifest["codebook"] == cls
    assert manifest["bits"] == manifest["exl3_slots"]["menu"] == list(_EXL3[cls])
    assert not any(key.startswith("fitq") for key in manifest)
    assert _info_words(out)[11:15] == [class_id, 0, 0, 1]
    manifest["bits"].pop()
    with pytest.raises(ValueError, match="full native"):
        exporter.write_bridge(out, manifest)


@pytest.mark.parametrize("path,options", [
    ("a8_decode", {}), ("a8_prefill", {}), ("a16_decode", dict(slot_kernel="c6")),
    ("a16_prefill", dict(tile_order="n64_major")), ("a16_prefill", dict(package_class="mcg")),
])
def test_native_slots_reject_incompatible_forms(tmp_path, monkeypatch, path, options):
    exporter, calls = _slot_exporter(monkeypatch)
    with pytest.raises(ValueError, match="EXL3 slots require"):
        exporter.export_slots(tmp_path, 512, 256, 16, "mul1", path, **options)
    assert not calls


def test_native_slots_reject_partial_compiler_menu(tmp_path, monkeypatch):
    exporter, _ = _slot_exporter(monkeypatch)
    monkeypatch.setitem(_EXL3, "mul1", (2, 3, 4, 5, 6))
    out = tmp_path / "slots"
    with pytest.raises(ValueError, match="full native mul1 menu"):
        exporter.export_slots(out, 512, 256, 16, "mul1", "a16_decode", slot_kernel="generic")
    assert not out.exists()
