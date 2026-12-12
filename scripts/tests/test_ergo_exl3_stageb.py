"""CPU contract tests for #574 Phase 1a Stage B (Ergo EXL3 K45 MUL1 Spark grouped)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
TOOLS_LIB = ROOT / "python" / "tools" / "lib"
SCRIPTS_LIB = ROOT / "scripts" / "lib"


class _FakeTensor:
    def __init__(self, nbytes: int, dtype: str, shape: tuple[int, ...] | None = None):
        self._nbytes = nbytes
        self.dtype = dtype
        self.shape = shape if shape is not None else (nbytes,)

    def numel(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return 1


@dataclass
class _ErgoLikeBuffers:
    rotation_gate: _FakeTensor
    fc2: _FakeTensor
    workspace: _FakeTensor
    ws_a8_contract: dict | None = None

    @property
    def allocation_owners(self) -> dict[str, str]:
        return {"fc2": "rotation_gate"}


@pytest.fixture()
def exl3_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    monkeypatch.syspath_prepend(str(TOOLS_LIB))
    monkeypatch.syspath_prepend(str(SCRIPTS_LIB))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="stageb-test"))
    for mod in ("export_b12x_exl3_aot", "package_exl3_aot", "spark_packages", "wip_aot_scopes"):
        sys.modules.pop(mod, None)
    import export_b12x_exl3_aot as exporter
    import package_exl3_aot as packager
    import spark_packages
    import wip_aot_scopes
    return exporter, packager, spark_packages, wip_aot_scopes


def test_collect_buffer_layouts_consumes_allocation_owners_property(exl3_tools):
    exporter, _, _, _ = exl3_tools
    owner = _FakeTensor(80 * 8 * 8192 * 2, "torch.float16", (80, 8, 8192))
    fc2_view = _FakeTensor(80 * 8 * 8192 * 2, "torch.bfloat16", (80, 8, 8192))
    zero_ws = _FakeTensor(16, "torch.int32", (4,))
    buffers = _ErgoLikeBuffers(rotation_gate=owner, fc2=fc2_view, workspace=zero_ws)

    layouts = exporter.collect_buffer_layouts(buffers, fc2_dtype="bf16")
    assert set(layouts) == {"rotation_gate", "fc2", "workspace"}
    assert layouts["rotation_gate"] == {
        "shape": [80, 8, 8192],
        "bytes": 80 * 8 * 8192 * 2,
        "dtype": "torch.float16",
        "allocation": "rotation_gate",
        "zero_on_create": False,
    }
    assert layouts["fc2"] == {
        "shape": [80, 8, 8192],
        "bytes": 80 * 8 * 8192 * 2,
        "dtype": "torch.bfloat16",
        "allocation": "rotation_gate",
        "zero_on_create": False,
    }
    assert layouts["workspace"]["zero_on_create"] is True


def test_collect_buffer_layouts_rejects_bad_owner_contracts(exl3_tools):
    exporter, _, _, _ = exl3_tools

    # Oversized aliased view
    @dataclass
    class _Oversized:
        rotation_gate: _FakeTensor
        fc2: _FakeTensor

        @property
        def allocation_owners(self):
            return {"fc2": "rotation_gate"}

    with pytest.raises(ValueError, match="exceeds owner"):
        exporter.collect_buffer_layouts(
            _Oversized(_FakeTensor(64, "torch.float16"), _FakeTensor(128, "torch.bfloat16")),
            fc2_dtype="bf16",
        )

    # Indirect alias chain
    @dataclass
    class _Indirect:
        a: _FakeTensor
        b: _FakeTensor
        c: _FakeTensor

        @property
        def allocation_owners(self):
            return {"b": "a", "c": "b"}

    with pytest.raises(ValueError, match="direct allocation owner"):
        exporter.collect_buffer_layouts(
            _Indirect(
                _FakeTensor(64, "torch.float16"),
                _FakeTensor(64, "torch.float16"),
                _FakeTensor(64, "torch.float16"),
            ),
            fc2_dtype="fp16",
        )

    # Alias onto zero_on_create owner
    @dataclass
    class _ZeroOwner:
        workspace: _FakeTensor
        fc2: _FakeTensor

        @property
        def allocation_owners(self):
            return {"fc2": "workspace"}

    with pytest.raises(ValueError, match="zero_on_create"):
        exporter.collect_buffer_layouts(
            _ZeroOwner(_FakeTensor(64, "torch.int32"), _FakeTensor(64, "torch.bfloat16")),
            fc2_dtype="bf16",
        )

    # BF16 fc2 with wrong owner dtype
    @dataclass
    class _WrongOwnerDtype:
        rotation_gate: _FakeTensor
        fc2: _FakeTensor

        @property
        def allocation_owners(self):
            return {"fc2": "rotation_gate"}

    with pytest.raises(ValueError, match="float16"):
        exporter.collect_buffer_layouts(
            _WrongOwnerDtype(_FakeTensor(64, "torch.bfloat16"), _FakeTensor(64, "torch.bfloat16")),
            fc2_dtype="bf16",
        )


def test_ergo_packager_cells_decode_options_and_zero_non_ergo_drift(exl3_tools):
    _, packager, spark_packages, _ = exl3_tools

    # Geometry, codebook, partial-reply, activation, fc2_dtype
    assert packager.GEOMETRIES["ergo"] == (8192, 4096, 256, 8)
    assert "ergo" in packager.MUL1_ONLY_GEOMETRIES
    assert "ergo" in packager.PARTIAL_REPLY_GEOMETRIES
    assert packager.swiglu_limit("ergo") is None
    assert packager.activation("ergo") == "relu2"
    assert packager.fc2_dtype("ergo") == "bf16"
    for other in ("glm", "glmf", "dsv4p", "muse", "ernie55f", "kimik3"):
        assert packager.fc2_dtype(other) == "fp16"

    # Exact COMPACT_WS_CELLS[('ergo', 768)]: N128 at m1024 (-6.06% N192 regression!), N192 at m2752/m4096
    assert packager.COMPACT_WS_CELLS[("ergo", 768)] == {
        256: (64, 128),
        1024: (64, 128),
        2048: (64, 128),
        2752: (64, 192),
        4096: (64, 192),
    }
    # Appended cleanly after existing entries so generic width-768 peer lookups stay untouched.
    assert list(packager.COMPACT_WS_CELLS)[-1] == ("ergo", 768)

    # Bare mN SM121 decode options pinned via SPARK_DECODE_CELLS (not GLM Exl3Schedule::Gb10)
    for cap in (1, 16, 80, 128):
        cell = packager.spark_decode_cell("ergo", "spark", "tp6-compact-width768", cap, (4, 5))
        assert cell == {
            "decode_schedule": packager.PURE_EVICT_FIRST,
            "tile": (64, 128, 64, 128),
            "blocks_per_sm": 2,
        }
    assert packager.spark_decode_cell("ergo", "spark", "tp6-compact-width768", 256, (4, 5)) is None

    # Exact spark-package-ranges.json worlds: [1, 2, 4, 6, 7, 8], never TP3 or TP5
    assert spark_packages.package_worlds("ergo", "exl3") == [1, 2, 4, 6, 7, 8]
    for invented in (3, 5):
        assert invented not in spark_packages.package_worlds("ergo", "exl3")

    # Ergo spark compact profiles include tp6-compact-width768 without touching GLM/Muse
    compact = {name: rest for name, *rest in packager.compact_profiles("ergo", packager.build_profiles("spark", "ergo"))}
    assert "tp6-compact-width768" in compact
    assert compact["tp6-compact-width768"][0] == 768
    assert compact["tp6-compact-width768"][4] == [f"tp6-compact-rank{r}" for r in range(6)]
    assert "tp7-compact-width640" in compact
    assert "tp3-compact-width1408" not in compact
    assert "tp5-compact-width896" not in compact

    # Compact WS cell tiles reflect measured m1024=N128 vs m2752/m4096=N192 (with FC2 N=256)
    assert packager.ws_tile("ergo", "spark", 768, 256, compact=True) == (64, 128, 64, 256)
    assert packager.ws_tile("ergo", "spark", 768, 1024, compact=True) == (64, 128, 64, 256)
    assert packager.ws_tile("ergo", "spark", 768, 2048, compact=True) == (64, 128, 64, 256)
    assert packager.ws_tile("ergo", "spark", 768, 2752, compact=True) == (64, 192, 64, 256)
    assert packager.ws_tile("ergo", "spark", 768, 4096, compact=True) == (64, 192, 64, 256)


def test_ergo_packager_verify_enforces_fc2_dtype_and_zero_non_ergo_drift(exl3_tools, tmp_path, monkeypatch):
    _, packager, _, _ = exl3_tools
    monkeypatch.setattr(packager, "verify_object_target", lambda *_args, **_kw: None)

    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _write_pkg(root: Path, geometry: str, *, fc2_dtype: str | None, fc2_alloc: str = "rotation_gate",
                   fc2_buf_dtype: str = "torch.bfloat16", activation: str | None = "relu2",
                   codebook: str | None = "mul1", direct: bool = False):
        is_ergo = geometry == "ergo"
        # GLM TP6 width384 requires a sibling m8192-segments variant (#661); TP7 width384 stays singleton.
        layout = "tp6-compact-rank0" if is_ergo else "tp7-compact-rank0"
        variant_dir = root / layout / "m80"
        variant_dir.mkdir(parents=True, exist_ok=True)
        lut = variant_dir / "trellis_lut.bin"
        lut.write_bytes(b"\x00" * 16)
        so = variant_dir / "libcuteafd_exl3.so"
        so.write_bytes(b"\x7fELF" + b"\x00" * 12)
        meta = {
            "schema": "cuteafd.v41-exl3-aot.v1",
            "sparkinfer_revision": "stageb-test",
            "compute": [12, 1],
            "hidden": 8192 if is_ergo else 6144,
            "intermediate": 768 if is_ergo else 384,
            "experts": 256,
            "capacity": 80,
            "top_k": 8,
            "bits": [4, 5],
            "output_dtype": "bf16",
            "swiglu_limit": None,
            "direct": direct,
            "requires_route_preparation": False,
            "sms": 48,
            "blocks_per_sm": 2,
            "tile": [64, 128, 64, 128],
            "descriptor_rows": 7,
            "native_info_version": 3,
            "buffers": {
                "rotation_gate": {
                    "bytes": 1024, "dtype": "torch.float16",
                    "allocation": "rotation_gate", "zero_on_create": False,
                },
                "fc2": {
                    "bytes": 1024, "dtype": fc2_buf_dtype,
                    "allocation": fc2_alloc, "zero_on_create": False,
                },
            },
            "objects": [{"label": "v41_exl3_core"}, {"label": "v41_exl3_sum"}],
            "trellis_lut": {"file": "trellis_lut.bin", "bytes": 16, "sha256": _sha256(lut)},
        }
        if codebook is not None:
            meta["codebook"] = codebook
        if activation is not None:
            meta["activation"] = activation
        if fc2_dtype is not None:
            meta["fc2_dtype"] = fc2_dtype
        meta_path = variant_dir / "v41_exl3.json"
        meta_path.write_text(json.dumps(meta))
        pkg_variant = {
            "directory": f"{layout}/m80",
            "layout": layout,
            "profile": "tp6-compact-width768" if is_ergo else "tp7-compact-width384",
            "capacity": 80,
            "intermediate": meta["intermediate"],
            "experts": 256,
            "top_k": 8,
            "output_dtype": "bf16",
            "bits": [4, 5],
            "descriptor_rows": 7,
            "native_info_version": 3,
            "activation": activation or "silu",
            "schedule": None,
            "decode_schedule": None,
            "compact_ws": False,
            "direct": direct,
            "row_addresses": False,
            "activations": "a16",
        }
        if codebook is not None:
            pkg_variant["codebook"] = codebook
        if fc2_dtype is not None:
            pkg_variant["fc2_dtype"] = fc2_dtype
        files = {
            f"{layout}/m80/v41_exl3.json": {
                "bytes": meta_path.stat().st_size, "sha256": _sha256(meta_path),
            },
            f"{layout}/m80/trellis_lut.bin": {
                "bytes": lut.stat().st_size, "sha256": _sha256(lut),
            },
            f"{layout}/m80/libcuteafd_exl3.so": {
                "bytes": so.stat().st_size, "sha256": _sha256(so),
            },
        }
        pkg_manifest = {
            "schema": "cuteafd.exl3-package.v1",
            "role": "spark",
            "compute": [12, 1],
            "geometry": geometry,
            "bits": [4, 5],
            "sparkinfer_revision": "stageb-test",
            "files": files,
            "variants": [pkg_variant],
        }
        if codebook is not None:
            pkg_manifest["codebook"] = codebook
        (root / "manifest.json").write_text(json.dumps(pkg_manifest))

    # Valid Ergo package passes
    ok_dir = tmp_path / "ok"
    _write_pkg(ok_dir, "ergo", fc2_dtype="bf16")
    packager.verify(ok_dir)

    # Missing fc2_dtype on Ergo fails
    missing_dir = tmp_path / "missing"
    _write_pkg(missing_dir, "ergo", fc2_dtype=None)
    with pytest.raises(ValueError, match="fc2_dtype|Ergo"):
        packager.verify(missing_dir)

    # Non-aliased fc2 on Ergo fails
    unaliased_dir = tmp_path / "unaliased"
    _write_pkg(unaliased_dir, "ergo", fc2_dtype="bf16", fc2_alloc="fc2")
    with pytest.raises(ValueError, match="rotation_gate"):
        packager.verify(unaliased_dir)

    # Explicit default fp16 on non-Ergo fails (zero non-Ergo drift)
    non_ergo_fp16 = tmp_path / "non_ergo_fp16"
    _write_pkg(non_ergo_fp16, "glm", fc2_dtype="fp16", activation=None, codebook=None, fc2_buf_dtype="torch.float16")
    with pytest.raises(ValueError, match="fc2_dtype"):
        packager.verify(non_ergo_fp16)

    # Non-Ergo with omitted fc2_dtype passes
    non_ergo_ok = tmp_path / "non_ergo_ok"
    _write_pkg(non_ergo_ok, "glm", fc2_dtype=None, activation=None, codebook=None, fc2_buf_dtype="torch.float16")
    packager.verify(non_ergo_ok)


def test_ergo_wip_aot_scopes_gates_grouped_exl3_to_opt_in_tp6_spark(exl3_tools, tmp_path):
    _, _, _, scopes = exl3_tools

    exl3_ckpt = tmp_path / "ergo_exl3"
    exl3_ckpt.mkdir()
    (exl3_ckpt / "config.json").write_text(json.dumps({
        "model_type": "ergo",
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
    }))
    (exl3_ckpt / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.1.mlp.experts.0.up_proj.trellis": "shard-0.safetensors",
        }
    }))

    mxfp4_ckpt = tmp_path / "ergo_mxfp4"
    mxfp4_ckpt.mkdir()
    (mxfp4_ckpt / "config.json").write_text(json.dumps({
        "model_type": "ergo",
        "quantization_config": {"quant_method": "mxfp4"},
    }))

    def _card(ckpt: Path, count: int, extra: dict[str, str] | None = None):
        vals = {"MODEL": str(ckpt), "SPARK_COUNT": str(count)}
        if extra:
            vals.update(extra)
        return {"family": "ergo", "resolved_values": vals}

    # Default (unset / rank): Spark scope does NOT include ergo:exl3-k45-mul1
    default_scope = scopes.family_scopes([_card(exl3_ckpt, 6)], lambda _: {})
    assert "ergo:exl3-k45-mul1" not in default_scope["CUTEAFD_WIP_EXPERT_FAMILIES"].split(";")
    assert "ergo:exl3-k45-mul1" not in default_scope["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"].split(";")

    # Opt-in ERGO_SPARK_EXL3=grouped at TP6 EXL3: adds ergo:exl3-k45-mul1 ONLY to Spark role
    grouped_scope = scopes.family_scopes([_card(exl3_ckpt, 6, {"ERGO_SPARK_EXL3": "grouped"})], lambda _: {})
    assert "ergo:exl3-k45-mul1" in grouped_scope["CUTEAFD_WIP_EXPERT_FAMILIES"].split(";")
    assert "ergo:exl3-k45-mul1" not in grouped_scope["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"].split(";")
    assert "ergo:exl3=6" in grouped_scope["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"].split(";")

    # Refuses grouped on MXFP4 or non-TP6
    with pytest.raises(ValueError, match="EXL3"):
        scopes.family_scopes([_card(mxfp4_ckpt, 6, {"ERGO_SPARK_EXL3": "grouped"})], lambda _: {})
    with pytest.raises(ValueError, match="TP6"):
        scopes.family_scopes([_card(exl3_ckpt, 4, {"ERGO_SPARK_EXL3": "grouped"})], lambda _: {})


def test_ergo_grouped_census_row_matches_the_packaged_tp6_compact_cells(exl3_tools):
    """The committed SM121 census row that admits ERGO_SPARK_EXL3=grouped (#597) was
    recorded from the TP6 compact package the packager builds: every capacity, the
    measured decode recipe at m1/m16/m80/m128, the BF16 FC2 alias and the K45 MUL1
    relu2 contract."""
    _, packager, _, _ = exl3_tools
    census = json.loads((ROOT / "rust/crates/cuteafd-loader/src/plan/layout/spark_slot_census.json").read_text())
    rows = [row for row in census if row.get("family") == "ergo"]
    assert len(rows) == 1
    row = rows[0]
    assert (row["package"], row["format"], row["world"], row["width"]) == (
        "exl3-ergo-k45-mul1/tp6-compact-width768", "exl3", 6, 768)
    manifests = row["manifests"]
    assert [m["capacity"] for m in manifests] == [1, 16, 80, 128, 256, 1024, 2048, 2752, 4096]
    for m in manifests:
        assert m["compute"] == [12, 1] and m["sms"] == 48
        assert (m["hidden"], m["experts"], m["top_k"], m["intermediate"]) == (8192, 256, 8, 768)
        assert (m["codebook"], m["bits"], m["activation"], m["fc2_dtype"]) == ("mul1", [4, 5], "relu2", "bf16")
        assert m["sparkinfer_revision"] == row["sparkinfer_revision"]
        fc2, rot = m["buffers"]["fc2"], m["buffers"]["rotation_gate"]
        assert fc2["allocation"] == "rotation_gate" and fc2["dtype"] == "torch.bfloat16"
        assert rot["dtype"] == "torch.float16" and fc2["bytes"] == m["capacity"] * 8 * 8192 * 2 <= rot["bytes"]
        cell = packager.spark_decode_cell("ergo", "spark", "tp6-compact-width768", m["capacity"], (4, 5))
        if cell is None:
            assert m["capacity"] >= 256
            continue
        assert m["decode_capacity"] is True
        assert tuple(m["tile"]) == cell["tile"]
        assert m["blocks_per_sm"] == cell["blocks_per_sm"]
        assert m["decode_schedule"] == cell["decode_schedule"]
