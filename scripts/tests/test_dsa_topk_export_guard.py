"""Fail-closed deterministic DSA index_topk / scored_index_topk AOT export guard tests (#564).

Exercises ``python/tools/lib/_dsa_topk_guard.py`` and every CuteAFD DSA AOT
exporter (``export_b12x_dsv4_aot.py``, ``export_b12x_hy4_aot.py``,
``export_b12x_ernie55_aot.py``, and ``live_programs/{dsv4,glm,glmf,ml4,kimik3}.py``)
purely on CPU with mocked SparkInfer modules — covering both pre-#564
(``9572d1a8``) and post-#564 (``56904f2f+``) SparkInfer route semantics.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT_DIR = ROOT / "python" / "tools" / "aot"
LIB_DIR = ROOT / "python" / "tools" / "lib"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import _dsa_topk_guard as guard
import _export_cache


@dataclasses.dataclass(frozen=True)
class _Dsv4Geom:
    name: str
    heads: int
    o_groups: int
    moe_inter: int
    index_topk: int
    hidden: int
    record_bytes: int = 584
    page_rows: int = 64
    kv_page_bytes: int = 584 * 64


@dataclasses.dataclass(frozen=True)
class _GlmGeom:
    name: str = "glm53"
    hidden: int = 6144
    heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_dim: int = 192
    qk_rope_dim: int = 64
    v_head_dim: int = 256
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 12288
    moe_inter: int = 2048
    page_rows: int = 64
    record_bytes: int = 656
    kv_page_bytes: int = 656 * 64

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim


@dataclasses.dataclass(frozen=True)
class _GlmfGeom:
    name: str = "glm53_flash"
    hidden: int = 4096
    heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 256
    v_head_dim: int = 256
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_kpool: int = 4
    kda_width: int = 8192
    dense_inter: int = 12288
    moe_inter: int = 2048
    page_rows: int = 64
    record_bytes: int = 528
    kv_page_bytes: int = 528 * 64


@dataclasses.dataclass(frozen=True)
class _Ml4Geom:
    name: str = "mistral_large4"
    hidden: int = 6144
    heads: int = 64
    kv_lora_rank: int = 512
    qk_nope_dim: int = 64
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 24576
    moe_inter: int = 6144
    routed_experts: int = 128
    top_k: int = 4
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    page_rows: int = 64
    record_bytes: int = 656
    kv_page_bytes: int = 656 * 64


FLASH_G = _Dsv4Geom("flash", heads=64, o_groups=8, moe_inter=2048, index_topk=512, hidden=4096)
PRO_G = _Dsv4Geom("pro", heads=128, o_groups=16, moe_inter=2048, index_topk=1024, hidden=7168)
GLM_G = _GlmGeom()
GLMF_G = _GlmfGeom()
ML4_G = _Ml4Geom()
KIMI_G = types.SimpleNamespace(
    index_heads=32,
    index_head_dim=128,
    index_topk=2048,
    index_norm_eps=1e-5,
    hidden=7168,
    q_lora_rank=1536,
    page_rows=64,
    sparse_mla_row_chunk_size=64,
)


def _sim_9572d1a8_indexer():
    """Simulate SparkInfer 9572d1a8 (pre-#564): auto-routes low-row decode to paged_fused."""
    mod = types.ModuleType("b12x.integration.cuteafd.dsv4_indexer")

    def _prepared_layout(geometry, max_rows, max_pages, mode, heads=64, route="auto", **_kw):
        if mode == "prefill":
            return types.SimpleNamespace(route="packed_contiguous")
        if route == "paged_tiled":
            return types.SimpleNamespace(route="paged_tiled")
        topk = int(geometry.index_topk)
        rows = int(max_rows)
        if (topk == 512 and int(heads) in (32, 64) and rows <= 16) or (
            topk == 2048 and int(heads) == 32 and rows <= 16
        ) or rows <= 6:
            return types.SimpleNamespace(route="paged_fused")
        return types.SimpleNamespace(route="paged_tiled")

    def index_topk_route(geometry, *, max_rows, max_pages, mode):
        # 9572d1a8 defaults heads=64 in index_topk_route.
        return _prepared_layout(geometry, max_rows, max_pages, mode).route

    mod._prepared_layout = _prepared_layout
    mod.index_topk_route = index_topk_route
    return mod


def _sim_56904f2f_indexer(environ: dict[str, str] | None = None):
    """Simulate SparkInfer 56904f2f (post-#564): _resolve_topk_route forces paged_tiled."""
    mod = types.ModuleType("b12x.integration.cuteafd.dsv4_indexer")

    def _det():
        env = environ if environ is not None else {}
        return env.get("B12X_DSA_TOPK_DETERMINISTIC", "1") != "0"

    def _resolve_topk_route(mode, *, scored_logical=False, deterministic=None):
        det = True if scored_logical else (_det() if deterministic is None else bool(deterministic))
        return "paged_tiled" if det and mode == "decode" else "auto"

    def _prepared_layout(geometry, max_rows, max_pages, mode, heads=64, route="auto", **_kw):
        if mode == "prefill":
            return types.SimpleNamespace(route="packed_contiguous")
        if route == "paged_tiled":
            return types.SimpleNamespace(route="paged_tiled")
        topk = int(geometry.index_topk)
        rows = int(max_rows)
        if (topk == 512 and int(heads) in (32, 64) and rows <= 16) or (
            topk == 2048 and int(heads) == 32 and rows <= 16
        ) or rows <= 6:
            return types.SimpleNamespace(route="paged_fused")
        return types.SimpleNamespace(route="paged_tiled")

    def index_topk_route(geometry, *, max_rows, max_pages, mode):
        route = _resolve_topk_route(mode)
        resolved = _prepared_layout(geometry, max_rows, max_pages, mode, route=route).route
        if _det() and resolved == "paged_fused":
            raise RuntimeError("deterministic index_topk refused non-deterministic arrival-order route 'paged_fused'")
        return resolved

    mod._resolve_topk_route = _resolve_topk_route
    mod._prepared_layout = _prepared_layout
    mod.index_topk_route = index_topk_route
    return mod


# ---------------------------------------------------------------------------
# 1. Environment parsing & fail-closed env check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   ", "1", " 1 ", "true", "TRUE", "yes", "on"])
def test_deterministic_env_accepts_unset_empty_and_truthy(raw):
    env = {} if raw is None else {"B12X_DSA_TOPK_DETERMINISTIC": raw}
    assert guard.dsa_topk_deterministic_enabled(env) is True
    guard.require_deterministic_dsa_topk_env("dsv4f_index_topk_decode_m64", environ=env)


@pytest.mark.parametrize("raw", ["0", " 0 ", "false", "False", "FALSE", "no", "NO", "off", "OFF", " off "])
def test_deterministic_env_refuses_falsy_values_fail_closed(raw):
    env = {"B12X_DSA_TOPK_DETERMINISTIC": raw}
    assert guard.dsa_topk_deterministic_enabled(env) is False
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*deterministic.*tie order") as exc:
        guard.require_deterministic_dsa_topk_env("dsv4f_index_topk_decode_m64", environ=env)
    assert "B12X_DSA_TOPK_DETERMINISTIC" in str(exc.value)
    # Explicit non-shipping override permits diagnostic A/B.
    guard.require_deterministic_dsa_topk_env(
        "dsv4f_index_topk_decode_m64", allow_nondeterministic=True, environ=env,
    )


# ---------------------------------------------------------------------------
# 2. Route resolution across 9572d1a8 (pre-#564), 56904f2f (post-#564), and offline fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [64, 128])
@pytest.mark.parametrize(
    "label,geom",
    [
        ("dsv4f", FLASH_G),
        ("dsv4p", PRO_G),
        ("glm", GLM_G),
        ("glmf", GLMF_G),
        ("ml4", ML4_G),
        ("kimik31", KIMI_G),
    ],
)
def test_default_shipping_capacities_pass_on_both_sparkinfer_pins_and_offline(label, geom, rows):
    for indexer in (_sim_9572d1a8_indexer(), _sim_56904f2f_indexer(), None):
        route = guard.validate_dsa_topk_request(
            f"{label}_index_topk_decode_m{rows}",
            geometry=geom,
            max_rows=rows,
            max_pages=4096,
            mode="decode",
            op="index_topk",
            environ={},
            dsv4_indexer=indexer,
        )
        assert route in (None, "paged_tiled")


@pytest.mark.parametrize(
    "label,geom,rows",
    [
        ("dsv4f", FLASH_G, 16),
        ("dsv4f", FLASH_G, 4),
        ("dsv4p", PRO_G, 6),
        ("dsv4p", PRO_G, 4),
        ("glm", GLM_G, 16),   # 32-head topk=2048: caught even though 9572d1a8 index_topk_route defaults to 64h
        ("glmf", GLMF_G, 16), # 32-head pooled topk=512
        ("ml4", ML4_G, 16),
        ("kimik31", KIMI_G, 16),
    ],
)
def test_pre564_pin_9572d1a8_and_offline_fallback_refuse_paged_fused_capacities(label, geom, rows):
    for indexer in (_sim_9572d1a8_indexer(), None):
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            guard.validate_dsa_topk_request(
                f"{label}_index_topk_decode_m{rows}",
                geometry=geom,
                max_rows=rows,
                max_pages=4096,
                mode="decode",
                op="index_topk",
                environ={},
                dsv4_indexer=indexer,
            )


@pytest.mark.parametrize(
    "label,geom,rows",
    [
        ("dsv4f", FLASH_G, 4),
        ("dsv4f", FLASH_G, 16),
        ("dsv4p", PRO_G, 4),
        ("glm", GLM_G, 16),
        ("glmf", GLMF_G, 16),
        ("ml4", ML4_G, 16),
        ("kimik31", KIMI_G, 16),
    ],
)
def test_post564_pin_56904f2f_allows_small_decode_when_deterministic_and_blocks_env_zero(label, geom, rows):
    indexer_det = _sim_56904f2f_indexer({})
    assert (
        guard.validate_dsa_topk_request(
            f"{label}_index_topk_decode_m{rows}",
            geometry=geom,
            max_rows=rows,
            max_pages=4096,
            mode="decode",
            op="index_topk",
            environ={},
            dsv4_indexer=indexer_det,
        )
        == "paged_tiled"
    )
    # Main-level request without geometry also succeeds on post-#564 pin when deterministic.
    guard.validate_dsa_topk_request(
        f"{label}_index_topk_decode_m{rows}",
        max_rows=rows,
        mode="decode",
        op="index_topk",
        environ={},
        dsv4_indexer=indexer_det,
    )
    # Explicit B12X_DSA_TOPK_DETERMINISTIC=0 fails closed even on post-#564 pin.
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        guard.validate_dsa_topk_request(
            f"{label}_index_topk_decode_m{rows}",
            geometry=geom,
            max_rows=rows,
            max_pages=4096,
            mode="decode",
            op="index_topk",
            environ={"B12X_DSA_TOPK_DETERMINISTIC": "0"},
            dsv4_indexer=_sim_56904f2f_indexer({"B12X_DSA_TOPK_DETERMINISTIC": "0"}),
        )


def test_simulated_index_topk_route_returning_paged_fused_fails_even_at_m64_and_m128():
    fake_indexer = types.SimpleNamespace(
        index_topk_route=lambda g, *, max_rows, max_pages, mode: "paged_fused"
    )
    for rows in (64, 128):
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*deterministic.*tie order"):
            guard.validate_dsa_topk_request(
                f"glm_index_topk_decode_m{rows}",
                geometry=GLM_G,
                max_rows=rows,
                max_pages=16384,
                mode="decode",
                op="index_topk",
                environ={},
                dsv4_indexer=fake_indexer,
            )


def test_sparkinfer_runtime_error_is_wrapped_with_564_context():
    def _boom(*_args, **_kwargs):
        raise RuntimeError("deterministic index_topk refused non-deterministic arrival-order route 'paged_fused'")

    fake_indexer = types.SimpleNamespace(index_topk_route=_boom)
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        guard.validate_dsa_topk_request(
            "dsv4f_index_topk_decode_m16",
            geometry=FLASH_G,
            max_rows=16,
            max_pages=4096,
            mode="decode",
            op="index_topk",
            environ={},
            dsv4_indexer=fake_indexer,
        )


def test_scored_index_topk_on_9572d1a8_uses_paged_tiled_and_rejects_paged_fused_geometry():
    indexer = _sim_9572d1a8_indexer()
    assert (
        guard.validate_dsa_topk_request(
            "dsv4f_scored_index_topk_decode_m16",
            geometry=FLASH_G,
            max_rows=16,
            max_pages=4096,
            mode="decode",
            scored_logical=True,
            op="scored_index_topk",
            environ={},
            dsv4_indexer=indexer,
        )
        == "paged_tiled"
    )
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        guard.validate_dsa_topk_program(
            "dsv4f_scored_index_topk_decode_m64",
            {"route": "paged_fused", "topk": 512},
            op="scored_index_topk",
            environ={},
        )


def test_non_dsa_programs_are_untouched_and_do_not_read_env():
    class _SpyEnv(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reads = []

        def get(self, key, default=None):
            self.reads.append(key)
            return super().get(key, default)

    env = _SpyEnv({"B12X_DSA_TOPK_DETERMINISTIC": "0"})
    # Qwen4 QSA index_topk is not DSA paged_fused; unrelated ops must not read the env key.
    guard.validate_dsa_topk_request(
        "qwen4_index_topk_m64",
        op="index_topk",
        family="qwen4",
        params={"max_rows": 64, "max_context": 262144},
        max_rows=64,
        environ=env,
    )
    guard.validate_dsa_topk_program(
        "qwen4_index_topk_m64",
        {"blocks": 512, "block": 4, "max_rows": 64},
        op="index_topk",
        family="qwen4",
        params={"max_rows": 64, "max_context": 262144},
        environ=env,
    )
    guard.validate_dsa_topk_program(
        "dsv4f_sparse_mla_decode_c4_m64",
        {"route": "decode", "max_rows": 64},
        op="sparse_mla",
        family="dsv4f",
        params={"route": "decode", "max_rows": 64},
        environ=env,
    )
    assert env.reads == []
    # Any program declaring route='paged_fused' still fails closed.
    with pytest.raises(ValueError, match=r"#564.*paged_fused"):
        guard.validate_dsa_topk_program(
            "unexpected_op",
            {"route": "paged_fused"},
            op="other",
            family="ernie55f",
            environ={},
        )


@pytest.mark.parametrize(
    "bad_geometry",
    [
        None,
        [],
        {},
        {"topk": 512, "max_rows": 64},
        {"route": None, "topk": 512},
        {"route": "", "topk": 512},
        {"route": "   ", "topk": 512},
        {"route": 123, "topk": 512},
        {"route": ["paged_tiled"], "topk": 512},
        {"mode": "prefill", "topk": 512},  # untrusted geometry must not downgrade known decode entry
        {"route": "paged_fused", "topk": 512},
        {"route": " paged_fused ", "topk": 512},
    ],
)
@pytest.mark.parametrize(
    "stem,op,family,params",
    [
        ("dsv4f_index_topk_decode_m64", "index_topk", "dsv4f", {"mode": "decode", "max_rows": 64, "max_pages": 4096}),
        ("dsv4f_scored_index_topk_decode_m64", "scored_index_topk", "dsv4f", {"mode": "decode", "max_rows": 64, "max_pages": 4096}),
        ("hy4_index_topk_decode", "index_topk_decode", "hy4", None),
        ("hy42_scored_index_topk_decode", "scored_index_topk_decode", "hy42", {"max_rows": 64}),
    ],
)
def test_validate_dsa_topk_program_requires_non_empty_route_for_dsa_decode(
    stem, op, family, params, bad_geometry,
):
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        guard.validate_dsa_topk_program(
            stem, bad_geometry, op=op, family=family, params=params, environ={},
        )
    # Explicit diagnostic override bypasses the route requirement.
    guard.validate_dsa_topk_program(
        stem, bad_geometry, op=op, family=family, params=params,
        allow_nondeterministic=True, environ={},
    )


@pytest.mark.parametrize(
    "stem,op",
    [
        ("scored_index_topk", "scored_index_topk"),
        ("dsv4_index_topk", "index_topk"),
    ],
)
def test_validate_dsa_topk_program_generic_stem_rejects_untrusted_prefill_mode_without_route(stem, op):
    """Untrusted geometry={'mode': 'prefill'} must not bypass require_route when worklist mode is unresolved."""
    for params in ({}, None):
        assert guard._effective_dsa_topk_mode(op=op, stem=stem, params=params) is None
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            guard.validate_dsa_topk_program(
                stem,
                {"mode": "prefill"},
                op=op,
                params=params,
                require_route=True,
                environ={},
            )
        # Genuine SparkInfer prefill metadata always carries route='packed_contiguous' and still passes.
        guard.validate_dsa_topk_program(
            stem,
            {"mode": "prefill", "route": "packed_contiguous"},
            op=op,
            params=params,
            require_route=True,
            environ={},
        )


def test_validate_dsa_topk_program_allows_valid_decode_prefill_and_qwen4_qsa():
    # Valid deterministic DSA decode route passes.
    guard.validate_dsa_topk_program(
        "dsv4f_index_topk_decode_m64",
        {"route": "paged_tiled", "topk": 512, "max_rows": 64},
        op="index_topk",
        family="dsv4f",
        params={"mode": "decode", "max_rows": 64, "max_pages": 4096},
        environ={},
    )
    guard.validate_dsa_topk_program(
        "hy42_scored_index_topk_decode",
        {"route": "paged_tiled", "topk": 2048},
        op="scored_index_topk_decode",
        family="hy42",
        environ={},
    )
    # DSA prefill (packed_contiguous or omitted route) is unaffected; explicit paged_fused still fails.
    for prefill_geom in ({"route": "packed_contiguous", "topk": 512}, {"topk": 512}):
        guard.validate_dsa_topk_program(
            "dsv4f_index_topk_prefill_m4096",
            prefill_geom,
            op="index_topk",
            family="dsv4f",
            params={"mode": "prefill", "max_rows": 4096, "max_pages": 16384},
            environ={},
        )
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        guard.validate_dsa_topk_program(
            "dsv4f_index_topk_prefill_m4096",
            {"route": "paged_fused", "topk": 512},
            op="index_topk",
            family="dsv4f",
            params={"mode": "prefill", "max_rows": 4096, "max_pages": 16384},
            environ={},
        )
    # Non-DSA Qwen4 / Qwen4MoE QSA index_topk programs are never gated on DSA route.
    for family, stem, op, params, geom in (
        ("qwen4", "qwen4_index_topk_m64", "index_topk", {"max_rows": 64, "max_context": 262144}, {"blocks": 512, "block": 4, "max_rows": 64}),
        ("qwen4", "qwen4_index_topk_m64", "index_topk", {"max_rows": 64, "max_context": 262144}, None),
        (None, "qwen4_index_topk_m64", "index_topk", {"max_rows": 64, "max_context": 262144}, {"blocks": 512, "block": 4, "max_rows": 64}),
        ("qwen4moe", "qwen4moe_index_topk_m64_live", "index_topk_m64_live", {"max_rows": 64, "live_rows": True}, {"blocks": 512, "block": 4}),
    ):
        guard.validate_dsa_topk_program(
            stem, geom, op=op, family=family, params=params, environ={"B12X_DSA_TOPK_DETERMINISTIC": "0"},
        )


def test_guarded_dsa_topk_compile_requires_route_on_exportable_program(monkeypatch):
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)

    class _ExportableNoRoute:
        def __init__(self, geom):
            self.geometry = geom

        def export_to_c(self, dest, label, sym):
            raise AssertionError("should fail before export_to_c")

    for bad_geom in (None, {}, {"topk": 512}, {"route": ""}, {"route": 99}):
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            guard.guarded_dsa_topk_compile(
                lambda g, **kw: _ExportableNoRoute(bad_geom),
                FLASH_G,
                stem="index_topk_decode_m64",
                max_rows=64,
                max_pages=4096,
                mode="decode",
            )
    ok = guard.guarded_dsa_topk_compile(
        lambda g, **kw: _ExportableNoRoute({"route": "paged_tiled", "topk": 512}),
        FLASH_G,
        stem="index_topk_decode_m64",
        max_rows=64,
        max_pages=4096,
        mode="decode",
    )
    assert ok.geometry["route"] == "paged_tiled"


# ---------------------------------------------------------------------------
# 3. End-to-end exporter thunk coverage & _export_cache.recipe_identity
# ---------------------------------------------------------------------------


class _Compilers(types.ModuleType):
    def __init__(self, name, *, route="paged_tiled", recorded=None):
        super().__init__(name)
        self._route = route
        self._recorded = recorded if recorded is not None else []

    def __getattr__(self, name):
        if name.startswith("compile_"):
            def _stub(*args, **kwargs):
                self._recorded.append((self.__name__.rsplit(".", 1)[-1], name, args, kwargs))
                return types.SimpleNamespace(
                    call=(self.__name__.rsplit(".", 1)[-1], name, args, kwargs),
                    geometry={"route": self._route},
                )
            return _stub
        raise AttributeError(name)


@dataclasses.dataclass(frozen=True)
class _KimiProgram:
    call: tuple
    geometry: dict


def _install_mock_b12x(monkeypatch, *, route="paged_tiled", indexer_route=None):
    monkeypatch.setattr(sys, "path", [str(AOT_DIR), str(LIB_DIR), *sys.path])
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test", LOCK_DATA={}))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16", float32="f32", uint8="u8"))

    recorded = []
    pkg = types.ModuleType("b12x.integration.cuteafd")
    names = (
        "dsv4_compressor", "dsv4_ffn", "dsv4_indexer", "dsv4_mhc", "dsv4_producer",
        "dsv4_sparse_mla", "dsv4_wo", "weights",
        "glm_attention", "glm_ffn", "glm_indexer", "glm_sparse_mla",
        "glmf", "glmf_split", "context_split",
        "mistral_large4", "kimi_dsa", "kimi_mla", "kimi_residual", "kimi_split",
        "hy4_indexer", "hy4_mla", "pointwise", "native_dense", "native_projection",
        "trellis_linear", "trellis_transform",
    )
    for mod_name in names:
        mod = _Compilers(f"b12x.integration.cuteafd.{mod_name}", route=route, recorded=recorded)
        setattr(pkg, mod_name, mod)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    if indexer_route is not None:
        pkg.dsv4_indexer.index_topk_route = indexer_route

    pkg.FLASH = FLASH_G
    pkg.PRO = PRO_G
    pkg.GLM53 = GLM_G
    pkg.GLM53_FLASH = GLMF_G
    pkg.hy4_indexer.HY4_INDEXER = types.SimpleNamespace(name="hy4_indexer")
    pkg.glmf.mhc_geometry = lambda g: ("mhc", g)
    pkg.dsv4_mhc.mhc_post_pre_route = lambda rows: "decode" if rows < 96 else "block_m"
    pkg.context_split.sparse_mla_partial_split_plan = lambda g, **kw: {
        (170, 1): 32, (170, 8): 8, (170, 64): 1,
        (188, 1): 32, (188, 8): 11, (188, 64): 4,
    }[(kw["sm_count"], kw["max_rows"])]
    pkg.mistral_large4.ML4 = ML4_G
    pkg.mistral_large4.ML4_DRAFT = types.SimpleNamespace(heads=64, window_size=1024, kv_cache="bf16")
    pkg.mistral_large4.ML4_DRAFT_TP2 = types.SimpleNamespace(heads=32, window_size=1024, kv_cache="bf16")
    pkg.mistral_large4.rope_attention = lambda g: dataclasses.replace(g, name=f"{g.name}_rope")
    pkg.mistral_large4.nope_attention = lambda g: dataclasses.replace(g, name=f"{g.name}_nope")
    pkg.kimi_dsa.KimiDsaGeometry = lambda: KIMI_G
    pkg.kimi_mla.KimiMlaGeometry = lambda **kw: types.SimpleNamespace(record_bytes=656, **kw)
    pkg.kimi_mla.MlaDraftGeometry = lambda **kw: types.SimpleNamespace(heads=64, record_bytes=656, **kw)
    pkg.kimi_mla.CausalMlaDraftGeometry = lambda **kw: types.SimpleNamespace(
        heads=96, window_size=1024, record_bytes=656, **kw,
    )
    for fn in ("compile_kimi_index_topk_aot", "compile_kimi_context_index_topk_aot"):
        def _mk(fn_name):
            def _compile(*args, **kw):
                recorded.append(("kimi_dsa", fn_name, args, kw))
                return _KimiProgram(("kimi_dsa", fn_name, args, kw), {"route": route})
            return _compile
        setattr(pkg.kimi_dsa, fn, _mk(fn))

    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", pkg)

    saved_live = {
        key: sys.modules[key]
        for key in list(sys.modules)
        if key == "live_programs" or key.startswith("live_programs.")
    }
    for key in saved_live:
        monkeypatch.delitem(sys.modules, key, raising=False)

    def _load(mod_name, path):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    dsv4_exp = _load("export_b12x_dsv4_aot_guard_test", AOT_DIR / "export_b12x_dsv4_aot.py")
    hy4_exp = _load("export_b12x_hy4_aot_guard_test", AOT_DIR / "export_b12x_hy4_aot.py")
    import live_programs.dsv4 as live_dsv4
    import live_programs.glm as live_glm
    import live_programs.glmf as live_glmf
    import live_programs.kimik3 as live_kimi
    import live_programs.ml4 as live_ml4

    # Track every newly imported live_programs* module in monkeypatch so teardown removes it
    # cleanly rather than leaving submodules bound to a stale live_programs._shared instance.
    for key in list(sys.modules):
        if (key == "live_programs" or key.startswith("live_programs.")) and key not in saved_live:
            mod = sys.modules.pop(key)
            monkeypatch.setitem(sys.modules, key, mod)

    return types.SimpleNamespace(
        dsv4=dsv4_exp,
        hy4=hy4_exp,
        live_dsv4=live_dsv4,
        live_glm=live_glm,
        live_glmf=live_glmf,
        live_ml4=live_ml4,
        live_kimi=live_kimi,
        pkg=pkg,
        recorded=recorded,
    )


def _collect_all_dsa_decode_thunks(env):
    """Return list of (label, thunk) covering EVERY DSA index_topk / scored_index_topk decode exporter."""
    items = []

    def _pick(prefix, entries):
        for stem, op, params, thunk in entries:
            if op in ("index_topk", "scored_index_topk", "index_topk_decode", "scored_index_topk_decode"):
                if params.get("mode", "decode") == "decode" or "decode" in stem:
                    items.append((f"{prefix}:{stem}", thunk))

    _pick("dsv4f", env.dsv4.programs(FLASH_G, 64, 4096, 1 << 20))
    _pick("dsv4f_wide", env.dsv4.dsv4_wide_decode_programs(FLASH_G, 64, 128, 1 << 20))
    _pick("glm", env.dsv4.glm_programs(GLM_G, 64, 4096, 1 << 20))
    _pick("glm_wide", env.dsv4.glm_wide_decode_programs(GLM_G, 64, 128, 1 << 20))
    _pick("glmf", env.dsv4.glmf_programs(GLMF_G, 64, 4096, 1 << 20))
    _pick("glmf_wide", env.dsv4.glmf_wide_decode_programs(GLMF_G, 64, 128, 1 << 20))
    _pick("ml4", env.dsv4.ml4_programs(ML4_G, 64, 4096, 1 << 20))
    _pick("ml4_ctx", env.dsv4.ml4_context_split_programs(ML4_G, 64, 1 << 20))
    _pick("ml4_wide", env.dsv4.ml4_wide_decode_programs(ML4_G, 64, 128, 1 << 20))
    _pick("ml4_ctx_wide", env.dsv4.ml4_context_split_wide_decode_programs(ML4_G, 64, 128, 1 << 20))
    _pick("kimik31", env.dsv4.kimi_k31_programs(KIMI_G, 64, 4096, 1 << 20))
    _pick("ctx_dsv4f", env.dsv4.context_split_programs(FLASH_G, 64, 1 << 20))
    _pick("ctx_dsv4f_wide", env.dsv4.context_split_wide_decode_programs(FLASH_G, 64, 128, 1 << 20))

    hy4_idx = env.hy4.hy4_builders(2, "indexer", decode_rows=64, max_rows=4096, max_context=262144)
    items.append(("hy4:index_topk_decode", hy4_idx["index_topk_decode"]))
    items.append(("hy4:scored_index_topk_decode", hy4_idx["scored_index_topk_decode"]))
    _pick("hy4_wide", env.hy4.wide_decode_programs("hy4", 2, 64, 128, 262144))

    dsv4_work = [("dsv4f", *e) for e in env.dsv4.programs(FLASH_G, 64, 4096, 1 << 20)]
    dsv4_work += [("dsv4f", *e) for e in env.dsv4.context_split_programs(FLASH_G, 64, 1 << 20)]
    _pick("live_dsv4", [(s, o, p, t) for _, s, o, p, t in env.live_dsv4.dsv4_live_twins(dsv4_work, 64, {"dsv4f": FLASH_G})])
    _pick("live_glm", env.live_glm.glm_live_decode_programs(GLM_G, 64, 1 << 20))
    _pick("live_glm_ctx", env.live_glm.glm_context_split_live_programs(GLM_G, 64, 1 << 20))
    _pick("live_glm_wide", env.live_glm.glm_wide_live_decode_programs(GLM_G, 64, 128, 1 << 20))
    _pick("live_glm_ctx_wide", env.live_glm.glm_context_split_wide_live_programs(GLM_G, 64, 128, 1 << 20))
    _pick("live_glmf", env.live_glmf.glmf_live_decode_programs(GLMF_G, 64, 128, 1 << 20, page_rows=64))
    _pick("live_glmf_ctx", env.live_glmf.glmf_context_split_live_programs(GLMF_G, 64, 1 << 20, wide_rows=128, page_rows=64))
    _pick("live_ml4", env.live_ml4.ml4_live_decode_programs(ML4_G, 64, 1 << 20))
    _pick("live_ml4_ctx", env.live_ml4.ml4_context_split_live_programs(ML4_G, 64, 1 << 20))
    _pick("live_ml4_wide", env.live_ml4.ml4_wide_live_decode_programs(ML4_G, 64, 128, 1 << 20))
    _pick("live_ml4_ctx_wide", env.live_ml4.ml4_context_split_wide_live_programs(ML4_G, 64, 128, 1 << 20))
    _pick("live_kimi", env.live_kimi.kimik31_live_decode_programs(KIMI_G, 64, 1 << 20, page_rows=64))
    return items


def test_all_dsa_exporters_pass_m64_m128_and_remain_cache_identifiable(monkeypatch):
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    thunks = _collect_all_dsa_decode_thunks(env)
    assert len(thunks) >= 30
    for label, thunk in thunks:
        # Export cache recipe_identity must identify every guarded thunk without Unidentifiable.
        _export_cache.recipe_identity(thunk)
        prog = thunk()
        assert prog.geometry["route"] == "paged_tiled", label


def test_all_dsa_exporters_refuse_env_zero_before_compiling(monkeypatch):
    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    thunks = _collect_all_dsa_decode_thunks(env)
    for label, thunk in thunks:
        before = len(env.recorded)
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            thunk()
        assert len(env.recorded) == before, f"{label}: invoked compiler despite falsy env"


def test_all_dsa_exporters_refuse_paged_fused_compiled_geometry(monkeypatch):
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(monkeypatch, route="paged_fused")
    thunks = _collect_all_dsa_decode_thunks(env)
    for label, thunk in thunks:
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            thunk()


def test_all_non_scored_dsa_exporters_refuse_simulated_paged_fused_route_before_compiling(monkeypatch):
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(
        monkeypatch,
        route="paged_tiled",
        indexer_route=lambda g, *, max_rows, max_pages, mode: "paged_fused",
    )
    thunks = [item for item in _collect_all_dsa_decode_thunks(env) if "scored_index_topk" not in item[0]]
    assert len(thunks) >= 15
    for label, thunk in thunks:
        before = len(env.recorded)
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            thunk()
        assert len(env.recorded) == before, f"{label}: invoked compiler despite paged_fused route"


# ---------------------------------------------------------------------------
# 4. Exporter main() integration (dsv4 + hy4 + ernie55)
# ---------------------------------------------------------------------------


def test_dsv4_exporter_cli_restricts_override_to_only_diagnostics(monkeypatch, tmp_path):
    env = _install_mock_b12x(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_b12x_dsv4_aot.py", "--output-dir", str(tmp_path), "--geometry", "flash", "--allow-nondeterministic-dsa-topk"],
    )
    with pytest.raises(SystemExit, match=r"restricted to non-shipping --only diagnostic"):
        env.dsv4.main()


def test_hy4_standalone_main_refuses_paged_fused_and_env_zero_before_export_to_c(monkeypatch, tmp_path):
    export_calls = []

    class _FakeProgram:
        def __init__(self, route):
            self.geometry = {"route": route, "topk": 2048, "max_rows": 64}
            self.abi = {"pointers": [], "scalars": []}

        def export_to_c(self, dest, label, sym):
            export_calls.append(label)
            (Path(dest) / f"{label}.o").write_bytes(b"obj")
            (Path(dest) / f"{label}.h").write_text("/* h */")

        def scratch_bytes(self, rows):
            return 0

    def _run_hy4_main(out_dir, *, route="paged_tiled", extra_args=()):
        export_calls.clear()
        env = _install_mock_b12x(monkeypatch, route=route)
        aot_target = types.ModuleType("b12x._lib.aot_target")
        aot_target.describe_target = lambda arch: None
        monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
        monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
        env.pkg.exportable_compilation = contextlib.nullcontext
        env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 1}
        sys.modules["torch"].cuda = types.SimpleNamespace(is_initialized=lambda: False)
        monkeypatch.setattr(
            env.hy4,
            "hy4_builders",
            lambda tp, group, **kw: {
                "index_post": lambda: _FakeProgram("other"),
                "index_topk_decode": lambda: _FakeProgram(route),
            },
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "export_b12x_hy4_aot.py",
                "--output-dir",
                str(out_dir),
                "--family",
                "hy4",
                "--group",
                "indexer",
                *extra_args,
            ],
        )
        env.hy4.main()

    # Default shipping paged_tiled succeeds and writes standard schema-1 manifest.
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    normal_dir = tmp_path / "normal"
    _run_hy4_main(normal_dir, route="paged_tiled")
    assert export_calls == ["hy4_index_post", "hy4_index_topk_decode"]
    assert (normal_dir / "hy4_indexer.json").is_file()

    # Compiled paged_fused fails closed BEFORE export_to_c.
    fail_fused_dir = tmp_path / "fail_fused"
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        _run_hy4_main(fail_fused_dir, route="paged_fused", extra_args=("--only", "index_topk_decode"))
    assert export_calls == []

    # Falsy env fails closed BEFORE export_to_c.
    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    fail_env_dir = tmp_path / "fail_env"
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        _run_hy4_main(fail_env_dir, route="paged_tiled", extra_args=("--only", "index_topk_decode"))
    assert export_calls == []

    # Explicit non-shipping --only + --allow-nondeterministic-dsa-topk in a separate dir succeeds
    # without writing any standard schema-1 manifest or PROGRAMS.json.
    diag_dir = tmp_path / "diag"
    _run_hy4_main(
        diag_dir,
        route="paged_fused",
        extra_args=("--only", "index_topk_decode", "--allow-nondeterministic-dsa-topk"),
    )
    assert export_calls == ["hy4_index_topk_decode"]
    assert not (diag_dir / "hy4_indexer.json").exists()
    assert not (diag_dir / "PROGRAMS.json").exists()
    assert not (diag_dir / "dsv4_programs.json").exists()
    diag_manifest = json.loads((diag_dir / "hy4_indexer.nondeterministic-diagnostic.json").read_text())
    assert diag_manifest["non_shipping_diagnostic"] is True
    assert diag_manifest["allow_nondeterministic_dsa_topk"] is True
    assert "schema" not in diag_manifest


def test_hy4_nondeterministic_bypass_requires_only_and_refuses_normal_export_dir(monkeypatch, tmp_path):
    export_calls = []

    class _FakeProgram:
        geometry = {"route": "paged_fused", "topk": 2048, "max_rows": 64}
        abi = {"pointers": [], "scalars": []}

        def export_to_c(self, dest, label, sym):
            export_calls.append(label)
            (Path(dest) / f"{label}.o").write_bytes(b"nondet-obj")
            (Path(dest) / f"{label}.h").write_text("/* nondet */\n")

        def scratch_bytes(self, rows):
            return 0

    def _invoke(out_dir, *extra_args):
        export_calls.clear()
        env = _install_mock_b12x(monkeypatch, route="paged_fused")
        aot_target = types.ModuleType("b12x._lib.aot_target")
        aot_target.describe_target = lambda arch: None
        monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
        monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
        env.pkg.exportable_compilation = contextlib.nullcontext
        env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 1}
        sys.modules["torch"].cuda = types.SimpleNamespace(is_initialized=lambda: False)
        monkeypatch.setattr(
            env.hy4,
            "hy4_builders",
            lambda tp, group, **kw: {"index_topk_decode": lambda: _FakeProgram()},
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "export_b12x_hy4_aot.py",
                "--output-dir",
                str(out_dir),
                "--family",
                "hy4",
                "--group",
                "indexer",
                *extra_args,
            ],
        )
        env.hy4.main()

    # Refuses full group export without --only.
    full_dir = tmp_path / "full"
    with pytest.raises(SystemExit, match=r"restricted to non-shipping --only diagnostic"):
        _invoke(full_dir, "--allow-nondeterministic-dsa-topk")
    assert export_calls == []
    assert not full_dir.exists()

    # Refuses overwriting a normal export directory containing hy4_indexer.json, PROGRAMS.json,
    # dsv4_programs.json, or pre-existing .o artifacts without the diagnostic manifest.
    for marker_name, marker_text in (
        ("hy4_indexer.json", '{"schema": 1, "programs": []}\n'),
        ("PROGRAMS.json", '{"schema": 1, "programs": []}\n'),
        ("dsv4_programs.json", '{"schema": 1, "programs": []}\n'),
        ("hy4_index_topk_decode.o", "shipping-obj"),
    ):
        existing_dir = tmp_path / f"existing_{marker_name.replace('.', '_')}"
        existing_dir.mkdir()
        marker = existing_dir / marker_name
        marker.write_text(marker_text)
        with pytest.raises(SystemExit, match=r"refuses to (write into standard export|overwrite existing exported)"):
            _invoke(existing_dir, "--only", "index_topk_decode", "--allow-nondeterministic-dsa-topk")
        assert export_calls == []
        assert marker.read_text() == marker_text
        assert sorted(p.name for p in existing_dir.iterdir()) == [marker_name]


def test_dsv4_exporter_main_guards_fresh_and_cached_programs_and_keeps_ab_uncacheable(monkeypatch, tmp_path):
    export_calls = []
    store_calls = []

    class _FakeProgram:
        def __init__(self, route):
            self.geometry = {"route": route, "topk": 512, "max_rows": 64, "minimum_sms": 0}
            self.abi = {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]}

        def export_to_c(self, dest, label, sym):
            export_calls.append(label)
            (Path(dest) / f"{label}.o").write_bytes(b"obj")
            (Path(dest) / f"{label}.h").write_text("/* h */")

        def scratch_bytes(self, rows):
            return {"scratch": 1024}

    class _FakeCache:
        def __init__(self, out_dir, reused_route=None):
            self.out_dir = out_dir
            self.reused_route = reused_route
            self.recorder = None
            self.unidentified = []
            self.misses = 0
            self.uncacheable = 0

        def start(self):
            pass

        def scope(self, recipe=None):
            return contextlib.nullcontext()

        def pause_execution_tracking(self):
            return contextlib.nullcontext()

        def lookup(self, identity, *, validate_metadata=None):
            if self.reused_route is None:
                return None
            metadata = {
                "geometry": {"route": self.reused_route, "topk": 512, "max_rows": 64, "minimum_sms": 0},
                "scratch": {"scratch": 1024},
                "abi": {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]},
                "checked": {"symbol": "cuteafd_dsv4f_index_topk_decode_m64", "argument_count": 3},
            }
            if validate_metadata is not None and validate_metadata(metadata) is False:
                return None
            (self.out_dir / "dsv4f_index_topk_decode_m64.o").write_bytes(b"cached-obj")
            return metadata

        def store_program(self, identity, scope, files, metadata):
            store_calls.append(files)

        def report(self):
            pass

    def _run_dsv4_main(run_dir, *, route="paged_tiled", reused_route=None, extra_args=()):
        export_calls.clear()
        store_calls.clear()
        env = _install_mock_b12x(monkeypatch, route=route)
        aot_target = types.ModuleType("b12x._lib.aot_target")
        aot_target.describe_target = lambda cap: None
        monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
        monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
        env.pkg.exportable_compilation = contextlib.nullcontext
        env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
        sys.modules["torch"].cuda = types.SimpleNamespace(
            is_initialized=lambda: False,
            get_device_properties=lambda idx: types.SimpleNamespace(major=12, minor=0, multi_processor_count=188),
        )
        fake_cache = _FakeCache(run_dir, reused_route=reused_route)
        monkeypatch.setattr(
            env.dsv4,
            "_export_cache",
            types.SimpleNamespace(
                ProgramCache=lambda out: fake_cache,
                recipe_identity=lambda thunk: ["recipe"],
                Unidentifiable=RuntimeError,
            ),
        )
        monkeypatch.setattr(
            env.dsv4,
            "build_worklist",
            lambda args, props: (
                {"schema": 1, "programs": []},
                [(
                    "dsv4f",
                    "index_topk_decode_m64",
                    "index_topk",
                    {"mode": "decode", "max_rows": 64, "max_pages": 4096},
                    lambda: _FakeProgram(route),
                )],
            ),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "export_b12x_dsv4_aot.py",
                "--output-dir",
                str(run_dir),
                "--geometry",
                "flash",
                *extra_args,
            ],
        )
        env.dsv4.main()

    # Default shipping paged_tiled compiles, writes standard manifests, and stores to cache.
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    normal_dir = tmp_path / "normal"
    _run_dsv4_main(normal_dir, route="paged_tiled")
    assert export_calls == ["dsv4f_index_topk_decode_m64"]
    assert len(store_calls) == 1
    assert (normal_dir / "dsv4_programs.json").is_file()
    assert (normal_dir / "dsv4_programs.h").is_file()

    # Fresh compile returning paged_fused fails closed BEFORE export_to_c (even with --only).
    fresh_fail_dir = tmp_path / "fresh_fail"
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        _run_dsv4_main(fresh_fail_dir, route="paged_fused", extra_args=("--only", "index_topk_decode_m64"))
    assert export_calls == []
    assert list(fresh_fail_dir.iterdir()) == []

    # Cached reused program with paged_fused fails closed BEFORE restoring blobs -> zero files written.
    cached_fail_dir = tmp_path / "cached_fail"
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        _run_dsv4_main(cached_fail_dir, reused_route="paged_fused", extra_args=("--only", "index_topk_decode_m64"))
    assert export_calls == []
    assert list(cached_fail_dir.iterdir()) == []

    # Falsy B12X_DSA_TOPK_DETERMINISTIC=0 fails closed even on cached paged_tiled hit -> zero files written.
    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    env_fail_dir = tmp_path / "env_fail"
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        _run_dsv4_main(env_fail_dir, reused_route="paged_tiled")
    assert export_calls == []
    assert list(env_fail_dir.iterdir()) == []

    # Explicit non-shipping --only + --allow-nondeterministic-dsa-topk refuses overwriting normal_dir.
    normal_manifest_before = (normal_dir / "dsv4_programs.json").read_text()
    with pytest.raises(SystemExit, match=r"refuses to write into standard export directory"):
        _run_dsv4_main(
            normal_dir,
            route="paged_fused",
            extra_args=("--only", "index_topk_decode_m64", "--allow-nondeterministic-dsa-topk"),
        )
    assert export_calls == []
    assert (normal_dir / "dsv4_programs.json").read_text() == normal_manifest_before

    # Also refuses a directory containing PROGRAMS.json or pre-existing .o without diagnostic manifest.
    for marker_name, marker_text in (
        ("PROGRAMS.json", '{"schema": 1, "programs": []}\n'),
        ("dsv4f_index_topk_decode_m64.o", "shipping-obj"),
    ):
        protected = tmp_path / f"protected_{marker_name.replace('.', '_')}"
        protected.mkdir()
        marker = protected / marker_name
        marker.write_text(marker_text)
        with pytest.raises(SystemExit, match=r"refuses to (write into standard export|overwrite existing exported)"):
            _run_dsv4_main(
                protected,
                route="paged_fused",
                extra_args=("--only", "index_topk_decode_m64", "--allow-nondeterministic-dsa-topk"),
            )
        assert export_calls == []
        assert marker.read_text() == marker_text
        assert sorted(p.name for p in protected.iterdir()) == [marker_name]

    # Separate diagnostic dir with --only + --allow-nondeterministic-dsa-topk succeeds, skips shared
    # cache store, and NEVER writes PROGRAMS.json, dsv4_programs.json, or dsv4_programs.h.
    diag_dir = tmp_path / "diag"
    _run_dsv4_main(
        diag_dir,
        route="paged_fused",
        extra_args=("--only", "index_topk_decode_m64", "--allow-nondeterministic-dsa-topk"),
    )
    assert export_calls == ["dsv4f_index_topk_decode_m64"]
    assert store_calls == []
    assert not (diag_dir / "PROGRAMS.json").exists()
    assert not (diag_dir / "dsv4_programs.json").exists()
    assert not (diag_dir / "dsv4_programs.h").exists()
    diag_manifest = json.loads((diag_dir / "dsv4_programs.nondeterministic-diagnostic.json").read_text())
    assert diag_manifest["non_shipping_diagnostic"] is True
    assert diag_manifest["allow_nondeterministic_dsa_topk"] is True
    assert "schema" not in diag_manifest


def test_dsv4_exporter_main_real_program_cache_rejects_paged_fused_with_zero_files_written(monkeypatch, tmp_path):
    """End-to-end proof with real _export_cache.ProgramCache that rejecting a cached paged_fused hit writes 0 files."""
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(monkeypatch, route="paged_fused")
    aot_target = types.ModuleType("b12x._lib.aot_target")
    aot_target.describe_target = lambda cap: None
    monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
    env.pkg.exportable_compilation = contextlib.nullcontext
    env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
    props = types.SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    sys.modules["torch"].cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_device_properties=lambda idx: props,
    )

    build_dir = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_dir = build_dir / "seed"
    out_dir = build_dir / "out"
    seed_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = _export_cache.Recorder(_export_cache.Roots(ROOT, build_dir))
    recorder.active = True
    monkeypatch.setattr(_export_cache, "ACTIVE", recorder)

    def _never_compile():
        raise AssertionError("cached hit should fail closed before compiling")

    params = {"mode": "decode", "max_rows": 64, "max_pages": 4096}
    stem = "dsv4f_index_topk_decode_m64"
    device = [12, 0, 188]
    recipe = _export_cache.recipe_identity(_never_compile)

    # Seed a cached paged_fused entry into the real Store for both diagnostic=True (--only) and False.
    seed_cache = _export_cache.ProgramCache(seed_dir)
    try:
        seed_cache.start()
        assert seed_cache.enabled
        (seed_dir / f"{stem}.o").write_bytes(b"cached-paged-fused-obj")
        (seed_dir / f"{stem}.h").write_text("/* cached-paged-fused-h */\n")
        cached_meta = {
            "geometry": {"route": "paged_fused", "topk": 512, "max_rows": 64, "minimum_sms": 0},
            "scratch": {"scratch": 1024},
            "abi": {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]},
            "checked": {"symbol": f"cuteafd_{stem}", "argument_count": 3},
        }
        for diagnostic_flag in (True, False):
            identity = env.dsv4.program_identity(
                "dsv4f", "index_topk_decode_m64", "index_topk", params, stem, None, 64, device, diagnostic_flag, recipe,
            )
            seed_cache.store_program(identity, _export_cache.Scope(), [f"{stem}.o", f"{stem}.h"], cached_meta)

        monkeypatch.setattr(
            env.dsv4,
            "build_worklist",
            lambda args, _props: (
                {"schema": 1, "programs": []},
                [("dsv4f", "index_topk_decode_m64", "index_topk", params, _never_compile)],
            ),
        )

        # Rejects cached paged_fused hit under --only with ZERO files written to out_dir.
        monkeypatch.setattr(
            sys,
            "argv",
            ["export_b12x_dsv4_aot.py", "--output-dir", str(out_dir), "--geometry", "flash", "--only", "index_topk_decode_m64"],
        )
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            env.dsv4.main()
        assert list(out_dir.iterdir()) == []

        # Rejects cached paged_fused hit in full shipping mode too with ZERO files written to out_dir.
        monkeypatch.setattr(
            sys,
            "argv",
            ["export_b12x_dsv4_aot.py", "--output-dir", str(out_dir), "--geometry", "flash"],
        )
        with pytest.raises(ValueError, match=r"paged_fused"):
            env.dsv4.main()
        assert list(out_dir.iterdir()) == []
    finally:
        for tool in (4, 3):
            if sys.monitoring.get_tool(tool) == _export_cache.Executed.TOOL_NAME:
                sys.monitoring.set_events(tool, 0)
                sys.monitoring.free_tool_id(tool)


@pytest.mark.parametrize("op,suffix", [
    ("index_topk", "index_topk_decode_m64"),
    ("scored_index_topk", "scored_index_topk_decode_m64"),
])
@pytest.mark.parametrize("case_name,geometry_field", [
    ("missing_geometry_key", ...),
    ("none_geometry", None),
    ("missing_route_key", {"topk": 512, "max_rows": 64, "minimum_sms": 0}),
    ("empty_route", {"route": "", "topk": 512, "max_rows": 64, "minimum_sms": 0}),
    ("whitespace_route", {"route": "   ", "topk": 512, "max_rows": 64, "minimum_sms": 0}),
    ("non_string_route", {"route": 123, "topk": 512, "max_rows": 64, "minimum_sms": 0}),
])
def test_dsv4_exporter_main_real_program_cache_rejects_missing_geometry_or_route_with_zero_files_written(
    monkeypatch, tmp_path, op, suffix, case_name, geometry_field,
):
    """Cached legacy/incomplete DSA decode index_topk entries lacking geometry['route'] fail closed with 0 files."""
    del case_name
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    aot_target = types.ModuleType("b12x._lib.aot_target")
    aot_target.describe_target = lambda cap: None
    monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
    env.pkg.exportable_compilation = contextlib.nullcontext
    env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
    props = types.SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    sys.modules["torch"].cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_device_properties=lambda idx: props,
    )

    build_dir = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_dir = build_dir / "seed"
    out_dir = build_dir / "out"
    seed_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = _export_cache.Recorder(_export_cache.Roots(ROOT, build_dir))
    recorder.active = True
    monkeypatch.setattr(_export_cache, "ACTIVE", recorder)

    def _never_compile():
        raise AssertionError("incomplete cached DSA decode entry should fail closed before compiling")

    params = {"mode": "decode", "max_rows": 64, "max_pages": 4096}
    stem = f"dsv4f_{suffix}"
    device = [12, 0, 188]
    recipe = _export_cache.recipe_identity(_never_compile)

    seed_cache = _export_cache.ProgramCache(seed_dir)
    try:
        seed_cache.start()
        assert seed_cache.enabled
        (seed_dir / f"{stem}.o").write_bytes(b"cached-incomplete-obj")
        (seed_dir / f"{stem}.h").write_text("/* cached-incomplete-h */\n")
        cached_meta = {
            "scratch": {"scratch": 1024},
            "abi": {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]},
            "checked": {"symbol": f"cuteafd_{stem}", "argument_count": 3},
        }
        if geometry_field is not ...:
            cached_meta["geometry"] = geometry_field
        for diagnostic_flag in (True, False):
            identity = env.dsv4.program_identity(
                "dsv4f", suffix, op, params, stem, None, 64, device, diagnostic_flag, recipe,
            )
            seed_cache.store_program(identity, _export_cache.Scope(), [f"{stem}.o", f"{stem}.h"], cached_meta)

        monkeypatch.setattr(
            env.dsv4,
            "build_worklist",
            lambda args, _props: (
                {"schema": 1, "programs": []},
                [("dsv4f", suffix, op, params, _never_compile)],
            ),
        )

        for argv in (
            ["export_b12x_dsv4_aot.py", "--output-dir", str(out_dir), "--geometry", "flash", "--only", suffix],
            ["export_b12x_dsv4_aot.py", "--output-dir", str(out_dir), "--geometry", "flash"],
        ):
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
                env.dsv4.main()
            assert list(out_dir.iterdir()) == []
    finally:
        for tool in (4, 3):
            if sys.monitoring.get_tool(tool) == _export_cache.Executed.TOOL_NAME:
                sys.monitoring.set_events(tool, 0)
                sys.monitoring.free_tool_id(tool)


@pytest.mark.parametrize(
    "stem,op",
    [
        ("scored_index_topk", "scored_index_topk"),
        ("dsv4_index_topk", "index_topk"),
    ],
)
def test_real_program_cache_lookup_generic_stem_rejects_untrusted_prefill_mode_without_route(
    monkeypatch, tmp_path, stem, op,
):
    """Real ProgramCache.lookup() with generic stem, params={}, and geometry={'mode': 'prefill'} fails closed with 0 files."""
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    build_dir = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_dir = build_dir / "seed"
    out_dir = build_dir / "out"
    seed_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = _export_cache.Recorder(_export_cache.Roots(ROOT, build_dir))
    recorder.active = True
    monkeypatch.setattr(_export_cache, "ACTIVE", recorder)

    params: dict[str, object] = {}
    identity = {"op": op, "stem": stem, "params": params}
    cached_meta = {
        "geometry": {"mode": "prefill"},
        "scratch": {"scratch": 1024},
        "abi": {"pointers": [["q", "fp8", "[rows,64,128]", "in"]], "scalars": [["rows", "int32"]]},
        "checked": {"symbol": f"cuteafd_{stem}", "argument_count": 3},
    }

    seed_cache = _export_cache.ProgramCache(seed_dir)
    lookup_cache = _export_cache.ProgramCache(out_dir)
    try:
        seed_cache.start()
        lookup_cache.start()
        assert seed_cache.enabled and lookup_cache.enabled
        (seed_dir / f"{stem}.o").write_bytes(b"cached-missing-route-obj")
        (seed_dir / f"{stem}.h").write_text("/* cached-missing-route-h */\n")
        seed_cache.store_program(identity, _export_cache.Scope(), [f"{stem}.o", f"{stem}.h"], cached_meta)

        def _validate_metadata(metadata: dict) -> bool:
            cached_geometry = metadata.get("geometry") if isinstance(metadata, dict) else None
            guard.validate_dsa_topk_program(
                stem,
                cached_geometry if isinstance(cached_geometry, dict) else None,
                op=op,
                params=params,
                require_route=True,
                environ={},
            )
            return True

        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            lookup_cache.lookup(identity, validate_metadata=_validate_metadata)
        assert list(out_dir.iterdir()) == []

        # Contrast: genuine SparkInfer prefill entry with route='packed_contiguous' restores cleanly.
        valid_identity = {"op": op, "stem": stem, "params": params, "variant": "packed_contiguous"}
        valid_meta = {**cached_meta, "geometry": {"mode": "prefill", "route": "packed_contiguous"}}
        seed_cache.store_program(valid_identity, _export_cache.Scope(), [f"{stem}.o", f"{stem}.h"], valid_meta)
        restored = lookup_cache.lookup(valid_identity, validate_metadata=_validate_metadata)
        assert restored == valid_meta
        assert sorted(p.name for p in out_dir.iterdir()) == [f"{stem}.h", f"{stem}.o"]
    finally:
        for tool in (4, 3):
            if sys.monitoring.get_tool(tool) == _export_cache.Executed.TOOL_NAME:
                sys.monitoring.set_events(tool, 0)
                sys.monitoring.free_tool_id(tool)


def test_dsv4_exporter_main_real_program_cache_accepts_valid_dsa_and_qwen4_entries(monkeypatch, tmp_path):
    """Real ProgramCache accepts DSA decode paged_tiled, DSA prefill packed_contiguous, and route-less Qwen4 QSA."""
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    aot_target = types.ModuleType("b12x._lib.aot_target")
    aot_target.describe_target = lambda cap: None
    monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
    env.pkg.exportable_compilation = contextlib.nullcontext
    env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
    props = types.SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    sys.modules["torch"].cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_device_properties=lambda idx: props,
    )

    build_dir = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_dir = build_dir / "seed"
    out_dir = build_dir / "out"
    seed_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = _export_cache.Recorder(_export_cache.Roots(ROOT, build_dir))
    recorder.active = True
    monkeypatch.setattr(_export_cache, "ACTIVE", recorder)

    def _never_compile():
        raise AssertionError("valid cached entry should hit without compiling")

    device = [12, 0, 188]
    recipe = _export_cache.recipe_identity(_never_compile)
    entries = [
        (
            "dsv4f",
            "index_topk_decode_m64",
            "index_topk",
            {"mode": "decode", "max_rows": 64, "max_pages": 4096},
            {"route": "paged_tiled", "topk": 512, "max_rows": 64, "minimum_sms": 0},
        ),
        (
            "dsv4f",
            "index_topk_prefill_m4096",
            "index_topk",
            {"mode": "prefill", "max_rows": 4096, "max_pages": 4096},
            {"route": "packed_contiguous", "topk": 512, "max_rows": 4096, "minimum_sms": 0},
        ),
        (
            "qwen4",
            "index_topk_m64",
            "index_topk",
            {"max_rows": 64, "max_context": 262144},
            {"blocks": 512, "block": 4, "max_rows": 64, "max_context": 262144},
        ),
    ]

    seed_cache = _export_cache.ProgramCache(seed_dir)
    try:
        seed_cache.start()
        assert seed_cache.enabled
        work = []
        for family, suffix, op, params, geom in entries:
            stem = f"{family}_{suffix}"
            capacity = int(params["max_rows"])
            (seed_dir / f"{stem}.o").write_bytes(f"obj:{stem}".encode())
            (seed_dir / f"{stem}.h").write_text(f"/* {stem} */\n")
            cached_meta = {
                "geometry": geom,
                "scratch": {"scratch": 1024},
                "abi": {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]},
                "checked": {"symbol": f"cuteafd_{stem}", "argument_count": 3},
            }
            identity = env.dsv4.program_identity(
                family, suffix, op, params, stem, None, capacity, device, False, recipe,
            )
            seed_cache.store_program(identity, _export_cache.Scope(), [f"{stem}.o", f"{stem}.h"], cached_meta)
            work.append((family, suffix, op, params, _never_compile))

        monkeypatch.setattr(
            env.dsv4,
            "build_worklist",
            lambda args, _props: ({"schema": 1, "programs": []}, work),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            ["export_b12x_dsv4_aot.py", "--output-dir", str(out_dir), "--geometry", "flash"],
        )
        env.dsv4.main()
        manifest = json.loads((out_dir / "dsv4_programs.json").read_text())
        assert [p["name"] for p in manifest["programs"]] == [
            "dsv4f_index_topk_decode_m64",
            "dsv4f_index_topk_prefill_m4096",
            "qwen4_index_topk_m64",
        ]
    finally:
        for tool in (4, 3):
            if sys.monitoring.get_tool(tool) == _export_cache.Executed.TOOL_NAME:
                sys.monitoring.set_events(tool, 0)
                sys.monitoring.free_tool_id(tool)


def test_hy4_and_ernie55_exporters_reject_missing_route_before_export_to_c(monkeypatch, tmp_path):
    """Standalone hy4 and ernie55 exporters enforce the same missing-route check before export_to_c."""
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    export_calls = []

    class _FakeProgram:
        def __init__(self, geometry):
            self.geometry = geometry
            self.abi = {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]}

        def export_to_c(self, dest, label, sym):
            export_calls.append(label)
            (Path(dest) / f"{label}.o").write_bytes(b"obj")
            (Path(dest) / f"{label}.h").write_text("/* h */\n")

        def scratch_bytes(self, rows):
            return {"scratch": 0}

    # 1. export_b12x_hy4_aot.py rejects missing geometry / missing or invalid route on decode before export_to_c.
    for idx, bad_geom in enumerate((None, {}, {"topk": 2048}, {"route": ""}, {"route": 7})):
        export_calls.clear()
        env = _install_mock_b12x(monkeypatch, route="paged_tiled")
        aot_target = types.ModuleType("b12x._lib.aot_target")
        aot_target.describe_target = lambda arch: None
        monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
        monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
        env.pkg.exportable_compilation = contextlib.nullcontext
        env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
        sys.modules["torch"].cuda = types.SimpleNamespace(is_initialized=lambda: False)
        monkeypatch.setattr(
            env.hy4,
            "hy4_builders",
            lambda tp, group, **kw: {"scored_index_topk_decode": lambda: _FakeProgram(bad_geom)},
        )
        out_dir = tmp_path / f"hy4_missing_{idx}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "export_b12x_hy4_aot.py",
                "--output-dir",
                str(out_dir),
                "--family",
                "hy4",
                "--tp",
                "2",
                "--group",
                "indexer",
                "--only",
                "scored_index_topk_decode",
            ],
        )
        with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
            env.hy4.main()
        assert export_calls == []
        assert list(out_dir.iterdir()) == []

    # 2. export_b12x_ernie55_aot.py allows non-DSA ERNIE programs without route and rejects DSA decode without route.
    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    aot_target = types.ModuleType("b12x._lib.aot_target")
    aot_target.describe_target = lambda cap: None
    monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
    env.pkg.exportable_compilation = contextlib.nullcontext
    env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
    sys.modules["torch"].cuda = types.SimpleNamespace(is_initialized=lambda: False)
    spec = importlib.util.spec_from_file_location("export_b12x_ernie55_aot_guard_test", AOT_DIR / "export_b12x_ernie55_aot.py")
    ernie_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ernie_exp)

    # Normal non-DSA ERNIE program without route exports cleanly.
    export_calls.clear()
    monkeypatch.setattr(
        ernie_exp,
        "programs",
        lambda max_rows, max_context: [
            ("index_select", "index_select", {"max_rows": max_rows}, lambda: _FakeProgram({"topk": 2048})),
        ],
    )
    ernie_ok = tmp_path / "ernie_ok"
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_b12x_ernie55_aot.py", "--output-dir", str(ernie_ok), "--capability", "120"],
    )
    ernie_exp.main()
    assert export_calls == ["ernie55f_index_select"]

    # DSA decode index_topk missing geometry or route fails closed before export_to_c.
    for idx, bad_geom in enumerate((None, {}, {"topk": 512}, {"route": ""}, {"route": "paged_fused"})):
        export_calls.clear()
        monkeypatch.setattr(
            ernie_exp,
            "programs",
            lambda max_rows, max_context, _g=bad_geom: [
                (
                    "index_topk_decode_m64",
                    "index_topk",
                    {"mode": "decode", "max_rows": 64, "max_pages": 4096},
                    lambda: _FakeProgram(_g),
                ),
            ],
        )
        ernie_fail = tmp_path / f"ernie_fail_{idx}"
        monkeypatch.setattr(
            sys,
            "argv",
            ["export_b12x_ernie55_aot.py", "--output-dir", str(ernie_fail), "--capability", "120"],
        )
        with pytest.raises(ValueError, match=r"paged_fused"):
            ernie_exp.main()
        assert export_calls == []
        assert list(ernie_fail.iterdir()) == []


@pytest.mark.parametrize("pin_name,make_indexer", [
    ("9572d1a8", _sim_9572d1a8_indexer),
    ("56904f2f", _sim_56904f2f_indexer),
])
def test_dsv4_pro_8row_decode_passes_preflight_and_resolves_to_paged_tiled_on_both_pins(
    monkeypatch, tmp_path, pin_name, make_indexer,
):
    """DSV4 Pro (64-head, top-k=1024) has a 6-row fused cap, so 8-row decode must resolve to paged_tiled."""
    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    indexer = make_indexer()
    assert (
        guard.validate_dsa_topk_request(
            "dsv4p_index_topk_decode_m8",
            geometry=PRO_G,
            max_rows=8,
            max_pages=4096,
            mode="decode",
            op="index_topk",
            environ={},
            dsv4_indexer=indexer,
        )
        == "paged_tiled"
    )

    env = _install_mock_b12x(monkeypatch, route="paged_tiled")
    # Wire the simulated SparkInfer pin's exact route resolver into the mocked dsv4_indexer module.
    env.pkg.dsv4_indexer._prepared_layout = indexer._prepared_layout
    env.pkg.dsv4_indexer.index_topk_route = indexer.index_topk_route
    if hasattr(indexer, "_resolve_topk_route"):
        env.pkg.dsv4_indexer._resolve_topk_route = indexer._resolve_topk_route

    class _CompiledProgram:
        def __init__(self, route):
            self.geometry = {"route": route, "topk": PRO_G.index_topk, "max_rows": 8, "minimum_sms": 0}
            self.abi = {"pointers": [("q", "fp8", "[rows,64,128]", "in")], "scalars": [("rows", "int32")]}

        def export_to_c(self, dest, label, sym):
            (Path(dest) / f"{label}.o").write_bytes(b"pro-m8-obj")
            (Path(dest) / f"{label}.h").write_text("/* pro-m8-h */\n")

        def scratch_bytes(self, rows):
            return {"scratch": 1024}

    compiled_calls = []

    def _compile_dsv4_index_topk_aot(geometry, *, max_rows, max_pages, mode):
        route = indexer.index_topk_route(geometry, max_rows=max_rows, max_pages=max_pages, mode=mode)
        compiled_calls.append((geometry.name, max_rows, mode, route))
        return _CompiledProgram(route)

    env.pkg.dsv4_indexer.compile_dsv4_index_topk_aot = _compile_dsv4_index_topk_aot
    aot_target = types.ModuleType("b12x._lib.aot_target")
    aot_target.describe_target = lambda cap: None
    monkeypatch.setitem(sys.modules, "b12x._lib", types.ModuleType("b12x._lib"))
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", aot_target)
    env.pkg.exportable_compilation = contextlib.nullcontext
    env.pkg.validate_exported_header = lambda prog, header, sym: {"symbol": sym, "argument_count": 3}
    sys.modules["torch"].cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_device_properties=lambda idx: types.SimpleNamespace(major=12, minor=0, multi_processor_count=188),
    )
    monkeypatch.setattr(env.dsv4, "_export_cache", None)

    pro_m8_entries = [
        ("dsv4p", suffix, op, params, thunk)
        for suffix, op, params, thunk in env.dsv4.programs(PRO_G, 8, 4096, 1 << 20)
        if suffix == "index_topk_decode_m8"
    ]
    assert len(pro_m8_entries) == 1
    monkeypatch.setattr(
        env.dsv4,
        "build_worklist",
        lambda args, props: ({"schema": 1, "programs": []}, pro_m8_entries),
    )

    # 1. Parent main() path succeeds for 8-row DSV4 Pro on both pins.
    parent_out = tmp_path / f"parent_{pin_name}"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_b12x_dsv4_aot.py",
            "--output-dir",
            str(parent_out),
            "--geometry",
            "pro",
            "--decode-rows",
            "8",
            "--only",
            "index_topk_decode_m8",
        ],
    )
    env.dsv4.main()
    assert compiled_calls == [("pro", 8, "decode", "paged_tiled")]
    manifest = json.loads((parent_out / "dsv4_programs.json").read_text())
    assert manifest["programs"][0]["geometry"]["route"] == "paged_tiled"

    # 2. Worker compile_program_task() path also passes preflight and resolves to paged_tiled.
    compiled_calls.clear()
    worker_out = tmp_path / f"worker_{pin_name}"
    worker_out.mkdir()
    export_jobs_mod = types.ModuleType("_export_jobs")
    export_jobs_mod.export_slot = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "_export_jobs", export_jobs_mod)
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "work", pro_m8_entries)
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "output", worker_out)
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "program_cache", None)
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "diagnostic", True)
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "allow_nondeterministic_dsa_topk", False)
    result = env.dsv4.compile_program_task((0, "dsv4p_index_topk_decode_m8", None, "dsv4p_index_topk_decode_m8", 8, None, False))
    assert compiled_calls == [("pro", 8, "decode", "paged_tiled")]
    assert result["geometry"]["route"] == "paged_tiled"

    # 3. Contrast on old pin 9572d1a8: 6-row DSV4 Pro and 8-row DSV4 Flash still fail closed before compiling.
    if pin_name == "9572d1a8":
        compiled_calls.clear()
        for geom, rows, family in ((PRO_G, 6, "dsv4p"), (FLASH_G, 8, "dsv4f")):
            entries = [
                (family, suffix, op, params, thunk)
                for suffix, op, params, thunk in env.dsv4.programs(geom, rows, 4096, 1 << 20)
                if suffix == f"index_topk_decode_m{rows}"
            ]
            assert len(entries) == 1
            monkeypatch.setitem(env.dsv4._WORKER_STATE, "work", entries)
            with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
                env.dsv4.compile_program_task(
                    (0, f"{family}_index_topk_decode_m{rows}", None, f"{family}_index_topk_decode_m{rows}", rows, None, False)
                )
            assert compiled_calls == []

    # 4. Falsy B12X_DSA_TOPK_DETERMINISTIC=0 still fails closed in parent and worker preflight before compiling.
    compiled_calls.clear()
    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    monkeypatch.setitem(env.dsv4._WORKER_STATE, "work", pro_m8_entries)
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        env.dsv4.compile_program_task((0, "dsv4p_index_topk_decode_m8", None, "dsv4p_index_topk_decode_m8", 8, None, False))
    assert compiled_calls == []
    env_fail_out = tmp_path / f"env_fail_{pin_name}"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_b12x_dsv4_aot.py",
            "--output-dir",
            str(env_fail_out),
            "--geometry",
            "pro",
            "--decode-rows",
            "8",
            "--only",
            "index_topk_decode_m8",
        ],
    )
    with pytest.raises(ValueError, match=r"#564.*paged_fused.*tie order"):
        env.dsv4.main()
    assert compiled_calls == []


def test_all_table_exporters_call_dsa_topk_guard_before_export_to_c():
    for rel in (
        "python/tools/aot/export_b12x_dsv4_aot.py",
        "python/tools/aot/export_b12x_hy4_aot.py",
        "python/tools/aot/export_b12x_ernie55_aot.py",
    ):
        source = (ROOT / rel).read_text()
        assert source.index("validate_dsa_topk_program(") < source.index("program.export_to_c("), rel


def test_placement_sources_registers_dsa_topk_guard():
    sources = json.loads((ROOT / "scripts/build/placement-sources.json").read_text())
    for kind in ("all", "v4"):
        assert "python/tools/lib/_dsa_topk_guard.py" in sources["compiled"][kind]
