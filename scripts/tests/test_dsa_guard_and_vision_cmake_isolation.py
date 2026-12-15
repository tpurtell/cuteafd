"""Regression tests for #867:
1. Lazy isolation of ``python/tools/lib/_dsa_topk_guard.py`` from non-DSA exports
   at module import, invocation cache, ProgramCache (AST/execution scope), and
   ``scripts/build/kernel-input-rules.json`` / ``kernel-records.py`` Stage-0 layers,
   while preserving strict fail-closed soundness for every DSA export path.
2. Consolidation of duplicate generic vision-tower invocations in
   ``native/cmake/shared/vision_attention.cmake`` (4 single invocations instead of 8)
   preserving exact targets, dependencies, borrowing, objects, and registry headers.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _minimal_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LANG": "C.UTF-8",
    }
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# 1. Static / import-time isolation & prefilter parity with _dsa_topk_guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_path",
    [
        "python/tools/aot/export_b12x_dsv4_aot.py",
        "python/tools/aot/export_b12x_hy4_aot.py",
        "python/tools/aot/export_b12x_ernie55_aot.py",
    ],
)
def test_exporters_do_not_eagerly_import_dsa_topk_guard(module_path: str):
    """Importing any table exporter must not eagerly import _dsa_topk_guard."""
    code = (
        "import importlib.util, sys, types\n"
        f"sys.path[:0] = [{str(ROOT / 'python/tools/aot')!r}, {str(ROOT / 'python/tools/lib')!r}]\n"
        "pinned = types.ModuleType('_pinned_sparkinfer')\n"
        "pinned.REVISION = 'test-rev'\n"
        "pinned.LOCK_DATA = {'revision': 'test-rev', 'source_tree_sha256': '0'*64}\n"
        "sys.modules['_pinned_sparkinfer'] = pinned\n"
        f"spec = importlib.util.spec_from_file_location('exp_mod', {str(ROOT / module_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert '_dsa_topk_guard' not in sys.modules, f'eagerly imported: {sys.modules[\"_dsa_topk_guard\"]}'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_minimal_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_flag_constant_and_prefilter_match_dsa_topk_guard():
    """Prefilters and CLI flag constants in all three exporters match _dsa_topk_guard verbatim."""
    cases = [
        # Non-DSA cases
        ("qwen4_index_topk_m64", "index_topk", "qwen4", {"max_context": 262144}, None),
        ("qwen4moe_index_topk_m64", "index_topk", "qwen4moe", {"max_rows": 64}, None),
        ("dsv4f_mhc_pre", "mhc_pre", "dsv4f", {"max_rows": 64}, {"width": 4096}),
        ("step5_attention_m64", "attention", "step5", {"max_rows": 64}, {"heads": 64}),
        ("muse_ffn_m64", "ffn", "muse", {"max_rows": 64}, None),
        ("hy4f_indexer_topk_expand", "indexer_topk_expand", "hy4f", {"max_rows": 4096}, None),
        ("ernie55f_hca_m64", "hca", "ernie55f", {"max_rows": 64}, {"heads": 64}),
        ("qwen4_index_topk_decode_m64", "index_topk", "qwen4", {"mode": "decode"}, None),
        # Rogue paged_fused geometry must ALWAYS trigger even on non-DSA families/ops!
        ("qwen4_index_topk_m64", "index_topk", "qwen4", None, {"route": "paged_fused"}),
        ("ernie55f_hca_m64", "hca", "ernie55f", None, {"route": "paged_fused"}),
        ("hy4f_indexer_topk_expand", "indexer_topk_expand", "hy4f", None, {"route": " paged_fused "}),
        # DSA cases
        ("dsv4f_index_topk_decode_m64", "index_topk", "dsv4f", {"mode": "decode", "max_pages": 1024}, None),
        ("dsv4p_index_topk_prefill_m4096", "index_topk", "dsv4p", {"mode": "prefill", "max_pages": 1024}, None),
        ("glm_scored_index_topk_decode_m64", "scored_index_topk", "glm", {"mode": "decode", "max_pages": 1024}, None),
        ("glmf_index_topk_decode_m128", "index_topk", "glmf", {"max_pages": 256}, None),
        ("ml4_index_topk_decode_m64_live", "index_topk", "ml4", {"mode": "decode"}, None),
        ("kimik31_scored_index_topk_prefill_m4096", "scored_index_topk", "kimik31", {"mode": "prefill"}, None),
        ("hy4_index_topk_decode", "index_topk_decode", "hy4", {"max_rows": 64}, None),
        ("hy42_scored_index_topk_decode", "scored_index_topk_decode", "hy42", {"max_rows": 64}, None),
        ("custom_index_topk_decode", "other", "other", None, None),
        ("custom_scored_index_topk", "other", "other", None, None),
        ("generic_topk", "index_topk", "custom", None, {"route": "paged_tiled"}),
        ("generic_topk", "index_topk", "custom", None, {"topk": 2048}),
    ]
    code = (
        "import importlib.util, json, sys, types\n"
        f"sys.path[:0] = [{str(ROOT / 'python/tools/aot')!r}, {str(ROOT / 'python/tools/lib')!r}]\n"
        "pinned = types.ModuleType('_pinned_sparkinfer')\n"
        "pinned.REVISION = 'test-rev'\n"
        "pinned.LOCK_DATA = {'revision': 'test-rev', 'source_tree_sha256': '0'*64}\n"
        "sys.modules['_pinned_sparkinfer'] = pinned\n"
        "def load(name, path):\n"
        "    spec = importlib.util.spec_from_file_location(name, path)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    return mod\n"
        f"guard = load('dsa_guard_ref', {str(ROOT / 'python/tools/lib/_dsa_topk_guard.py')!r})\n"
        f"dsv4 = load('dsv4_pf', {str(ROOT / 'python/tools/aot/export_b12x_dsv4_aot.py')!r})\n"
        f"hy4 = load('hy4_pf', {str(ROOT / 'python/tools/aot/export_b12x_hy4_aot.py')!r})\n"
        f"ernie = load('ernie_pf', {str(ROOT / 'python/tools/aot/export_b12x_ernie55_aot.py')!r})\n"
        "assert dsv4.ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG == guard.ALLOW_NONDETERMINISTIC_FLAG\n"
        "assert hy4.ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG == guard.ALLOW_NONDETERMINISTIC_FLAG\n"
        f"cases = json.loads({json.dumps(cases)!r})\n"
        "for stem, op, family, params, geometry in cases:\n"
        "    expected = guard.is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params, geometry=geometry)\n"
        "    for name, mod in (('dsv4', dsv4), ('hy4', hy4), ('ernie', ernie)):\n"
        "        actual = mod._is_dsa_topk_candidate(stem, op=op, family=family, params=params, geometry=geometry)\n"
        "        assert actual == expected, (name, stem, op, family, params, geometry, actual, expected)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=30, env=_minimal_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr


# ---------------------------------------------------------------------------
# 2. Real export-cache (invocation + ProgramCache) isolation & soundness
# ---------------------------------------------------------------------------


def _build_fake_export_repo(tmp_path: Path) -> Path:
    """Build an isolated source tree with real _export_cache, export-cache.py,
    _dsa_topk_guard, and real exporter drivers + minimal pure-Python b12x/torch stubs."""
    src = tmp_path / "repo"
    (src / "python/tools/lib/export_cache_site").mkdir(parents=True)
    (src / "python/tools/aot/live_programs").mkdir(parents=True)
    (src / "scripts/build").mkdir(parents=True)
    (src / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (src / "third_party/sparkinfer/b12x/attention/_shared").mkdir(parents=True)
    (src / "third_party/sparkinfer/b12x/integration/cuteafd").mkdir(parents=True)

    # Copy REAL cache, guard, and exporter files under test.
    for rel in (
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
        "python/tools/lib/_export_jobs.py",
        "python/tools/lib/allocatable_memory.py",
        "python/tools/lib/_dsa_topk_guard.py",
        "scripts/build/export-cache.py",
        "python/tools/aot/export_b12x_dsv4_aot.py",
        "python/tools/aot/export_b12x_hy4_aot.py",
        "python/tools/aot/export_b12x_ernie55_aot.py",
        "python/tools/aot/export_b12x_p3d_k3.py",
    ):
        shutil.copy2(ROOT / rel, src / rel)
    for lp in (ROOT / "python/tools/aot/live_programs").glob("*.py"):
        shutil.copy2(lp, src / "python/tools/aot/live_programs" / lp.name)

    # Minimal _pinned_sparkinfer stub that puts fake sparkinfer (with stub b12x + torch) on sys.path.
    (src / "python/tools/lib/_pinned_sparkinfer.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "SOURCE = Path(__file__).resolve().parents[3] / 'third_party/sparkinfer'\n"
        "if str(SOURCE) not in sys.path:\n"
        "    sys.path.insert(0, str(SOURCE))\n"
        "REVISION = 'test-pin'\n"
        "LOCK_DATA = {'revision': 'test-pin', 'source_tree_sha256': '0'*64}\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "test-pin", "source_tree_sha256": "0" * 64}) + "\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/pyproject.toml").write_text("[project]\nname = 'b12x'\n", encoding="utf-8")

    # Minimal pure-Python stub torch inside third_party/sparkinfer (classified as src, never temp!).
    (src / "third_party/sparkinfer/torch.py").write_text(
        "bfloat16 = 'bfloat16'\n"
        "float16 = 'float16'\n"
        "float32 = 'float32'\n"
        "int32 = 'int32'\n"
        "uint8 = 'uint8'\n"
        "class _Props:\n"
        "    major = 12\n"
        "    minor = 0\n"
        "    multi_processor_count = 188\n"
        "class cuda:\n"
        "    @staticmethod\n"
        "    def get_device_properties(idx=0):\n"
        "        return _Props()\n"
        "    @staticmethod\n"
        "    def is_initialized():\n"
        "        return False\n",
        encoding="utf-8",
    )

    # Minimal fake b12x package inside third_party/sparkinfer.
    (src / "third_party/sparkinfer/b12x/__init__.py").write_text("", encoding="utf-8")
    (src / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("", encoding="utf-8")
    (src / "third_party/sparkinfer/b12x/_lib/aot_target.py").write_text(
        "def describe_target(cap, **kwargs):\n    return cap\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/attention/__init__.py").write_text("", encoding="utf-8")
    (src / "third_party/sparkinfer/b12x/attention/_shared/__init__.py").write_text("", encoding="utf-8")
    (src / "third_party/sparkinfer/b12x/attention/_shared/gqa_int_cache.py").write_text(
        "GQA_INT_FORMATS = ('i8', 'i8:i4', 'i4')\n"
        "SWA_INT_FORMATS = ('i8',)\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/__init__.py").write_text("", encoding="utf-8")
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/__init__.py").write_text(
        "import contextlib\n"
        "from dataclasses import dataclass\n"
        "from pathlib import Path\n"
        "@dataclass(frozen=True)\n"
        "class _Geom:\n"
        "    name: str = 'stub'\n"
        "    heads: int = 64\n"
        "    o_groups: int = 16\n"
        "    moe_inter: int = 2048\n"
        "    dense_inter: int = 2048\n"
        "    hidden: int = 4096\n"
        "    index_topk: int = 2048\n"
        "    index_heads: int = 64\n"
        "    index_head_dim: int = 128\n"
        "    kda_heads: int = 32\n"
        "    kda_width: int = 2048\n"
        "    index_kpool: int = 4\n"
        "    kv_lora_rank: int = 512\n"
        "    qk_rope_dim: int = 64\n"
        "    full_kv_heads: int = 8\n"
        "    swa_kv_heads: int = 8\n"
        "    routed_experts: int = 64\n"
        "    top_k: int = 8\n"
        "    swiglu_limit: float = 7.0\n"
        "    index_norm_eps: float = 1e-6\n"
        "    record_bytes: int = 656\n"
        "    page_rows: int = 64\n"
        "    kv_page_bytes: int = 41984\n"
        "    def kv_record_bytes(self, fmt):\n"
        "        return 128\n"
        "FLASH = _Geom(name='dsv4f')\n"
        "PRO = _Geom(name='dsv4p')\n"
        "GLM53 = _Geom(name='glm53', index_heads=32)\n"
        "GLM53_FLASH = _Geom(name='glmf')\n"
        "MIMO_V2_FLASH = _Geom(name='mimo')\n"
        "MIMO_V26_FLASH = _Geom(name='mimof')\n"
        "MIMO_V26_PRO = _Geom(name='mimop')\n"
        "QWEN35_9B = _Geom(name='qwen35_9b')\n"
        "QWEN38_27B = _Geom(name='qwen38_27b')\n"
        "QWEN38_FLASH_NEXT = _Geom(name='qwen4')\n"
        "class FakeProgram:\n"
        "    def __init__(self, name, geometry=None):\n"
        "        self.name = name\n"
        "        self.geometry = dict(geometry or {'route': 'paged_tiled'})\n"
        "        self.abi = {\n"
        "            'pointers': [('x', 'bfloat16', '[rows]', 'in')],\n"
        "            'scalars': [('rows', 'int32')],\n"
        "        }\n"
        "    def scratch_bytes(self, capacity):\n"
        "        return {'workspace': int(capacity) * 4}\n"
        "    def export_to_c(self, out_dir, label, symbol):\n"
        "        out = Path(out_dir)\n"
        "        (out / f'{label}.o').write_bytes(f'OBJ:{label}:{self.name}'.encode())\n"
        "        (out / f'{label}.h').write_text(\n"
        "            f'void _mlir_{symbol}_cuda_init(void**);\\n'\n"
        "            f'void _mlir_{symbol}_cuda_load_to_device(void**);\\n'\n"
        "            f'void _mlir_{symbol}_entry(void** args, int32_t n);\\n'\n"
        "        )\n"
        "def exportable_compilation():\n"
        "    return contextlib.nullcontext()\n"
        "def validate_exported_header(program, header_path, symbol):\n"
        "    return {'symbol': f'_mlir_{symbol}_entry', 'argument_count': 3}\n",
        encoding="utf-8",
    )

    # Submodules needed by qwen35 (non-DSA), dsv4 flash (DSA + non-DSA), hy4 / hy4f.
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/qwen_dense.py").write_text(
        "from . import FakeProgram\n"
        "def _mk(name):\n"
        "    def fn(*args, **kwargs):\n"
        "        return FakeProgram(name, {'kind': 'qwen_dense'})\n"
        "    return fn\n"
        "def compile_qwen_dense_post_aot(g, *, max_rows=4096, kv_format='bf16'):\n"
        "    return FakeProgram('qwen_dense_post', {'kind': 'qwen_dense'})\n"
        "def compile_qwen_dense_full_gqa_aot(g, *, max_rows=64, max_splits=1, split_chunk=512, kv_format='bf16'):\n"
        "    return FakeProgram('qwen_dense_gqa', {'kind': 'qwen_dense'})\n"
        "for _n in ('compile_qwen_dense_norm_aot', 'compile_qwen_dense_add_aot',\n"
        "           'compile_qwen_dense_gdn_commit_aot', 'compile_qwen_dense_projection_aot',\n"
        "           'compile_qwen_dense_gdn_aot', 'compile_qwen_dense_attn_o_aot',\n"
        "           'compile_qwen_dense_ffn_aot'):\n"
        "    globals()[_n] = _mk(_n)\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/dsv4_mhc.py").write_text(
        "from . import FakeProgram\n"
        "def mhc_post_pre_route(rows): return 'decode'\n"
        "def compile_dsv4_mhc_pre_aot(g, **kw): return FakeProgram('mhc_pre', {'kind': 'mhc'})\n"
        "def compile_dsv4_mhc_post_aot(g, **kw): return FakeProgram('mhc_post', {'kind': 'mhc'})\n"
        "def compile_dsv4_mhc_post_pre_aot(g, **kw): return FakeProgram('mhc_post_pre', {'kind': 'mhc'})\n"
        "def compile_dsv4_mhc_head_aot(g, **kw): return FakeProgram('mhc_head', {'kind': 'mhc'})\n",
        encoding="utf-8",
    )
    for mod_name, fns in (
        ("weights", ("compile_dsv4_block_fp8_scale_prep_aot", "compile_dsv4_i64_to_i32_aot")),
        ("dsv4_producer", ("compile_dsv4_producer_aot", "compile_dsv4_index_producer_aot")),
        ("dsv4_compressor", ("compile_dsv4_compressor_decode_aot", "compile_dsv4_compressor_continuation_aot", "compile_dsv4_compressor_prefill_aot")),
        ("dsv4_sparse_mla", ("compile_dsv4_sparse_mla_aot",)),
        ("dsv4_wo", ("compile_dsv4_wo_projection_aot",)),
        ("dsv4_ffn", ("compile_dsv4_shared_ffn_aot", "compile_dsv4_router_scores_aot", "compile_dsv4_expert_input_quant_aot")),
        ("pointwise", ("compile_bf16_projection_aot", "compile_affine_norm_aot", "compile_route_weights_aot", "compile_post_silu_split_aot", "compile_gated_residual_bf16_aot")),
        ("context_split", ("compile_scored_index_topk_aot", "compile_dsa_candidate_merge_aot", "compile_lse_combine2_aot", "compile_paged_staging_gather_aot", "compile_sparse_mla_partial_aot")),
        ("glm_indexer", ("compile_glm_index_topk_aot",)),
    ):
        lines = ["from . import FakeProgram"]
        for fn in fns:
            if "index_topk" in fn:
                lines.append(f"def {fn}(*a, **kw): return FakeProgram({fn!r}, {{'route': 'paged_tiled'}})")
            else:
                lines.append(f"def {fn}(*a, **kw): return FakeProgram({fn!r}, {{'kind': {fn!r}}})")
        if mod_name == "context_split":
            lines.append("def sparse_mla_partial_split_plan(*a, **kw): return 4")
        (src / f"third_party/sparkinfer/b12x/integration/cuteafd/{mod_name}.py").write_text(
            "\n".join(lines) + "\n", encoding="utf-8",
        )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/dsv4_indexer.py").write_text(
        "from . import FakeProgram\n"
        "def _resolve_topk_route(mode, scored_logical=False):\n"
        "    return 'paged_tiled'\n"
        "def index_topk_route(g, *, max_rows, max_pages, mode='decode'):\n"
        "    return 'paged_tiled'\n"
        "def compile_dsv4_index_topk_aot(g, **kw):\n"
        "    return FakeProgram('dsv4_index_topk', {'route': 'paged_tiled'})\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/hy4_mla.py").write_text(
        "from . import FakeProgram\n"
        "class Hy4MlaGeometry:\n"
        "    def __init__(self, **kw):\n"
        "        self.heads = kw.get('heads', 32)\n"
        "        self.record_bytes = 656\n"
        "        self.__dict__.update(kw)\n"
        "def _use_fast_mla(g): return True\n"
        "class _Hy4SinkGateUvCoalescedMma:\n"
        "    def __init__(self, **kw): pass\n"
        "def compile_hy4_mla_attention_aot(g, **kw): return FakeProgram('hy4_mla_attn', {'kind': 'hy4_mla'})\n"
        "def compile_hy4_mla_rank_norm_pack_aot(g, **kw): return FakeProgram('hy4_mla_pack', {'kind': 'hy4_mla'})\n"
        "def compile_hy4_mla_q_absorb_aot(g, **kw): return FakeProgram('hy4_mla_q', {'kind': 'hy4_mla'})\n"
        "def compile_hy4_mla_sink_gate_uv_aot(g, **kw): return FakeProgram('hy4_mla_uv', {'kind': 'hy4_mla'})\n"
        "def compile_hy4_mla_dsa_partial_aot(g, **kw): return FakeProgram('hy4_mla_part', {'kind': 'hy4_mla'})\n"
        "def compile_hy4_mla_gate_uv_aot(g, **kw): return FakeProgram('hy4_mla_guv', {'kind': 'hy4_mla'})\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/hy4_indexer.py").write_text(
        "from . import FakeProgram\n"
        "HY4_FLASH_INDEXER = {'kind': 'hy4f_idx'}\n"
        "HY4_INDEXER = {'kind': 'hy4_idx'}\n"
        "def compile_hy4_index_post_aot(g, **kw): return FakeProgram('hy4_idx_post', {'kind': 'hy4_idx'})\n"
        "def compile_hy4_indexer_query_rope_aot(g, **kw): return FakeProgram('hy4f_qrope', {'kind': 'hy4f_idx'})\n"
        "def compile_hy4_indexer_pool_group_aot(g, **kw): return FakeProgram('hy4f_pool', {'kind': 'hy4f_idx'})\n"
        "def compile_hy4_indexer_score_groups_aot(g, **kw): return FakeProgram('hy4f_score', {'kind': 'hy4f_idx'})\n"
        "def compile_hy4_indexer_topk_expand_aot(g, **kw): return FakeProgram('hy4f_topk', {'kind': 'hy4f_idx'})\n"
        "def compile_hy4_indexer_scored_topk_aot(g, **kw): return FakeProgram('hy4f_stopk', {'kind': 'hy4f_idx'})\n"
        "def compile_hy4_indexer_merge_expand_owned_aot(g, **kw): return FakeProgram('hy4f_merge', {'kind': 'hy4f_idx'})\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/hy4_ihc.py").write_text(
        "from . import FakeProgram\n"
        "HY4_FLASH_IHC = {'kind': 'hy4f_ihc'}\n"
        "HY4_IHC = {'kind': 'hy4_ihc'}\n"
        "def compile_hy4_ihc_pre_aot(g, **kw): return FakeProgram('ihc_pre', {'kind': 'ihc'})\n"
        "def compile_hy4_ihc_post_aot(g, **kw): return FakeProgram('ihc_post', {'kind': 'ihc'})\n"
        "def compile_hy4_ihc_post_pre_aot(g, **kw): return FakeProgram('ihc_post_pre', {'kind': 'ihc'})\n"
        "def compile_hy4_hc_head_aot(g, **kw): return FakeProgram('hc_head', {'kind': 'ihc'})\n",
        encoding="utf-8",
    )
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/hy4_engram.py").write_text(
        "from . import FakeProgram\n"
        "HY4_FLASH_ENGRAM = {'kind': 'hy4f_eng'}\n"
        "def compile_hy4_engram_head_norm_aot(g, **kw): return FakeProgram('eng_norm', {'kind': 'eng'})\n"
        "def compile_hy4_engram_gate_add_aot(g, **kw): return FakeProgram('eng_add', {'kind': 'eng'})\n",
        encoding="utf-8",
    )
    return src


def _run_cached_export(
    src: Path,
    store: Path,
    build_dir: Path,
    out_dir: Path,
    exporter_rel: str,
    exporter_args: list[str],
    *,
    stats_path: Path,
    trace_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _minimal_env({
        "CUTEAFD_EXPORT_CACHE": str(store),
        "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "a" * 64,
        "CUTEAFD_EXPORT_CACHE_STATS": str(stats_path),
        "CUTEAFD_EXPORT_JOBS": "1",
        "CUTEAFD_EXPORT_HOST_WORKERS": "1",
    })
    if trace_path is not None:
        env["CUTEAFD_EXPORT_CACHE_TRACE"] = str(trace_path)
    if extra_env:
        env.update(extra_env)
    cmd = [
        sys.executable,
        str(src / "scripts/build/export-cache.py"),
        "run",
        "--build-dir",
        str(build_dir),
        "--",
        sys.executable,
        str(src / exporter_rel),
        "--output-dir",
        str(out_dir),
        *exporter_args,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)


def _read_stats(stats_path: Path) -> list[dict]:
    if not stats_path.exists():
        return []
    return [json.loads(line) for line in stats_path.read_text().splitlines() if line.strip()]


def _all_recorded_checks(store: Path) -> list[dict]:
    """Return every recorded candidate check dict across all identities in store."""
    results = []
    for cand in sorted((store / "identities").rglob("*.json")):
        results.append(json.loads(cand.read_text())["checks"])
    return results


def test_real_export_cache_non_dsa_hits_and_dsa_misses_across_guard_edits(tmp_path: Path):
    """End-to-end real export-cache.py + _export_cache.py test:
    1. Non-DSA export_b12x_dsv4_aot.py (--geometry qwen35 --only norm) does NOT import
       _dsa_topk_guard, records zero _dsa_topk_guard checks, and gets an invocation-cache HIT
       after editing python/tools/lib/_dsa_topk_guard.py.
    2. Mixed DSA + non-DSA export_b12x_dsv4_aot.py (--geometry flash --only mhc_pre,index_topk_decode_m64)
       records _dsa_topk_guard ONLY on the DSA program (NOT on mhc_pre): after editing
       _dsa_topk_guard.py, the invocation soundly MISSES, mhc_pre gets a ProgramCache HIT,
       and index_topk_decode_m64 gets a ProgramCache MISS!
    """
    src = _build_fake_export_repo(tmp_path)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    guard_file = src / "python/tools/lib/_dsa_topk_guard.py"

    # --- Part A: Pure non-DSA invocation (--geometry qwen35 --only norm) ---
    store_non_dsa = tmp_path / "store_non_dsa"
    stats_a = tmp_path / "stats_a.jsonl"
    trace_a = tmp_path / "trace_a.jsonl"
    out_a = build_dir / "out_qwen35"

    res1 = _run_cached_export(
        src, store_non_dsa, build_dir, out_a,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "qwen35", "--only", "norm"],
        stats_path=stats_a, trace_path=trace_a,
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    events1 = _read_stats(stats_a)
    assert any(e.get("event") == "miss" and e.get("layer") == "invocation" for e in events1), events1

    # Neither invocation nor program checks may mention _dsa_topk_guard.py!
    for checks in _all_recorded_checks(store_non_dsa):
        guard_keys = [k for k in checks if "_dsa_topk_guard" in k]
        assert guard_keys == [], f"non-DSA export leaked _dsa_topk_guard checks: {guard_keys}"
    trace_entries_a = [json.loads(line) for line in trace_a.read_text().splitlines() if line.strip()]
    assert len(trace_entries_a) == 1
    assert not any("_dsa_topk_guard" in p for p in trace_entries_a[0]["keyed"])
    assert not any("_dsa_topk_guard" in p for p in trace_entries_a[0]["executed"])

    # Edit _dsa_topk_guard.py -> non-DSA invocation MUST still get an invocation-cache HIT!
    guard_file.write_text(guard_file.read_text(encoding="utf-8") + "\n# harmless guard edit 1\n", encoding="utf-8")
    shutil.rmtree(out_a)
    stats_a2 = tmp_path / "stats_a2.jsonl"
    res2 = _run_cached_export(
        src, store_non_dsa, build_dir, out_a,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "qwen35", "--only", "norm"],
        stats_path=stats_a2,
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    events2 = _read_stats(stats_a2)
    assert any(e.get("event") == "hit" and e.get("layer") == "invocation" for e in events2), events2
    assert (out_a / "qwen35_norm.o").is_file()

    # --- Part B: Mixed DSA + non-DSA invocation (--geometry flash --only mhc_pre,index_topk_decode_m64) ---
    store_mixed = tmp_path / "store_mixed"
    stats_b1 = tmp_path / "stats_b1.jsonl"
    trace_b1 = tmp_path / "trace_b1.jsonl"
    out_b = build_dir / "out_flash"

    res_b1 = _run_cached_export(
        src, store_mixed, build_dir, out_b,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre,index_topk_decode_m64"],
        stats_path=stats_b1, trace_path=trace_b1,
    )
    assert res_b1.returncode == 0, res_b1.stdout + res_b1.stderr
    trace_entries_b1 = {
        entry["label"]: entry
        for entry in (json.loads(line) for line in trace_b1.read_text().splitlines() if line.strip())
    }
    assert set(trace_entries_b1) == {"dsv4f_mhc_pre", "dsv4f_index_topk_decode_m64"}
    # ProgramCache isolation: non-DSA program inside mixed invocation MUST NOT key _dsa_topk_guard!
    assert "file|src:python/tools/lib/_dsa_topk_guard.py" not in trace_entries_b1["dsv4f_mhc_pre"]["keyed"]
    # ProgramCache soundness: DSA program MUST key _dsa_topk_guard!
    assert "file|src:python/tools/lib/_dsa_topk_guard.py" in trace_entries_b1["dsv4f_index_topk_decode_m64"]["keyed"]

    # Edit _dsa_topk_guard.py -> mixed invocation MUST MISS at invocation layer,
    # HIT mhc_pre at ProgramCache layer, and MISS index_topk_decode_m64 at ProgramCache layer!
    guard_file.write_text(guard_file.read_text(encoding="utf-8") + "\n# guard edit 2\n", encoding="utf-8")
    shutil.rmtree(out_b)
    stats_b2 = tmp_path / "stats_b2.jsonl"
    trace_b2 = tmp_path / "trace_b2.jsonl"
    res_b2 = _run_cached_export(
        src, store_mixed, build_dir, out_b,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre,index_topk_decode_m64"],
        stats_path=stats_b2, trace_path=trace_b2,
    )
    assert res_b2.returncode == 0, res_b2.stdout + res_b2.stderr
    events_b2 = _read_stats(stats_b2)
    assert any(e.get("event") == "miss" and e.get("layer") == "invocation" for e in events_b2), events_b2
    prog_events = [e for e in events_b2 if e.get("event") == "programs" and e.get("layer") == "program"]
    assert len(prog_events) == 1, events_b2
    assert prog_events[0]["hits"] == 1, prog_events[0]
    assert prog_events[0]["misses"] == 1, prog_events[0]
    # Only the DSA program re-executed (traced on miss); mhc_pre was restored without compiling!
    recompiled_labels = [
        json.loads(line)["label"] for line in trace_b2.read_text().splitlines() if line.strip()
    ]
    assert recompiled_labels == ["dsv4f_index_topk_decode_m64"]

    # Subsequent run with no guard edit hits cleanly at invocation layer.
    shutil.rmtree(out_b)
    stats_b3 = tmp_path / "stats_b3.jsonl"
    res_b3 = _run_cached_export(
        src, store_mixed, build_dir, out_b,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre,index_topk_decode_m64"],
        stats_path=stats_b3,
    )
    assert res_b3.returncode == 0, res_b3.stdout + res_b3.stderr
    assert any(e.get("event") == "hit" and e.get("layer") == "invocation" for e in _read_stats(stats_b3))


def test_real_export_cache_hy4f_non_dsa_vs_hy4_dsa_and_wide_decode_scope(tmp_path: Path):
    """Hy4-flash (non-DSA) must never pull _dsa_topk_guard into invocation OR ProgramCache
    checks (including wide_decode_programs!), while Hy4 indexer (DSA) must key it and miss on edits."""
    src = _build_fake_export_repo(tmp_path)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    guard_file = src / "python/tools/lib/_dsa_topk_guard.py"

    # 1. export_b12x_hy4_aot.py --family hy4f --group indexer (non-DSA!) -> HIT across guard edits.
    store_hy4f = tmp_path / "store_hy4f"
    out_hy4f = build_dir / "out_hy4f"
    stats_1 = tmp_path / "hy4f_1.jsonl"
    res1 = _run_cached_export(
        src, store_hy4f, build_dir, out_hy4f,
        "python/tools/aot/export_b12x_hy4_aot.py",
        ["--family", "hy4f", "--group", "indexer", "--only", "indexer_topk_expand"],
        stats_path=stats_1,
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    for checks in _all_recorded_checks(store_hy4f):
        assert not [k for k in checks if "_dsa_topk_guard" in k]

    guard_file.write_text(guard_file.read_text(encoding="utf-8") + "\n# hy4f edit\n", encoding="utf-8")
    shutil.rmtree(out_hy4f)
    stats_2 = tmp_path / "hy4f_2.jsonl"
    res2 = _run_cached_export(
        src, store_hy4f, build_dir, out_hy4f,
        "python/tools/aot/export_b12x_hy4_aot.py",
        ["--family", "hy4f", "--group", "indexer", "--only", "indexer_topk_expand"],
        stats_path=stats_2,
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert any(e.get("event") == "hit" and e.get("layer") == "invocation" for e in _read_stats(stats_2)), _read_stats(stats_2)

    # 2. export_b12x_hy4_aot.py --family hy4 --group indexer --only index_topk_decode (DSA!) -> MISS across guard edits.
    store_hy4 = tmp_path / "store_hy4"
    out_hy4 = build_dir / "out_hy4"
    stats_3 = tmp_path / "hy4_1.jsonl"
    res3 = _run_cached_export(
        src, store_hy4, build_dir, out_hy4,
        "python/tools/aot/export_b12x_hy4_aot.py",
        ["--family", "hy4", "--group", "indexer", "--only", "index_topk_decode"],
        stats_path=stats_3,
    )
    assert res3.returncode == 0, res3.stdout + res3.stderr
    assert any(
        "file|src:python/tools/lib/_dsa_topk_guard.py" in checks
        for checks in _all_recorded_checks(store_hy4)
    )

    guard_file.write_text(guard_file.read_text(encoding="utf-8") + "\n# hy4 edit\n", encoding="utf-8")
    shutil.rmtree(out_hy4)
    stats_4 = tmp_path / "hy4_2.jsonl"
    res4 = _run_cached_export(
        src, store_hy4, build_dir, out_hy4,
        "python/tools/aot/export_b12x_hy4_aot.py",
        ["--family", "hy4", "--group", "indexer", "--only", "index_topk_decode"],
        stats_path=stats_4,
    )
    assert res4.returncode == 0, res4.stdout + res4.stderr
    assert any(e.get("event") == "miss" and e.get("layer") == "invocation" for e in _read_stats(stats_4)), _read_stats(stats_4)

    # 3. Verify hy4f wide_decode_programs (mla_swa_decode_bf16_m128) under real ProgramCache AST
    #    tracking does NOT pull _dsa_topk_guard.py via _resolve_driver_defs, whereas hy4
    #    index_topk_decode_m128 DOES!
    probe = (
        "import os, sys\n"
        "from pathlib import Path\n"
        f"src = Path({str(src)!r})\n"
        "sys.path[:0] = [str(src / 'python/tools/aot'), str(src / 'python/tools/lib')]\n"
        "os.environ['CUTEAFD_EXPORT_IMAGE_ID'] = 'sha256:' + 'b'*64\n"
        f"os.environ['CUTEAFD_EXPORT_CACHE'] = {str(tmp_path / 'pc_store')!r}\n"
        "import _export_cache as ec\n"
        "rec = ec.Recorder(ec.Roots(src, src / 'build')).install()\n"
        "import export_b12x_hy4_aot as hy4\n"
        "pc = ec.ProgramCache(src / 'build')\n"
        "pc.start()\n"
        "assert pc.enabled, f'ProgramCache disabled: unknown={rec.unknown}'\n"
        "hy4f_wide = dict((stem, fn) for stem, _, _, fn in hy4.wide_decode_programs('hy4f', 1, 64, 128, 262144))\n"
        "with pc.scope(recipe=hy4f_wide['mla_swa_decode_bf16_m128']) as s_non_dsa:\n"
        "    hy4f_wide['mla_swa_decode_bf16_m128']()\n"
        "assert '_dsa_topk_guard' not in sys.modules, 'hy4f wide decode imported _dsa_topk_guard'\n"
        "assert 'file|src:python/tools/lib/_dsa_topk_guard.py' not in s_non_dsa.checks, s_non_dsa.checks\n"
        "hy4_wide = dict((stem, fn) for stem, _, _, fn in hy4.wide_decode_programs('hy4', 2, 64, 128, 262144))\n"
        "with pc.scope(recipe=hy4_wide['index_topk_decode_m128']) as s_dsa:\n"
        "    hy4_wide['index_topk_decode_m128']()\n"
        "assert '_dsa_topk_guard' in sys.modules\n"
        "assert 'file|src:python/tools/lib/_dsa_topk_guard.py' in s_dsa.checks, s_dsa.checks\n"
        "pc.close()\n"
    )
    res_probe = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, timeout=30, env=_minimal_env(), cwd=str(src),
    )
    assert res_probe.returncode == 0, res_probe.stdout + res_probe.stderr


def test_ernie55_and_live_programs_do_not_import_guard_on_non_dsa_and_fail_closed_on_paged_fused(tmp_path: Path):
    """ERNIE 5.5 and head-split live_programs skip _dsa_topk_guard on non-DSA paths,
    while ERNIE 5.5 still fails closed if any program returns route='paged_fused'."""
    src = _build_fake_export_repo(tmp_path)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"src = Path({str(src)!r})\n"
        "sys.path[:0] = [str(src / 'python/tools/aot'), str(src / 'python/tools/lib')]\n"
        "import export_b12x_ernie55_aot as ernie\n"
        "ernie._validate_dsa_topk_program_if_needed('ernie55f_hca_m64', {'heads': 64}, op='hca', family='ernie55f')\n"
        "assert '_dsa_topk_guard' not in sys.modules\n"
        "try:\n"
        "    ernie._validate_dsa_topk_program_if_needed('ernie55f_rogue', {'route': 'paged_fused'}, op='hca', family='ernie55f')\n"
        "except ValueError as err:\n"
        "    assert 'paged_fused' in str(err)\n"
        "else:\n"
        "    raise AssertionError('expected ValueError for paged_fused')\n"
        "assert '_dsa_topk_guard' in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=30, env=_minimal_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr

    # Head-split live_programs (glm2 / glmf2 / ml4 / kimik3) must NOT import _dsa_topk_guard when constructing worklists!
    for name in ("glm_attention", "glm_ffn", "glm_sparse_mla", "glmf", "mistral_large4", "native_dense", "kimi_dsa", "kimi_mla"):
        (src / f"third_party/sparkinfer/b12x/integration/cuteafd/{name}.py").write_text(
            "from . import FakeProgram\n"
            "class KimiDsaGeometry:\n"
            "    sparse_mla_row_chunk_size = 64\n"
            "class KimiMlaGeometry:\n"
            "    def __init__(self, **kw): pass\n"
            "def __getattr__(attr):\n"
            "    if attr in ('rope_attention', 'nope_attention', 'mhc_geometry'):\n"
            "        return lambda g: g\n"
            "    return lambda *a, **kw: FakeProgram(attr)\n",
            encoding="utf-8",
        )
    lp_code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"src = Path({str(src)!r})\n"
        "sys.path[:0] = [str(src / 'python/tools/aot'), str(src / 'python/tools/lib')]\n"
        "import _pinned_sparkinfer\n"
        "from b12x.integration.cuteafd import GLM53, GLM53_FLASH\n"
        "from live_programs import glm as lp_glm, glmf as lp_glmf, kimik3 as lp_kimik3, ml4 as lp_ml4\n"
        "lp_glm.glm_live_decode_programs(GLM53, 64, 131072, page_rows=64)\n"
        "lp_glm.glm_context_split_live_programs(GLM53, 64, 131072, page_rows=64)\n"
        "lp_glm.glm_wide_live_decode_programs(GLM53, 64, 128, 131072, page_rows=64)\n"
        "lp_glm.glm_context_split_wide_live_programs(GLM53, 64, 128, 131072, page_rows=64)\n"
        "lp_glmf.glmf_live_decode_programs(GLM53_FLASH, 64, 128, 131072, page_rows=64)\n"
        "lp_glmf.glmf_context_split_live_programs(GLM53_FLASH, 64, 131072, page_rows=64)\n"
        "lp_ml4.ml4_live_decode_programs(GLM53, 64, 131072, page_rows=64)\n"
        "lp_ml4.ml4_context_split_live_programs(GLM53, 64, 131072, page_rows=64)\n"
        "k31 = lp_kimik3.kimik31_live_decode_programs(GLM53_FLASH, 64, 131072, page_rows=64)\n"
        "# Executing a non-DSA kimik31 live thunk must NOT import _dsa_topk_guard.\n"
        "dict((s, fn) for s, _, _, fn in k31)['lse_combine2_live']()\n"
        "assert '_dsa_topk_guard' not in sys.modules, 'live_programs eagerly imported _dsa_topk_guard'\n"
    )
    res_lp = subprocess.run(
        [sys.executable, "-c", lp_code],
        capture_output=True, text=True, timeout=30, env=_minimal_env(),
    )
    assert res_lp.returncode == 0, res_lp.stdout + res_lp.stderr


# ---------------------------------------------------------------------------
# 3. kernel-input-rules.json & kernel-records.py Stage-0 scoping
# ---------------------------------------------------------------------------


@pytest.fixture
def stage0_repo(tmp_path: Path, monkeypatch):
    records = _load_module("kr_iso_867", "scripts/build/kernel-records.py")
    compiler = types.SimpleNamespace(
        _runtime_toolchain_key=lambda: "toolchain",
        _compile_environment_key=lambda: "environment",
    )
    monkeypatch.setitem(sys.modules, "b12x._lib", types.SimpleNamespace(compiler=compiler))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:test-image")
    ptxas = tmp_path / "ptxas"
    ptxas.write_bytes(b"ptxas")
    monkeypatch.setattr(records.shutil, "which", lambda _: str(ptxas))
    monkeypatch.setattr(records.subprocess, "check_output", lambda *a, **kw: "ptxas test")

    (tmp_path / "scripts/build").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/build/kernel-input-rules.json", tmp_path / "scripts/build/kernel-input-rules.json")
    (tmp_path / "python/tools/lib").mkdir(parents=True)
    guard = tmp_path / "python/tools/lib/_dsa_topk_guard.py"
    guard.write_text("GUARD_V = 1\n", encoding="utf-8")
    (tmp_path / "python/tools/lib/_pinned_sparkinfer.py").write_text("PIN = 1\n", encoding="utf-8")
    (tmp_path / "python/tools/aot").mkdir(parents=True)
    for exp in (
        "export_b12x_dsv4_aot.py",
        "export_b12x_hy4_aot.py",
        "export_b12x_ernie55_aot.py",
        "package_exl3_aot.py",
        "package_fp8_moe_aot.py",
        "export_b12x_v41_fp8_aot.py",
        "export_b12x_v41_experts_aot.py",
        "export_b12x_slices_aot.py",
        "export_b12x_vision_aot.py",
    ):
        (tmp_path / "python/tools/aot" / exp).write_text(f"# {exp}\n", encoding="utf-8")
    return records, tmp_path, guard


def test_kernel_input_rules_scopes_dsa_topk_guard_strictly_to_dsa_jobs(stage0_repo):
    records, repo, guard = stage0_repo
    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text())
    assert "python/tools/lib/_dsa_topk_guard.py" not in rules["global"]

    non_dsa_payloads = [
        {"exporter": "package_exl3_aot.py", "args": ["--geometry", "glmf", "--bits", "3,4"], "sms": 188},
        {"exporter": "package_fp8_moe_aot.py", "args": ["--geometry", "glm"], "sms": 188},
        {"exporter": "export_b12x_v41_fp8_aot.py", "args": ["--rows", "64"], "sms": 188},
        {"exporter": "export_b12x_v41_experts_aot.py", "args": ["--role", "coordinator"], "sms": 188},
        {"exporter": "export_b12x_slices_aot.py", "args": ["--role", "rtx_backbone"], "sms": 188},
        {"exporter": "export_b12x_vision_aot.py", "args": ["--group", "tower", "--tower", "kimi"], "sms": 188},
        {"exporter": "export_b12x_ernie55_aot.py", "args": [], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "qwen4"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "step5,muse,inkling2"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "ernie55f,dense_trellis_k6"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "ergo_attention,ling3,lfm3"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "hy4f,hy4f2,mimo,minimax,qwen4moe"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "flash2,pro2,glm2,glmf2"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4f", "--group", "indexer"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4", "--group", "attention"], "sms": 188},
    ]
    dsa_payloads = [
        {"exporter": "export_b12x_dsv4_aot.py", "args": [], "sms": 188},  # default --geometry=flash
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "flash"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry=pro"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "qwen4,glm"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "glmf"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "ml4"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "kimik31"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "hy4"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "hy42"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "all"], "sms": 188},
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "qwen4", "--allow-nondeterministic-dsa-topk"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4", "--group", "indexer"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family=hy4", "--group=indexer"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4f", "--allow-nondeterministic-dsa-topk"], "sms": 188},
    ]

    non_dsa_priors = []
    for payload in non_dsa_payloads:
        inputs = records.stage0_inputs(repo, payload, (12, 0))
        assert "python/tools/lib/_dsa_topk_guard.py" not in inputs["global_sources"], payload
        exp_rel = f"python/tools/aot/{payload['exporter']}"
        non_dsa_priors.append((payload, {
            "stage0_inputs": inputs,
            "source_reads_sha256": {exp_rel: records.digest((repo / exp_rel).read_bytes())},
        }))

    dsa_priors = []
    for payload in dsa_payloads:
        inputs = records.stage0_inputs(repo, payload, (12, 0))
        assert "python/tools/lib/_dsa_topk_guard.py" in inputs["global_sources"], payload
        exp_rel = f"python/tools/aot/{payload['exporter']}"
        dsa_priors.append((payload, {
            "stage0_inputs": inputs,
            "source_reads_sha256": {exp_rel: records.digest((repo / exp_rel).read_bytes())},
        }))

    # Edit _dsa_topk_guard.py: ALL non-DSA jobs replay cleanly, ALL DSA jobs miss!
    guard.write_text("GUARD_V = 2\n", encoding="utf-8")
    for payload, prior in non_dsa_priors:
        assert records.job_candidates(repo, prior, records.stage0_inputs(repo, payload, (12, 0))) == [], payload
    for payload, prior in dsa_priors:
        assert records.job_candidates(repo, prior, records.stage0_inputs(repo, payload, (12, 0))) == ["job-global-inputs"], payload


def test_placement_jobs_dsa_classification_is_exact(stage0_repo):
    """Every job in scripts/build/placement-jobs.json gets exact DSA vs non-DSA Stage-0 guard scoping."""
    records, repo, guard = stage0_repo
    jobs = json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())
    expected_dsa = {
        ("all", "programs"),
        ("v4", "131072"),
        ("v4", "1048576"),
    }
    observed_dsa = set()
    for kind, group_jobs in jobs.items():
        for name, exporter, args in group_jobs:
            exp_path = repo / "python/tools/aot" / exporter
            if not exp_path.exists():
                exp_path.write_text(f"# {exporter}\n", encoding="utf-8")
            payload = {"exporter": exporter, "args": args, "sms": 188}
            inputs = records.stage0_inputs(repo, payload, (12, 0))
            if "python/tools/lib/_dsa_topk_guard.py" in inputs["global_sources"]:
                observed_dsa.add((kind, name))
    assert observed_dsa == expected_dsa


def test_kernel_input_rules_dsa_geometries_cover_all_dsv4_dsa_paths():
    """Guard against drift: every DSA geometry in export_b12x_dsv4_aot.py must be in kernel-input-rules.json."""
    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text())
    dsv4_rule = next(
        rule for rule in rules["scoped"]
        if "export_b12x_dsv4_aot.py" in rule.get("exporters", ())
        and "python/tools/lib/_dsa_topk_guard.py" in rule.get("patterns", ())
    )
    covered = set(dsv4_rule["geometries"])
    # Every geometry in VALID_GEOMETRIES that calls _guarded_dsa_topk_compile or hy4_programs
    required_dsa_geometries = {"flash", "pro", "glm", "glmf", "ml4", "kimik31", "hy4", "hy42"}
    assert required_dsa_geometries <= covered
    assert "all" in covered
    # Spot-check non-DSA geometries stay excluded.
    for non_dsa in ("qwen4", "qwen35", "qwen38", "step5", "muse", "inkling2", "ernie55f", "dense_trellis_k6", "ling3", "hy4f"):
        assert non_dsa not in covered


# ---------------------------------------------------------------------------
# 4. vision_attention.cmake single-invocation tower consolidation contract
# ---------------------------------------------------------------------------


def _write_fake_vision_header(path: Path, stem: str, *, attention_kind: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    symbol = "cuteafd_" + stem
    if attention_kind == "legacy":
        args = (
            f"{symbol}_Kernel_Module_t *module, "
            "void *q, void *k, void *v, void *o, void *lse, void *cu_q, void *cu_k, void *sink, "
            "float scale, int32_t l2, cudaStream_t stream"
        )
    elif attention_kind == "varlen":
        args = (
            f"{symbol}_Kernel_Module_t *module, "
            "void *q, void *k, void *v, void *o, void *lse, void *cu, "
            "float scale, int32_t l2, cudaStream_t stream"
        )
    elif attention_kind == "dynamic":
        args = (
            f"{symbol}_Kernel_Module_t *module, "
            "void *q, void *k, void *v, void *o, void *lse, void *cu, "
            "int32_t rows, float scale, int32_t l2, cudaStream_t stream"
        )
    else:
        args = (
            f"{symbol}_Kernel_Module_t *module, "
            "void *x, void *out, int32_t rows, cudaStream_t stream"
        )
    path.write_text(
        f"void _mlir_{symbol}_cuda_init(void **args);\n"
        f"void _mlir_{symbol}_cuda_load_to_device(void **args);\n"
        f"void _mlir_{symbol}_entry(void **args, int32_t num_args);\n"
        f"static inline int32_t cute_dsl_{symbol}_wrapper({args}) {{ return 0; }}\n",
        encoding="utf-8",
    )


def test_vision_attention_cmake_consolidates_generic_towers_and_preserves_registry_contract(tmp_path: Path):
    """Real CMake configure of native/cmake/shared/vision_attention.cmake + real
    vision-owner-registry.py execution:
    - Each of kimi, minimax, hy4f, hy4 runs export_b12x_vision_aot.py ONCE (4 total, not 8).
    - Zero pointwise_tower_* directories or invocations exist.
    - Borrowed programs omit cleanly and resolve to their lender directories.
    - vision_tower_programs.py is in DEPENDS of every tower command.
    - CUTEAFD_VISION_OWNER_OBJECTS has zero duplicates and exact object coverage.
    - vision-owner-registry.py succeeds and emits exact CUTEAFD_VISION_OWNER_ENTRIES.
    """
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    # Mirror minimal native/ layout so relative paths inside vision_attention.cmake resolve to the real repo!
    cmake_src = tmp_path / "cmake_project"
    cmake_src.mkdir()
    build = tmp_path / "build"
    # vision_attention.cmake references ${CMAKE_CURRENT_SOURCE_DIR}/../python/... and ../scripts/...
    # Setting CMAKE_CURRENT_SOURCE_DIR to a subdir whose parent symlinks python/ and scripts/ matches native/.
    fake_native = cmake_src / "native"
    fake_native.mkdir()
    os.symlink(ROOT / "python", cmake_src / "python")
    os.symlink(ROOT / "scripts", cmake_src / "scripts")
    os.symlink(ROOT / "native/shared", fake_native / "shared")

    (fake_native / "CMakeLists.txt").write_text(
        "\n".join([
            "cmake_minimum_required(VERSION 3.19)",
            "project(vision_cmake_test NONE)",
            "set(CUTEAFD_ENABLE_CUDA ON)",
            "set(CUTEAFD_CUDA_ARCHITECTURES 120)",
            f'set(Python3_EXECUTABLE "{sys.executable}")',
            'set(CUTEAFD_SPARKINFER_VERIFY_COMMAND "${CMAKE_COMMAND}" -E true)',
            "set(CUTEAFD_SPARKINFER_PYTHON_ENV FOO=1)",
            'set(CUTEAFD_EXPORT_LAUNCHER "")',
            'set(CUTEAFD_EXPORT_CACHE_COMMAND "")',
            f'set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS "{ROOT / "third_party/sparkinfer.lock.json"}")',
            "set(CUTEAFD_SPARKINFER_EXPORT_INPUTS)",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{ROOT / "native/cmake/shared/vision_attention.cmake"}")',
            'get_property(_objs GLOBAL PROPERTY CUTEAFD_VISION_OWNER_OBJECTS)',
            'string(JOIN "\\n" _objs_txt ${_objs})',
            'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/owner_objects_raw.txt" "${_objs_txt}\\n")',
            'string(JOIN "\\n" _native_txt ${CUTEAFD_NATIVE_SOURCES})',
            'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_sources.txt" "${_native_txt}\\n")',
            'string(JOIN "\\n" _outs_txt ${CUTEAFD_VISION_ATTENTION_OUTPUTS})',
            'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/owner_outputs.txt" "${_outs_txt}\\n")',
        ]) + "\n",
        encoding="utf-8",
    )

    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    res = subprocess.run(
        ["cmake", "-G", generator, "-S", str(fake_native), "-B", str(build)],
        capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    # 1. Inspect generated build file for tower invocations.
    if generator == "Ninja":
        build_text = (build / "build.ninja").read_text(encoding="utf-8")
    else:
        build_text = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(build.rglob("build.make"))
        )

    assert "pointwise_tower_" not in build_text, "stale split pointwise_tower_* invocation still emitted!"

    expected_omits = {
        "kimi": ["vision_projection_h4096_o4096", "vision_gelu_h4096"],
        "minimax": [],
        "hy4f": [],
        "hy4": [
            "vision_patches_raster_p16_t1",
            "vision_residual_h1536",
            "vision_gelu_h6144",
            "vision_biased_projection_h1536_o1536",
            "vision_biased_projection_h6144_o6144",
        ],
    }

    # Count distinct export commands for each tower (--group tower --tower <kind>).
    for kind, omits in expected_omits.items():
        # Match command lines invoking export_b12x_vision_aot.py for this tower.
        pattern = re.compile(
            rf"export_b12x_vision_aot\.py[^\n]*--output-dir [^\n]*tower_{kind}\b[^\n]*--group tower --tower {kind}\b[^\n]*"
        )
        matches = pattern.findall(build_text)
        assert len(matches) == 1, f"expected exactly 1 invocation for tower_{kind}, found {len(matches)}: {matches}"
        cmd_line = matches[0]
        actual_omits = re.findall(r"--omit-program\s+(\S+)", cmd_line)
        assert actual_omits == omits, (kind, actual_omits, omits)

    if generator == "Ninja":
        # Verify vision_tower_programs.py is a build dependency of every tower build edge!
        for kind in expected_omits:
            edge_match = re.search(
                rf"^build [^\n]*vision_attention/tower_{kind}/[^\n]+: CUSTOM_COMMAND ([^\n]+)$",
                build_text,
                re.MULTILINE,
            )
            assert edge_match is not None, f"missing ninja build edge for tower_{kind}"
            assert "vision_tower_programs.py" in edge_match.group(1), edge_match.group(1)

    # 2. Verify deduplicated CUTEAFD_NATIVE_SOURCES and raw tower objects have zero duplicates!
    vision_dir = build / "vision_attention"
    native_sources = [line for line in (build / "native_sources.txt").read_text().splitlines() if line.strip()]
    owner_objects = [line for line in native_sources if line.endswith(".o")]
    assert len(owner_objects) == len(set(owner_objects)), "duplicate .o files in CUTEAFD_NATIVE_SOURCES!"
    raw_objects = [line for line in (build / "owner_objects_raw.txt").read_text().splitlines() if line.strip()]
    raw_tower_objects = [obj for obj in raw_objects if "/tower_" in obj]
    assert len(raw_tower_objects) == len(set(raw_tower_objects)), "duplicate tower .o files in CUTEAFD_VISION_OWNER_OBJECTS!"
    assert not any("pointwise_tower_" in obj for obj in raw_objects)

    # 3. Verify entries.json matches exact --list-tower-programs order, head_dim, group, and borrowing dirs.
    entries = json.loads((vision_dir / "entries.json").read_text(encoding="utf-8"))
    by_group = {e["pointwise_group"]: e for e in entries if e["pointwise_group"].startswith("tower_")}
    assert set(by_group) == {"tower_kimi", "tower_minimax", "tower_hy4f", "tower_hy4"}
    expected_dims = {"kimi": 128, "minimax": 80, "hy4f": 72, "hy4": 96}
    expected_lender_dirs = {
        "vision_projection_h4096_o4096": str(vision_dir / "pointwise_muse"),
        "vision_gelu_h4096": str(vision_dir / "pointwise_muse"),
        "vision_patches_raster_p16_t1": str(vision_dir / "tower_hy4f"),
        "vision_residual_h1536": str(vision_dir / "pointwise_muse"),
        "vision_gelu_h6144": str(vision_dir / "tower_minimax"),
        "vision_biased_projection_h1536_o1536": str(vision_dir / "pointwise_muse"),
        "vision_biased_projection_h6144_o6144": str(vision_dir / "tower_minimax"),
    }

    tower_progs_mod = _load_module("vtp_check", "python/tools/aot/vision_tower_programs.py")
    for kind in ("kimi", "minimax", "hy4f", "hy4"):
        entry = by_group[f"tower_{kind}"]
        assert entry["head_dim"] == expected_dims[kind]
        assert entry["windowed"] is False
        assert entry["directory"] == str(vision_dir / f"tower_{kind}")
        expected_names = tower_progs_mod.names(kind)
        actual_specs = [
            (entry["directory"], item) if isinstance(item, str) else (item["directory"], item["name"])
            for item in entry["programs"]
        ]
        assert [name for _, name in actual_specs] == expected_names
        # First program is dynamic attention in tower_${kind}.
        assert actual_specs[0] == (str(vision_dir / f"tower_{kind}"), expected_names[0])
        for directory, stem in actual_specs[1:]:
            if stem in expected_omits[kind]:
                assert directory == expected_lender_dirs[stem], (kind, stem, directory)
                assert f"{vision_dir}/tower_{kind}/{stem}.o" not in owner_objects
            else:
                assert directory == str(vision_dir / f"tower_{kind}"), (kind, stem, directory)
                assert f"{vision_dir}/tower_{kind}/{stem}.o" in owner_objects
        assert f"{vision_dir}/tower_{kind}/{expected_names[0]}.o" in owner_objects

    # 4. Materialize stub headers for EVERY entry in entries.json and run real vision-owner-registry.py!
    for entry in entries:
        base_dir = Path(entry["directory"])
        for idx, item in enumerate(entry["programs"]):
            pdir, stem = (base_dir, item) if isinstance(item, str) else (Path(item["directory"]), item["name"])
            if idx == 0:
                if stem.startswith("vision_dynamic_attention_"):
                    kind_tag = "dynamic"
                elif entry["pointwise_group"] == "":
                    kind_tag = "legacy"
                else:
                    kind_tag = "varlen"
            else:
                kind_tag = None
            _write_fake_vision_header(pdir / f"{stem}.h", stem, attention_kind=kind_tag)

    registry_out = vision_dir / "vision_owner_entries.h"
    reg_res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build/vision-owner-registry.py"),
            "--entries",
            str(vision_dir / "entries.json"),
            "--output",
            str(registry_out),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert reg_res.returncode == 0, reg_res.stdout + reg_res.stderr
    header_text = registry_out.read_text(encoding="utf-8")
    assert "#define CUTEAFD_VISION_OWNER_ENTRIES " in header_text
    for kind in ("kimi", "minimax", "hy4f", "hy4"):
        assert f'{{{expected_dims[kind]}, false, "tower_{kind}", {{' in header_text
    # Every #include emitted in vision_owner_entries.h must exist and never point to pointwise_tower_*.
    includes = re.findall(r'^#include "([^"]+)"$', header_text, re.MULTILINE)
    assert includes
    for inc in includes:
        assert "pointwise_tower_" not in inc
        assert Path(inc).is_file(), f"missing included header: {inc}"
