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


def test_single_source_dsa_topk_matcher_shared_by_guard_and_exporters():
    """All three exporters and _dsa_topk_guard share one single-source classifier in _dsa_topk_match."""
    # Verify zero duplicate matcher definitions remain in _dsa_topk_guard or any exporter.
    for rel in (
        "python/tools/lib/_dsa_topk_guard.py",
        "python/tools/aot/export_b12x_dsv4_aot.py",
        "python/tools/aot/export_b12x_hy4_aot.py",
        "python/tools/aot/export_b12x_ernie55_aot.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "def _is_dsa_topk_candidate(" not in text, rel
        assert "def is_dsa_index_topk_program(" not in text, rel

    # Verify _dsa_topk_match.py is registered in placement-sources.json for all & v4.
    placement_sources = json.loads((ROOT / "scripts/build/placement-sources.json").read_text(encoding="utf-8"))
    for kind in ("all", "v4"):
        assert "python/tools/lib/_dsa_topk_match.py" in placement_sources["compiled"][kind], kind

    # Verify exact object identity of is_dsa_index_topk_program and ALLOW_NONDETERMINISTIC_FLAG.
    code = (
        "import importlib.util, sys, types\n"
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
        "import _dsa_topk_match as match\n"
        f"guard = load('dsa_guard_ref', {str(ROOT / 'python/tools/lib/_dsa_topk_guard.py')!r})\n"
        f"dsv4 = load('dsv4_pf', {str(ROOT / 'python/tools/aot/export_b12x_dsv4_aot.py')!r})\n"
        f"hy4 = load('hy4_pf', {str(ROOT / 'python/tools/aot/export_b12x_hy4_aot.py')!r})\n"
        f"ernie = load('ernie_pf', {str(ROOT / 'python/tools/aot/export_b12x_ernie55_aot.py')!r})\n"
        "assert guard.is_dsa_index_topk_program is match.is_dsa_index_topk_program\n"
        "assert dsv4.is_dsa_index_topk_program is match.is_dsa_index_topk_program\n"
        "assert hy4.is_dsa_index_topk_program is match.is_dsa_index_topk_program\n"
        "assert ernie.is_dsa_index_topk_program is match.is_dsa_index_topk_program\n"
        "assert dsv4.ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG == match.ALLOW_NONDETERMINISTIC_FLAG\n"
        "assert hy4.ALLOW_NONDETERMINISTIC_DSA_TOPK_FLAG == match.ALLOW_NONDETERMINISTIC_FLAG\n"
        "assert guard.ALLOW_NONDETERMINISTIC_FLAG == match.ALLOW_NONDETERMINISTIC_FLAG\n"
        "assert not hasattr(dsv4, '_is_dsa_topk_candidate')\n"
        "assert not hasattr(hy4, '_is_dsa_topk_candidate')\n"
        "assert not hasattr(ernie, '_is_dsa_topk_candidate')\n"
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
        "python/tools/lib/_dsa_topk_match.py",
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


def test_widening_dsa_topk_match_forces_miss_and_enforces_guard_while_guard_edit_keeps_non_dsa_hits(tmp_path: Path):
    """Widening _dsa_topk_match.py to match a previously non-DSA op immediately invalidates
    the warm command cache and forces the exporter to run _dsa_topk_guard (refusing missing route),
    while editing _dsa_topk_guard.py alone still yields command + program HITs on non-DSA exports."""
    src = _build_fake_export_repo(tmp_path)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    store = tmp_path / "store"
    out_dir = build_dir / "out_mhc"
    guard_file = src / "python/tools/lib/_dsa_topk_guard.py"
    match_file = src / "python/tools/lib/_dsa_topk_match.py"

    # 1. Warm export of non-DSA op (mhc_pre).
    stats1 = tmp_path / "stats1.jsonl"
    res1 = _run_cached_export(
        src, store, build_dir, out_dir,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre"],
        stats_path=stats1,
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    assert any(
        "file|src:python/tools/lib/_dsa_topk_match.py" in checks
        for checks in _all_recorded_checks(store)
    )
    for checks in _all_recorded_checks(store):
        assert "file|src:python/tools/lib/_dsa_topk_guard.py" not in checks

    # 2. Editing _dsa_topk_guard.py alone -> non-DSA export still gets invocation-cache HIT!
    guard_file.write_text(guard_file.read_text(encoding="utf-8") + "\n# guard edit\n", encoding="utf-8")
    shutil.rmtree(out_dir)
    stats2 = tmp_path / "stats2.jsonl"
    res2 = _run_cached_export(
        src, store, build_dir, out_dir,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre"],
        stats_path=stats2,
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert any(e.get("event") == "hit" and e.get("layer") == "invocation" for e in _read_stats(stats2))

    # 3. Widening _dsa_topk_match.py to treat 'mhc_pre' as a DSA top-k op ->
    #    warm cache MUST miss at invocation layer and refuse missing geometry['route']!
    old_text = match_file.read_text(encoding="utf-8")
    widened = old_text.replace('"scored_index_topk",', '"scored_index_topk",\n        "mhc_pre",', 1)
    assert widened != old_text
    match_file.write_text(widened, encoding="utf-8")

    shutil.rmtree(out_dir)
    stats3 = tmp_path / "stats3.jsonl"
    res3 = _run_cached_export(
        src, store, build_dir, out_dir,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre"],
        stats_path=stats3,
    )
    assert res3.returncode != 0, "warm cache failed to miss and enforce guard after widening _dsa_topk_match.py!"
    assert "geometry['route']" in (res3.stdout + res3.stderr) or "route" in (res3.stdout + res3.stderr)

    # 4. Empty cache with widened _dsa_topk_match.py MUST also refuse!
    empty_store = tmp_path / "empty_store"
    out_empty = build_dir / "out_mhc_empty"
    stats4 = tmp_path / "stats4.jsonl"
    res4 = _run_cached_export(
        src, empty_store, build_dir, out_empty,
        "python/tools/aot/export_b12x_dsv4_aot.py",
        ["--geometry", "flash", "--only", "mhc_pre"],
        stats_path=stats4,
    )
    assert res4.returncode != 0, "empty cache failed to enforce guard after widening _dsa_topk_match.py!"
    assert "route" in (res4.stdout + res4.stderr)


def test_serial_path_allow_nondeterministic_dsa_topk_scope_enables_diagnostic_export(tmp_path: Path):
    """Exercise export_b12x_dsv4_aot.py's serial compilation path (jobs=1) with
    --allow-nondeterministic-dsa-topk: without the flag, paged_fused / B12X_DSA_TOPK_DETERMINISTIC=0
    are refused; with the flag on an isolated --only diagnostic dir, nondet_ctx propagates into
    guarded_dsa_topk_compile and succeeds."""
    src = _build_fake_export_repo(tmp_path)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    # Force dsv4_indexer to return arrival-order 'paged_fused'.
    (src / "third_party/sparkinfer/b12x/integration/cuteafd/dsv4_indexer.py").write_text(
        "from . import FakeProgram\n"
        "def _resolve_topk_route(mode, scored_logical=False):\n"
        "    return 'paged_fused'\n"
        "def index_topk_route(g, *, max_rows, max_pages, mode='decode'):\n"
        "    return 'paged_fused'\n"
        "def compile_dsv4_index_topk_aot(g, **kw):\n"
        "    return FakeProgram('dsv4_index_topk', {'route': 'paged_fused', 'minimum_sms': 64})\n",
        encoding="utf-8",
    )

    env_base = _minimal_env({
        "CUTEAFD_EXPORT_JOBS": "1",
        "CUTEAFD_EXPORT_HOST_WORKERS": "1",
        "B12X_DSA_TOPK_DETERMINISTIC": "0",
    })

    # 1. Serial path WITHOUT --allow-nondeterministic-dsa-topk must fail closed.
    out_refused = build_dir / "serial_refused"
    res_refused = subprocess.run(
        [
            sys.executable,
            str(src / "python/tools/aot/export_b12x_dsv4_aot.py"),
            "--output-dir", str(out_refused),
            "--geometry", "flash",
            "--only", "index_topk_decode_m64",
        ],
        capture_output=True, text=True, timeout=60, env=env_base,
    )
    assert res_refused.returncode != 0
    assert "B12X_DSA_TOPK_DETERMINISTIC" in (res_refused.stdout + res_refused.stderr)

    # 2. Serial path WITH --allow-nondeterministic-dsa-topk in isolated diagnostic dir must succeed!
    #    If nondet_ctx were replaced by nullcontext() in the serial path, guarded_dsa_topk_compile
    #    would still see _ALLOW_NONDETERMINISTIC=False and refuse both the env var and paged_fused.
    out_diag = build_dir / "serial_diag"
    res_allowed = subprocess.run(
        [
            sys.executable,
            str(src / "python/tools/aot/export_b12x_dsv4_aot.py"),
            "--output-dir", str(out_diag),
            "--geometry", "flash",
            "--only", "index_topk_decode_m64",
            "--allow-nondeterministic-dsa-topk",
        ],
        capture_output=True, text=True, timeout=60, env=env_base,
    )
    assert res_allowed.returncode == 0, res_allowed.stdout + res_allowed.stderr
    assert (out_diag / "dsv4f_index_topk_decode_m64.o").is_file()
    assert (out_diag / "dsv4_programs.nondeterministic-diagnostic.json").is_file()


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
    matcher = tmp_path / "python/tools/lib/_dsa_topk_match.py"
    matcher.write_text("MATCH_V = 1\n", encoding="utf-8")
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
    return records, tmp_path, guard, matcher


def test_kernel_input_rules_scopes_dsa_topk_guard_strictly_to_dsa_jobs(stage0_repo):
    records, repo, guard, matcher = stage0_repo
    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text())
    assert "python/tools/lib/_dsa_topk_guard.py" not in rules["global"]
    assert "python/tools/lib/_dsa_topk_match.py" not in rules["global"]

    table_exporters = {"export_b12x_dsv4_aot.py", "export_b12x_hy4_aot.py", "export_b12x_ernie55_aot.py"}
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
        {"exporter": "export_b12x_dsv4_aot.py", "args": ["--geometry", "qwen4", "--allow-nondeterministic-dsa-topk"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4", "--group", "indexer"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family=hy4", "--group=indexer"], "sms": 188},
        {"exporter": "export_b12x_hy4_aot.py", "args": ["--family", "hy4f", "--allow-nondeterministic-dsa-topk"], "sms": 188},
    ]

    non_dsa_priors = []
    for payload in non_dsa_payloads:
        inputs = records.stage0_inputs(repo, payload, (12, 0))
        assert "python/tools/lib/_dsa_topk_guard.py" not in inputs["global_sources"], payload
        if payload["exporter"] in table_exporters:
            assert "python/tools/lib/_dsa_topk_match.py" in inputs["global_sources"], payload
        else:
            assert "python/tools/lib/_dsa_topk_match.py" not in inputs["global_sources"], payload
        exp_rel = f"python/tools/aot/{payload['exporter']}"
        non_dsa_priors.append((payload, {
            "stage0_inputs": inputs,
            "source_reads_sha256": {exp_rel: records.digest((repo / exp_rel).read_bytes())},
        }))

    dsa_priors = []
    for payload in dsa_payloads:
        inputs = records.stage0_inputs(repo, payload, (12, 0))
        assert "python/tools/lib/_dsa_topk_guard.py" in inputs["global_sources"], payload
        assert "python/tools/lib/_dsa_topk_match.py" in inputs["global_sources"], payload
        exp_rel = f"python/tools/aot/{payload['exporter']}"
        dsa_priors.append((payload, {
            "stage0_inputs": inputs,
            "source_reads_sha256": {exp_rel: records.digest((repo / exp_rel).read_bytes())},
        }))

    # 1. Edit _dsa_topk_guard.py: ALL non-DSA jobs replay cleanly, ALL DSA jobs miss!
    guard.write_text("GUARD_V = 2\n", encoding="utf-8")
    for payload, prior in non_dsa_priors:
        assert records.job_candidates(repo, prior, records.stage0_inputs(repo, payload, (12, 0))) == [], payload
    for payload, prior in dsa_priors:
        assert records.job_candidates(repo, prior, records.stage0_inputs(repo, payload, (12, 0))) == ["job-global-inputs"], payload

    # 2. Edit _dsa_topk_match.py: ALL 3 table exporters miss cleanly, unrelated exporters still replay!
    guard.write_text("GUARD_V = 1\n", encoding="utf-8")
    matcher.write_text("MATCH_V = 2\n", encoding="utf-8")
    for payload, prior in non_dsa_priors + dsa_priors:
        expected = ["job-global-inputs"] if payload["exporter"] in table_exporters else []
        assert records.job_candidates(repo, prior, records.stage0_inputs(repo, payload, (12, 0))) == expected, payload


def test_placement_jobs_dsa_classification_is_exact(stage0_repo):
    """Every job in scripts/build/placement-jobs.json gets exact DSA vs non-DSA Stage-0 guard scoping."""
    records, repo, _guard, _matcher = stage0_repo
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


def test_kernel_input_rules_dsa_geometries_match_real_worklists():
    """Real-worklist drift test across EVERY geometry in VALID_GEOMETRIES (context_split off/on,
    live_rows=all), every (family, tp, group) of export_b12x_hy4_aot, and export_b12x_ernie55_aot:
    derives the exact DSA sets directly from live worklists and asserts exact equality with
    scripts/build/kernel-input-rules.json (no duplicate hand-written list!)."""
    probe = f"""
import collections, dataclasses, importlib.abc, importlib.machinery, json, sys, types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path({str(ROOT)!r})
torch_mod = types.ModuleType("torch")
torch_mod.dtype = str
for dt in ("bfloat16", "float16", "float32", "float64", "int32", "int64", "uint8", "uint32", "float8_e4m3fn"):
    setattr(torch_mod, dt, dt)
sys.modules["torch"] = torch_mod

@dataclasses.dataclass(frozen=True)
class _Geom:
    name: str = "stub"
    heads: int = 64
    kv_heads: int = 8
    o_groups: int = 16
    moe_inter: int = 2048
    dense_inter: int = 2048
    hidden: int = 4096
    index_topk: int = 2048
    index_heads: int = 64
    index_head_dim: int = 128
    kda_heads: int = 32
    kda_width: int = 2048
    index_kpool: int = 4
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    latent_dim: int = 512
    qk_nope_dim: int = 128
    qk_head_dim: int = 256
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    full_kv_heads: int = 8
    swa_kv_heads: int = 8
    routed_experts: int = 64
    top_k: int = 8
    swiglu_limit: float = 7.0
    index_norm_eps: float = 1e-6
    record_bytes: int = 656
    page_rows: int = 64
    kv_page_bytes: int = 41984
    sparse_mla_row_chunk_size: int = 64
    def kv_record_bytes(self, fmt="fp8"): return 128
    def head_split(self, n=2): return self
    def with_tp(self, tp=1): return self

B12X_INIT = str((ROOT / "third_party/sparkinfer/b12x/__init__.py").resolve())
_GEOM_MAP = collections.defaultdict(lambda: _Geom("default"))
_GEOM_MAP.update({{"v41": _Geom("v41"), "dsv4f": _Geom("dsv4f")}})
_GEOM_FIELDS = {{f.name for f in dataclasses.fields(_Geom)}}

class _StubModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__file__ = B12X_INIT
        self.__path__ = [str(Path(B12X_INIT).parent)]
        self.__package__ = name
    def __call__(self, *a, **kw):
        return collections.defaultdict(lambda: lambda *a, **kw: None)
    def __iter__(self):
        return iter(())
    def __getattr__(self, attr):
        if (attr.startswith("__") and attr.endswith("__")) or attr in ("RHT_BMS_KV_SUFFIXES", "BMS_KV_SUFFIXES", "gqa_bms_seal"):
            raise AttributeError(attr)
        if attr == "GQA_INT_FORMATS": return ("i8", "i8:i4", "i4")
        if attr == "SWA_INT_FORMATS": return ("i8",)
        if attr == "GEOMETRIES": return _GEOM_MAP
        if attr in ("NORMS", "SHAPES"): return ()
        if attr in ("FLASH", "PRO", "GLM53", "GLM54", "GLM54_LOOP", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO",
                    "QWEN35_9B", "QWEN38_27B", "QWEN38_FLASH_NEXT", "ML4", "ML4_TP2", "INKLING2_SMALL", "INKLING2_MINI"):
            return _Geom(name=attr.lower())
        if attr in ("rope_attention", "nope_attention", "mhc_geometry"):
            return lambda g: g
        if attr == "qwen4_tp2_half": return lambda: _Geom(name="qwen38_flash_next_tp2")
        if attr == "head_split_program_inventory":
            def _hs_inv(include_live=False):
                names = list(sys.modules["export_b12x_dsv4_aot"].QWEN4MOE_HEAD_SPLIT_NAMES)
                if include_live:
                    import live_programs.qwen4moe as _qm
                    names += list(_qm.HEAD_SPLIT_LIVE_NAMES)
                return {{name: (64, None) for name in names}}
            return _hs_inv
        if attr == "sparse_mla_partial_split_plan": return lambda *a, **kw: 4
        if attr == "record_bytes": return lambda *a, **kw: 128
        if attr == "kimi_context_heads_per_tile": return lambda *a, **kw: 8
        if attr == "_use_fast_mla": return lambda *a, **kw: True
        if attr in ("KimiDsaGeometry", "KimiMlaGeometry", "Hy4MlaGeometry", "KDAGeometry", "Ernie55Geometry", "Ling3Geometry", "MlaGeometry"):
            def _mk_geom(*a, **kw):
                filtered = {{k: v for k, v in kw.items() if k in _GEOM_FIELDS}}
                filtered.setdefault("name", attr)
                return _Geom(**filtered)
            return _mk_geom
        if attr.startswith("compile_"):
            def _stub_compile(*a, kv_format="bf16", kv_cache="fp8", max_splits=1, split_chunk=512, **kw):
                return None
            _stub_compile.__name__ = attr
            return _stub_compile
        sub = _StubModule(f"{{self.__name__}}.{{attr}}")
        setattr(self, attr, sub)
        return sub

class _B12xFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "b12x" or fullname.startswith("b12x."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        return _StubModule(spec.name)
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, _B12xFinder())
sys.path[:0] = [str(ROOT / "python/tools/aot"), str(ROOT / "python/tools/lib")]
pinned = types.ModuleType("_pinned_sparkinfer")
pinned.REVISION = "drift-test"
pinned.LOCK_DATA = {{"revision": "drift-test", "source_tree_sha256": "0" * 64}}
pinned.SOURCE = ROOT / "third_party/sparkinfer"
sys.modules["_pinned_sparkinfer"] = pinned

import _dsa_topk_match as matcher
import export_b12x_dsv4_aot as dsv4
import export_b12x_hy4_aot as hy4
import export_b12x_ernie55_aot as ernie
import export_b12x_kimi_split_aot as kimi_split
kimi_split.check_stock_integer_rank_norm_abi = lambda *a, **kw: None

props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
dsv4_dsa = set()
errors = []
for geom in sorted(dsv4.VALID_GEOMETRIES):
    argv = ["--output-dir", "/tmp/x", "--geometry", geom]
    for cs in ("off", "on"):
        args = dsv4.parse_args(argv + ["--context-split", cs, "--live-rows", "all"])
        try:
            _, work = dsv4.build_worklist(args, props)
        except BaseException as exc:
            errors.append(f"dsv4 {{geom}} cs={{cs}}: {{type(exc).__name__}}: {{exc}}")
            continue
        for family, suffix, op, params, _ in work:
            stem = dsv4.program_stem(family, suffix, op)
            if matcher.is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params):
                dsv4_dsa.add(geom)

hy4_dsa_families = set()
hy4_dsa_groups = set()
for family, builder_fn, groups in (
    ("hy4f", hy4.builders, hy4.GROUPS),
    ("hy4", hy4.hy4_builders, hy4.HY4_GROUPS),
):
    for tp in (1, 2):
        tag = family if tp == 1 else f"{{family}}2"
        for group in groups:
            items = builder_fn(tp, group, decode_rows=64, max_rows=4096, max_context=262144)
            for name in items:
                if matcher.is_dsa_index_topk_program(op=name, stem=f"{{tag}}_{{name}}", family=tag):
                    hy4_dsa_families.add(family)
                    hy4_dsa_groups.add(group)

ernie_dsa = []
for suffix, op, params, _ in ernie.programs(4096, 1 << 20) + ernie.wide_decode_programs(128, 1 << 20):
    if matcher.is_dsa_index_topk_program(op=op, stem=f"ernie55f_{{suffix}}", family="ernie55f", params=params):
        ernie_dsa.append(suffix)
for family, suffix, op, params, _ in ernie.mla_programs(4096, 1 << 20) + ernie.mla_wide_decode_programs(128, 1 << 20):
    if matcher.is_dsa_index_topk_program(op=op, stem=f"{{family}}_{{suffix}}", family=family, params=params):
        ernie_dsa.append(f"{{family}}_{{suffix}}")

print(json.dumps({{
    "valid_count": len(dsv4.VALID_GEOMETRIES),
    "errors": errors,
    "dsv4_dsa": sorted(dsv4_dsa),
    "hy4_dsa_families": sorted(hy4_dsa_families),
    "hy4_dsa_groups": sorted(hy4_dsa_groups),
    "ernie_dsa": ernie_dsa,
}}))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, timeout=60, env=_minimal_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr
    result = json.loads(res.stdout)
    assert result["errors"] == [], f"failed to inspect all VALID_GEOMETRIES: {result['errors']}"
    assert result["valid_count"] >= 50

    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text())
    dsv4_rule = next(
        rule for rule in rules["scoped"]
        if "export_b12x_dsv4_aot.py" in rule.get("exporters", ())
        and "python/tools/lib/_dsa_topk_guard.py" in rule.get("patterns", ())
    )
    hy4_rule = next(
        rule for rule in rules["scoped"]
        if "export_b12x_hy4_aot.py" in rule.get("exporters", ())
        and "python/tools/lib/_dsa_topk_guard.py" in rule.get("patterns", ())
    )
    assert "all" not in dsv4_rule["geometries"]
    assert set(dsv4_rule["geometries"]) == set(result["dsv4_dsa"]), (
        f"kernel-input-rules.json dsv4 geometries {dsv4_rule['geometries']} drifted from real worklists {result['dsv4_dsa']}"
    )
    assert set(hy4_rule["families"]) == set(result["hy4_dsa_families"])
    assert set(hy4_rule["groups"]) == set(result["hy4_dsa_groups"])
    assert result["ernie_dsa"] == []


# ---------------------------------------------------------------------------
# 4. vision_attention.cmake single-invocation tower consolidation contract
# ---------------------------------------------------------------------------


def test_vision_attention_cmake_consolidates_generic_towers_and_preserves_registry_contract(tmp_path: Path):
    """Real CMake configure + real Ninja build with stub exporter + real vision-owner-registry.py:
    - Total vision exports = 15; each of kimi, minimax, hy4f, hy4 runs ONCE.
    - Zero pointwise_tower_* directories or invocations exist.
    - Exact 114 deduplicated objects in exact order, all emitted on disk by Ninja.
    - vision-owner-registry.py runs as part of the Ninja build and emits valid vision_owner_entries.h.
    - Second Ninja build is a 0-invocation no-op.
    - Editing vision_tower_programs.py rebuilds ONLY the 5 generic tower exports.
    """
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    # Mirror minimal native/ + python/tools/aot/ layout in tmp_path so we can run a stub
    # exporter and safely edit vision_tower_programs.py without touching the real repo!
    cmake_src = tmp_path / "cmake_project"
    fake_native = cmake_src / "native"
    (fake_native / "cmake/shared").mkdir(parents=True)
    (cmake_src / "python/tools/aot").mkdir(parents=True)
    build = tmp_path / "build"
    invocations_log = tmp_path / "vision_invocations.jsonl"

    shutil.copy2(
        ROOT / "native/cmake/shared/vision_attention.cmake",
        fake_native / "cmake/shared/vision_attention.cmake",
    )
    temp_tower_inventory = cmake_src / "python/tools/aot/vision_tower_programs.py"
    shutil.copy2(ROOT / "python/tools/aot/vision_tower_programs.py", temp_tower_inventory)
    os.symlink(ROOT / "scripts", cmake_src / "scripts")
    os.symlink(ROOT / "native/shared", fake_native / "shared")

    # Passthrough wrapper for CUTEAFD_EXPORT_CACHE_COMMAND (--output ... -- <cmd...>).
    passthrough = cmake_src / "passthrough.py"
    passthrough.write_text(
        "import subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "sep = args.index('--')\n"
        "raise SystemExit(subprocess.call(args[sep + 1:]))\n",
        encoding="utf-8",
    )

    # Stub export_b12x_vision_aot.py: delegates --list-* queries to real inventory modules,
    # logs every export invocation, and emits valid .o/.h/.json files matching CLI flags.
    stub_exporter = cmake_src / "python/tools/aot/export_b12x_vision_aot.py"
    stub_exporter.write_text(
        "import argparse, json, subprocess, sys\n"
        "from pathlib import Path\n"
        f"REAL_EXPORTER = Path({str(ROOT / 'python/tools/aot/export_b12x_vision_aot.py')!r})\n"
        f"LOG_PATH = Path({str(invocations_log)!r})\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "import vision_tower_programs as vtp\n"
        "def query_real(*flags):\n"
        "    out = subprocess.check_output([sys.executable, str(REAL_EXPORTER), *flags], text=True).strip()\n"
        "    return [item for item in out.split(';') if item]\n"
        "def write_header(path: Path, stem: str, kind: str | None):\n"
        "    sym = 'cuteafd_' + stem\n"
        "    if kind == 'legacy':\n"
        "        args = f'{sym}_Kernel_Module_t *module, void *q, void *k, void *v, void *o, void *lse, void *cu_q, void *cu_k, void *sink, float scale, int32_t l2, cudaStream_t stream'\n"
        "    elif kind == 'varlen':\n"
        "        args = f'{sym}_Kernel_Module_t *module, void *q, void *k, void *v, void *o, void *lse, void *cu, float scale, int32_t l2, cudaStream_t stream'\n"
        "    elif kind == 'dynamic':\n"
        "        args = f'{sym}_Kernel_Module_t *module, void *q, void *k, void *v, void *o, void *lse, void *cu, int32_t rows, float scale, int32_t l2, cudaStream_t stream'\n"
        "    else:\n"
        "        args = f'{sym}_Kernel_Module_t *module, void *x, void *out, int32_t rows, cudaStream_t stream'\n"
        "    path.write_text(\n"
        "        f'void _mlir_{sym}_cuda_init(void **args);\\n'\n"
        "        f'void _mlir_{sym}_cuda_load_to_device(void **args);\\n'\n"
        "        f'void _mlir_{sym}_entry(void **args, int32_t num_args);\\n'\n"
        "        f'static inline int32_t cute_dsl_{sym}_wrapper({args}) {{ return 0; }}\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--list-transformer-programs', action='store_true')\n"
        "p.add_argument('--list-perception-programs', action='store_true')\n"
        "p.add_argument('--list-tower-programs', action='store_true')\n"
        "p.add_argument('--output-dir', type=Path)\n"
        "p.add_argument('--capability', type=int)\n"
        "p.add_argument('--group', default=None)\n"
        "p.add_argument('--head-dim', type=int, default=None)\n"
        "p.add_argument('--hidden', type=int, default=None)\n"
        "p.add_argument('--windowed', action='store_true')\n"
        "p.add_argument('--learned-position', action='store_true')\n"
        "p.add_argument('--with-transformer', action='store_true')\n"
        "p.add_argument('--bf16-products', action='store_true')\n"
        "p.add_argument('--bf16-before-gamma', action='store_true')\n"
        "p.add_argument('--perception', default=None)\n"
        "p.add_argument('--tower', default=None)\n"
        "p.add_argument('--omit-program', action='append', default=[])\n"
        "a = p.parse_args()\n"
        "if a.list_transformer_programs:\n"
        "    print(';'.join(query_real('--list-transformer-programs')))\n"
        "    raise SystemExit(0)\n"
        "if a.list_perception_programs:\n"
        "    print(';'.join(query_real('--list-perception-programs', '--perception', a.perception)))\n"
        "    raise SystemExit(0)\n"
        "if a.list_tower_programs:\n"
        "    print(';'.join(vtp.names(a.tower)))\n"
        "    raise SystemExit(0)\n"
        "with LOG_PATH.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'argv': sys.argv[1:], 'group': a.group, 'tower': a.tower, 'output_dir': str(a.output_dir)}) + '\\n')\n"
        "out = a.output_dir\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "omits = set(a.omit_program)\n"
        "if a.group is None:\n"
        "    for stem in ('vision_attention_d64', 'vision_attention_d72'):\n"
        "        (out / f'{stem}.o').write_bytes(f'OBJ:{stem}'.encode())\n"
        "        write_header(out / f'{stem}.h', stem, 'legacy')\n"
        "        (out / f'{stem}.json').write_text('{}', encoding='utf-8')\n"
        "elif a.group == 'attention':\n"
        "    stem = f'vision_attention_d{a.head_dim}_{(\"windows\" if a.windowed else \"full\")}'\n"
        "    (out / f'{stem}.o').write_bytes(f'OBJ:{stem}'.encode())\n"
        "    write_header(out / f'{stem}.h', stem, 'varlen')\n"
        "elif a.group == 'pointwise':\n"
        "    if a.head_dim == 96:\n"
        "        stems = ['vision_axial_rotary_d96_f32', 'vision_position_gather_h1536'] + (query_real('--list-transformer-programs') if a.with_transformer else [])\n"
        "    elif a.head_dim == 128:\n"
        "        stems = ['vision_axial_rotary_d128_bf16', 'vision_rms_bf16_gamma_h2048']\n"
        "    else:\n"
        "        raise SystemExit(f'unexpected pointwise head_dim={a.head_dim}')\n"
        "    for stem in stems:\n"
        "        if stem in omits: continue\n"
        "        (out / f'{stem}.o').write_bytes(f'OBJ:{stem}'.encode())\n"
        "        write_header(out / f'{stem}.h', stem, None)\n"
        "elif a.group == 'perception':\n"
        "    for stem in query_real('--list-perception-programs', '--perception', a.perception):\n"
        "        if stem in omits: continue\n"
        "        (out / f'{stem}.o').write_bytes(f'OBJ:{stem}'.encode())\n"
        "        write_header(out / f'{stem}.h', stem, None)\n"
        "elif a.group == 'tower':\n"
        "    for idx, stem in enumerate(vtp.names(a.tower)):\n"
        "        if stem in omits: continue\n"
        "        (out / f'{stem}.o').write_bytes(f'OBJ:{stem}'.encode())\n"
        "        write_header(out / f'{stem}.h', stem, 'dynamic' if idx == 0 else None)\n"
        "    (out / 'vision.json').write_text('{}', encoding='utf-8')\n"
        "else:\n"
        "    raise SystemExit(f'unexpected group={a.group}')\n",
        encoding="utf-8",
    )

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
            f'set(CUTEAFD_EXPORT_CACHE_COMMAND "{sys.executable}" "{passthrough}")',
            f'set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS "{ROOT / "third_party/sparkinfer.lock.json"}")',
            "set(CUTEAFD_SPARKINFER_EXPORT_INPUTS)",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            'include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/shared/vision_attention.cmake")',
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

    has_ninja = shutil.which("ninja") is not None
    generator = "Ninja" if has_ninja else "Unix Makefiles"
    res = subprocess.run(
        ["cmake", "-G", generator, "-S", str(fake_native), "-B", str(build)],
        capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    # 1. Inspect generated build file for tower invocations.
    if has_ninja:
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
        "glm54": [],
        "hy4": [
            "vision_patches_raster_p16_t1",
            "vision_residual_h1536",
            "vision_gelu_h6144",
            "vision_biased_projection_h1536_o1536",
            "vision_biased_projection_h6144_o6144",
        ],
    }

    for kind, omits in expected_omits.items():
        pattern = re.compile(
            rf"export_b12x_vision_aot\.py[^\n]*--output-dir [^\n]*tower_{kind}\b[^\n]*--group tower --tower {kind}\b[^\n]*"
        )
        matches = pattern.findall(build_text)
        assert len(matches) == 1, f"expected exactly 1 invocation for tower_{kind}, found {len(matches)}: {matches}"
        actual_omits = re.findall(r"--omit-program\s+(\S+)", matches[0])
        assert actual_omits == omits, (kind, actual_omits, omits)

    if has_ninja:
        for kind in expected_omits:
            edge_match = re.search(
                rf"^build [^\n]*vision_attention/tower_{kind}/[^\n]+: CUSTOM_COMMAND ([^\n]+)$",
                build_text,
                re.MULTILINE,
            )
            assert edge_match is not None, f"missing ninja build edge for tower_{kind}"
            assert "vision_tower_programs.py" in edge_match.group(1), edge_match.group(1)

    # 2. Verify deduplicated CUTEAFD_NATIVE_SOURCES has exact 114 entries (1 .cc + 113 unique .o) in order!
    vision_dir = build / "vision_attention"
    native_sources = [line for line in (build / "native_sources.txt").read_text().splitlines() if line.strip()]
    assert native_sources[0] == "shared/src/vision_attention_aot.cc"
    assert len(native_sources) == 114, f"expected 114 CUTEAFD_NATIVE_SOURCES entries, got {len(native_sources)}"
    owner_objects = [line for line in native_sources if line.endswith(".o")]
    assert len(owner_objects) == len(set(owner_objects)), "duplicate .o files in CUTEAFD_NATIVE_SOURCES!"
    assert len(owner_objects) == 113, f"expected exact 113 vision .o objects, got {len(owner_objects)}"
    raw_objects = [line for line in (build / "owner_objects_raw.txt").read_text().splitlines() if line.strip()]
    raw_tower_objects = [obj for obj in raw_objects if "/tower_" in obj]
    assert len(raw_tower_objects) == len(set(raw_tower_objects)), "duplicate tower .o files!"
    assert not any("pointwise_tower_" in obj for obj in raw_objects)

    # 3. Verify entries.json matches exact --list-tower-programs order, head_dim, group, and borrowing dirs.
    entries = json.loads((vision_dir / "entries.json").read_text(encoding="utf-8"))
    by_group = {e["pointwise_group"]: e for e in entries if e["pointwise_group"].startswith("tower_")}
    assert set(by_group) == {"tower_kimi", "tower_minimax", "tower_hy4f", "tower_hy4", "tower_glm54"}
    expected_dims = {"kimi": 128, "minimax": 80, "hy4f": 72, "hy4": 96, "glm54": 64}
    expected_lender_dirs = {
        "vision_projection_h4096_o4096": str(vision_dir / "pointwise_muse"),
        "vision_gelu_h4096": str(vision_dir / "pointwise_muse"),
        "vision_patches_raster_p16_t1": str(vision_dir / "tower_hy4f"),
        "vision_residual_h1536": str(vision_dir / "pointwise_muse"),
        "vision_gelu_h6144": str(vision_dir / "tower_minimax"),
        "vision_biased_projection_h1536_o1536": str(vision_dir / "pointwise_muse"),
        "vision_biased_projection_h6144_o6144": str(vision_dir / "tower_minimax"),
    }
    expected_ordered_objects: list[str] = []
    seen_objs: set[str] = set()
    for entry in entries:
        base_dir = Path(entry["directory"])
        for item in entry["programs"]:
            pdir, stem = (base_dir, item) if isinstance(item, str) else (Path(item["directory"]), item["name"])
            obj = str(pdir / f"{stem}.o")
            if obj not in seen_objs:
                seen_objs.add(obj)
                expected_ordered_objects.append(obj)
    assert owner_objects == expected_ordered_objects

    tower_progs_mod = _load_module("vtp_check", "python/tools/aot/vision_tower_programs.py")
    for kind in ("kimi", "minimax", "hy4f", "hy4", "glm54"):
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
        assert actual_specs[0] == (str(vision_dir / f"tower_{kind}"), expected_names[0])
        for directory, stem in actual_specs[1:]:
            if stem in expected_omits[kind]:
                assert directory == expected_lender_dirs[stem], (kind, stem, directory)
                assert f"{vision_dir}/tower_{kind}/{stem}.o" not in owner_objects
            else:
                assert directory == str(vision_dir / f"tower_{kind}"), (kind, stem, directory)
                assert f"{vision_dir}/tower_{kind}/{stem}.o" in owner_objects
        assert f"{vision_dir}/tower_{kind}/{expected_names[0]}.o" in owner_objects

    # 4. Execute real build (Ninja when available, else cmake --build) with the stub exporter!
    build_cmd = (
        ["ninja", "-C", str(build), "-j", "4", "cuteafd_vision_attention_export"]
        if has_ninja
        else ["cmake", "--build", str(build), "--target", "cuteafd_vision_attention_export", "-j", "4"]
    )
    b1 = subprocess.run(build_cmd, capture_output=True, text=True, timeout=120)
    assert b1.returncode == 0, b1.stdout + b1.stderr

    # Exact 15 export invocations: 5 generic towers (1 each) + 10 non-tower commands.
    run1_invocations = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(run1_invocations) == 15, f"expected 15 vision exports, got {len(run1_invocations)}: {run1_invocations}"
    tower_runs = [inv["tower"] for inv in run1_invocations if inv["group"] == "tower"]
    assert sorted(tower_runs) == ["glm54", "hy4", "hy4f", "kimi", "minimax"]

    # Every single one of the 113 .o and .h files must exist on disk, plus vision_owner_entries.h!
    for obj in owner_objects:
        assert Path(obj).is_file(), f"missing built object: {obj}"
        assert Path(obj).with_suffix(".h").is_file(), f"missing built header: {obj}"

    registry_out = vision_dir / "vision_owner_entries.h"
    assert registry_out.is_file(), "vision_owner_entries.h was not generated by build!"
    header_text = registry_out.read_text(encoding="utf-8")
    assert "#define CUTEAFD_VISION_OWNER_ENTRIES " in header_text
    for kind in ("kimi", "minimax", "hy4f", "hy4", "glm54"):
        assert f'{{{expected_dims[kind]}, false, "tower_{kind}", {{' in header_text
    includes = re.findall(r'^#include "([^"]+)"$', header_text, re.MULTILINE)
    assert includes
    for inc in includes:
        assert "pointwise_tower_" not in inc
        assert Path(inc).is_file(), f"missing included header: {inc}"

    # 5. Second build must be a strict 0-invocation no-op!
    invocations_log.write_text("", encoding="utf-8")
    b2 = subprocess.run(build_cmd, capture_output=True, text=True, timeout=120)
    assert b2.returncode == 0, b2.stdout + b2.stderr
    run2_invocations = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert run2_invocations == [], f"second build should be a no-op, got {run2_invocations}"

    # 6. Editing vision_tower_programs.py MUST rebuild ONLY the 5 generic tower exports!
    temp_tower_inventory.write_text(
        temp_tower_inventory.read_text(encoding="utf-8") + "\n# trigger tower rebuild\n",
        encoding="utf-8",
    )
    future_ts = temp_tower_inventory.stat().st_mtime + 2.0
    os.utime(temp_tower_inventory, (future_ts, future_ts))
    b3 = subprocess.run(build_cmd, capture_output=True, text=True, timeout=120)
    assert b3.returncode == 0, b3.stdout + b3.stderr
    run3_invocations = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(run3_invocations) == 5, f"editing vision_tower_programs.py should rebuild only the 5 towers, got {run3_invocations}"
    assert sorted(inv["tower"] for inv in run3_invocations) == ["glm54", "hy4", "hy4f", "kimi", "minimax"]
    assert all(inv["group"] == "tower" for inv in run3_invocations)
