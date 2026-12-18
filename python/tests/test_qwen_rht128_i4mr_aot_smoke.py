"""CPU-only AOT contract & header smoke test for #493 PR 1 (+12 rotated `i4mr` programs).

Runs inside `scripts/build/cuteafd-dev.sh cpu -- env PYTHONDONTWRITEBYTECODE=1 pytest
python/tests/test_qwen_rht128_i4mr_aot_smoke.py` with `CUDA_VISIBLE_DEVICES=""` (no GPU lock).
Skips cleanly on host `gate-venv` where `torch`/`cutlass` are not installed.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]


def _has_aot_toolchain() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("cutlass") is not None
        and (ROOT / "third_party" / "sparkinfer" / "b12x" / "integration" / "cuteafd" / "qwen4_rht128.py").is_file()
    )


pytestmark = pytest.mark.skipif(
    not _has_aot_toolchain(),
    reason="requires container CPU AOT toolchain (torch + cutlass + pinned sparkinfer S1)",
)


def _run_isolated(script: str, *args: str) -> dict:
    env = {
        **minimal_env(),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(ROOT), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError(f"no JSON payload in stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


def test_all_12_i4mr_programs_abi_geometry_and_scratch_match_s1_contract():
    """Inspect all 12 `i4mr` `AotProgram` specs produced by the real CuteAFD exporters against
    the pinned SparkInfer S1 checkout on CPU (`describe_target(120)`), asserting exact pointer
    ABIs, scalar signatures, geometry keys, measured scratch bytes, and zero duplicate sealers."""
    script = """
import json, os, sys
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = sys.argv[1]
sys.path[:0] = [root + "/python/tools/aot", root + "/python/tools/lib"]

import export_b12x_dsv4_aot as exporter
import export_b12x_p3d_k3 as p3d
from b12x._lib.aot_target import describe_target
describe_target(120)

from b12x.integration.cuteafd import _common, qwen4_rht128, qwen4moe_core, qwen_dense

def record(launch, *, name, operands, scalars, key, geometry=None, scratch=None, doc="", version=1, validate_scalars=None):
    return _common.AotProgram(
        name=name, compiled=None, operands=tuple(operands), scalars=tuple(scalars),
        geometry=dict(geometry or {}), scratch=dict(scratch or {}), doc=doc,
        validate_scalars=validate_scalars,
    )

real = _common.compile_program
for mod_name, mod in list(sys.modules.items()):
    if mod_name.startswith("b12x.integration.cuteafd") and getattr(mod, "compile_program", None) is real:
        mod.compile_program = record

p3d_work = p3d.programs(("qwen4", "qwen35", "qwen38"), 64, 4096)
q4m_work = exporter.qwen4moe_work(("qwen4moe",), 120)

i4mr = {}
all_stems = []
for family, suffix, op, params, thunk in p3d_work + q4m_work:
    stem = exporter.program_stem(family, suffix, op)
    all_stems.append(stem)
    if "i4mr" not in stem:
        continue
    capacity = int(params.get("max_rows", 4096))
    program = thunk()
    assert program.compiled is None, stem
    geometry = json.loads(json.dumps(dict(program.geometry)))
    abi = json.loads(json.dumps(program.abi))
    abi_scalars = [tuple(item) for item in abi["scalars"]]
    kinds, public_scalars = exporter.native_scalar_abi(stem, geometry, abi_scalars)
    i4mr[stem] = {
        "family": family,
        "op": op,
        "capacity": capacity,
        "geometry": geometry,
        "pointers": abi["pointers"],
        "scalar_kinds": kinds,
        "scalars": public_scalars,
        "scratch": program.scratch_bytes(capacity),
    }

print(json.dumps({
    "i4mr": i4mr,
    "has_i8_i4mr": any("i8_i4mr" in s for s in all_stems),
    "has_rotated_seal": any("bms_seal" in s and "i4mr" in s for s in all_stems),
}))
"""
    payload = _run_isolated(script)
    assert payload["has_i8_i4mr"] is False
    assert payload["has_rotated_seal"] is False
    i4mr = payload["i4mr"]
    assert len(i4mr) == 12

    expected_scratch = {
        "qwen4_attn_post_c_kv_i4mr": {},
        "qwen4_sparse_gqa_kv_i4mr_m64": {"scratch": 2_048},
        "qwen4_sparse_gqa_kv_i4mr_m4096": {"scratch": 32_768},
        "qwen4moe_attn_post_c_kv_i4mr": {},
        "qwen4moe_sparse_gqa_kv_i4mr_m64": {"scratch": 2_048},
        "qwen4moe_sparse_gqa_kv_i4mr_m4096": {"scratch": 32_768},
        "qwen35_attn_post_kv_i4mr": {},
        "qwen35_full_gqa_kv_i4mr_m64": {"scratch": 1_052_672},
        "qwen35_full_gqa_kv_i4mr_m4096": {"scratch": 67_371_008},
        "qwen38_attn_post_kv_i4mr": {},
        "qwen38_full_gqa_kv_i4mr_m64": {"scratch": 1_579_008},
        "qwen38_full_gqa_kv_i4mr_m4096": {"scratch": 101_056_512},
    }
    assert set(i4mr) == set(expected_scratch)

    for stem, scratch in expected_scratch.items():
        rec = i4mr[stem]
        geom = rec["geometry"]
        ptr_names = [p[0] for p in rec["pointers"]]
        ptr_by_name = {p[0]: p for p in rec["pointers"]}
        assert rec["scratch"] == scratch, stem
        assert geom["kv_format"] == "i4mr", stem
        assert geom["rht_layout_version"] == 1, stem
        assert geom["base_layout"] == "i4m", stem
        assert "live_rows" not in geom, stem

        if "attn_post" in stem:
            assert rec["scalar_kinds"] == ("iill" if stem.startswith("qwen4") else "ill"), stem
            assert ptr_names[-5:] == ["staging", "staging_slots", "launch_rows", "k_signs", "v_signs"], stem
            assert ptr_by_name["k_signs"] == ["k_signs", "int32", "[8]", "in"], stem
            assert ptr_by_name["v_signs"] == ["v_signs", "int32", "[8]", "in"], stem
            assert geom["kv_cache"] == "i4mr", stem
        elif "sparse_gqa" in stem:
            assert rec["scalar_kinds"] == "iiii", stem
            assert ptr_names == [
                "query", "kv_cache", "positions", "page_table", "indices", "out", "scratch", "v_signs"
            ], stem
            assert ptr_by_name["v_signs"] == ["v_signs", "int32", "[8]", "in"], stem
            assert geom["splits"] == 1, stem
            assert geom["inverse_fused"] is True, stem
            if stem.startswith("qwen4moe_"):
                assert geom["reduction"] == "direct", stem
            else:
                assert "reduction" not in geom, stem
        else:
            assert "full_gqa" in stem, stem
            assert rec["scalar_kinds"] == "iii", stem
            assert ptr_names == ["query", "kv_cache", "positions", "page_table", "out", "scratch", "v_signs"], stem
            assert ptr_by_name["v_signs"] == ["v_signs", "int32", "[8]", "in"], stem
            assert geom["max_splits"] == 1, stem
            assert geom["split_chunk"] == 0, stem
            assert geom["per_row_splits"] is False, stem


def test_cpu_aot_compile_and_header_validation_for_all_12_i4mr_programs(tmp_path):
    """Real CPU-only CuTe DSL AOT compilation + C header validation (`export_to_c` +
    `validate_exported_header`) for ALL 12 `i4mr` programs across Qwen4 (+3), Qwen4-MoE (+3),
    Qwen3.5 (+3), and Qwen3.8 (+3) without touching any GPU."""
    script = """
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = sys.argv[1]
out_dir = Path(sys.argv[2])
sys.path[:0] = [root + "/python/tools/aot", root + "/python/tools/lib"]

import export_b12x_dsv4_aot as exporter
import export_b12x_p3d_k3 as p3d
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
describe_target(120)

work = p3d.programs(("qwen4", "qwen35", "qwen38"), 64, 4096) + exporter.qwen4moe_work(("qwen4moe",), 120)
results = {}
with exportable_compilation():
    for family, suffix, op, params, thunk in work:
        stem = exporter.program_stem(family, suffix, op)
        if "i4mr" not in stem:
            continue
        program = thunk()
        program.export_to_c(str(out_dir), stem, "cuteafd_" + stem)
        checked = validate_exported_header(program, out_dir / f"{stem}.h", "cuteafd_" + stem)
        kinds, _ = exporter.native_scalar_abi(stem, dict(program.geometry), program.abi["scalars"])
        assert checked["argument_count"] == len(program.abi["pointers"]) + len(kinds) + 1, (stem, checked)
        results[stem] = {
            "obj_bytes": (out_dir / f"{stem}.o").stat().st_size,
            "hdr_bytes": (out_dir / f"{stem}.h").stat().st_size,
            "argument_count": checked["argument_count"],
        }

print(json.dumps(results))
"""
    results = _run_isolated(script, str(tmp_path))
    assert set(results) == {
        "qwen4_attn_post_c_kv_i4mr",
        "qwen4_sparse_gqa_kv_i4mr_m64",
        "qwen4_sparse_gqa_kv_i4mr_m4096",
        "qwen4moe_attn_post_c_kv_i4mr",
        "qwen4moe_sparse_gqa_kv_i4mr_m64",
        "qwen4moe_sparse_gqa_kv_i4mr_m4096",
        "qwen35_attn_post_kv_i4mr",
        "qwen35_full_gqa_kv_i4mr_m64",
        "qwen35_full_gqa_kv_i4mr_m4096",
        "qwen38_attn_post_kv_i4mr",
        "qwen38_full_gqa_kv_i4mr_m64",
        "qwen38_full_gqa_kv_i4mr_m4096",
    }
    for stem, info in results.items():
        assert info["obj_bytes"] > 0, stem
        assert info["hdr_bytes"] > 0, stem
