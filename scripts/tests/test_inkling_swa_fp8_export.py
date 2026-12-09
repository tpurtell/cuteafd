"""Private #524 export inventory; source geometry is the actual SM120 compiler receipt."""
import dataclasses
import importlib.util
import json
import subprocess
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_private_inkling_fp8_swa_inventory_matches_real_readers(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class Geometry:
        heads: int
        kv_heads: int

    package = types.ModuleType("b12x.integration.cuteafd")
    package.INKLING2_SMALL = Geometry(48,8)
    package.INKLING2_MINI = Geometry(24,8)
    attention = types.ModuleType("b12x.integration.cuteafd.inkling2_attention")
    attention.compile_inkling2_attention_aot = lambda g, **params: (g, params)
    for name in ("b12x", "b12x.integration"):
        monkeypatch.setitem(sys.modules,name,types.ModuleType(name))
    monkeypatch.setitem(sys.modules,package.__name__,package)
    monkeypatch.setitem(sys.modules,attention.__name__,attention)
    path = ROOT / "python/tools/aot/export_b12x_inkling_swa_fp8.py"
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fixture=ROOT/"rust/crates/cuteafd-loader/tests/fixtures/inkling2_fp8_swa_records.json"
    records={r["name"]:r for r in json.loads(fixture.read_text())["programs"]
             if "_local_attention_" in r["name"]}
    work = [e for f in ("inkling2","inkling2_mini") for e in module.programs(f)]
    assert len(work)==len(records)==9
    assert set(records)=={f"{fam}_{stem}" for fam,stem,*_ in work}
    for family,stem,op,params,thunk in work:
        rec=records[f"{family}_{stem}"]
        geometry,actual=thunk()
        assert actual==params==rec["params"]
        assert op==rec["op"]=="attention"
        assert (geometry.heads,geometry.kv_heads)==(rec["geometry"]["heads"],rec["geometry"]["kv_heads"])
        assert rec["geometry"]["record_bytes"]==geometry.kv_heads*(2*128+8)
        assert rec["geometry"]["scale_offset"]==geometry.kv_heads*2*128
        assert rec["geometry"]["window"]==1024
        assert rec["scratch_bytes_at_capacity"]=={"scratch":1024}
    with pytest.raises(ValueError):
        module.programs("inkling2",16,4096)
    with pytest.raises(ValueError):
        module.programs("qwen4")
    # The real receipt's six shared FP8 writer keys must survive the additive
    # union unchanged, together with the BF16/i8 and global control keys.
    controls = [
        (rec["family"], rec["name"].removeprefix(rec["family"] + "_"), rec["op"], rec["params"], None)
        for rec in json.loads(fixture.read_text())["programs"]
        if "_kv_pack_fp8_" in rec["name"]
    ]
    assert len(controls) == 6
    for fam, stem, op, params, _ in work:
        for fmt in ("bf16", "i8"):
            controls.append((fam, stem.replace("_fp8_", f"_{fmt}_"), op, dict(params, kv_format=fmt), None))
        controls.append((fam, stem.replace("local_attention_", "global_attention_"), op,
                         dict(params, kind="global"), None))
    baseline = controls.copy()
    union = module.append_private_readers(controls, ["inkling2", "inkling2_mini"], 64, 4096, (12, 0))
    assert controls == baseline == union[:-9]
    assert set(records) == {f"{fam}_{stem}" for fam, stem, *_ in union[-9:]}
    assert len({(fam, stem) for fam, stem, *_ in union}) == len(union)
    for geometries, arch, kwargs in (
        (["inkling2"], (12, 0), {}),
        (["inkling2", "inkling2_mini"], (12, 1), {}),
        (["inkling2", "inkling2_mini"], (12, 0), {"context_only": True}),
        (["inkling2", "inkling2_mini"], (12, 0), {"selected": {"local_attention_decode_fp8_v2_m64"}}),
    ):
        with pytest.raises(ValueError):
            module.append_private_readers(controls, geometries, 64, 4096, arch, **kwargs)
    mini = module.append_private_readers(controls, ["inkling2_mini", "expert_reply"], 64, 4096, (12, 0), mode="MINI")
    assert mini[:-3] == baseline
    assert {f"{fam}_{stem}" for fam, stem, *_ in mini[-3:]} == {name for name in records if name.startswith("inkling2_mini_")}
    for geometries, arch, kwargs in (
        (["inkling2_mini"], (12, 0), {}),
        (["inkling2", "inkling2_mini", "expert_reply"], (12, 0), {}),
        (["inkling2_mini", "expert_reply", "glm"], (12, 0), {}),
        (["inkling2_mini", "expert_reply"], (12, 1), {}),
        (["inkling2_mini", "expert_reply"], (12, 0), {"context_only": True}),
        (["inkling2_mini", "expert_reply"], (12, 0), {"selected": {"local_attention_decode_fp8_v2_m64"}}),
    ):
        with pytest.raises(ValueError):
            module.append_private_readers(controls, geometries, 64, 4096, arch, mode="MINI", **kwargs)
    with monkeypatch.context() as env:
        env.setenv("CUTEAFD_BUILD_KIND", "release")
        with pytest.raises(ValueError, match="development"):
            module.append_private_readers(controls, ["inkling2_mini", "expert_reply"], 64, 4096, (12, 0), mode="MINI")
    with pytest.raises(ValueError, match="3 additive"):
        module.append_private_readers(mini, ["inkling2_mini", "expert_reply"], 64, 4096, (12, 0), mode="MINI")
    with pytest.raises(ValueError, match="9 additive"):
        module.append_private_readers(union, ["inkling2", "inkling2_mini"], 64, 4096, (12, 0))


@pytest.mark.parametrize("enabled,build_kind,arch,small,mini,context,decode,prefill,valid", [
    ("OFF", "release", "121", "OFF", "OFF", "ONLY", "16", "1024", True),
    ("ON", "development", "120", "ON", "ON", "OFF", "64", "4096", True),
    ("ON", "development", "120f", "ON", "ON", "ON", "128", "4096", True),
    ("ON", "release", "120", "ON", "ON", "OFF", "64", "4096", False),
    ("ON", "development", "121", "ON", "ON", "OFF", "64", "4096", False),
    ("ON", "development", "120", "ON", "OFF", "OFF", "64", "4096", False),
    ("ON", "development", "120", "OFF", "ON", "OFF", "64", "4096", False),
    ("ON", "development", "120", "ON", "ON", "ONLY", "64", "4096", False),
    ("ON", "development", "120", "ON", "ON", "OFF", "16", "4096", False),
    ("ON", "development", "120", "ON", "ON", "OFF", "64", "1024", False),
    ("MINI", "development", "120", "OFF", "ON", "OFF", "64", "4096", True),
    ("MINI", "release", "120", "OFF", "ON", "OFF", "64", "4096", False),
    ("MINI", "development", "121", "OFF", "ON", "OFF", "64", "4096", False),
    ("MINI", "development", "120", "ON", "ON", "OFF", "64", "4096", False),
    ("MINI", "development", "120", "OFF", "OFF", "OFF", "64", "4096", False),
    ("MINI", "development", "120", "OFF", "ON", "ONLY", "64", "4096", False),
    ("MINI", "development", "120", "OFF", "ON", "OFF", "16", "4096", False),
    ("MINI", "development", "120", "OFF", "ON", "OFF", "64", "1024", False),
    ("YES", "development", "120", "OFF", "ON", "OFF", "64", "4096", False),
])
def test_private_inkling_swa_fp8_build_only_gate(
        tmp_path, enabled, build_kind, arch, small, mini, context, decode, prefill, valid):
    # Standalone CMake execution of the real helper; no CUDA configure/build.
    helper = ROOT / "native/cmake/shared/inkling_swa_fp8.cmake"
    script = tmp_path / "private-role.cmake"
    geometry = "inkling2_mini,expert_reply" if enabled == "MINI" else "inkling2,inkling2_mini"
    script.write_text(f"""
cmake_minimum_required(VERSION 3.24)
set(CUTEAFD_PRIVATE_INKLING_SWA_FP8_AOT {enabled})
set(CUTEAFD_BUILD_KIND {build_kind})
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_ENABLE_INKLING2_AOT {small})
set(CUTEAFD_ENABLE_INKLING2_MINI_AOT {mini})
set(CUTEAFD_CONTEXT_SPLIT_AOT {context})
set(CUTEAFD_DSV4_DECODE_ROWS {decode})
set(CUTEAFD_DSV4_PREFILL_ROWS {prefill})
set(CUTEAFD_PROGRAM_GEOMETRY {geometry})
set(CUTEAFD_DSV4_EXPORT_ARGS --geometry {geometry} --max-context 1048576)
include("{helper}")
cuteafd_validate_private_inkling_swa_fp8()
cuteafd_append_private_inkling_swa_fp8()
message("ARGS=${{CUTEAFD_DSV4_EXPORT_ARGS}}")
message("DEPEND=${{CUTEAFD_INKLING_SWA_FP8_EXPORT_INPUTS}}")
""")
    # The CMake variable spelling in the generated script is literal.
    proc = subprocess.run(["cmake", "-P", str(script)], text=True, capture_output=True)
    assert (proc.returncode == 0) == valid, proc.stderr
    if valid:
        args = f"--geometry;{geometry};--max-context;1048576"
        if enabled == "ON":
            args += ";--inkling-swa-fp8"
        elif enabled == "MINI":
            args += ";--inkling-swa-fp8-mini"
        assert f"ARGS={args}\n" in proc.stderr
        dep = next(line.removeprefix("DEPEND=") for line in proc.stderr.splitlines() if line.startswith("DEPEND="))
        if enabled != "OFF":
            assert Path(dep).resolve() == ROOT / "python/tools/aot/export_b12x_inkling_swa_fp8.py"
        else:
            assert dep == ""


def test_private_inkling_swa_fp8_role_option_reaches_union_and_reuse_identity():
    top = (ROOT / "native/CMakeLists.txt").read_text()
    assert 'set(CUTEAFD_PRIVATE_INKLING_SWA_FP8_AOT "OFF" CACHE STRING' in top
    assert 'PROPERTY STRINGS OFF ON MINI)' in top
    assert "cuteafd_validate_private_inkling_swa_fp8()" in top
    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    assert cmake.index("cuteafd_append_private_inkling_swa_fp8()") < cmake.index('file(GENERATE OUTPUT "${stamp}"')
    assert "${CUTEAFD_DSV4_EXPORT_ARGS}${pmul_stamp}" in cmake
    assert "${CUTEAFD_INKLING_SWA_FP8_EXPORT_INPUTS}" in cmake.split("  DEPENDS ", 1)[1]
    builder = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert '-DCUTEAFD_PRIVATE_INKLING_SWA_FP8_AOT="$private_inkling_swa_fp8_aot"' in builder
    assert "PRIVATE_INKLING_SWA_FP8)_AOT=OFF$" in builder
    wip = (ROOT / "wip.sh").read_text()
    assert 'wip_private_inkling_swa_fp8_env=(-e "CUTEAFD_WIP_PRIVATE_INKLING_SWA_FP8_AOT=$private_inkling_swa_fp8_aot"' in wip
    assert '-e CUTEAFD_WIP_NATIVE_STORE=/wip/cache/native-store)' in wip
    sync = wip.split("native_store_sync() {", 1)[1].split("  local script=", 1)[0]
    assert 'if [[ "$output" == coordinator && "$private_inkling_swa_fp8_aot" != OFF ]]; then\n    return 0' in sync
    assert r"""printf 'CUTEAFD_WIP_PRIVATE_INKLING_SWA_FP8_AOT=%s\n' "$private_inkling_swa_fp8_aot" """ .strip() in wip
    assert wip.count('${wip_private_inkling_swa_fp8_env[@]+"${wip_private_inkling_swa_fp8_env[@]}"}') == 1
    assert "PRIVATE_INKLING_SWA_FP8_AOT" not in (ROOT / "scripts/build/build-release-artifacts.sh").read_text()
