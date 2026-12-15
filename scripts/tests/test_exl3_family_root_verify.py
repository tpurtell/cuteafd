#!/usr/bin/env python3
"""CPU-only regressions for verifying an EXL3 root with nested families.

Release images keep one well-known `exl3/` root. Multi-family builds nest
`exl3-kXX` packages beneath it, while a direct `manifest.json` in the root is
the legacy single-family layout. `build.sh` verifies and checksums the exported
root, so both layouts must be handled, strictly:

* every `exl3-*` family must be verified with the unchanged strict
  single-package validation -- one valid package must never mask a broken
  sibling, and a family without a manifest is an error rather than skipped;
* a root mixing a flat manifest with family packages is rejected as ambiguous;
* a root with no package at all is an error.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "python" / "tools" / "aot" / "package_exl3_aot.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("package_exl3_aot", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("geometry", ["dsv4p", "glm", "glmf", "qwen4"])
def test_generic_spark_profiles_cover_every_nonempty_whole_block_rank(geometry):
    tool = load_tool()
    intermediate = tool.GEOMETRIES[geometry][1]
    profiles = tool.profiles_for_role("spark", geometry)
    for tp in range(1, 9):
        ranks = {}
        for _name, width, _experts, _topk, dtype, destinations in profiles:
            assert dtype == "bf16"
            for destination in destinations:
                if destination.startswith(f"tp{tp}-rank"):
                    rank = int(destination.split("rank")[1])
                    assert rank not in ranks
                    ranks[rank] = width
        if tp > intermediate // 128:
            assert not ranks
        else:
            assert sorted(ranks) == list(range(tp))
            assert sum(ranks.values()) == intermediate
            assert all(width > 0 and width % 128 == 0 for width in ranks.values())
            assert max(ranks.values()) - min(ranks.values()) <= 128


@pytest.mark.parametrize("geometry", ["dsv4p", "glm", "glmf", "qwen4"])
def test_default_profiles_follow_checkpoint_package_ranges(geometry):
    tool = load_tool()
    legacy = tool.build_profiles("spark", geometry)
    worlds = {int(profile[0].split("-")[0][2:]) for profile in legacy}
    ranges = json.loads((REPO / "scripts/build/spark-package-ranges.json").read_text())
    assert worlds == set(ranges["entries"][f"{geometry}:exl3"]["worlds"])
    assert tool.build_profiles("spark", geometry, all_spark_counts=True) == tool.profiles_for_role("spark", geometry)


@pytest.mark.parametrize("geometry", ["dsv4p", "glm", "glmf", "qwen4", "kimik3", "ernie55f"])
def test_cmake_spark_profiles_exist_in_production_package(tmp_path, geometry):
    import subprocess
    tool = load_tool()
    script = tmp_path / 'profiles.cmake'
    output = tmp_path / 'profiles.txt'
    script.write_text(f'''
cmake_minimum_required(VERSION 3.20)
function(add_custom_command)
  file(WRITE "{output}" "${{CUTEAFD_EXL3_PROFILE_ARGS}}")
endfunction()
function(add_custom_target)
endfunction()
function(add_dependencies)
endfunction()
set(CMAKE_CURRENT_SOURCE_DIR "{REPO}/native")
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 121)
set(CUDAToolkit_INCLUDE_DIRS unused)
set(CUTEAFD_EXPERT_FAMILIES "{geometry}:exl3-{"k45-mul1" if geometry == "ernie55f" else "k23"}")
include("{REPO}/native/cmake/shared/exl3.cmake")
''')
    subprocess.run(['cmake', '-P', str(script)], check=True, capture_output=True, text=True)
    args = output.read_text().split(';')
    requested = set(args[1::2])
    expected = {profile[0] for profile in tool.build_profiles('spark', geometry)}
    assert requested == expected
    ranges = json.loads((REPO / 'scripts/build/spark-package-ranges.json').read_text())
    assert ranges['entries'][f'{geometry}:exl3']['intermediate'] == tool.GEOMETRIES[geometry][1]


def test_kimi_coordinator_exports_whole_and_tp2_fp32_latent_experts():
    tool = load_tool()
    assert tool.GEOMETRIES["kimik3"] == (3584, 3072, 896, 16)
    assert tool.activation("kimik3") == "situ"
    assert tool.build_profiles("coordinator", "kimik3") == [
        ("rtx-tp1", 3072, 896, 16, "fp32", ["rtx-tp1"]),
        ("rtx-tp2", 1536, 896, 16, "fp32", ["rtx-tp2"]),
    ]
    assert tool.parse_requested_layouts(["rtx-tp2"], "coordinator", "kimik3") == ["rtx-tp2"]
    assert tool.package_capacities("kimik3", "1,16,80,256,1024,4096") == [1, 80, 256, 1024, 4096]
    profiles = tool.build_profiles("spark", "kimik3")
    assert {p[0].split("-")[0] for p in profiles} == {"tp6", "tp7", "tp8"}
    assert ("tp6-width512", 512, 896, 16, "bf16", [f"tp6-rank{rank}" for rank in range(6)]) in profiles


def _manifest(path: Path, role: str = "coordinator") -> None:
    path.write_text(json.dumps({"schema": "cuteafd.exl3-package.v1", "role": role}))


@pytest.fixture()
def recorded(monkeypatch):
    """Replace the strict single-package verifier with a recorder."""
    tool = load_tool()
    calls: list[Path] = []

    def fake_verify(package, revision=None, runtime=None, role=None):
        calls.append(Path(package))
        return {"role": "coordinator", "variants": [1]}

    monkeypatch.setattr(tool, "verify", fake_verify)
    return tool, calls


def test_legacy_flat_root_verifies_the_root_itself(tmp_path, recorded):
    tool, calls = recorded
    _manifest(tmp_path / "manifest.json")
    manifests = tool.verify_root(tmp_path)
    assert calls == [tmp_path]
    assert len(manifests) == 1


def test_nested_family_root_verifies_every_family(tmp_path, recorded):
    tool, calls = recorded
    for family in ("exl3-k23", "exl3-k34"):
        child = tmp_path / family
        child.mkdir()
        _manifest(child / "manifest.json")
    manifests = tool.verify_root(tmp_path)
    assert calls == [tmp_path / "exl3-k23", tmp_path / "exl3-k34"]
    assert len(manifests) == 2


def test_nested_family_root_verifies_mul1_suffix_agreement(tmp_path, monkeypatch):
    tool = load_tool()
    assert tool.package_name("glm", [4, 5]) == "exl3-glm-k45"
    assert tool.package_name("glm", [4, 5], "mul1") == "exl3-glm-k45-mul1"

    def fake_verify(package, revision=None, runtime=None, role=None):
        return json.loads((Path(package) / "manifest.json").read_text())

    monkeypatch.setattr(tool, "verify", fake_verify)
    mcg = tmp_path / "exl3-glm-k45"
    mul1 = tmp_path / "exl3-glm-k45-mul1"
    mcg.mkdir()
    mul1.mkdir()
    (mcg / "manifest.json").write_text(json.dumps({"schema": "cuteafd.exl3-package.v1", "role": "spark"}))
    (mul1 / "manifest.json").write_text(json.dumps({
        "schema": "cuteafd.exl3-package.v1", "role": "spark", "codebook": "mul1",
    }))
    assert len(tool.verify_root(tmp_path)) == 2

    # Installing an MCG manifest into a -mul1 directory (or vice versa) fails closed.
    (mul1 / "manifest.json").write_text(json.dumps({"schema": "cuteafd.exl3-package.v1", "role": "spark"}))
    with pytest.raises(ValueError, match="disagrees with manifest codebook"):
        tool.verify_root(tmp_path)


def test_missing_family_manifest_fails_closed(tmp_path, recorded):
    """A broken sibling must fail the whole root, not be skipped."""
    tool, calls = recorded
    good = tmp_path / "exl3-k23"
    good.mkdir()
    _manifest(good / "manifest.json")
    (tmp_path / "exl3-k34").mkdir()  # no manifest.json
    with pytest.raises(ValueError, match="missing its manifest.json"):
        tool.verify_root(tmp_path)


def test_ambiguous_flat_and_nested_root_is_rejected(tmp_path, recorded):
    tool, _calls = recorded
    _manifest(tmp_path / "manifest.json")
    child = tmp_path / "exl3-k34"
    child.mkdir()
    _manifest(child / "manifest.json")
    with pytest.raises(ValueError, match="ambiguous EXL3 root"):
        tool.verify_root(tmp_path)


def test_unexpected_package_directory_is_rejected(tmp_path, recorded):
    tool, _calls = recorded
    child = tmp_path / "k34-not-a-family"
    child.mkdir()
    _manifest(child / "manifest.json")
    with pytest.raises(ValueError, match="unexpected EXL3 package directory"):
        tool.verify_root(tmp_path)


def test_root_without_any_package_is_an_error(tmp_path, recorded):
    tool, _calls = recorded
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no EXL3 package or family manifest"):
        tool.verify_root(tmp_path)


def test_missing_root_is_an_error(tmp_path, recorded):
    tool, _calls = recorded
    with pytest.raises(ValueError, match="no EXL3 package or family manifest"):
        tool.verify_root(tmp_path / "absent")


def test_build_sh_verifies_the_exported_root():
    text = (REPO / "build.sh").read_text()
    assert 'verify --package "$repo_root/dist/$role/exl3"' in text


def test_build_sh_checksums_real_exl3_manifest_paths():
    """The dist checksum list must not name a flat manifest that never exists."""
    text = (REPO / "build.sh").read_text()
    checksum_block = text.split(">SHA256SUMS", 1)[0].rsplit("\n  sha256sum ", 1)[1]
    assert "coordinator/exl3/manifest.json" not in checksum_block
    assert "spark-expert/exl3/manifest.json" not in checksum_block
    assert '"${dist_exl3_manifests[@]}"' in checksum_block


def test_sm121_object_requires_actual_cuda_target(tmp_path):
    import struct
    tool = load_tool()
    blob = bytearray(64)
    blob[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<H', blob, 18, 190)
    struct.pack_into('<I', blob, 48, 0x06007902)
    path = tmp_path / 'kernel.o'
    path.write_bytes(b'host object prefix' + blob)
    tool.verify_object_target(path, (12, 1))
    with pytest.raises(ValueError, match='target differs'):
        tool.verify_object_target(path, (12, 0))
    struct.pack_into('<I', blob, 48, 0x06007802)
    path.write_bytes(blob)
    with pytest.raises(ValueError, match='target differs'):
        tool.verify_object_target(path, (12, 1))


@pytest.mark.parametrize('geometry', ['glm', 'glmf', 'kimik3', 'step5', 'ml4', 'muse', 'qwen4', 'dsv4p', 'inkling2', 'hy4f', 'hy4', 'ernie55f'])
def test_segments_follow_shipping_spark_layouts_and_native_ingress(geometry):
    tool = load_tool()
    codebook = 'mul1' if geometry in tool.MUL1_ONLY_GEOMETRIES else 'mcg'
    for profile, width, *_ in tool.build_profiles('spark', geometry):
        options = tool.segment_export_options(geometry, 'spark', width, codebook=codebook)
        world = tool.profile_world(profile)
        if geometry in tool.PARTIAL_REPLY_GEOMETRIES:
            # Partial replies merge only on qualified (world, width) layouts: Muse TP4.
            assert options is None
            qualified = tool.segment_export_options(geometry, 'spark', width, world=world, codebook=codebook)
            assert (qualified is not None) == ((geometry, world, width) == ('muse', 4, 1024))
            if qualified is not None:
                assert qualified['row_addresses'] and qualified['warp_specialized'] and qualified['wire_input']
                assert (qualified['tile'], qualified['route_block'], qualified['ws_input_stages']) == ((64, 256, 64, 256), 64, 3)
                assert tool.segment_export_options(geometry, 'spark', width, world=world, compact=True) is None
            continue
        if geometry in tool.FP32_REPLY_GEOMETRIES:
            # FP32 replies merge only on qualified (world, width) layouts: ERNIE TP2,
            # reading BF16 ingress rows (never the K32 wire) and writing FP32 rows.
            assert options is None
            qualified = tool.segment_export_options(geometry, 'spark', width, world=world, codebook=codebook)
            assert (qualified is not None) == ((geometry, world, width) == ('ernie55f', 2, 1024))
            if qualified is not None:
                assert qualified['row_addresses'] and qualified['warp_specialized'] and 'wire_input' not in qualified
                assert (qualified['tile'], qualified['route_block'], qualified['ws_input_stages']) == ((64, 256, 64, 256), 64, 3)
                assert qualified['activation'] == 'situ' and qualified['codebook'] == 'mul1'
                assert tool.segment_export_options(geometry, 'spark', width, world=world, compact=True,
                                                   codebook=codebook) is None
                assert tool.segment_export_options(geometry, 'coordinator', width, world=world, codebook=codebook) is None
            continue
        assert options['row_addresses'] and options['warp_specialized']
        assert options.get('wire_input', False) == (tool.GEOMETRIES[geometry][0] % 512 == 0)
        assert options['hidden'] == tool.GEOMETRIES[geometry][0]
        assert options['route_block'] == 64
        assert width % options['tile'][1] == 0
        assert options['tile'][3] == 256 and tool.GEOMETRIES[geometry][0] % 256 == 0
        if codebook == 'mul1':
            assert options['codebook'] == 'mul1'
            with pytest.raises(ValueError, match='requires --codebook mul1'):
                tool.segment_export_options(geometry, 'spark', width, codebook='mcg')
        else:
            assert 'codebook' not in options
        assert tool.segment_export_options(geometry, 'coordinator', width, codebook=codebook) is None
    # Widths are the stored H128 pitch, not each expert's live column count.
    expected = {'glm': (6, 384), 'hy4': (6, 384), 'inkling2': (4, 640), 'ml4': (5, 1280)}
    qualified = []
    for profile, width, *_ in tool.compact_profiles(geometry, tool.build_profiles('spark', geometry)):
        world = int(profile.split('-')[0][2:])
        compact = tool.segment_export_options(geometry, 'spark', width, compact=True, world=world, codebook=codebook)
        if compact is None:
            continue
        qualified.append((world, width))
        assert compact['row_addresses'] and compact['compact_weights'] and compact['wire_input']
        assert compact['warp_specialized'] and compact['ws_dynamic_tiles']
        assert compact['ws_input_stages'] == 3 and compact['route_block'] == 64
        assert compact['tile'] == (64, 192, 64, 256)
        assert compact.get('codebook', 'mcg') == codebook
        assert compact.get('activation', 'silu') == tool.activation(geometry)
        assert compact.get('swiglu_limit', 10.0) == tool.swiglu_limit(geometry)
    assert qualified == ([expected[geometry]] if geometry in expected else [])
    assert tool.SEGMENT_MAX_ROWS == 8192


def test_segments_package_records_row_address_variant(tmp_path, monkeypatch):
    tool = load_tool()
    monkeypatch.setattr(tool, 'verify_object_target', lambda *args: None)
    directory = 'tp4-rank0/m8192-segments'
    variant = dict(directory=directory, capacity=8192, intermediate=512, experts=256,
                   top_k=8, output_dtype='bf16', bits=[4, 5], row_addresses=True,
                   warp_specialized=True, route_block=64, input_format='e4m3_k32')
    meta = {**variant, 'hidden': 6144, 'compute': [12, 1],
            'requires_route_preparation': False, 'sparkinfer_revision': 'test'}
    destination = tmp_path / directory
    destination.mkdir(parents=True)
    (destination / 'v41_exl3.json').write_text(json.dumps(meta))
    (destination / 'trellis_lut.bin').write_bytes(b'lut')
    (destination / 'libcuteafd_exl3.so').write_bytes(b'library')
    files = {str(path.relative_to(tmp_path)): dict(bytes=path.stat().st_size, sha256=tool.digest(path))
             for path in destination.iterdir()}
    manifest = dict(schema='cuteafd.exl3-package.v1', role='spark', geometry='glm',
                    compute=[12, 1], sparkinfer_revision='test', variants=[variant], files=files)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    assert tool.verify(tmp_path) == manifest
    variant['row_addresses'] = False
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='row-address mismatch'):
        tool.verify(tmp_path)


def test_worker_target_is_explicit_and_failures_are_observed_unordered():
    source = TOOL.read_text()
    assert 'args, target_compute, raw' in source
    assert 'describe_target(tuple(target_compute))' in source
    assert "meta['compute'] != list(target_compute)" in source
    assert 'as_completed(futures)' in source and 'pool.map(' not in source
    assert 'process.kill()' in source and 'process.join()' in source
    assert 'for group in groups:' in source
    assert source.index('for group in groups:') > source.index('process.join(timeout=5)')


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_verification_checks_every_packaged_dso_including_routes(tmp_path):
    import struct
    tool = load_tool()
    files = {}
    for name, compute in [('core.so', 121), ('routes/metadata.so', 120)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = bytearray(64)
        data[:6] = b'\x7fELF\x02\x01'
        struct.pack_into('<H', data, 18, 190)
        struct.pack_into('<I', data, 48, compute << 8)
        path.write_bytes(data)
        files[name] = {'bytes': len(data), 'sha256': tool.digest(path)}
    (tmp_path / 'manifest.json').write_text(json.dumps({
        'schema': 'cuteafd.exl3-package.v1', 'role': 'coordinator',
        'variants': [], 'files': files, 'compute': [12, 1]}))
    with pytest.raises(ValueError, match='metadata.so'):
        tool.verify(tmp_path)


@pytest.mark.parametrize("geometry,profile,bits", [
    ("glm", "tp6-compact-width384", [4, 5]),
    ("glmf", "tp4-width512", [3, 4]),
    ("qwen4", "tp4-compact-width256", [4, 5]),
    ("kimik3", "tp6-width512", [2, 3]),
])
def test_only_measured_spark_decode_profiles_default_to_pure_hint(geometry, profile, bits):
    tool = load_tool()
    measured = [1, 16, 80] if geometry in ("glm", "qwen4") else [1, 80]
    for capacity in measured:
        assert tool.default_decode_schedule(geometry, "spark", profile, capacity, bits) == tool.PURE_EVICT_FIRST
    for capacity in set([1, 16, 80, 256, 1024, 4096]) - set(measured):
        assert tool.default_decode_schedule(geometry, "spark", profile, capacity, bits) is None
    assert tool.default_decode_schedule(geometry, "coordinator", profile, 1, bits) is None
    assert tool.default_decode_schedule(geometry, "spark", profile + "-other", 1, bits) is None
    assert tool.default_decode_schedule(geometry, "spark", profile, 1, [2, 3, 4]) is None


@pytest.mark.parametrize("geometry,bits", [("glm", [4, 5]), ("glmf", [3, 4])])
def test_only_measured_coordinator_capacities_default_to_pure_hint(geometry, bits):
    tool = load_tool()
    for capacity in [1, 16, 80, 256, 1024, 4096]:
        expected = tool.PURE_EVICT_FIRST if capacity in [1, 80] else None
        assert tool.default_decode_schedule(geometry, "coordinator", "rtx-tp2", capacity, bits) == expected
        assert tool.default_decode_schedule(geometry, "coordinator", "rtx-tp1", capacity, bits) is None
        for other_bits in ([2, 3], [3, 4], [4, 5], [3, 4, 5]):
            if other_bits != bits:
                assert tool.default_decode_schedule(geometry, "coordinator", "rtx-tp2", capacity, other_bits) is None


@pytest.mark.parametrize("schedule,allowed", [(None, True), ("l2=2,pf1=0,pf2=0,pdl=1", True),
                                               ("l2=2,pf1=1,pf2=0,pdl=1", False)])
@pytest.mark.parametrize("explicit", [False, True])
def test_compact_package_accepts_only_pure_l2_schedule(tmp_path, monkeypatch, schedule, allowed, explicit):
    tool = load_tool()
    monkeypatch.setattr(tool, "verify_object_target", lambda *args: None)
    suffix = "-hint" if schedule and explicit else ""
    # TP7 shares TP6 width but intentionally has no merged program.
    directory = f"tp7-compact-rank0/m80{suffix}"
    variant = dict(directory=directory, capacity=80, intermediate=384, experts=256,
                   top_k=8, output_dtype="bf16", bits=[4, 5], descriptor_rows=7, native_info_version=3)
    meta = {**variant, "hidden": 6144, "compute": [12, 1], "tile": [64, 128, 64, 128],
            "requires_route_preparation": False, "sparkinfer_revision": "test"}
    if schedule:
        variant["decode_schedule"] = schedule
        if explicit:
            variant["schedule"] = "hint"
        meta["decode_schedule"] = schedule
    dest = tmp_path / directory
    dest.mkdir(parents=True)
    (dest / "v41_exl3.json").write_text(json.dumps(meta))
    (dest / "trellis_lut.bin").write_bytes(b"test")
    (dest / "libcuteafd_exl3.so").write_bytes(b"test")
    files = {str(p.relative_to(tmp_path)): dict(bytes=p.stat().st_size, sha256=tool.digest(p))
             for p in dest.iterdir()}
    manifest = dict(schema="cuteafd.exl3-package.v1", role="spark", geometry="glm",
                    compute=[12, 1], sparkinfer_revision="test", variants=[variant], files=files)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    if allowed:
        assert tool.verify(tmp_path) == manifest
        variant["decode_schedule"] = "mismatched-package-identity"
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="variant decode schedule mismatch"):
            tool.verify(tmp_path)
    else:
        with pytest.raises(ValueError, match="invalid compact geometry or execution contract"):
            tool.verify(tmp_path)


def test_mul1_fails_early_on_older_sparkinfer_pin_while_default_mcg_is_unaffected(tmp_path, monkeypatch):
    import argparse
    from types import SimpleNamespace
    import sys

    before_modules = set(sys.modules)
    try:
        lib_dir = str(REPO / "python" / "tools" / "lib")
        aot_dir = str(REPO / "python" / "tools" / "aot")
        monkeypatch.syspath_prepend(lib_dir)
        monkeypatch.syspath_prepend(aot_dir)
        for mod in ("_pinned_sparkinfer", "_sparkinfer_capabilities", "export_b12x_exl3_aot", "package_exl3_aot"):
            sys.modules.pop(mod, None)

        import _sparkinfer_capabilities
        if _sparkinfer_capabilities.supports_routed_mul1():
            pytest.skip("current SparkInfer pin already provides routed MUL1")

        exporter = importlib.import_module("export_b12x_exl3_aot")
        packager = load_tool()

        # MUL1 fails early before touching CUDA/torch, naming the pin requirement explicitly.
        with pytest.raises(ValueError, match="MUL1 requires a newer SparkInfer pin"):
            exporter.export(tmp_path / "mul1-raw", 512, 256, 1, (4, 5), "auto", codebook="mul1")

        mul1_args = argparse.Namespace(
            output=tmp_path / "exl3-glm-k45-mul1",
            build_dir=tmp_path / "build-mul1",
            role="coordinator",
            geometry="glm",
            bits=[4, 5],
            capacities="1",
            require_layout=["rtx-tp1"],
            tile=[],
            compact_companions=False,
            profile=["rtx-tp1"],
            codebook="mul1",
            cxx="unused",
            cuda_include=tmp_path,
            cuda_libdir=tmp_path,
            cuda_driver=tmp_path / "libcuda.so",
            runtime=tmp_path / "libcute_dsl_runtime.so",
        )
        with pytest.raises(ValueError, match="MUL1 requires a newer SparkInfer pin"):
            packager.build(mul1_args)

        # Default MCG passes capability validation unaffected (stopping only at the stubbed torch check).
        sentinel_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                get_device_properties=lambda _: (_ for _ in ()).throw(RuntimeError("reached_mcg_gpu_probe"))
            )
        )
        monkeypatch.setitem(sys.modules, "torch", sentinel_torch)
        mcg_args = argparse.Namespace(**(vars(mul1_args) | {"output": tmp_path / "exl3-glm-k45", "codebook": "mcg"}))
        with pytest.raises(RuntimeError, match="reached_mcg_gpu_probe"):
            packager.build(mcg_args)
    finally:
        for added in set(sys.modules) - before_modules:
            sys.modules.pop(added, None)


def test_ernie_spark_profiles_return_native_fp32():
    tool = load_tool()
    ordinary = tool.shard_profiles('ernie55f', 'spark')
    compact = tool.compact_profiles('ernie55f', ordinary)
    assert ordinary and compact
    for _, width, _, _, dtype, _ in ordinary + compact:
        assert dtype == 'fp32'
        assert tool.segment_export_options('ernie55f', 'spark', width, codebook='mul1') is None


def test_exl3_m128_cooperative_decode_contract_across_sm120_and_sm121():
    tool = load_tool()
    cmake = (REPO / "native/cmake/shared/exl3.cmake").read_text()
    assert '1;16;80;128;256;1024;2048;2752;4096' in cmake
    exporter_src = (REPO / "python/tools/aot/export_b12x_exl3_aot.py").read_text()
    assert '"decode_capacity": capacity <= 128' in exporter_src
    for geometry in tool.GEOMETRIES:
        caps = tool.package_capacities(geometry, '1,16,80,128,256,1024,2048,2752,4096')
        assert 128 in caps, f'{geometry} missing m128'
        for role in ('coordinator', 'spark'):
            for profile, width, *_ in tool.profiles_for_role(role, geometry):
                assert not tool.warp_specialized(geometry, role, width, 128), (geometry, role, profile)
                assert tool.coordinator_ws_cell(geometry, role, width, 128) is None
                assert tool.spark_ws_cell(geometry, role, width, 128) is None
                assert tool.route_block(geometry, 128, role) == 8
                assert not tool.token_major_rotation(geometry, 128, role)
                if role == 'spark':
                    assert not tool.compact_warp_specialized(geometry, role, width, 128)
    for (geometry, profile, bits), expected in tool.SPARK_DECODE_CELLS.items():
        assert tool.spark_decode_cell(geometry, 'spark', profile, 128, list(bits)) == expected
        assert tool.spark_decode_cell(geometry, 'spark', profile, 256, list(bits)) is None


def test_fitq_syav_prefill_probe_needs_ws_a16_and_fused_ws_a8_support(tmp_path, monkeypatch):
    """#629: the SyAv prefill pin probe requires the WS A16 SyAv step, the fused WS A8 SyAv
    loop, the SyAv INT8 decode and the fused WS A8 schedule; any one missing refuses."""
    import sys

    monkeypatch.syspath_prepend(str(REPO / "python" / "tools" / "lib"))
    sys.modules.pop("_pinned_sparkinfer", None)
    sys.modules.pop("_sparkinfer_capabilities", None)
    import _sparkinfer_capabilities as caps

    kernels = Path("b12x/moe/_shared/kernels/w4a16")
    markers = {
        Path("b12x/gemm/trellis_linear/_fitq.py"): "def fitq_syav_windows_to_s8x4x2(",
        kernels / "mixed_trellis_ws.py": "def _ws_kloop_step_syav(",
        kernels / "fitq_ws_a8.py": "def _ws_kloop_syav_a8(",
        kernels / "mixed_trellis.py": "class FitqWsA8ScratchContract",
    }

    def tree(name, skip=None):
        root = tmp_path / name
        for path, marker in markers.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text("" if path == skip else f"{marker}\n", encoding="utf-8")
        return root

    complete = tree("complete")
    assert caps.supports_routed_fitq_syav_prefill(complete)
    caps.require_routed_fitq_syav_prefill(complete, "fixture")
    for path in markers:
        partial = tree(path.stem, skip=path)
        assert not caps.supports_routed_fitq_syav_prefill(partial), path
        with pytest.raises(ValueError, match="warp-specialized and A8 prefill requires a newer SparkInfer pin"):
            caps.require_routed_fitq_syav_prefill(partial, "fixture")


def test_fitq_q_probe_needs_the_registered_q_widths(tmp_path, monkeypatch):
    """#796: the FITQ Q pin probe accepts a SparkInfer tree whose routed-expert codebook table
    defines `FITQ_Q_WIDTHS` at module level; a tree without it (a commented or indented one
    included) refuses with the pin message. The pinned tree registers it."""
    import sys

    monkeypatch.syspath_prepend(str(REPO / "python" / "tools" / "lib"))
    sys.modules.pop("_pinned_sparkinfer", None)
    sys.modules.pop("_sparkinfer_capabilities", None)
    import _sparkinfer_capabilities as caps

    def tree(name, text):
        root = tmp_path / name
        codebooks = root / "b12x" / "moe" / "_shared" / "trellis_codebooks.py"
        codebooks.parent.mkdir(parents=True)
        codebooks.write_text(text, encoding="utf-8")
        return root

    registered = tree("registered", 'FITQ_CODES = {}\nFITQ_Q_WIDTHS = {1032: "fitq_q3k2"}\n')
    assert caps.supports_routed_fitq_q(registered)
    caps.require_routed_fitq_q(registered, "fixture")
    # A cooperative decoder alone cannot export the Q INT8 siblings.
    with pytest.raises(ValueError, match="SM120 Q kernels"):
        caps.require_routed_fitq_q_a8(registered, "fixture")
    caps.require_routed_fitq_q_a8()
    for name, text in (("absent", "FITQ_CODES = {}\n"), ("commented", "# FITQ_Q_WIDTHS = {}\n"),
                       ("indented", "if True:\n    FITQ_Q_WIDTHS = {}\n")):
        unregistered = tree(name, text)
        assert not caps.supports_routed_fitq_q(unregistered), name
        with pytest.raises(ValueError, match=r"FITQ Q codes .*require a newer SparkInfer pin \(current revision fixture"):
            caps.require_routed_fitq_q(unregistered, "fixture")
    assert not caps.supports_routed_fitq_q(tmp_path / "missing")
    assert caps.supports_routed_fitq_q()

    # #830: Spark Q packages also need the general WS A8 kernel that decodes each tier by its code.
    kernel = registered / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "fitq_ws_a8.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("kind = FITQ_T2 if bits == 2 else FITQ_T3\n", encoding="utf-8")
    assert not caps.supports_routed_fitq_q_spark_a8(registered)
    with pytest.raises(ValueError, match=r"FITQ Q Spark packages require a newer SparkInfer pin \(current revision fixture"):
        caps.require_routed_fitq_q_spark_a8(registered, "fixture")
    kernel.write_text("import struct\n\n\ndef fitq_ws_a8_code(code, bits):\n    return code\n", encoding="utf-8")
    assert caps.supports_routed_fitq_q_spark_a8(registered)
    assert caps.supports_routed_fitq_q_spark_a8()


def test_the_second_six_bit_core_code_needs_its_own_probe(tmp_path, monkeypatch):
    """A tree with the older FITQ cores does not decode fitq_q4k6: only the registered name does."""
    import sys

    monkeypatch.syspath_prepend(str(REPO / "python" / "tools" / "lib"))
    sys.modules.pop("_pinned_sparkinfer", None)
    sys.modules.pop("_sparkinfer_capabilities", None)
    import _sparkinfer_capabilities as caps

    fitq = tmp_path / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
    fitq.parent.mkdir(parents=True)
    for text, expected in (('FITQ_T6 = "fitq_t6"\n', False), ('# FITQ_Q4K6 = "fitq_q4k6"\n', False),
                           ('FITQ_T6 = "fitq_t6"\nFITQ_Q4K6 = "fitq_q4k6"\n', True)):
        fitq.write_text(text, encoding="utf-8")
        assert caps.supports_dense_fitq(tmp_path) and caps.supports_dense_fitq_q4k6(tmp_path) == expected, text
    assert not caps.supports_dense_fitq_q4k6(tmp_path / "missing")


def test_fitq_t2p5_probe_needs_the_registered_t2p5_code(tmp_path, monkeypatch):
    """#631: the t2p5 pin probe accepts a SparkInfer tree whose FITQ registry defines
    `FITQ_T2P5 = "fitq_t2p5"`; a tree without that line (a commented or differently spelled
    one included) refuses, as the current pin does until it moves."""
    import sys

    monkeypatch.syspath_prepend(str(REPO / "python" / "tools" / "lib"))
    sys.modules.pop("_pinned_sparkinfer", None)
    sys.modules.pop("_sparkinfer_capabilities", None)
    import _pinned_sparkinfer as pinned
    import _sparkinfer_capabilities as caps

    def tree(name, text):
        root = tmp_path / name
        fitq = root / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
        fitq.parent.mkdir(parents=True)
        fitq.write_text(text, encoding="utf-8")
        return root

    registered = tree("registered", 'FITQ_T3 = "fitq_t3"\n    FITQ_T2P5 = "fitq_t2p5"  \nFITQ_T4 = "fitq_t4"\n')
    assert caps.supports_routed_fitq_t2p5(registered)
    caps.require_routed_fitq_t2p5(registered, "fixture")
    for name, text in (("absent", 'FITQ_T3 = "fitq_t3"\n'), ("commented", '# FITQ_T2P5 = "fitq_t2p5"\n'),
                       ("quoted", "FITQ_T2P5 = 'fitq_t2p5'\n"), ("other", 'FITQ_T2P5 = "fitq_t25"\n')):
        unregistered = tree(name, text)
        assert not caps.supports_routed_fitq_t2p5(unregistered), name
        with pytest.raises(ValueError, match=r"FITQ t2p5 .*requires a newer SparkInfer pin \(current revision fixture"):
            caps.require_routed_fitq_t2p5(unregistered, "fixture")
    assert not caps.supports_routed_fitq_t2p5(tmp_path / "missing")
    # The pinned tree: refused with the pin message until it registers t2p5.
    pinned_fitq = pinned.SOURCE / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
    if pinned_fitq.is_file():
        registers = any(line.strip() == 'FITQ_T2P5 = "fitq_t2p5"'
                        for line in pinned_fitq.read_text(encoding="utf-8").splitlines())
        assert caps.supports_routed_fitq_t2p5() == registers
        if not registers:
            with pytest.raises(ValueError, match="requires a newer SparkInfer pin"):
                caps.require_routed_fitq_t2p5()
