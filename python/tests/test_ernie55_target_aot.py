"""Target-only export inventory and ABI contracts; no model forward."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import struct
import sys
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from capability_stub import capability_stub  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python/tools/aot"


def dense_inventory(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub())
    monkeypatch.setattr(sys, "path", list(sys.path))
    return runpy.run_path(str(AOT / "export_b12x_dense_trellis_k6_aot.py"))


def test_target_dense_inventory_is_native_mul1(monkeypatch):
    dense = dense_inventory(monkeypatch)
    rows = dense["row_policies"](("ernie55f",))
    keys = {(p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6)) for p in rows}
    expected = {item[1:4] for item in dense["ERNIE55F_SHAPES"]}
    assert len(expected) == 18
    assert len(keys) == len(rows) == 36
    assert keys == {(*shape, bits) for shape in expected for bits in (6, 8)}
    assert all(p["codebook"] == "mul1" for p in rows)
    assert all(k % 128 == n % 128 == 0 for k, n, _, _ in keys)
    assert (4096, 640, 1) in expected
    assert (4096, 576, 1) not in expected
    assert (4096, 1024, 1) in expected  # each independent HCA output group
    assert (4096, 8192, 1) not in expected  # not one widened group
    assert (4096, 4096, 2) in expected  # input-sharded HCA output
    assert (12288, 4096, 1) in expected  # three dSpark taps, projected on each RTX
    assert all(len(f"dense_trellis_k6_{p[member]}".encode("utf-8")) < 128 for p in rows
               for member in ("native_program", "native_input", "output_program", "fused_program") if member in p)
    combined = dense["row_policies"](("kimik3", "glm", "glmf", "step5", "muse", "ml4",
                                      "inkling2", "hy4f", "hy4", "ernie55f"))
    combined_mul1 = {(p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6))
                     for p in combined if p["codebook"] == "mul1"}
    assert keys <= combined_mul1


def read_header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size))


@pytest.mark.skipif(not os.getenv("CUTEAFD_ERNIE55_SNAPSHOT"), reason="requires installed checkpoint metadata")
def test_target_shapes_follow_published_storage(monkeypatch):
    dense = dense_inventory(monkeypatch)
    snapshot = Path(os.environ["CUTEAFD_ERNIE55_SNAPSHOT"])
    expected = {item[1:4] for item in dense["ERNIE55F_SHAPES"]}
    config = json.loads((snapshot / "config.json").read_text())
    assert config["activation_situ_beta"] == 4.0
    assert config["activation_situ_linear_beta"] == 25.0
    for bits in (6, 8):
        index = json.loads((snapshot / f"model.k{bits}.safetensors.index.json").read_text())["weight_map"]
        headers = {}
        metadata = json.loads((snapshot / f"quantize_config.k{bits}.json").read_text())["tensor_storage"]
        actual = set()
        for name, spec in metadata.items():
            if not name.startswith(("model.layers.", "model.mtp.")) or ".experts." in name:
                continue
            assert spec["bits_per_weight"] == bits
            assert spec["mul1_multiplier"] == 2212286765
            k, n = spec["in_features"], spec["stored_out_features"]
            assert spec["side"] == 1
            for tensor, stored in spec["stored_tensors"].items():
                shard = index[tensor]
                if shard not in headers:
                    headers[shard] = read_header(snapshot / shard)
                assert headers[shard][tensor]["shape"] == stored["shape"], tensor
            actual.add((k, n, 1))
            # MLA attention is whole on its owning rank; HCA heads and dense/shared FFNs split.
            if name.endswith((".linear_q_up_proj", ".mlp.gate_proj", ".mlp.up_proj",
                              ".shared_experts.w1", ".shared_experts.w3")) or (
                    name.endswith(".self_attn.gate_proj") and n == 8192):
                actual.add((k, n // 2, 1))
            elif name.endswith((".mlp.down_proj", ".shared_experts.w2")) or (
                    name.endswith(".self_attn.o_proj") and k == 8192):
                actual.add((k // 2, n, 2))
        assert actual == expected


@pytest.mark.skipif(not os.getenv("CUTEAFD_ERNIE55_TARGET_MANIFEST"), reason="requires CPU AOT export receipt")
def test_target_manifest_matches_qualified_components():
    manifest_path = Path(os.environ["CUTEAFD_ERNIE55_TARGET_MANIFEST"])
    manifest = json.loads(manifest_path.read_text())
    prior = Path(os.environ["CUTEAFD_ERNIE55_STANDALONE_MANIFESTS"])
    programs = {p["name"].removeprefix("ernie55f_"): p for p in manifest["programs"]
                if p["family"] == "ernie55f"}
    qualified = {p.stem for p in prior.glob("*.json")} - {"phase_draft"}
    assert set(programs) == qualified | {"mhc_post", "mhc_post_pre"}
    assert len(programs) == 23
    assert manifest["families"]["ernie55f"] == {
        "hidden": 4096, "local_heads": [64, 32], "hca_dim": 512,
        "mla_value_dim": 256, "target_only": True,
    }
    # This receipt is for an explicitly isolated target scope, not a
    # combined release or the bundled dSpark runtime.
    coordinator = manifest["capability"] == [12, 0]
    assert set(manifest["families"]) == ({"ernie55f", "dense_trellis_k6"} if coordinator else {"ernie55f"})
    assert len(manifest["programs"]) == (91 if coordinator else 23)
    assert len({p["name"] for p in manifest["programs"]}) == len(manifest["programs"])
    package = runpy.run_path(str(AOT / "package_exl3_aot.py"))
    for program in manifest["programs"]:
        assert len(program["name"].encode("utf-8")) < 128
        obj = manifest_path.parent / f"{program['name']}.o"
        assert hashlib.sha256(obj.read_bytes()).hexdigest() == program["object_sha256"]
        package["verify_object_target"](obj, manifest["capability"])
        header = (manifest_path.parent / f"{program['name']}.h").read_text()
        module = re.search(r"typedef struct\s*\{\s*cudaLibrary_t module(?:\[(\d+)\])?;", header)
        assert module and int(module[1] or "1") == 1  # native launcher stores one cudaLibrary_t

    if manifest["capability"] == [12, 0]:
        rows = manifest["families"]["dense_trellis_k6"]["row_policies"]
        assert len(rows) == 34
        by_name = {p["name"]: p for p in manifest["programs"]}
        for row in rows:
            for member in ("native_program", "native_input", "output_program"):
                assert f"dense_trellis_k6_{row[member]}" in by_name
            geometry = by_name[f"dense_trellis_k6_{row['native_program']}"]["geometry"]
            for key in ("input_features", "output_features", "sharded_side", "codebook"):
                assert geometry[key] == row[key]
            assert geometry["bits"] == row.get("bits", 6)
    # Post uses the existing shared Flash mHC mix-back ABI at H=4096.
    # It is an additional object; the original target receipt did not export it.
    post = programs["mhc_post"]
    assert post["geometry"]["hidden"] == 4096
    assert [(p["name"], p["dtype"], p["role"], p["shape"]) for p in post["pointers"]] == [
        ("x", "bfloat16", "in", "[rows,4096]"),
        ("residual", "bfloat16", "in", "[rows,4,4096]"),
        ("prev_post", "float32", "in", "[rows,4]"),
        ("prev_comb", "float32", "in", "[rows,4,4]"),
        ("out", "bfloat16", "out", "[rows,4,4096]"),
    ]
    assert [s["name"] for s in post["scalars"]] == ["rows"]
    assert not any(post["scratch_bytes_at_capacity"].values())
    post_pre = programs["mhc_post_pre"]
    assert post_pre["geometry"] == {"hidden": 4096, "eps_outside_sqrt": True, "eps": 1e-6, "sinkhorn_iters": 20}
    assert [(p["name"], p["dtype"], p["role"], p["shape"]) for p in post_pre["pointers"]] == [
        ("x", "bfloat16", "in", "[rows,4096]"),
        ("residual", "bfloat16", "in", "[rows,4,4096]"),
        ("prev_post", "float32", "in", "[rows,4]"),
        ("prev_comb", "float32", "in", "[rows,4,4]"),
        ("fn", "float32", "in", "[16384,24]"),
        ("scale", "float32", "in", "[3]"),
        ("base", "float32", "in", "[24]"),
        ("norm", "bfloat16", "in", "[4096]"),
        ("residual_out", "bfloat16", "out", "[rows,4,4096]"),
        ("post", "float32", "out", "[rows,4]"),
        ("comb", "float32", "out", "[rows,4,4]"),
        ("y", "bfloat16", "out", "[rows,4096]"),
        ("scratch", "float32", "scratch", "[rows,64,25]"),
    ]
    assert [s["name"] for s in post_pre["scalars"]] == ["rows"]
    assert post_pre["scratch_bytes_at_capacity"] == {"scratch": post_pre["capacity_rows"] * 6400}
    for name, program in programs.items():
        if name in ("mhc_post", "mhc_post_pre"):
            continue
        receipt = json.loads((prior / f"{name}.json").read_text())
        assert program["geometry"] == receipt["geometry"]
        assert [(p["name"], p["dtype"].removeprefix("torch."), p["role"]) for p in program["pointers"]] == [
            (name, dtype, role) for name, dtype, _, role in receipt["operands"]]
        assert [(s["name"], s["type"]) for s in program["scalars"]] == [tuple(s) for s in receipt["scalars"]]
        assert program["scratch_bytes_at_capacity"] == {
            key: size * program["capacity_rows"] for key, size in receipt["scratch_per_row"].items()}
        assert (manifest_path.parent / f"{program['name']}.h").is_file()
        assert (manifest_path.parent / f"{program['name']}.o").is_file()
    for heads in (64, 32):
        for dim in (512, 256):
            partial = programs[f"vha_partial_{heads}_{dim}"]
            apply = programs[f"vha_apply_{heads}_{dim}"]
            assert partial["pointers"][2]["shape"] == apply["pointers"][2]["shape"] == f"[rows,16,{dim}]"
            assert partial["pointers"][2]["dtype"] == apply["pointers"][2]["dtype"] == "float32"
            assert ("phase" in {p["name"] for p in apply["pointers"]}) == (dim == 512)


@pytest.mark.skipif(not os.getenv("CUTEAFD_ERNIE55_EXPERT_PACKAGE"), reason="requires CPU EXL3 package receipt")
def test_expert_manifest_preserves_target_geometry():
    package = runpy.run_path(str(AOT / "package_exl3_aot.py"))
    root = Path(os.environ["CUTEAFD_ERNIE55_EXPERT_PACKAGE"])
    target_path = os.getenv("CUTEAFD_ERNIE55_TARGET_MANIFEST")
    revision = json.loads(Path(target_path).read_text())["sparkinfer_revision"] if target_path else None
    manifest = package["verify"](root, revision=revision)
    assert manifest["geometry"] == "ernie55f"
    assert manifest["codebook"] == "mul1"
    role = manifest["role"]
    expected = {dest: width for _, width, _, _, _, destinations in package["build_profiles"](role, "ernie55f")
                for dest in destinations}
    actual = {}
    for variant in manifest["variants"]:
        if "-segments" in variant["directory"]:
            continue
        meta = json.loads((root / variant["directory"] / "v41_exl3.json").read_text())
        assert meta["activation"] == "situ"
        assert meta["bits"] == [4, 5]
        assert meta["hidden"] == 2048
        assert meta["experts"] == 512 and meta["top_k"] == 10
        profile = variant["directory"].split("/")[0]
        if "-compact-" not in profile:
            actual.setdefault(variant["capacity"], {})[profile] = meta["intermediate"]
    assert 1 in actual
    assert all(widths == expected for widths in actual.values())


@pytest.mark.skipif(not os.getenv("CUTEAFD_ERNIE55_SNAPSHOT"), reason="requires installed checkpoint metadata")
def test_target_expert_bytes_follow_published_headers():
    snapshot = Path(os.environ["CUTEAFD_ERNIE55_SNAPSHOT"])
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for name, shard in index.items():
        if name.startswith("model.layers.") and ".experts." in name:
            shards.setdefault(shard, []).append(name)
    total, markers = 0, 0
    for shard, names in shards.items():
        header = read_header(snapshot / shard)
        for name in names:
            entry = header[name]
            low, high = entry["data_offsets"]
            total += high - low
            suffix = name.rsplit(".", 1)[1]
            if suffix == "mul1":
                markers += 1
                assert entry["shape"] == [] and entry["dtype"] == "I32"
            elif suffix == "trellis":
                assert entry["shape"] == [128, 128, 64] and entry["dtype"] == "I16"
            else:
                assert suffix in ("suh", "svh") and entry["shape"] == [2048] and entry["dtype"] == "F16"
    policy = json.loads((ROOT / "scripts/build/spark-package-ranges.json").read_text())["entries"]["ernie55f:exl3"]
    assert markers == 42 * 512 * 3
    assert total == policy["checkpoints"][0]["routed_expert_bytes"]


def test_ordinary_native_projection_export_requirements(monkeypatch):
    dense = dense_inventory(monkeypatch)
    exporter = runpy.run_path(str(AOT / "export_b12x_dsv4_aot.py"))
    # Reuse an existing shared draft projection rather than emit a duplicate.
    factory = exporter["compile_draft_bf16_projection"]
    existing = ("draft_bf16", "k4096_n1024", "bf16_projection", {"max_rows": 2048}, factory)
    work = [existing]
    exporter["append_ernie55_native_projections"](work)
    by_name = {(family, suffix): params for family, suffix, _, params, _ in work}
    assert len(by_name) == len(work)
    shapes = {item[1:4] for item in dense["ERNIE55F_TARGET_SHAPES"]}
    assert (12288, 4096) in exporter["flash_native_bf16_shapes"]()
    assert ("native_attention", "n4096_k12288_m64") not in by_name
    assert ("native_attention", "n4096_k12288_m4096") not in by_name
    assert by_name[("draft_bf16", "k12288_n4096")]["max_rows"] == 4096
    feature = [entry for entry in work if entry[:2] == ("draft_bf16", "k12288_n4096")]
    assert len(feature) == 1 and feature[0][4].args == (12288, 4096, "bf16")
    assert len(by_name) == 4 * len(shapes) + 1
    for k, n, side in shapes:
        suffix = "_f32" if side == 2 else ""
        assert by_name[("draft_bf16", f"k{k}_n{576 if n == 640 else n}{suffix}")]["max_rows"] == 4096
        for capacity in (64, 128, 4096):
            assert by_name[("native_attention", f"n{n}_k{k}_m{capacity}{suffix}")]["max_rows"] == capacity
        assert by_name[("native_attention", f"n{n}_k{k}_m128{suffix}")]["decode_rows"] == 128
    assert work[0][4] is factory  # capacity upgrade preserves its shared implementation
    assert ("draft_bf16", "k4096_n640") not in by_name
    assert ("native_attention", "n576_k4096_m64") not in by_name


def test_ernie55_draft_feature_projection_reuses_shared_capacity(monkeypatch):
    dense_inventory(monkeypatch)
    exporter = runpy.run_path(str(AOT / "export_b12x_dsv4_aot.py"))
    factory = exporter["compile_draft_bf16_projection"]
    for capacity in (64, 128, 1024, 4096):
        work = [("draft_bf16", "k12288_n4096", "bf16_projection", {"max_rows": capacity}, factory)]
        exporter["append_ernie55_native_projections"](work)
        exporter["append_ernie55_native_projections"](work)
        feature = [entry for entry in work if entry[:2] == ("draft_bf16", "k12288_n4096")]
        assert len(feature) == 1 and feature[0][3]["max_rows"] == max(4096, capacity)
        assert feature[0][4] is factory


def test_ernie55_target_programs_export_mhc_post_pre_alongside_mhc_post(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "b12x", ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", ModuleType("b12x.integration"))
    cuteafd = ModuleType("b12x.integration.cuteafd")
    common = ModuleType("b12x.integration.cuteafd._common")
    common.FLASH = "flash_stub"
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", cuteafd)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._common", common)

    class Fn:
        def __init__(self, target):
            self.target = target

        def __call__(self, *args, **kwargs):
            return (self.target, args, kwargs)

    class Stub:
        def __init__(self, prefix):
            self._prefix = prefix

        def __getattr__(self, name):
            return Fn(f"{self._prefix}.{name}")

    for mod in (
        "dsv4_mhc", "ernie55_compressor", "ernie55_context", "ernie55_hca",
        "ernie55_mhc", "ernie55_mla_dsa", "ernie55_output", "ernie55_router",
    ):
        stub = Stub(mod)
        if mod == "ernie55_mla_dsa":
            stub.MLA_KV_CACHES = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
            stub.mla_kv_cache_tag = lambda kind: kind.replace(":", "_")
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{mod}", stub)
        setattr(cuteafd, mod, stub)

    exporter = runpy.run_path(str(AOT / "export_b12x_ernie55_aot.py"))
    items = exporter["programs"](4096, 1048576)
    by_name = {name: (op, params, factory) for name, op, params, factory in items}
    assert len(items) == len(by_name) == 23
    assert by_name["mhc_pre"][0] == "mhc_pre" and by_name["mhc_pre"][2].func.target == "ernie55_mhc.compile_ernie55_mhc_pre_aot"
    assert by_name["mhc_post"][0] == "mhc_post"
    assert by_name["mhc_post_pre"][0] == "mhc_post_pre"
    assert by_name["mhc_post_pre"][1] == {"max_rows": 4096}
    assert by_name["mhc_post_pre"][2].func.target == "ernie55_mhc.compile_ernie55_mhc_post_pre_aot"

    wide = exporter["wide_decode_programs"](128, 1048576)
    wide_by_name = {name: (op, params, factory) for name, op, params, factory in wide}
    assert set(wide_by_name) == {"hca64_m128", "hca32_m128"}
    for stem, heads in (("hca64_m128", 64), ("hca32_m128", 32)):
        assert wide_by_name[stem][1] == {"max_rows": 128, "heads": heads}

    mla_wide = exporter["mla_wide_decode_programs"](128, 1048576)
    mla_wide_names = {(family, stem) for family, stem, *_ in mla_wide}
    assert len(mla_wide) == len(mla_wide_names) == 17
    assert ("ernie55", "index_select_m128") in mla_wide_names
    assert ("ernie55", "context_score_m128") in mla_wide_names
    assert ("ernie55", "context_fold_m128") in mla_wide_names
    assert ("ernie55", "context_partition_m128") in mla_wide_names
    assert ("ernie55", "context_combine_m128") in mla_wide_names
    for tag in ("fp8", "bf16", "i8", "i8_i8", "i4", "i4_i8"):
        assert ("ernie55", f"mla_attention_{tag}_m128") in mla_wide_names
        assert ("ernie55", f"context_partial_{tag}_m128") in mla_wide_names


def test_ernie55_target_manifest_ok_requires_mhc_post_and_mhc_post_pre():
    scopes = runpy.run_path(str(ROOT / "scripts/lib/wip_aot_scopes.py"))
    required_shapes = {
        (4096, 1024, 1), (4096, 512, 1), (4096, 640, 1),
        (1024, 32768, 1), (1024, 16384, 1), (1024, 8192, 1), (1024, 4096, 1),
        (8192, 4096, 1), (4096, 4096, 2), (16384, 4096, 1),
        (4096, 2048, 1), (2048, 4096, 1), (1024, 4096, 2),
        (4096, 14336, 1), (14336, 4096, 1), (4096, 7168, 1), (7168, 4096, 2),
    }
    stems = ["mhc_pre", "mhc_post", "mhc_post_pre", "mhc_head", "swa", "pool", "commit",
             "phase_target", "router", "multimax", "hca64", "hca32", "hca64_m128", "hca32_m128",
             "gate4096", "gate8192", "gate16384",
             *(f"vha_{op}_{heads}_{dim}" for op in ("partial", "apply") for heads in (64, 32) for dim in (512, 256))]
    programs = [{"name": f"ernie55f_{stem}", "family": "ernie55f"} for stem in stems]
    policies = []
    for k, n, side in sorted(required_shapes):
        for bits in (6, 8):
            tag = f"k{k}_n{n}_s{side}_b{bits}"
            policies.append({
                "input_features": k, "output_features": n, "sharded_side": side, "bits": bits, "codebook": "mul1",
                "native_program": tag, "native_input": tag, "output_program": tag,
            })
            programs.append({"name": f"dense_trellis_k6_{tag}", "family": "dense_trellis_k6"})
    manifest = {
        "families": {"ernie55f": {"target_only": True}, "dense_trellis_k6": {"architectures": ["ernie55f"], "row_policies": policies}},
        "programs": programs,
    }
    assert scopes["ernie55_target_manifest_ok"](manifest) is True
    for dropped in ("ernie55f_mhc_post_pre", "ernie55f_mhc_post", "ernie55f_hca64_m128", "ernie55f_hca32_m128"):
        without = {**manifest, "programs": [p for p in programs if p["name"] != dropped]}
        assert scopes["ernie55_target_manifest_ok"](without) is False


def test_ernie55_bms_pages_export_exactly_the_bound_programs(monkeypatch):
    """#418, #482: on the pinned SparkInfer (Wave E), the MLA exports add the BMS pre-pass per
    KV-A stride and, per record, the shared open-page writer and seals, the sparse MLA-DSA reader
    and the ContextSplit decode partial and page gather: the Wave E names and capacities without
    ``*_live`` twins. A pin without the inventory adds none."""
    pytest.importorskip("cutlass")
    monkeypatch.setattr(sys, "path", list(sys.path))
    exporter = runpy.run_path(str(AOT / "export_b12x_ernie55_aot.py"))
    from b12x.integration.cuteafd import ernie55_mla_dsa as mla
    wave_e = {entry["name"]: entry for entry in json.loads(
        (ROOT / "rust/crates/cuteafd-daemon/tests/fixtures/ernie_hy4_bms_programs_32c99937.json").read_text())["programs"]}
    bms = exporter["bms_programs"](mla, 4096)
    names = {f"{family}_{suffix}" for family, suffix, *_ in bms}
    assert names == {name for name in wave_e if name.startswith("ernie55_") and not name.endswith("_live")}
    assert len(names) == 14
    assert {name for name in names if name.startswith("ernie55_context_")} == {
        "ernie55_context_partial_i4m", "ernie55_context_partial_i4m_i8",
        "ernie55_context_gather_i4m", "ernie55_context_gather_i4m_i8"}
    for family, suffix, op, params, _ in bms:
        assert family == "ernie55" and op == suffix and params == {"max_rows": wave_e[f"ernie55_{suffix}"]["capacity_rows"]}
    monkeypatch.delattr(mla, "ernie55_bms_program_inventory")
    assert exporter["bms_programs"](mla, 4096) == []
