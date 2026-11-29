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

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python/tools/aot"


def dense_inventory(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return runpy.run_path(str(AOT / "export_b12x_dense_trellis_k6_aot.py"))


def test_target_dense_inventory_is_native_mul1(monkeypatch):
    dense = dense_inventory(monkeypatch)
    rows = dense["row_policies"](("ernie55f",))
    keys = {(p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6)) for p in rows}
    expected = {item[1:4] for item in dense["ERNIE55F_SHAPES"]}
    assert len(expected) == 17
    assert len(keys) == len(rows) == 34
    assert keys == {(*shape, bits) for shape in expected for bits in (6, 8)}
    assert all(p["codebook"] == "mul1" for p in rows)
    assert all(k % 128 == n % 128 == 0 for k, n, _, _ in keys)
    assert (4096, 640, 1) in expected
    assert (4096, 576, 1) not in expected
    assert (4096, 1024, 1) in expected  # each independent HCA output group
    assert (4096, 8192, 1) not in expected  # not one widened group
    assert (4096, 4096, 2) in expected  # input-sharded HCA output
    assert all("draft" not in p["shape"] for p in rows)
    assert all(len(f"dense_trellis_k6_{p[member]}") < 64 for p in rows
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
            if not name.startswith("model.layers.") or ".experts." in name:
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
    assert set(programs) == qualified | {"mhc_post"}
    assert len(programs) == 22
    assert manifest["families"]["ernie55f"] == {
        "hidden": 4096, "local_heads": [64, 32], "hca_dim": 512,
        "mla_value_dim": 256, "target_only": True,
    }
    # This receipt is for an explicitly isolated target scope, not a
    # combined release or the bundled dSpark runtime.
    coordinator = manifest["capability"] == [12, 0]
    assert set(manifest["families"]) == ({"ernie55f", "dense_trellis_k6"} if coordinator else {"ernie55f"})
    assert len(manifest["programs"]) == (90 if coordinator else 22)
    assert len({p["name"] for p in manifest["programs"]}) == len(manifest["programs"])
    package = runpy.run_path(str(AOT / "package_exl3_aot.py"))
    for program in manifest["programs"]:
        assert len(program["name"].encode("ascii")) < 64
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
    for name, program in programs.items():
        if name == "mhc_post":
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
    shapes = {item[1:4] for item in dense["ERNIE55F_SHAPES"]}
    assert len(by_name) == 3 * len(shapes)
    for k, n, side in shapes:
        suffix = "_f32" if side == 2 else ""
        assert by_name[("draft_bf16", f"k{k}_n{576 if n == 640 else n}{suffix}")]["max_rows"] == 4096
        for capacity in (64, 4096):
            assert by_name[("native_attention", f"n{n}_k{k}_m{capacity}{suffix}")]["max_rows"] == capacity
    assert work[0][4] is factory  # capacity upgrade preserves its shared implementation
    assert ("draft_bf16", "k4096_n640") not in by_name
    assert ("native_attention", "n576_k4096_m64") not in by_name
