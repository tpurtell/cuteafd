"""FITQ 2.0 packages written by MCQ (#1030 C8): plan, writer, metadata, verify, naming and release checks.

These tests hand the writer synthetic ``LinearRecord``s in 2.0 layout (random streams, which every code decodes) and
check what lands on disk; the pinned fork's 2.0 decoder (C2 #1035) decodes them as MCQ's reference does.
"""
import dataclasses
import hashlib
import re
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quantization"))
sys.path.insert(0, str(ROOT / "scripts/lib"))
from mcq import fitq2, fitq2_verify, fitq_reference as reference, journal as journaling, naming, release  # noqa: E402
from mcq.fitq2 import Exact, Linear, LinearRecord  # noqa: E402

SOURCE = ("org/Model-BF16", "0123456789abcdef0123456789abcdef01234567")
NAMES = dict(embedding="model.embed_tokens.weight", experts="mlp.experts", head="lm_head.weight",
             layers="model.layers.")
HIDDEN, INNER, VOCAB = 256, 256, 512


def items(layers=3, experts=4, expert_code="fq4", open_layer=None, core_code="fq6"):
    rows = [Exact("model.embed_tokens.weight", "BF16", (VOCAB, HIDDEN), "embed", -1, role="embedding")]
    for layer in range(layers):
        unit, prefix = f"layer-{layer:02d}", f"model.layers.{layer}."
        rows += [Exact(prefix + "input_layernorm.weight", "BF16", (HIDDEN,), unit, layer),
                 Exact(prefix + "mlp.gate.weight", "F32", (experts, HIDDEN), unit, layer),
                 Exact(prefix + "mlp.gate.e_score_correction_bias", "F32", (experts,), unit, layer)]
        for projection, shape in (("self_attn.q_proj", (HIDDEN, HIDDEN)), ("self_attn.k_proj", (128, HIDDEN)),
                                  ("self_attn.o_proj", (HIDDEN, HIDDEN))):
            rows.append(Linear(f"{prefix}{projection}.weight", core_code, shape, unit, layer, "core", "core"))
        for expert in range(experts):
            code = expert_code
            if open_layer == layer:
                code = "fq3" if expert < experts // 2 else "fq4"
            for part, shape in (("gate_proj", (INNER, HIDDEN)), ("up_proj", (INNER, HIDDEN)),
                                ("down_proj", (HIDDEN, INNER))):
                rows.append(Linear(f"{prefix}mlp.experts.{expert}.{part}.weight", code, shape, unit, layer,
                                   "experts", "expert", open=open_layer == layer))
    rows += [Exact("model.norm.weight", "BF16", (HIDDEN,), "head", -1),
             Linear("lm_head.weight", core_code, (VOCAB, HIDDEN), "head", -1, "core", "head")]
    return rows


def snapshot(tmp_path):
    root = tmp_path / "source"
    root.mkdir(parents=True, exist_ok=True)
    config = dict(model_type="qwen4_moe", architectures=["Synthetic"], num_hidden_layers=3, hidden_size=HIDDEN,
                  quantization_config=dict(quant_method="fp8"))
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text("{}")
    (root / "LICENSE").write_text("license")
    return root


def adapter(tmp_path):
    root = snapshot(tmp_path)
    return SimpleNamespace(source=SimpleNamespace(repo=SOURCE[0], revision=SOURCE[1], snapshot=root),
                           document=json.loads((root / "config.json").read_text()),
                           assets=("tokenizer.json", "LICENSE"), name="synthetic", complete=True)


class Records:
    """Deterministic synthetic encodes in 2.0 layout: one input sign vector per input width, as the fork draws."""

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.signs = {}

    def sign(self, k):
        if k not in self.signs:
            self.signs[k] = self.rng.integers(0, 2 ** 32, k // 32, dtype=np.uint32)
        return self.signs[k]

    def __call__(self, code, shape, **extra):
        n, k = shape
        s_row = (self.rng.random(n, dtype=np.float32) + np.float32(0.5)) * np.float32(1e-2)
        out_signs = self.rng.integers(0, 2 ** 32, n // 32, dtype=np.uint32)
        if code == "plain8":
            return LinearRecord(code, shape, s_row, self.sign(k), out_signs,
                                q=self.rng.integers(0, 256, (n, k), dtype=np.uint8), **extra)
        streams = self.rng.integers(0, 2 ** 32, (k // 16, n // 16, fitq2.CODES[code]["words"]), dtype=np.uint32)
        return LinearRecord(code, shape, s_row, self.sign(k), out_signs, streams=streams, **extra)

    def exact(self, record):
        return self.rng.integers(0, 256, fitq2._nbytes(record["dtype"], record["shape"]), dtype=np.uint8)


def write(tmp_path, plan, *, directory="pkg", records=None, reply_ref=None, decide=None, before_seal=None,
          exact_last=False):
    """Drive the writer as the causal pass does: per unit its exact tensors and matrices in plan order (``exact_last``:
    the matrices first, as encodes may finish before a later lease), then seal."""
    records = records or Records()
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test=directory),
                                 [f"{directory}/{f}" for f in plan.files])
    writer = fitq2.Writer(journal, plan, adapter(tmp_path), directory=directory, provenance=dict(schema="test"))
    written = {}
    try:
        for unit in plan.units:
            if decide and unit in decide:
                plan.decide(decide[unit])
            order = sorted(plan.order, key=lambda n: plan.records[n]["kind"] == "exact") if exact_last else plan.order
            for name in order:
                r = plan.records[name]
                if r["unit"] != unit or r["kind"] == "signs":
                    continue
                if r["kind"] == "exact":
                    writer.exact(unit, name, records.exact(r))
                else:
                    written[name] = records(r["code"], tuple(r["shape"]))
                    writer.linear(unit, name, written[name])
            if before_seal:
                before_seal(unit, writer)
            writer.seal(unit)
            journal.seal(unit)
        result = writer.finalize(reply_ref)
    finally:
        journal.close()
    return tmp_path / "out" / directory, result, written


def small_plan(**options):
    bounds = dict(min_bytes=1, max_bytes=200_000)
    return fitq2.Plan(items(**options), names=NAMES, model_type="qwen4_moe", **bounds)


LOW_CODES = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75")       # #1051: no engine oracle yet


def test_reference_decodes_every_code_like_the_engine_oracle():
    rng = np.random.default_rng(3)
    module = fitq2_verify._oracle()
    assert module is not None
    assert set(fitq2.CODES) == set(fitq2_verify.ORACLE_CODES) | set(LOW_CODES)
    for code in fitq2_verify.ORACLE_CODES:
        words = rng.integers(0, 2 ** 32, (5, fitq2.CODES[code]["words"]), dtype=np.uint32)
        ours = reference.v2_values(words, code)
        assert np.array_equal(ours, fitq2_verify._oracle_values(module, words, code)), code
        assert ours.max() <= {"fq5": 229, "fq5p5": 195, "fq6": 240}.get(code, 57)


@pytest.mark.parametrize("code", LOW_CODES)
def test_reference_decodes_the_codes_below_2_bits_as_the_pinned_fork_does(code):
    """The codes below 2 bits (#1051, no fine bits, 16, 32 or 64 steps a tile) through MCQ's reference and the pinned
    fork's own stream decode, bit for bit, with an all-zero and an all-ones tile among random ones; every value in the
    code's range and the full range reached."""
    import torch
    from mcq import fork
    internal = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2").V2_CODES[code]["internal"]
    stream = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq_stream")
    row = fitq2.CODES[code]
    assert (internal.code_id, internal.words, internal.unit_bits, internal.centre, internal.f_bits) == (
        int(20000 + 100 * row["bits"]), row["words"], row["unit_bits"], row["centre"], 0)
    words = np.random.default_rng(len(code)).integers(0, 2 ** 32, (64, row["words"]), dtype=np.uint32)
    words[0], words[1] = 0, 0xFFFFFFFF
    ours = reference.v2_values(words, code)
    theirs = stream.decode_words(torch.from_numpy(words.astype(np.int64)), internal).numpy()
    assert np.array_equal(ours, theirs) and ours.max() == internal.cmax == 2 * row["centre"]


def test_values_lie_output_major_inside_input_major_tiles():
    words = np.random.default_rng(1).integers(0, 2 ** 32, (4, 2, 48), dtype=np.uint32)   # K = 64, N = 32
    q = reference.v2_codes(words, "fq6", 32, 64)
    values = reference.v2_values(words.reshape(-1, 48), "fq6").reshape(4, 2, 256)
    for kt, nt, p in ((0, 0, 0), (1, 0, 17), (3, 1, 255), (2, 1, 100)):
        assert q[16 * nt + (p >> 4), 16 * kt + (p & 15)] == values[kt, nt, p]


def test_unrotation_inverts_the_signed_hadamard_in_fp64():
    rng = np.random.default_rng(2)
    w = rng.standard_normal((256, 384))
    si, so = np.where(rng.random(384) < 0.5, -1.0, 1.0), np.where(rng.random(256) < 0.5, -1.0, 1.0)
    rotated = reference._hadamard_rows(np.ascontiguousarray((w * so[:, None]).T), 128).T
    rotated = reference._hadamard_rows(np.ascontiguousarray(rotated) * si[None, :], 128)
    back = reference.v2_unrotate(rotated, si, 128, so, 128)
    assert np.allclose(back, w, atol=1e-5)
    words = reference.pack_signs(si)
    assert np.array_equal(reference.sign_bits(words, 384), si)


def test_weights_digest_is_float_free_and_layout_invariant():
    tensors = {"a": dict(kind="packed", unit=fitq2.unit_value("fq6"), parts={"x": "y"}, shard=3, layer=0)}
    other = {"a": dict(tensors["a"], parts={"z": "w"}, shard=0)}
    digests = {"a": "11" * 32}
    assert fitq2.weights_sha256(digests, tensors) == fitq2.weights_sha256(digests, other)
    text = json.dumps(dict(tensor_sha256=digests, tensors={"a": dict(kind="packed", layer=0, unit="3d116618")}),
                      sort_keys=True, separators=(",", ":"))
    assert fitq2.weights_sha256(digests, tensors) == hashlib.sha256(text.encode()).hexdigest()


def test_package_end_to_end(tmp_path):
    plan = small_plan()
    assert len(plan.files) > 3 and set(plan.group.values()) == {"core", "experts"}
    output, result, written = write(tmp_path, plan)
    report = fitq2_verify.verify(output)
    assert report["status"] == "passed" and report["codes"] == ["fq4", "fq6"]
    assert report["decode"][-1]["note"].startswith("the fork's 2.0 decoder was not run")
    assert all(row["comparison"] == "mcq-reference+engine-oracle-exact" for row in report["decode"] if "code" in row)
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    meta = manifest["meta"]
    assert meta["snapshot"] == fitq2.SNAPSHOT and meta["a8_block_size"] == 128 and meta["partial"] is None
    assert "required_features" not in meta and "source_files" not in meta
    assert meta["model"] == dict(model_type="qwen4_moe", config_sha256=hashlib.sha256(
        (tmp_path / "source/config.json").read_bytes()).hexdigest())
    # One input signs record per layer, stack and width; q and k of a layer share theirs.
    q = manifest["tensors"]["model.layers.1.self_attn.q_proj.weight"]
    assert q["sign_in"] == manifest["tensors"]["model.layers.1.self_attn.k_proj.weight"]["sign_in"] == "L1.in.core.k256"
    assert q["parts"] == {"streams": "model.layers.1.self_attn.q_proj.weight.streams",
                          "s_row": "model.layers.1.self_attn.q_proj.weight.s_row",
                          "out_signs": "model.layers.1.self_attn.q_proj.weight.out_signs"}
    assert q["unit"] == fitq2.unit_value("fq6") and q["rot_in"] == q["rot_out"] == 128
    config = json.loads((output / "config.json").read_text())
    assert config["quantization_config"] == fitq2.QUANTIZATION_CONFIG
    addendum = json.loads((output / fitq2.ADDENDUM).read_text())
    assert addendum["base"] == {"weights_sha256": meta["weights_sha256"]} == {"weights_sha256": result["weights_sha256"]}
    assert addendum["source"] == dict(repo=SOURCE[0], revision=SOURCE[1]) and addendum["schema"] == "cuteafd-fitq-v1"
    assert (output / "LICENSE").read_text() == "license" and not (output / fitq2.ERROR_CSV).exists()
    # Every stored stream is the record's own bytes, and the format's digests are the bytes' (written, not checked).
    name = "model.layers.2.mlp.experts.3.down_proj.weight"
    record = manifest["tensors"][name]
    shard = meta["shards"][record["shard"]]
    streams = np.frombuffer(fitq2_verify._read_part(output, shard, record["parts"]["streams"]), "<u4")
    assert np.array_equal(streams, written[name].streams.reshape(-1))
    digest = hashlib.sha256()
    for part in ("out_signs", "s_row", "streams"):
        digest.update(fitq2_verify._read_part(output, shard, record["parts"][part]))
    assert meta["tensor_sha256"][name] == digest.hexdigest()
    assert shard["sha256"] == hashlib.sha256((output / shard["file"]).read_bytes()).hexdigest()
    # Shard headers: minimal space padding to a 256-byte data start, sizes in 16 KiB.
    for row in meta["shards"]:
        raw = (output / row["file"]).read_bytes()
        length = struct.unpack("<Q", raw[:8])[0]
        assert (8 + length) % 256 == 0 and len(raw) % 16384 == 0
        assert len(raw[8:8 + length]) - len(raw[8:8 + length].rstrip(b" ")) < 256


# #1053 ticket (a): run 2's 1.5 bpw layer (fq1p25 + fq1p75 + fq2) in one layer, an expert whose FC1 and FC2 differ,
# a low + standard pair layer and a flat low layer. The Rust planner, pricing and binder read the checked-in copy.
THREE_CODE_LAYERS = (
    (("fq1p25", "fq1p25"), ("fq1p75", "fq1p75"), ("fq2", "fq2"), ("fq2", "fq1p75")),
    (("fq1p25", "fq1p25"), ("fq2", "fq2"), ("fq1p25", "fq1p25"), ("fq2", "fq2")),
    (("fq1p25", "fq1p25"),) * 4,
)
THREE_CODE_FIXTURE = ROOT / "rust/crates/cuteafd-loader-placement/tests/fixtures/fitq2_writer_3code"
THREE_CODE_FILES = ("config.json", "fitq_manifest.json", "model.safetensors.index.json", "cuteafd.json")


def three_code_package(tmp_path):
    """Write the tiny 3-code Qwen4-like package through the real plan and writer, and return its directory and the
    shard headers the Rust fixture rebuilds its shards from."""
    rows = items(layers=len(THREE_CODE_LAYERS), experts=len(THREE_CODE_LAYERS[0]))
    for i, row in enumerate(rows):
        if isinstance(row, Linear) and ".mlp.experts." in row.name:
            layer, rest = row.name.removeprefix("model.layers.").split(".mlp.experts.")
            expert, part = rest.split(".")[:2]
            fc1, fc2 = THREE_CODE_LAYERS[int(layer)][int(expert)]
            rows[i] = dataclasses.replace(row, code=fc2 if part == "down_proj" else fc1)
    plan = fitq2.Plan(rows, names=NAMES, model_type="qwen4_moe", min_bytes=1, max_bytes=200_000)
    output, _, _ = write(tmp_path, plan, directory="three-code")
    shard_headers = {}
    for name in plan.files:
        raw = (output / name).read_bytes()
        length = struct.unpack("<Q", raw[:8])[0]
        shard_headers[name] = dict(bytes=len(raw), data_offset=8 + length, header=raw[8:8 + length].decode("ascii"))
    return output, (json.dumps(shard_headers, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def test_three_code_rust_fixture_is_in_sync(tmp_path):
    """The Rust fixture is this writer's output byte for byte (regenerate with ``CUTEAFD_REGEN_FIXTURES=1``)."""
    output, shard_headers = three_code_package(tmp_path)
    report = fitq2_verify.verify(output)
    assert report["status"] == "passed" and report["codes"] == ["fq1p25", "fq1p75", "fq2", "fq6"]
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    codes = {name: rec["code"] for name, rec in manifest["tensors"].items() if rec["kind"] == "packed"}
    assert {codes[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(4)} == {"fq1p25", "fq1p75", "fq2"}
    assert codes["model.layers.0.mlp.experts.3.up_proj.weight"] == "fq2"
    assert codes["model.layers.0.mlp.experts.3.down_proj.weight"] == "fq1p75"
    if os.environ.get("CUTEAFD_REGEN_FIXTURES") == "1":
        THREE_CODE_FIXTURE.mkdir(parents=True, exist_ok=True)
        for name in THREE_CODE_FILES:
            (THREE_CODE_FIXTURE / name).write_bytes((output / name).read_bytes())
        (THREE_CODE_FIXTURE / "shard_headers.json").write_bytes(shard_headers)
    for name in THREE_CODE_FILES:
        assert (output / name).read_bytes() == (THREE_CODE_FIXTURE / name).read_bytes(), f"{name} drifted"
    assert shard_headers == (THREE_CODE_FIXTURE / "shard_headers.json").read_bytes(), "shard_headers.json drifted"


ROWS_GOLDEN = ROOT / "rust/crates/cuteafd-loader-io/tests/fixtures/fitq2_rows_golden.json"


def payload_words(seed, count):
    """``payload_word`` of the Rust fixture (cuteafd-loader-io ``fitq2::fixture``)."""
    i = np.arange(1, count + 1, dtype=np.uint32)
    x = (i * np.uint32(0x9E3779B1) ^ np.uint32(seed * 0x85EBCA6B & 0xFFFFFFFF)) * np.uint32(0xC2B2AE35)
    return x ^ (x >> np.uint32(15))


def rows_golden():
    """What the engine must decode a head without output rotation to (#1157), from MCQ's reference decoder: one tile's
    codes per code, and the BF16 rows of a ``[128, 256]`` head."""
    n, k = 128, 256
    s_row = np.array([(0.25 + i % 7 * 0.125) * (-1 if i % 5 == 0 else 1) for i in range(n)], np.float32)
    signs = reference.sign_bits(payload_words(21, k // 32), k)
    out = {}
    for code in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"):
        if code == "plain8":
            q = payload_words(22, n * k // 4).astype("<u4").view(np.uint8).reshape(n, k)
        else:
            count = reference.V2_CODES[code][0]
            q = reference.v2_codes(payload_words(22, n * k // 256 * count).reshape(k // 16, n // 16, count), code, n, k)
        weight = reference.v2_unrotate(reference.v2_rotated(q, code, s_row), signs, 128, None, 1)
        bits = weight.view(np.uint32)
        bf16 = ((bits + np.uint32(0x7FFF) + (bits >> np.uint32(16) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        out[code] = dict(tile=q[:16, :16].tobytes().hex(), rows={str(r): bf16[r].tobytes().hex() for r in (0, 17, 127)},
                         sha256=hashlib.sha256(bf16.tobytes()).hexdigest())
    return json.dumps(out, sort_keys=True, indent=1) + "\n"


def test_rust_rows_golden_is_in_sync():
    """The engine's head decoder is checked against these rows (regenerate with ``CUTEAFD_REGEN_FIXTURES=1``)."""
    if os.environ.get("CUTEAFD_REGEN_FIXTURES") == "1":
        ROWS_GOLDEN.write_text(rows_golden())
    assert ROWS_GOLDEN.read_text() == rows_golden(), "fitq2_rows_golden.json drifted"


@pytest.mark.parametrize("code", sorted(fitq2.CODES))
def test_verify_decodes_every_code_as_the_pinned_fork_does(tmp_path, code):
    """Whole matrices of every FITQ 2.0 code through the pinned fork's 2.0 decoder, bit for bit as MCQ's reference and
    the engine oracle decode their sampled tiles."""
    plan = fitq2.Plan(items(layers=1, experts=2, expert_code=code), names=NAMES, model_type="qwen4_moe", min_bytes=1,
                      max_bytes=200_000)
    output, _, _ = write(tmp_path, plan)
    report = fitq2_verify.verify(output, fork_decode=fitq2_verify.fork_decoder())
    rows = [row for row in report["decode"] if row.get("code") == code]
    oracle = code in fitq2_verify.ORACLE_CODES
    assert rows and all(row["comparison"] == ("mcq-reference+engine-oracle-exact+fork-v2-decoder-exact" if oracle else
                                              "mcq-reference+fork-v2-decoder-exact") for row in rows)
    assert all(row.get("note") == (None if oracle else f"the engine oracle has no {code}") for row in rows)
    assert not any("note" in row for row in report["decode"] if row.get("code") != code)


def test_verify_refuses_row_scales_that_are_not_positive_normal(tmp_path):
    output, _, _ = write(tmp_path, small_plan())
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    record = manifest["tensors"]["model.layers.0.mlp.experts.1.up_proj.weight"]
    path, start, _ = fitq2_verify._part_extent(output, manifest["meta"]["shards"][record["shard"]],
                                               record["parts"]["s_row"])
    with path.open("r+b") as file:
        file.seek(start + 4)
        file.write(bytes(4))
    with pytest.raises(fitq2_verify.Problems, match=r"experts.1.up_proj.weight: s_row must hold positive normal FP32"):
        fitq2_verify.verify(output)


def test_resharding_keeps_the_weights_digest(tmp_path):
    split, whole = small_plan(), fitq2.Plan(items(), names=NAMES, model_type="qwen4_moe")
    assert len(whole.files) == 2 < len(split.files)       # one file per stack (core, experts) at the default sizes
    many = write(tmp_path / "a", split)[1]
    few = write(tmp_path / "b", whole)[1]
    assert many["weights_sha256"] == few["weights_sha256"]
    assert fitq2_verify.verify(tmp_path / "b/out/pkg")["shards"] == 2


def layout_items():
    """``items`` with a PLE-style table in layer 1 and a drafter unit after the head: native tensors (one of them large)
    and routed experts of its own, as Qwen4's MTP has."""
    rows = items()
    at = max(i for i, item in enumerate(rows) if item.unit == "layer-01") + 1
    table = Exact("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", (VOCAB, HIDDEN),
                  "layer-01", 1, "tables", "table")
    rows[at:at] = [table]
    rows += [Exact("mtp.norm.weight", "BF16", (HIDDEN,), "mtp", 3, "mtp"),
             Linear("mtp.fc_hidden.weight", "fq6", (HIDDEN, 2 * HIDDEN), "mtp", 3, "core", "core"),
             Linear("mtp.layers.0.self_attn.q_proj.weight", "fq6", (HIDDEN, HIDDEN), "mtp", 3, "core", "core")]
    rows += [Linear(f"mtp.layers.0.mlp.experts.{e}.{part}.weight", "fq4", shape, "mtp", 3, "mtp", "expert")
             for e in range(2) for part, shape in (("gate_proj", (INNER, HIDDEN)), ("down_proj", (HIDDEN, INNER)))]
    return rows


def test_files_follow_the_layout_rule(tmp_path):
    """TJ's rule: per layer (drafter included) the routed experts in one file and the core, native tensors with the
    encoded matrices, in one file; files hold several whole layers; stacks never mix; each table in its own stack."""
    plan = fitq2.Plan(layout_items(), names=NAMES, model_type="qwen4_moe", min_bytes=1, max_bytes=300_000)
    expert = {n for n, r in plan.records.items() if r["role"] == "expert"}
    spans = {}
    for name, r in plan.records.items():
        stack = "tables" if r["stack"] == "tables" else "experts" if name in expert or (
            r["kind"] == "signs" and r["stack"] in ("experts", "mtp")) else "core"
        key = r["layer"] if r["layer"] >= 0 else r["unit"]
        spans.setdefault((stack, key), set()).add(plan.shard_of[name])
    assert all(len(files) == 1 for files in spans.values()), spans
    assert spans["core", 3] != spans["experts", 3]                     # the drafter's core and experts never share
    assert plan.records["mtp.fc_hidden.weight"]["sign_in"] == f"L3.in.core.k{2 * HIDDEN}"
    assert plan.records["mtp.layers.0.self_attn.q_proj.weight"]["sign_in"] == f"L3.in.core.k{HIDDEN}"
    assert plan.records["mtp.layers.0.mlp.experts.0.gate_proj.weight"]["sign_in"] == f"L3.in.mtp.k{HIDDEN}"
    assert spans["core", "embed"] and spans["core", "head"]
    for filename in plan.files:
        names = [n for n in plan.records if plan.shard_of[n] == filename]
        group = plan.group[filename]
        if group in ("experts", "mtp"):
            assert all(n in expert or plan.records[n]["kind"] == "signs" for n in names), filename
        elif group == "tables":
            assert all(plan.records[n]["role"] == "table" for n in names), filename
        else:
            assert group == "core" and not any(n in expert for n in names), filename
        for slot in plan.slots[filename]:
            if slot.nbytes >= 256 or slot.field in ("streams", "s_row"):
                assert slot.offset % 256 == 0, slot
    assert "native" not in plan.group.values()
    layers = [{plan.records[n]["layer"] for n in plan.records if plan.shard_of[n] == f and plan.records[n]["layer"] >= 0}
              for f in plan.files if plan.group[f] == "core"]
    assert max(map(len, layers)) > 1                                       # files hold several whole layers
    # A unit's exact tensors may arrive after its encodes: they wait in its tail. The package verifies as laid out.
    output, _, _ = write(tmp_path, plan, exact_last=True)
    report = fitq2_verify.verify(output)
    assert report["status"] == "passed" and set(report["groups"]) == {"core", "experts", "mtp", "tables"}


def test_verify_refuses_a_layer_core_in_several_shards(tmp_path, monkeypatch):
    """A layer's core across shards (as the old native/core split had it) breaks the rule, as does an expert shard
    holding core."""
    monkeypatch.setattr(fitq2.file_layout, "pack_stack", lambda sizes, **bounds: [[name] for name in sizes])
    output, _, _ = write(tmp_path / "split", fitq2.Plan(items(layers=1, experts=1), names=NAMES,
                                                        model_type="qwen4_moe"))
    with pytest.raises(fitq2_verify.Problems, match=r"file layout: .*core \('layer', 0\) spans"):
        fitq2_verify.verify(output)
    monkeypatch.undo()
    output, _, _ = write(tmp_path / "mixed", small_plan())
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    for row in manifest["meta"]["shards"]:
        row["group"] = "experts" if row["group"] == "core" else row["group"]
    (output / fitq2.MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(fitq2_verify.Problems, match=r"file layout: .*\(core\) sits in a experts shard"):
        fitq2_verify.verify(output)


def test_verify_parses_each_shard_header_once_and_reports_progress(tmp_path, monkeypatch):
    plan = small_plan(layers=3, experts=8)
    output, _, _ = write(tmp_path, plan)
    calls = {}
    real = fitq2_verify.read_header

    def counted(path):
        calls[Path(path).name] = calls.get(Path(path).name, 0) + 1
        return real(path)

    monkeypatch.setattr(fitq2_verify, "read_header", counted)
    steps = []
    monkeypatch.setattr(fitq2_verify, "PROGRESS_RECORDS", 16)
    report = fitq2_verify.verify(output, progress=steps.append)
    assert report["status"] == "passed" and report["records"] >= 100 and report["shards"] == len(plan.files)
    # One read for the shard check, one for every later part read: never one per record.
    assert set(calls) == set(plan.files) and max(calls.values()) <= 2, calls
    assert steps[:2] == ["manifest", "records"] and "row scales" in steps and "file layout" in steps
    assert any(step.startswith("row scales ") and "/" in step for step in steps)


def test_finish_reports_progress_to_the_journal(tmp_path):
    """Hashing the shards is progress: the stall watchdog holds the finish to it, never to the last seal."""
    write(tmp_path, small_plan())
    progress = json.loads((tmp_path / "journal/progress.json").read_text())
    assert progress["phase"] == journaling.FINISH and progress["step"].startswith("sha256 model-")


def test_a_mix_decides_codes_in_place(tmp_path):
    plan = small_plan(open_layer=1)
    mixed = sorted(plan.mixed_files)
    assert mixed and plan.undecided
    swap = {n: ("fq4" if plan.records[n]["code"] == "fq3" else "fq3") for n in plan.undecided}
    with pytest.raises(ValueError, match="change the size"):
        plan.decide({n: "fq4" for n in plan.undecided})
    assert plan.undecided
    output, _, _ = write(tmp_path, plan, decide={"layer-01": swap})
    report = fitq2_verify.verify(output)
    assert report["codes"] == ["fq3", "fq4", "fq6"]
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    assert manifest["tensors"]["model.layers.1.mlp.experts.0.gate_proj.weight"]["code"] == "fq4"
    assert manifest["tensors"]["model.layers.1.mlp.experts.3.up_proj.weight"]["code"] == "fq3"


def test_dead_outputs_must_reconstruct_to_zero(tmp_path):
    """A 2.0 output sign cannot be 0, so a dead output is stored only when it decodes to exactly 0. plain8 can say so
    (u = 128 for a whole 128-row block); a random trellis block, or fq4's half-integer centre, never does."""
    name = "model.layers.0.self_attn.q_proj.weight"
    plan = fitq2.Plan([Linear(name, "plain8", (256, 256), "layer-00", 0, "core", "core")], names=NAMES,
                      model_type="qwen4_moe")
    records = Records()
    base = records("plain8", (256, 256))
    q = base.q.copy()
    q[:128] = 128
    dead = LinearRecord("plain8", (256, 256), base.s_row, base.sign_in, base.out_signs, q=q,
                        dead_outputs=tuple(range(128)))
    assert plan.files == ["model.safetensors"]
    output, _, _ = write(tmp_path, plan, records=lambda code, shape: dead)
    addendum = json.loads((output / fitq2.ADDENDUM).read_text())
    assert addendum["provenance"]["dead_outputs"] == {name: 128}
    fitq2_verify.verify(output)
    q[1:128] = base.q[1:128]          # one dead row in a live block: the output Hadamard spreads the block into it
    with pytest.raises(ValueError, match=r"dead output rows \[0\] do not reconstruct to exactly 0"):
        fitq2._require_zero_rows(name, "plain8", q, base.s_row, base.sign_in, base.out_signs, [0], 256, 256)
    for code in ("fq6", "fq4"):
        record = records(code, (256, 256))
        with pytest.raises(ValueError, match="do not reconstruct to exactly 0"):
            fitq2._require_zero_rows(name, code, record.streams, record.s_row, record.sign_in, record.out_signs,
                                     list(range(128)), 256, 256)


def test_writer_refuses_what_the_engine_would(tmp_path):
    plan = small_plan()
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test=1),
                                 [f"pkg/{f}" for f in plan.files])
    writer = fitq2.Writer(journal, plan, adapter(tmp_path), directory="pkg", provenance={})
    records = Records()
    name = "model.layers.0.self_attn.q_proj.weight"
    good = records("fq6", (HIDDEN, HIDDEN))
    with pytest.raises(ValueError, match="belongs to layer-00"):
        writer.linear("layer-01", name, good)
    with pytest.raises(ValueError, match="arrived as fq4"):
        writer.linear("layer-00", name, records("fq4", (HIDDEN, HIDDEN)))
    with pytest.raises(ValueError, match="not the fq6 default"):
        writer.linear("layer-00", name, LinearRecord("fq6", good.shape, good.s_row, good.sign_in, good.out_signs,
                                                     streams=good.streams, unit=0.0355))
    bad = good.s_row.copy()
    bad[5] = np.float32(1e-40)
    with pytest.raises(ValueError, match="finite and normal"):
        writer.linear("layer-00", name, LinearRecord("fq6", good.shape, bad, good.sign_in, good.out_signs,
                                                     streams=good.streams))
    with pytest.raises(ValueError, match="out of the planned order"):      # k_proj lies after q_proj
        writer.linear("layer-00", "model.layers.0.self_attn.k_proj.weight", records("fq6", (128, HIDDEN)))
    journal.close()


def test_writer_refuses_differing_signs_in_one_group(tmp_path):
    plan = small_plan()
    records = Records()

    class Other(Records):
        def __call__(self, code, shape, **extra):
            record = records(code, shape, **extra)
            if shape == (128, HIDDEN) and code == "fq6":       # k_proj: same group as q_proj, other signs
                return LinearRecord(code, shape, record.s_row, ~record.sign_in, record.out_signs,
                                    streams=record.streams)
            return record

    with pytest.raises(ValueError, match="differ from the rest of sign group L0.in.core.k256"):
        write(tmp_path, plan, records=Other())


def test_verify_checks_metadata_never_hashes_or_exact_bytes(tmp_path):
    output, _, _ = write(tmp_path, small_plan())
    path = output / fitq2.MANIFEST
    text = path.read_bytes()
    root = json.loads(text)
    # No canonical form, no signature, no weights_sha256 recomputation (TJ): a re-indented manifest with a stale
    # signature and a changed record still verifies; the writer wrote them, verify does not recompute them.
    root["tensors"]["lm_head.weight"]["role"] = "hed"
    root["meta"]["signature"] = "f" * 64
    path.write_text(json.dumps(root, indent=2))
    assert fitq2_verify.verify(output)["status"] == "passed"
    # The digest fields are typed, and the addendum's base binds to the manifest's stored weights_sha256 string.
    for bad in ("x" * 64, 5, None):
        path.write_text(json.dumps(dict(root, meta=dict(root["meta"], weights_sha256=bad))))
        with pytest.raises(fitq2_verify.Problems, match="meta.weights_sha256 must be 64 hex"):
            fitq2_verify.verify(output)
    path.write_text(json.dumps(dict(root, meta=dict(root["meta"], signature="nope"))))
    with pytest.raises(fitq2_verify.Problems, match="meta.signature must be 64 hex"):
        fitq2_verify.verify(output)
    path.write_bytes(text)
    addendum = output / fitq2.ADDENDUM
    document = json.loads(addendum.read_text())
    addendum.write_text(json.dumps(dict(document, base=dict(weights_sha256="0" * 64))))
    with pytest.raises(fitq2_verify.Problems, match="base.weights_sha256 is not the manifest's"):
        fitq2_verify.verify(output)


def test_reply_ref_goes_in_the_addendum(tmp_path):
    import torch
    from mcq import reply_ref
    from mcq.mc_package import mc_manifest
    source = dict(repo=SOURCE[0], revision=SOURCE[1])
    tensors = {}
    for layer in (0, 1, 2):
        mean, rows = mc_manifest.reply_ref_tensors(layer)
        tensors[mean], tensors[rows] = torch.zeros(4, INNER), torch.ones(4, dtype=torch.int32)
    data = reply_ref._safetensors_bytes(tensors, mc_manifest.reply_ref_metadata(source))
    sidecar = tmp_path / reply_ref.SIDECAR
    sidecar.write_bytes(data)
    entry = reply_ref.manifest_entry(hashlib.sha256(data).hexdigest(), source=source, layers=[0, 1, 2], experts=4,
                                     intermediate=INNER, dataset=dict(repo_id="org/panel", revision="r",
                                                                      sha256sums_sha256="1" * 64),
                                     tokens=10, commit="a" * 40)
    output, result, _ = write(tmp_path, small_plan(), reply_ref=(entry, sidecar))
    assert reply_ref.SIDECAR in result["metadata_files"]
    report = fitq2_verify.verify(output)
    assert report["addendum"]["reply_ref"] == dict(file=reply_ref.SIDECAR, layers=3)
    assert json.loads((output / fitq2.ADDENDUM).read_text())["reply_ref"] == entry
    # Attached later to a package made without it: the base files stay byte for byte.
    later, _, _ = write(tmp_path / "later", small_plan())
    before = {f.name: f.read_bytes() for f in later.iterdir() if f.name != fitq2.ADDENDUM}
    store = tmp_path / "store"
    store.mkdir()
    (store / reply_ref.SIDECAR).write_bytes(data)
    (store / reply_ref.RECEIPT).write_text(json.dumps(dict(entry=entry)))
    assert reply_ref.attach(later, store) == dict(package=str(later), layers=3)
    assert {f.name: f.read_bytes() for f in later.iterdir() if f.name not in (fitq2.ADDENDUM, reply_ref.SIDECAR)} \
        == before
    assert fitq2_verify.verify(later)["addendum"]["reply_ref"]["layers"] == 3
    other = dict(entry, layers=[0, 1])
    with pytest.raises(fitq2_verify.Problems, match="sidecar tensors"):
        fitq2.attach_reply_ref(later, other, store / reply_ref.SIDECAR)


def test_fp8_engram_tables_join_a_finished_package(tmp_path):
    """They come from the package's own BF16 tables; the base, its index and a reply reference stay as they are."""
    import torch
    from safetensors.torch import save_file
    from mcq import engram_fp8
    original = tmp_path / f"models--{SOURCE[0].replace('/', '--')}" / "snapshots" / SOURCE[1]
    original.mkdir(parents=True)
    rows = {1: 19, 2: 7}
    (original / "config.json").write_text(json.dumps(dict(model_type="hy_v4_flash", text_config=dict(
        engram_layer_ids=[2, 3], engram_layer_head_vocab_sizes={str(n + 1): [[count]] for n, count in rows.items()}))))
    tables = {engram_fp8.TENSOR.format(n): torch.randn(count, 96).to(torch.bfloat16) for n, count in rows.items()}
    save_file(tables, original / "model.safetensors")
    store = tmp_path / "store"
    engram_fp8.write(original, store)
    data = {tuple(table.shape): table.view(torch.uint8).numpy().reshape(-1) for table in tables.values()}

    class WithTables(Records):
        def exact(self, record):
            return data[tuple(record["shape"])] if tuple(record["shape"]) in data else super().exact(record)

    def package(name, records):
        entries = [Exact(engram_fp8.TENSOR.format(n), "BF16", (count, 96), f"layer-{n:02d}", n, "tables", "table")
                   for n, count in rows.items()]
        entries = sorted(items() + entries, key=lambda item: item.layer if item.layer >= 0 else 99 * (item.unit == "head"))
        plan = fitq2.Plan(entries, names=NAMES, model_type="qwen4_moe", min_bytes=1, max_bytes=200_000)
        return write(tmp_path / name, plan, records=records)[0]

    ours = package("ours", WithTables())
    before = {f.name: f.read_bytes() for f in ours.iterdir()}
    engram_fp8.attach(store, ours)
    added = {f"engram-fp8-layer-{n:02d}-part-00000.safetensors" for n in rows}
    after = {f.name: f.read_bytes() for f in ours.iterdir()}
    assert after.keys() - before.keys() == added
    assert {name for name in before if after[name] != before[name]} == {fitq2.ADDENDUM}
    old, new = json.loads(before[fitq2.ADDENDUM]), json.loads(after[fitq2.ADDENDUM])
    entry = new.pop("engram_fp8")
    assert new == old and entry["source"] == old["source"]
    assert fitq2_verify.verify(ours)["addendum"]["engram_fp8"] == dict(layers=2, parts=2)
    assert {layer: row["of"] for layer, row in engram_fp8.check(original, ours).items()} == rows

    # Another model's tables, by their bytes and by their origin; nothing is copied.
    other = package("other", Records())
    with pytest.raises(fitq2_verify.Problems, match="made from another model.layers.1.engram_layer"):
        engram_fp8.attach(store, other)
    renamed = json.loads((store / engram_fp8.MANIFEST).read_text())
    renamed["source"]["revision"] = "b" * 40
    (tmp_path / "renamed").mkdir()
    (tmp_path / "renamed" / engram_fp8.MANIFEST).write_text(json.dumps(renamed))
    with pytest.raises(fitq2_verify.Problems, match="not made from the package's source"):
        engram_fp8.attach(tmp_path / "renamed", other)
    assert not list(other.glob("engram*")) and "engram_fp8" not in json.loads((other / fitq2.ADDENDUM).read_text())

    # Attached again nothing changes, and no table is taken from a package that contradicts itself.
    engram_fp8.attach(store, ours)
    assert {f.name: f.read_bytes() for f in ours.iterdir()} == after
    split = json.loads(after[fitq2.ADDENDUM])
    split["engram_fp8"]["source"]["revision"] = "b" * 40
    (ours / fitq2.ADDENDUM).write_text(json.dumps(split))
    fresh = package("fresh", WithTables())
    for use in (lambda: engram_fp8.attach(ours, fresh), lambda: engram_fp8.check(original, ours)):
        with pytest.raises(ValueError, match=f"engram_fp8 was made from .*{'b' * 40}.*, the package from .*{SOURCE[1]}"):
            use()
    (ours / fitq2.ADDENDUM).write_bytes(after[fitq2.ADDENDUM])

    # Stopped after the first table, run again.
    first, second = (f"engram-fp8-layer-{n:02d}-part-00000.safetensors" for n in rows)
    good = (store / second).read_bytes()
    (store / second).write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    was = {f.name for f in fresh.iterdir()}
    with pytest.raises(ValueError, match=f"{second} has SHA256"):
        engram_fp8.attach(store, fresh)
    assert {f.name for f in fresh.iterdir()} == was | {first}
    assert "engram_fp8" not in json.loads((fresh / fitq2.ADDENDUM).read_text())
    (store / second).write_bytes(good)
    (fresh / second).write_bytes(b"other")
    with pytest.raises(ValueError, match=f"{second} is there with other content"):
        engram_fp8.attach(store, fresh)
    (fresh / second).unlink()
    engram_fp8.attach(store, fresh)
    assert {f.name for f in fresh.iterdir()} == was | added
    assert fitq2_verify.verify(fresh)["addendum"]["engram_fp8"] == dict(layers=2, parts=2)

    # What the verifier finds in a finished package.
    first = ours / "engram-fp8-layer-01-part-00000.safetensors"
    whole = first.read_bytes()
    for damage, match in ((lambda: first.write_bytes(whole[:-1]), "tensors end at"), (first.unlink, "is missing"),
                          (lambda: first.write_bytes(whole.replace(b"row_start", b"row_stort")), "layout or first row")):
        damage()
        with pytest.raises(fitq2_verify.Problems, match=match):
            fitq2_verify.verify(ours)
        first.write_bytes(whole)
    assert fitq2_verify.verify(ours)["status"] == "passed"


def test_names_and_release_checks(tmp_path):
    for repo, bits, widths, name in (
            ("Qwen/Qwen4-35B-A3B", 4, None, "Qwen4-35B-A3B-FITQ2-K4"),
            ("Qwen/Qwen4-35B-A3B", 1.25, None, "Qwen4-35B-A3B-FITQ2-K1.25"),
            ("Qwen/Qwen4-35B-A3B", 0.5, None, "Qwen4-35B-A3B-FITQ2-K0.5"),
            ("Qwen/Qwen4-35B-A3B", 3, (2, 4), "Qwen4-35B-A3B-FITQ2-3bpw"),
            ("Qwen/Qwen4-35B-A3B", 1.5, (1, 2), "Qwen4-35B-A3B-FITQ2-1.5bpw"),
            ("Qwen/Qwen4-35B-A3B", 0.75, (0.5, 1), "Qwen4-35B-A3B-FITQ2-0.75bpw"),
            ("org/NemoChonk-Flash-422B-A24B-Preview-BF16", 2.75, (2, 3),
             "NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw")):
        assert naming.package_name(repo, "fitq2", bits, mc=False, widths=widths) == name
    with pytest.raises(ValueError, match="no MC views"):
        naming.package_name("Qwen/Qwen4-35B-A3B", "fitq2", 4, mc=True)
    with pytest.raises(ValueError, match="no MC views"):
        naming.package_name("Qwen/Qwen4-35B-A3B", "fitq2", 4, mc=False, refit=True)
    for bad in (0, -1, float("nan"), float("inf"), True, "2.5", None, 1e-7):
        with pytest.raises(ValueError, match="invalid codebook or expert width"):
            naming.package_name("Qwen/Qwen4-35B-A3B", "fitq2", bad, mc=False, widths=(1, 2))
    good = ("Model-FITQ2-K4", "Model-FITQ2-K1.25", "Model-FITQ2-K0.5", "Model-FITQ2-3bpw", "Model-FITQ2-2.75bpw",
            "Model-FITQ2-1.5bpw", "Model-FITQ2-0.75bpw")
    refused = ("Model-FITQ2-K4-MC", "Model-FITQ2-3bpw-MC", "Model-FITQ2-K4-REFIT", "Model-FITQ-K4", "Model-FITQ-K3-4M3P25",
               "Model-FITQ2-K2P5", "Model-FITQ2-K1.50", "Model-FITQ2-2.50bpw", "Model-FITQ2-3.bpw", "Model-FITQ2-.5bpw",
               "Model-FITQ2-0bpw", "Model-FITQ2-K0", "Model-FITQ2-bpw", "Model-FITQ2-3", "Model-FITQ2-3BPW",
               "Model-FITQ2-1.5.5bpw", "Model-FITQp-K4")
    output, _, _ = write(tmp_path, small_plan(), directory="Model-FITQ2-K4")
    for name in good:
        assert re.fullmatch(naming.fitq2_name_pattern("Model"), name), name
    for name in refused:
        assert not re.fullmatch(naming.fitq2_name_pattern("Model"), name), name
        with pytest.raises(fitq2_verify.Problems, match="package name"):
            fitq2_verify.verify(output, name=name)
    assert fitq2_verify.verify(output, name="Model-FITQ2-K4")["name"] == "Model-FITQ2-K4"
    assert fitq2_verify.verify(output, name="Model-FITQ2-2.75bpw")["name"] == "Model-FITQ2-2.75bpw"
    card = tmp_path / "card.md"
    front = ("---\nlibrary_name: cuteafd\nbase_model: {base}\nlicense: apache-2.0\ntags:\n{tags}---\n\n"
             "**Loading it needs CuteAFD's FITQ 2.0 loader.**\n\n**Engine fidelity is not measured yet.**\n")
    card.write_text(front.format(base=SOURCE[0], tags="- fitq\n- fitq2\n- mixture-of-experts\n"))
    release.check_card(card, output, "Model-FITQ2-K4")
    release.check_card(card, output, "Model-FITQ2-0.75bpw")
    for name in refused:
        with pytest.raises(release.Refused, match="no -MC"):
            release.check_card(card, output, name)
    card.write_text(front.format(base="org/Other", tags="- fitq\n- fitq2\n- mixture-of-experts\n"))
    with pytest.raises(release.Refused, match="base_model"):
        release.check_card(card, output, "Model-FITQ2-K4")
    card.write_text(front.format(base=SOURCE[0], tags="- exl3\n- mixture-of-experts\n"))
    with pytest.raises(release.Refused, match="fitq"):
        release.check_card(card, output)
    release.check_card(card)        # an MC package's card keeps the exl3 tag


def test_finished_checkpoint_is_never_overwritten(tmp_path):
    plan = small_plan()
    write(tmp_path, plan)
    journal = journaling.Journal(tmp_path / "journal2", tmp_path / "out", dict(test="again"),
                                 [f"pkg/{f}" for f in plan.files])
    with pytest.raises(ValueError, match="refusing to overwrite"):
        fitq2.Writer(journal, plan, adapter(tmp_path), directory="pkg", provenance={})
    journal.close()


class StubAdapter:
    """An adapter's planning surface (units, read plans, roles, modules): two decoder layers, a head, an MTP unit."""

    def __init__(self, tmp_path):
        from mcq.adapters import Module
        from mcq.source import Extent, ReadUnit
        self.source = adapter(tmp_path).source
        self.document, self.assets, self.name, self.complete, self.layers = dict(model_type="qwen4_moe"), (), "stub", \
            True, 2
        self._units = ["embed", "layer-00", "layer-01", "head", "mtp"]
        self.inventory, self.roles, self.reads, self.mods = {}, {}, {}, {}

        def extent(name, dtype, shape, role):
            self.inventory[name], self.roles[name] = SimpleNamespace(dtype=dtype, shape=shape), role
            return Extent(name, "model.safetensors", 0, fitq2._nbytes(dtype, shape), dtype, tuple(shape))

        self.reads["embed"] = [ReadUnit("embed", (extent("model.embed_tokens.weight", "BF16", [VOCAB, HIDDEN],
                                                         "native"),))]
        for layer in (0, 1):
            p = f"model.layers.{layer}."
            core = [extent(p + "self_attn.q_proj.weight", "BF16", [HIDDEN, HIDDEN], "core"),
                    extent(p + "input_layernorm.weight", "BF16", [HIDDEN], "native")]
            self.reads[f"layer-{layer:02d}"] = [ReadUnit(f"core-{layer}", tuple(core))]
            self.mods[f"layer-{layer:02d}"] = [Module(p + "self_attn.q_proj", HIDDEN, HIDDEN, (6,))] + [
                Module(f"{p}mlp.experts.{e}.{part}", *dims, (4,), True)
                for e in range(2) for part, dims in (("gate_proj", (HIDDEN, INNER)), ("up_proj", (HIDDEN, INNER)),
                                                     ("down_proj", (INNER, HIDDEN)))]
        self.reads["head"] = [ReadUnit("head", (extent("model.norm.weight", "BF16", [HIDDEN], "native"),
                                                extent("lm_head.weight", "BF16", [VOCAB, HIDDEN], "core")))]
        self.mods["head"] = [Module("lm_head", HIDDEN, VOCAB, (6,))]
        self.reads["mtp"] = [ReadUnit("mtp", (extent("mtp.layers.0.mlp.experts.down_proj", "BF16", [2, HIDDEN, INNER],
                                                     "drafter"),
                                              extent("mtp.norm.weight", "BF16", [HIDDEN], "native")))]
        self.mods["mtp"] = [Module(f"mtp.layers.0.mlp.experts.{e}.down_proj", INNER, HIDDEN, (4,), True, True)
                            for e in range(2)]

    def units(self):
        return list(self._units)

    def read_plan(self, unit):
        return self.reads.get(unit, [])

    def modules(self, unit):
        return self.mods.get(unit, [])

    def role(self, name):
        return self.roles[name]


def test_plan_from_an_adapter(tmp_path):
    stub = StubAdapter(tmp_path)
    plan = fitq2.Plan.from_adapter(stub)
    assert plan.names == NAMES
    records = plan.records
    assert "model.layers.0.self_attn.q_proj.weight" in records and "lm_head.weight" in records
    assert records["lm_head.weight"]["code"] == "fq6"
    assert records["lm_head.weight"]["role"] == "head" and records["lm_head.weight"]["layer"] == -1
    assert records["model.layers.1.mlp.experts.1.down_proj.weight"]["code"] == "fq4"
    drafter = records["mtp.layers.0.mlp.experts.0.down_proj.weight"]
    assert drafter["stack"] == "mtp" and drafter["layer"] == 2 and records["mtp.norm.weight"]["stack"] == "mtp"
    # The drafter's native tensors are its core: a core file, never the file of its routed experts.
    assert plan.place["mtp.norm.weight"] == "core" and plan.group[plan.shard_of["mtp.norm.weight"]] == "core"
    assert plan.shard_of["mtp.norm.weight"] != plan.shard_of["mtp.layers.0.mlp.experts.0.down_proj.weight"]
    # No original core and no drafter source: only native tensors are stored exact.
    assert {n for n, r in records.items() if r["kind"] == "exact"} == {
        "model.embed_tokens.weight", "model.layers.0.input_layernorm.weight", "model.layers.1.input_layernorm.weight",
        "model.norm.weight", "mtp.norm.weight"}
    assert set(plan.group.values()) == {"core", "experts", "mtp"}
    with pytest.raises(ValueError, match="core_code fq6 is 6"):
        stub.mods["head"][0] = stub.mods["head"][0].__class__("lm_head", HIDDEN, VOCAB, (8,))
        fitq2.Plan.from_adapter(stub)
    with pytest.raises(ValueError, match="core_code is one of"):
        fitq2.Plan.from_adapter(stub, core_code="fq4")


def test_unit_layer_delegates_to_adapter_record_layer_hook(tmp_path):
    """Adapters whose units are logical blocks (e.g. NemoChonk) override ``record_layer(unit)`` so FITQ 2.0 records
    carry the runtime's consolidated sublayer index and ``n_layers`` for MTP; other adapters keep the default rule."""
    stub = StubAdapter(tmp_path)
    assert fitq2.unit_layer(stub, "embed", ["mtp"]) == -1
    assert fitq2.unit_layer(stub, "layer-00", ["mtp"]) == 0
    assert fitq2.unit_layer(stub, "layer-01", ["mtp"]) == 1
    assert fitq2.unit_layer(stub, "head", ["mtp"]) == -1
    assert fitq2.unit_layer(stub, "mtp", ["mtp"]) == 2

    remapped = {"embed": -1, "layer-00": 3, "layer-01": 7, "head": -1, "mtp": 12}
    stub.record_layer = remapped.__getitem__
    for unit, expected in remapped.items():
        assert fitq2.unit_layer(stub, unit, ["mtp"]) == expected
    plan = fitq2.Plan.from_adapter(stub)
    assert plan.records["model.layers.0.mlp.experts.0.down_proj.weight"]["layer"] == 3
    assert plan.records["model.layers.1.mlp.experts.1.gate_proj.weight"]["layer"] == 7
    assert plan.records["mtp.layers.0.mlp.experts.0.down_proj.weight"]["layer"] == 12
    assert plan.records["L3.in.experts.k256"]["layer"] == 3
    assert plan.records["L12.in.mtp.k256"]["layer"] == 12
    assert plan.records["lm_head.weight"]["layer"] == -1


RECIPE = """adapter = "qwen4_moe"
source = "{source}"
codebooks = {codebooks}
expert_bits = 4
core_widths = {widths}
panel_revision = "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"
output = "{output}"
{extra}
[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
"""


def recipe(tmp_path, codebooks='["fitq2"]', widths="[]", extra=""):
    path = tmp_path / "recipe.toml"
    path.write_text(RECIPE.format(source=tmp_path / "source", output=tmp_path / "out", codebooks=codebooks,
                                  widths=widths, extra=extra))
    return path


@pytest.mark.parametrize("code,bits", [("fq4p5", 4.5), ("fq5", 5), ("fq5p5", 5.5)])
def test_native_core_recipe(tmp_path, code, bits):
    from mcq import cli, encode
    loaded = cli.Recipe.load(recipe(tmp_path, extra=f'core_code = "{code}"'))
    assert loaded.identity()["core_code"] == code and loaded.core_widths == ()
    assert cli._options(loaded)["core_widths"] == (bits,)
    assert encode.Fitq2Codec().code(bits) == code


@pytest.mark.parametrize("code", ["fq4p5", "fq5", "fq5p5", "plain8"])
@pytest.mark.parametrize("extra,experts", [("", "K4"), ("expert_widths = [3, 4]\nexpert_target = 3.25", "3.25bpw")])
def test_nondefault_core_names(tmp_path, code, extra, experts):
    from mcq import cli
    loaded = cli.Recipe.load(recipe(tmp_path, extra=f'core_code = "{code}"\n{extra}'))
    row, = cli.packages(loaded, SimpleNamespace(repo=SOURCE[0]), tmp_path / "root")
    name = f"Model-FITQ2-{experts}-{code}"
    assert row.output.name == row.receipts.name == row.name == name
    assert row.repo == f"{naming.ORGANIZATION}/{name}"
    assert re.fullmatch(naming.fitq2_name_pattern("Model"), name)


def test_recipe_core_code_and_package_names(tmp_path):
    from mcq import cli
    loaded = cli.Recipe.load(recipe(tmp_path))
    assert loaded.core_code == "fq6" and loaded.identity()["core_code"] == "fq6"
    assert cli._options(loaded)["core_widths"] == (6,)
    assert cli.Recipe.load(recipe(tmp_path, extra='core_code = "plain8"')).core_code == "plain8"
    source = SimpleNamespace(repo="Qwen/Qwen4-35B-A3B", revision="r")
    rows = cli.packages(loaded, source, tmp_path / "root")
    assert [row.name for row in rows] == ["Qwen4-35B-A3B-FITQ2-K4"]
    assert rows[0].codec().name == "fitq2" and rows[0].codec().supports(3.5) and not rows[0].codec().supports(3.25)
    for bad, match in ((dict(widths="[6]"), "core_widths"), (dict(extra='rotation = "wide"'), "rotation 128"),
                       (dict(extra="refit_scales = 1"), "refit"), (dict(codebooks='["fitq2", "mul1"]'), "no other"),
                       (dict(extra='core_code = "fq4"'), "core_code is one of"),
                       (dict(codebooks='["mul1"]', widths="[6]", extra='core_code = "fq6"'), "for the fitq2")):
        with pytest.raises(ValueError, match=match):
            cli.Recipe.load(recipe(tmp_path, **bad))
    mixed = cli.Recipe.load(recipe(tmp_path, extra="expert_widths = [3, 4]\nexpert_target = 3.25"))
    assert [row.name for row in cli.packages(mixed, source, tmp_path / "root")] == ["Qwen4-35B-A3B-FITQ2-3.25bpw"]


def test_verify_fitq2_command(tmp_path, capsys):
    from mcq import cli
    output, _, _ = write(tmp_path, small_plan(), directory="Model-FITQ2-K4")
    cli.main(["verify-fitq2", str(output), "--name", "Model-FITQ2-K4", "--sample", "1"])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "passed" and report["name"] == "Model-FITQ2-K4"


def test_verify_fitq2_loads_the_fork_only_for_a_packed_sample(tmp_path, capsys, monkeypatch):
    """No sample and plain8-only packages decode nothing through the fork, so they verify without it; a packed sample
    decodes through the pinned fork's 2.0 decoder."""
    from mcq import cli, fork
    real, requested = fork.fork_module, []

    def broken(name):
        raise ImportError(f"the fork cannot initialise: {name}")

    packed, _, _ = write(tmp_path / "packed", small_plan())
    plain8, _, _ = write(tmp_path / "plain8", small_plan(expert_code="plain8", core_code="plain8"))
    monkeypatch.setattr(fork, "fork_module", broken)
    for output, sample in ((packed, "0"), (plain8, "2")):
        cli.main(["verify-fitq2", str(output), "--sample", sample])
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "passed" and not any("tiles" in row for row in report["decode"])
    with pytest.raises(ImportError, match="cannot initialise"):
        cli.main(["verify-fitq2", str(packed), "--sample", "1"])
    monkeypatch.setattr(fork, "fork_module", lambda name: requested.append(name) or real(name))
    cli.main(["verify-fitq2", str(packed), "--sample", "1"])
    report = json.loads(capsys.readouterr().out)
    assert requested and set(requested) == {"exllamav3.modules.quant.exl3_lib.fitq2"}
    assert {row["comparison"] for row in report["decode"] if "tiles" in row} == {
        "mcq-reference+engine-oracle-exact+fork-v2-decoder-exact"}


def test_verify_fitq2_requires_requested_loader(tmp_path):
    from mcq import cli
    output, _, _ = write(tmp_path, small_plan())
    command = ["verify-fitq2", str(output), "--planner"]
    with pytest.raises(fitq2_verify.Problems, match="planner failed"):
        cli.main([*command, str(tmp_path / "missing-cuteafd")])
    with pytest.raises(fitq2_verify.Problems, match="planner output"):
        cli.main([*command, "true"])  # A successful process without a report proves nothing.
    with pytest.raises(SystemExit):
        cli.main([*command, "cuteafd", "--plan-args=--require-ready"])


def test_verify_fitq2_native_inventory(tmp_path, capsys):
    from mcq import cli
    planner = os.environ.get("CUTEAFD_TEST_FITQ2_PLANNER")
    if not planner:
        pytest.skip("set CUTEAFD_TEST_FITQ2_PLANNER to a native FITQ 2.0 cuteafd binary")
    output, _, _ = write(tmp_path, small_plan())
    cli.main(["verify-fitq2", str(output), "--planner", planner])
    report = json.loads(capsys.readouterr().out)
    stored = json.loads((output / fitq2.INDEX).read_text())["metadata"]["total_size"]
    assert report["loader"] == {"check": "inventory_only", "stored_bytes": stored}
    assert stored < report["bytes"]
    with pytest.raises(fitq2_verify.Problems, match="inventory disagrees"):
        fitq2_verify._loader_inventory(output, planner, report["bytes"])


# Review #3620's refusals.
def remanifest(output, mutate):
    """Rewrite the manifest after ``mutate(meta, tensors)`` the way the writer would (digest fields kept well formed;
    verify never recomputes them): only the change under test is wrong."""
    root = json.loads((output / fitq2.MANIFEST).read_text())
    meta, tensors = root["meta"], root["tensors"]
    mutate(meta, tensors)
    meta["weights_sha256"] = fitq2.weights_sha256(meta["tensor_sha256"], tensors)
    (output / fitq2.MANIFEST).write_bytes(fitq2.manifest_bytes(meta, tensors))


def test_release_refuses_a_fitq2_addendum_without_a_source(tmp_path):
    output, _, _ = write(tmp_path, small_plan(), directory="Model-FITQ2-K4")
    card = tmp_path / "card.md"
    card.write_text("---\nlibrary_name: cuteafd\nbase_model: org/Model-BF16\nlicense: apache-2.0\ntags:\n- exl3\n"
                    "- mixture-of-experts\n---\n")
    path = output / fitq2.ADDENDUM
    document = json.loads(path.read_text())
    for source in (None, "org/Model-BF16", {}, dict(revision=SOURCE[1]), dict(repo="", revision=SOURCE[1]),
                   dict(repo=["org/Model"], revision=SOURCE[1]), dict(repo=SOURCE[0]),
                   dict(repo=SOURCE[0], revision=""), dict(repo=SOURCE[0], revision=7)):
        path.write_text(json.dumps(dict(document, source=source)))
        with pytest.raises(release.Refused, match="no source.repo"):
            release.check_card(card, output, "Model-FITQ2-K4")
    path.write_text(json.dumps({k: v for k, v in document.items() if k != "source"}))
    with pytest.raises(release.Refused, match="no source.repo"):
        release.fitq2_source(output)
    path.write_text("{not json")
    with pytest.raises(release.Refused, match="not JSON"):
        release.fitq2_source(output)


def test_recipe_refuses_a_core_code_that_is_not_a_string(tmp_path):
    from mcq import cli
    for value in ('["fq6"]', "{ code = \"fq6\" }", "6"):
        with pytest.raises(ValueError, match="core_code is one of"):
            cli.Recipe.load(recipe(tmp_path, extra=f"core_code = {value}"))


def test_headers_are_read_bounded(tmp_path):
    output, _, _ = write(tmp_path, small_plan())
    shard = sorted(output.glob("model-*.safetensors"))[0]
    original = shard.read_bytes()
    for damaged, match in ((original[:5], "shorter than the 8-byte"),
                           (struct.pack("<Q", 2 ** 62) + original[8:], "does not fit"),
                           (struct.pack("<Q", len(original)) + original[8:], "does not fit"),
                           (struct.pack("<Q", fitq2_verify.MAX_HEADER + 1) + original[8:], "does not fit")):
        shard.write_bytes(damaged)
        with pytest.raises(fitq2_verify.Problems, match=match):
            fitq2_verify.read_header(shard)
        with pytest.raises(fitq2_verify.Problems, match=match):
            fitq2_verify.verify(output)
    shard.write_bytes(original)
    sidecar = tmp_path / "sidecar.safetensors"
    sidecar.write_bytes(struct.pack("<Q", 2 ** 40) + b"{}")
    with pytest.raises(fitq2_verify.Problems, match="does not fit"):
        fitq2_verify.read_header(sidecar)
    sidecar.write_bytes(b"\x01\x00")
    with pytest.raises(fitq2_verify.Problems, match="shorter than the 8-byte"):
        fitq2_verify.read_header(sidecar)
    # The sidecar check refuses an entry it cannot trust before it reads the file.
    check = fitq2_verify.Check()
    assert fitq2_verify._reply_ref_header(check, sidecar, {}) is None and "reply_ref entry" in check.errors[0]


def test_decode_sample_reads_only_the_sampled_tiles(tmp_path, monkeypatch):
    output, _, _ = write(tmp_path, small_plan())
    whole, real = [], fitq2_verify._read_part
    monkeypatch.setattr(fitq2_verify, "_read_part", lambda out, shard, name, headers=None: whole.append(name) or real(
        out, shard, name, headers))
    assert fitq2_verify.verify(output)["status"] == "passed"
    assert whole and not [name for name in whole if name.endswith(".streams")]
    # The fork's comparison alone reads whole matrices.

    class Seen(Exception):
        pass

    def fork(streams, s_row, code):
        assert streams.ndim == 3 and streams.shape[2] == fitq2.CODES[code]["words"]
        raise Seen

    with pytest.raises(Seen):
        fitq2_verify.verify(output, fork_decode=fork)
    assert [name for name in whole if name.endswith(".streams")]
    # A streams extent shorter than its declared tiles is refused, not read past.
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    record = manifest["tensors"]["lm_head.weight"]
    shard = manifest["meta"]["shards"][record["shard"]]
    n, k = record["shape"]
    last = (k // 16) * (n // 16) - 1
    with pytest.raises(fitq2_verify.Problems, match="past its extent"):
        fitq2_verify._read_tiles(output, shard, record["parts"]["streams"], [last + 1], fitq2.CODES["fq6"]["words"])


def test_verify_holds_each_shard_to_its_own_parts(tmp_path):
    output, _, _ = write(tmp_path, small_plan())
    text = (output / fitq2.MANIFEST).read_bytes()
    name = "model.layers.1.mlp.experts.0.gate_proj.weight"
    home = json.loads(text)["tensors"][name]["shard"]
    other = json.loads(text)["tensors"]["model.layers.0.self_attn.q_proj.weight"]["shard"]
    assert home != other

    def move(meta, tensors):
        tensors[name]["shard"] = other

    remanifest(output, move)
    with pytest.raises(fitq2_verify.Problems, match="whose manifest shard is another file"):
        fitq2_verify.verify(output)
    count = len(json.loads(text)["meta"]["shards"])
    for bad in (count, -1, "0", 1.0):
        (output / fitq2.MANIFEST).write_bytes(text)

        def invalid(meta, tensors, bad=bad):
            tensors[name]["shard"] = bad

        remanifest(output, invalid)
        with pytest.raises(fitq2_verify.Problems, match="is not 0.."):
            fitq2_verify.verify(output)
    (output / fitq2.MANIFEST).write_bytes(text)
    linear = "model.layers.0.self_attn.q_proj.weight"

    def duplicate(meta, tensors):
        scale = tensors[linear]["parts"]["s_row"]
        tensors[scale] = dict(kind="exact", dtype="F32", shape=[HIDDEN], layer=0, role="native",
                              parts={"data": scale}, shard=tensors[linear]["shard"])
        meta["tensor_sha256"][scale] = "0" * 64

    remanifest(output, duplicate)
    with pytest.raises(fitq2_verify.Problems, match="is named by both"):
        fitq2_verify.verify(output)


def test_plan_refuses_repeated_physical_names():
    rows = items()
    rows.insert(1, Exact("model.layers.0.self_attn.q_proj.weight.s_row", "F32", (HIDDEN,), "layer-00", 0))
    with pytest.raises(ValueError, match="repeats a part"):
        fitq2.Plan(rows, names=NAMES, model_type="qwen4_moe", min_bytes=1, max_bytes=200_000)


def test_reply_ref_sidecar_extents_cover_the_payload(tmp_path):
    import torch
    from mcq import reply_ref
    from mcq.mc_package import mc_manifest
    source = dict(repo=SOURCE[0], revision=SOURCE[1])
    tensors = {}
    for layer in (0, 1, 2):
        mean, rows = mc_manifest.reply_ref_tensors(layer)
        tensors[mean], tensors[rows] = torch.zeros(4, INNER), torch.ones(4, dtype=torch.int32)
    data = reply_ref._safetensors_bytes(tensors, mc_manifest.reply_ref_metadata(source))
    entry = reply_ref.manifest_entry(hashlib.sha256(data).hexdigest(), source=source, layers=[0, 1, 2], experts=4,
                                     intermediate=INNER, dataset=dict(repo_id="org/panel", revision="r",
                                                                      sha256sums_sha256="1" * 64),
                                     tokens=10, commit="a" * 40)
    output, _, _ = write(tmp_path, small_plan())
    sidecar = tmp_path / reply_ref.SIDECAR
    length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + length])
    first = min((k for k in header if k != "__metadata__"), key=lambda k: header[k]["data_offsets"][0])
    gap = dict(header, **{first: dict(header[first], data_offsets=[16, header[first]["data_offsets"][1]])})
    text = json.dumps(gap).encode()
    for damaged, match in ((data[:8 + length], "tensors end at"), (data[:-4], "tensors end at"),
                           (data + b"\0" * 8, "tensors end at"),
                           (struct.pack("<Q", len(text)) + text + data[8 + length:], "gap or overlaps")):
        sidecar.write_bytes(damaged)
        with pytest.raises(fitq2_verify.Problems, match=match):
            fitq2.attach_reply_ref(output, entry, sidecar)
    assert not (output / reply_ref.SIDECAR).exists()
    sidecar.write_bytes(data)
    assert fitq2.attach_reply_ref(output, entry, sidecar)["layers"] == 3
    (output / reply_ref.SIDECAR).write_bytes(data[:-4])
    with pytest.raises(fitq2_verify.Problems, match="tensors end at"):
        fitq2_verify.verify(output)


# Review #3622's refusals.
def safetensors_file(path, header, payload=b""):
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + payload)
    return path


def test_a_dtype_that_is_not_a_string_is_a_refusal(tmp_path):
    for dtype in (["F32"], {"F32": 1}, 4):
        path = safetensors_file(tmp_path / "x.safetensors",
                                {"x": dict(dtype=dtype, shape=[1], data_offsets=[0, 4])}, b"\0" * 4)
        with pytest.raises(fitq2_verify.Problems, match="is not {dtype, shape, data_offsets}"):
            fitq2_verify.read_header(path)
    output, _, _ = write(tmp_path / "pkg", small_plan())
    shard = sorted(output.glob("model-*.safetensors"))[0]
    raw = shard.read_bytes()
    assert b'"dtype":"U8"' in raw
    shard.write_bytes(raw.replace(b'"dtype":"U8"', b'"dtype":[88]', 1))     # same header length
    with pytest.raises(fitq2_verify.Problems, match="is not {dtype, shape, data_offsets}"):
        fitq2_verify.verify(output)


def test_malformed_pads_are_refused_unread(tmp_path, monkeypatch):
    reads = []
    real_open = Path.open

    class _Spy:
        """Logs every read size of the files the verifier opens."""

        def __init__(self, handle, log):
            self.handle, self.log = handle, log

        def read(self, n=-1):
            self.log.append(n)
            return self.handle.read(n)

        def seek(self, *args):
            return self.handle.seek(*args)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

    meta = dict(fitq2.SHARD_METADATA)
    huge = 2 ** 62
    cases = {
        # Geometry fails (a pad far past the file): neither OverflowError nor a huge allocation, a refusal.
        "past the file": {"__metadata__": meta, "__fitq_pad_0": dict(dtype="U8", shape=[huge], data_offsets=[0, huge])},
        # Geometry holds but the pad is over its 256-byte limit: refused, its bytes never read.
        "over the limit": {"__metadata__": meta, "__fitq_pad_0": dict(dtype="U8", shape=[4096],
                                                                       data_offsets=[0, 4096])},
        # A pad whose dtype or shape disagrees with its extent.
        "wrong shape": {"__metadata__": meta, "__fitq_pad_0": dict(dtype="U8", shape=[4], data_offsets=[0, 4])},
    }
    for label, header in cases.items():
        path = safetensors_file(tmp_path / f"{label}.safetensors", header, b"\0" * 4096)
        size = path.stat().st_size
        row = dict(file=path.name, bytes=size, data_offset=size - 4096, sha256="0" * 64, group="native")
        check = fitq2_verify.Check()
        reads.clear()
        monkeypatch.setattr(Path, "open", lambda self, *a, **k: _Spy(real_open(self, *a, **k), reads))
        assert fitq2_verify._shard(check, path, row, {}, {}) == set()
        monkeypatch.setattr(Path, "open", real_open)
        assert check.errors, label
        assert all(n <= fitq2_verify.MAX_HEADER for n in reads if n is not None), (label, reads)
        assert not [n for n in reads if n not in (8, size - 4096 - 8)], (label, reads)    # header only
        with pytest.raises(fitq2_verify.Problems):
            check.done(label)


def test_verify_refuses_malformed_json_shapes(tmp_path):
    output, _, _ = write(tmp_path, small_plan())
    files = {name: (output / name).read_bytes() for name in ("config.json", fitq2.MANIFEST, fitq2.INDEX,
                                                            fitq2.ADDENDUM)}
    for name in files:
        for value in (b"[]", b'"text"'):
            (output / name).write_bytes(value)
            with pytest.raises(fitq2_verify.Problems, match="not a JSON object"):
                fitq2_verify.verify(output)
        (output / name).write_bytes(files[name])
    (output / fitq2.INDEX).unlink()
    with pytest.raises(fitq2_verify.Problems, match="is missing"):
        fitq2_verify.verify(output)
    (output / fitq2.INDEX).write_bytes(files[fitq2.INDEX])
    config = json.loads(files["config.json"])
    for text_config in (["x"], "text", 3, [], None):
        (output / "config.json").write_text(json.dumps(dict(config, text_config=text_config)))
        with pytest.raises(fitq2_verify.Problems, match="text_config is not an object"):
            fitq2_verify.verify(output)
    (output / "config.json").write_text(json.dumps(dict(config, text_config=dict(hidden_size=HIDDEN))))
    assert fitq2_verify.verify(output)["status"] == "passed"     # an object without a second quantization_config
    (output / "config.json").write_bytes(files["config.json"])
    addendum = json.loads(files[fitq2.ADDENDUM])
    for source in (["org/Model-BF16"], "org/Model-BF16", dict(repo=SOURCE[0], revision=[SOURCE[1]])):
        (output / fitq2.ADDENDUM).write_text(json.dumps(dict(addendum, source=source)))
        with pytest.raises(fitq2_verify.Problems, match="cuteafd.json source"):
            fitq2_verify.verify(output)
    (output / fitq2.ADDENDUM).write_bytes(files[fitq2.ADDENDUM])
    manifest = files[fitq2.MANIFEST]

    def damage(mutate):
        (output / fitq2.MANIFEST).write_bytes(manifest)
        remanifest(output, mutate)
        with pytest.raises(fitq2_verify.Problems):
            fitq2_verify.verify(output)

    def kind(meta, tensors):
        tensors["model.norm.weight"]["kind"] = ["exact"]

    def dtype(meta, tensors):
        tensors["model.norm.weight"]["dtype"] = ["BF16"]

    def code(meta, tensors):
        tensors["lm_head.weight"]["code"] = {"fq6": 1}

    def signs(meta, tensors):
        name = tensors["lm_head.weight"]["sign_in"]
        tensors[name]["n"], tensors[name]["shape"] = "256", ["256"]

    def shards(meta, tensors):
        meta["shards"] = {"0": meta["shards"][0]}

    def group(meta, tensors):
        meta["shards"][0]["group"] = ["native"]

    for mutate in (kind, dtype, code, signs, shards, group):
        damage(mutate)


def test_verify_takes_exact_matrices_with_block_scales(tmp_path):
    """An FP8 matrix with one scale for each block (#1666), and what the format refuses. The scales may be in another shape."""
    gate, scale, plain = (f"model.layers.0.{name}" for name in ("f_proj.weight", "f_proj.weight_scale_inv", "other"))
    rows = items()
    rows[2:2] = [Exact(gate, "F8_E4M3", (320, 200), "layer-00", 0), Exact(scale, "F32", (6,), "layer-00", 0),
                 Exact(plain, "F8_E4M3", (320, 200), "layer-00", 0)]
    plan = fitq2.Plan(rows, names=NAMES, model_type="qwen4_moe", min_bytes=1, max_bytes=200_000)
    output, _, _ = write(tmp_path, plan)
    assert fitq2_verify.verify(output)["status"] == "passed"
    original = (output / fitq2.MANIFEST).read_bytes()
    form = dict(format="fp8", block=[128, 128], scale=scale)

    def check(mutate, wanted=None, features=("exact_block_float",)):
        def change(meta, tensors):
            meta["required_features"] = list(features)
            tensors[gate]["block_float"] = dict(form)
            mutate(meta, tensors)

        (output / fitq2.MANIFEST).write_bytes(original)
        remanifest(output, change)
        if wanted is None:
            weights = json.loads((output / fitq2.MANIFEST).read_text())["meta"]["weights_sha256"]
            addendum = json.loads((output / fitq2.ADDENDUM).read_text())
            addendum["base"]["weights_sha256"] = weights
            (output / fitq2.ADDENDUM).write_text(json.dumps(addendum))
            assert fitq2_verify.verify(output)["status"] == "passed"
            return
        with pytest.raises(fitq2_verify.Problems, match=wanted):
            fitq2_verify.verify(output)

    check(lambda meta, tensors: None)
    disagree = "disagree about exact_block_float"
    check(lambda meta, tensors: None, disagree, features=())
    check(lambda meta, tensors: tensors[gate].pop("block_float"), disagree)
    check(lambda meta, tensors: None, "required_features", features=("exact_block_float", "future"))
    check(lambda meta, tensors: None, "required_features", features=("exact_block_float",) * 2)
    check(lambda meta, tensors: None, "meta.ragged_expert_intermediate disagree",
          features=("exact_block_float", "ragged_expert_intermediate"))
    for key, value, wanted in (("more", 1, "exactly format"), ("format", "fp4", "is no block_float format"),
                               ("format", ["fp8"], "is no block_float format"), ("block", [128], "block_float.block"),
                               ("block", [128, 0], "block_float.block"), ("block", [64, 128], "for 10 blocks"),
                               ("scale", "nobody", "no exact scale record"), ("scale", [scale], "no exact scale record"),
                               ("scale", gate, "no exact scale record"), ("scale", plain, "no exact scale record"),
                               ("scale", "lm_head.weight", "no exact scale record")):
        check(lambda meta, tensors: tensors[gate]["block_float"].update({key: value}), wanted)
    check(lambda meta, tensors: tensors[gate]["block_float"].pop("block"), "exactly format")
    for key, value in (("role", "norm"), ("layer", 1)):
        check(lambda meta, tensors: tensors[scale].update({key: value}), "another role or layer")
    check(lambda meta, tensors: tensors[plain].update(block_float=dict(form)), "belongs to .* already")
    check(lambda meta, tensors: tensors["lm_head.weight"].update(block_float=dict(form)), "differ from a v2 record")
    check(lambda meta, tensors: tensors[plain].update(dtype="F8_E8M0"), "a dtype of block scales only")


def test_verify_knows_packed_fp4_and_exponent_scales():
    """The two other forms of the format: E2M1 values two to a byte, and scales that are powers of two."""
    def record(dtype, shape, **more):
        return dict(kind="exact", dtype=dtype, shape=shape, role="mtp", layer=-1, **more)

    def problems(tensors):
        check = fitq2_verify.Check()
        fitq2_verify._block_floats(check, tensors, True)
        return check.errors

    form = dict(format="fp4", block=[1, 32], scale="scale")
    tensors = dict(weight=record("I8", [2304, 2560], block_float=form), scale=record("F8_E8M0", [2304, 160]))
    assert problems(tensors) == []
    tensors["scale"]["shape"] = [2304, 80]          # one scale for 32 bytes, not for 32 values
    assert len(problems(tensors)) == 1
    tensors = dict(weight=record("F8_E5M2", [1280, 5120], block_float=dict(form, format="fp8", block=[32, 32])),
                   scale=record("F8_E8M0", [40, 160]))
    assert problems(tensors) == []


def test_verify_checks_the_header_of_experts_with_their_own_widths():
    def problems(**change):
        check, header = fitq2_verify.Check(), dict(block=128, align_blocks=2, layers={"5": dict(full_blocks=56, blocks=[32, 56])})
        fitq2_verify._ragged(check, dict(ragged_expert_intermediate={**header, **change}), True)
        return check.errors

    assert problems() == []
    for change in (dict(block=64), dict(align_blocks=0), dict(layers={}), dict(layers={"5": dict(full_blocks=56, blocks=[])}),
                   dict(layers={"5": dict(full_blocks=56, blocks=[58])}), dict(layers={"5": dict(full_blocks=56, blocks=[31])}),
                   dict(layers={"5": dict(full_blocks=4096, blocks=[32])})):
        assert len(problems(**change)) == 1, change


@pytest.mark.parametrize("code", ["fq6", "fq4p5", "fq5", "fq5p5", "plain8"])
def test_release_takes_a_real_verify_fitq2_report_as_the_verification_and_cards_the_package(tmp_path, code):
    """#1065: a package from the real writer, its real verify-fitq2 report and the run.json row the MCQ run writes
    satisfy ``publish.require_verified``; a later change to a weight file fails it; the card reads the package."""
    from mcq import fitq2_card, publish
    name = "Model-FITQ2-K4" + ("" if code == "fq6" else f"-{code}")
    wrong = "Model-FITQ2-K4" + ("-fq5" if code == "fq6" else "")
    output, result, _ = write(tmp_path, small_plan(core_code=code), directory=name)
    with pytest.raises(fitq2_verify.Problems, match="package name"):
        fitq2_verify.verify(output, name=wrong)
    report = fitq2_verify.verify(output, name=name)
    report["inventory"] = publish.fitq2_inventory(output)       # as the run records it
    shards = json.loads((output / fitq2.MANIFEST).read_text())["meta"]["shards"]
    assert all(report["inventory"][row["file"]]["sha256"] == row["sha256"] for row in shards)   # never reread
    receipts = tmp_path / "root/packages" / name
    receipts.mkdir(parents=True)
    journaling.atomic_json(receipts / "verify-fitq2.json", report)
    row = dict(result, codebook="fitq2", expert_bits=4, repo="org/" + name, receipts=str(receipts), verify_fitq2="passed")
    (tmp_path / "root/run.json").write_text(json.dumps(dict(status="complete", output=str(output.parent),
                                                            packages={name: row})))
    baseline = receipts / f"{name}.sha256"

    def hash_baseline():        # release's baseline step: the one hash pass, over the files as they are now
        baseline.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {n}\n"
                                    for n, p in sorted(publish.package_files(output).items())))

    hash_baseline()
    with pytest.raises(ValueError, match="must match the package name"):
        publish.publish(output, "org/" + wrong, baseline, receipts, api=object())
    verification = publish.require_verified(receipts, output, baseline, repo="org/" + name)
    assert verification["check"] == "verify-fitq2" and verification["status"] == "passed"
    for path in (output / report_shard(output), output / "config.json"):
        data, stat = path.read_bytes(), path.stat()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))          # same size, old timestamp
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        hash_baseline()
        with pytest.raises(ValueError, match="changed since it"):
            publish.require_verified(receipts, output, baseline)
        path.write_bytes(data)
    snapshot = tmp_path / f"hub/models--org--Model-BF16/snapshots/{SOURCE[1]}"
    snapshot.mkdir(parents=True)
    (snapshot / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    text = fitq2_card.render(output, name=name, siblings={}, source_snapshot=snapshot)
    assert "base_model: org/Model-BF16" in text and "every expert matrix in the one code `fq4`" in text
    assert f"one FITQ 2.0 `{code}` core" in text and "CuteAFD's FITQ 2.0 loader" in text and "not measured yet" in text
    for code, row in fitq2.CODES.items():           # the card reads widths from the code names
        assert fitq2_card.code_bits(code) == row["bits"], code


def report_shard(output):
    return json.loads((output / fitq2.MANIFEST).read_text())["meta"]["shards"][-1]["file"]


def _plan_layout_signature(plan):
    """Complete byte-level shard layout signature (files, groups, shard map, offsets, slots, headers)."""
    return (
        list(plan.files),
        dict(plan.group),
        dict(plan.shard_of),
        dict(plan.sizes),
        dict(plan.data_offsets),
        {f: list(plan.slots[f]) for f in plan.files},
        {f: plan.header(f) for f in plan.files},
    )


def test_outer_vision_split_is_opt_in_and_preserves_qwen4_and_nemochonk_plans(tmp_path):
    """Review #3917: outer-vision packing split is strictly opt-in via ``adapter.split_outer_vision = True`` so
    existing families (``qwen4_moe``, ``glm5_flash``, ``ling3``, ``nemochonk``) keep byte-identical FITQ 2.0 plans."""
    import torch
    from safetensors.torch import save_file
    from mcq import source as sourcing
    from mcq.adapters import glm5_flash, ling3, muse_glimmer, nemochonk, qwen4_moe
    from mcq.source import Extent, ReadUnit
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mcq_nemochonk_tiny as nemo_tiny

    # Only MuseGlimmer opts into outer-vision splitting; all prior families stay untouched.
    assert getattr(muse_glimmer.Adapter, "split_outer_vision", False) is True
    for cls in (qwen4_moe.Adapter, glm5_flash.Adapter, ling3.Adapter, nemochonk.Adapter):
        assert getattr(cls, "split_outer_vision", False) is False, cls

    # 1. Qwen4 MoE-shaped tiny adapter with model.visual.* in unit "embed": default plan is byte-identical
    #    to split_outer_vision=False (pre-change plan), whereas split_outer_vision=True separates them.
    qwen4_stub = StubAdapter(tmp_path / "qwen4")
    qwen4_stub.name = "qwen4_moe"
    vis_extents = []
    for vname, vshape in (
        ("model.visual.patch_embed.proj.weight", (256, 256)),
        ("model.visual.blocks.0.attn.qkv.weight", (256, 256)),
        ("model.visual.merger.linear_fc1.weight", (256, 128)),
    ):
        qwen4_stub.inventory[vname] = SimpleNamespace(dtype="BF16", shape=list(vshape))
        qwen4_stub.roles[vname] = "native"
        vis_extents.append(Extent(vname, "model.safetensors", 0, fitq2._nbytes("BF16", vshape), "BF16", vshape))
    qwen4_stub.reads["embed"] = [ReadUnit("embed", (*qwen4_stub.reads["embed"][0].extents, *vis_extents))]
    embed_bytes = fitq2._nbytes("BF16", (VOCAB, HIDDEN))
    vision_bytes = sum(e.nbytes for e in vis_extents)
    # Pick max_bytes strictly above each piece alone and below their sum so split_outer_vision=True splits them.
    qwen4_bounds = dict(min_bytes=1, max_bytes=max(embed_bytes, vision_bytes) + 16_384)
    assert embed_bytes + vision_bytes > qwen4_bounds["max_bytes"]

    qwen4_default = fitq2.Plan.from_adapter(qwen4_stub, **qwen4_bounds)
    qwen4_unsplit = fitq2.Plan.from_adapter(qwen4_stub, split_outer_vision=False, **qwen4_bounds)
    qwen4_split = fitq2.Plan.from_adapter(qwen4_stub, split_outer_vision=True, **qwen4_bounds)
    assert _plan_layout_signature(qwen4_default) == _plan_layout_signature(qwen4_unsplit)
    assert (qwen4_default.shard_of["model.embed_tokens.weight"]
            == qwen4_default.shard_of["model.visual.patch_embed.proj.weight"])
    assert (qwen4_split.shard_of["model.embed_tokens.weight"]
            != qwen4_split.shard_of["model.visual.patch_embed.proj.weight"])
    assert _plan_layout_signature(qwen4_default) != _plan_layout_signature(qwen4_split)

    # 2. Real NemoChonk tiny adapter WITH vision tower (vision_encoder.*, patch_merger.*, pre_mm_projector_norm.*):
    #    default Plan.from_adapter is byte-identical to split_outer_vision=False.
    pattern = "M-M*EMEM-"
    sharing = ",".join("full" if m == "*" else "off" for m in pattern)
    dsa_trunk = dict(topk=4, n_heads=4, head_dim=128, rope_head_dim=0, match_nope=True, ssmax_scaling=False,
                     norm_eps=1e-6, sharing=sharing, fp8_indexer=True, fp8_kv_cache=True)
    dsa_mtp = dict(dsa_trunk, sharing=None, fp8_kv_cache=False)
    nemo_doc = dict(
        dim=256, n_layers=len(pattern), head_dim=256, hidden_dim=256, n_heads=2, n_kv_heads=1, rope_theta=10000.0,
        norm_eps=1e-5, vocab_size=128, tied_embeddings=False, max_position_embeddings=4096, nope="nope",
        dsa=dsa_trunk,
        moe=dict(expert_parallel=1, expert_model_parallel=1, route_every_n=1, first_k_dense_replace=0,
                 num_experts=4, num_experts_per_tok=2, num_expert_groups=1, num_expert_groups_per_tok=1,
                 routed_scale=3.16, expert_hidden_dim=256, num_shared_experts=1, expert_latent_dim=128,
                 expert_latent_rms_norm=True, shortcut_moe_pos1=True, experts_fake_quant="mxfp4",
                 renorm_strategy="NORMALIZED_SIGMOID", use_load_balancing_bias=True, router_bias_space="logit"),
        vision_encoder=dict(image_token_id=10, image_break_token_id=12, image_end_token_id=13, intermediate_size=128,
                            num_hidden_layers=2, num_attention_heads=2, mm_projector_id="patch_merge",
                            spatial_merge_size=2, hidden_size=64, num_channels=3, image_size=56, max_image_size=56,
                            patch_size=14, rope_theta=10000.0, add_pre_mm_projector_layer_norm=True,
                            adapter_bias=False, projector_gelu_tanh_approximate=True),
        mtp=dict(n_layers=1, depth=3, ragged_attention=None, target_activation_layers="-1", norm_strategy="megatron",
                 dspark=None, is_moe=True, nope="nope", dsa=dsa_mtp),
        hybrid_layer_pattern=pattern, layer_naming_convention="megatron", ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16.0, unemb_logits_in_fp32=True,
        gdp=dict(n_qk_heads=2, n_v_heads=2, qk_head_dim=128, v_head_dim=128, conv_kernel_size=4, output_gate="mamba2",
                 decay=dict(activation="softplus", lower_bound=-20.0), num_householder=3),
        residual=dict(residual_discount=None, wide_residual=dict(num_residuals=3, wide_embedding=False,
                                                                 write_init_scale=0.01,
                                                                 retention=dict(init=0.999, max_forget=0.1))),
        converted=dict(PackMxfp4RoutedExperts=True),
    )
    snap = nemo_tiny.snapshot_path(tmp_path / "nemochonk")
    snap.mkdir(parents=True)
    (snap / "params.json").write_text(json.dumps(nemo_doc, sort_keys=True))
    for asset in ("LICENSE.md", "tekken.json"):
        (snap / asset).write_text(json.dumps(dict(asset=asset)))
    r = nemochonk._reference()
    cfg = r.config.NemoChonkConfig.from_dict(nemo_doc)
    model = r.model.NemoChonkForConditionalGeneration(cfg, include_mtp=True, include_vision=True)
    nemo_tiny._fill(model, torch.Generator().manual_seed(11))
    tensors = {k: v.detach().clone().contiguous() for k, v in model.checkpoint_tensor_bindings().items()}
    save_file(tensors, str(snap / "consolidated-00001-of-00001.safetensors"))
    (snap / "consolidated.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
        weight_map={k: "consolidated-00001-of-00001.safetensors" for k in sorted(tensors)},
    )))
    nemo_adapter = nemochonk.Adapter(sourcing.SnapshotSource(snap), nemo_tiny.prompts(), core_widths=(6,), expert_bits=4)
    vis_names = [n for n in tensors if fitq2._OUTER_VISION.search(n)]
    assert vis_names and "tok_embeddings.weight" in tensors
    tok_bytes = tensors["tok_embeddings.weight"].numel() * tensors["tok_embeddings.weight"].element_size()
    nemo_vis_bytes = sum(tensors[n].numel() * tensors[n].element_size() for n in vis_names)
    # Choose max_bytes strictly above each part and below their sum so split_outer_vision=True would split them.
    nemo_bounds = dict(min_bytes=1, max_bytes=max(tok_bytes, nemo_vis_bytes) + 16_384)
    assert tok_bytes + nemo_vis_bytes > nemo_bounds["max_bytes"]

    nemo_default = fitq2.Plan.from_adapter(nemo_adapter, core_code="fq6", **nemo_bounds)
    nemo_unsplit = fitq2.Plan.from_adapter(nemo_adapter, core_code="fq6", split_outer_vision=False, **nemo_bounds)
    nemo_split = fitq2.Plan.from_adapter(nemo_adapter, core_code="fq6", split_outer_vision=True, **nemo_bounds)
    assert _plan_layout_signature(nemo_default) == _plan_layout_signature(nemo_unsplit)
    assert all(nemo_default.shard_of[n] == nemo_default.shard_of["tok_embeddings.weight"] for n in vis_names)
    assert any(nemo_split.shard_of[n] != nemo_split.shard_of["tok_embeddings.weight"] for n in vis_names)
    assert _plan_layout_signature(nemo_default) != _plan_layout_signature(nemo_split)


def test_fitq2_has_experts_fails_closed_on_missing_or_corrupt_manifest(tmp_path):
    """Review #3917: ``release.fitq2_has_experts`` and ``release.check_card`` fail closed when
    ``fitq_manifest.json`` is missing, unreadable, invalid JSON, or malformed."""
    output, _, _ = write(tmp_path, small_plan(), directory="Model-FITQ2-K4")
    card = tmp_path / "card.md"
    card.write_text(
        f"---\nlibrary_name: cuteafd\nbase_model: {SOURCE[0]}\nlicense: apache-2.0\n"
        "tags:\n- fitq\n- fitq2\n- mixture-of-experts\n---\n\n"
        "**Loading it needs CuteAFD's FITQ 2.0 loader.**\n\n**Engine fidelity is not measured yet.**\n"
    )
    assert release.fitq2_has_experts(output) is True
    release.check_card(card, output, "Model-FITQ2-K4")

    manifest_path = output / fitq2.MANIFEST
    original = manifest_path.read_bytes()

    # Dense-only manifest (zero role=="expert" tensors) returns False.
    dense_doc = json.loads(original)
    dense_doc["tensors"] = {k: v for k, v in dense_doc["tensors"].items() if v.get("role") != "expert"}
    manifest_path.write_text(json.dumps(dense_doc))
    assert release.fitq2_has_experts(output) is False

    # Missing manifest fails closed.
    manifest_path.unlink()
    with pytest.raises(release.Refused, match="is missing"):
        release.fitq2_has_experts(output)
    with pytest.raises(release.Refused, match="is missing"):
        release.check_card(card, output, "Model-FITQ2-K4")

    # Corrupt JSON and invalid UTF-8 bytes fail closed.
    for bad_bytes, match in (
        (b"{not json", "not readable JSON"),
        (b"\xff\xfe\x00", "not readable JSON"),
        (b"[]", "no tensors object"),
        (b"{}", "no tensors object"),
        (b'{"tensors": []}', "no tensors object"),
        (b'{"tensors": null}', "no tensors object"),
    ):
        manifest_path.write_bytes(bad_bytes)
        with pytest.raises(release.Refused, match=match):
            release.fitq2_has_experts(output)
        with pytest.raises(release.Refused, match=match):
            release.check_card(card, output, "Model-FITQ2-K4")


def test_verify_catches_single_bit_flip_across_all_record_kinds(tmp_path, monkeypatch):
    """Streaming ``tensor_sha256`` verification catches a 1-bit flip in any record kind (dense core
    packed streams/s_row/out_signs, routed expert packed streams/out_signs, exact native tensor,
    input signs record, plain8 q, and int8row q) even across bounded multi-chunk reads."""
    monkeypatch.setattr(fitq2_verify, "HASH_CHUNK", 128)  # exercise multi-chunk streaming reads
    output, _, _ = write(tmp_path / "std", small_plan())
    manifest = json.loads((output / fitq2.MANIFEST).read_text())
    shards = manifest["meta"]["shards"]
    tensors = manifest["tensors"]

    targets = [
        ("model.layers.0.self_attn.q_proj.weight", "streams", 17),       # dense core packed streams
        ("model.layers.0.self_attn.q_proj.weight", "s_row", 0),          # dense core s_row mantissa LSB (stays positive normal)
        ("model.layers.0.self_attn.q_proj.weight", "out_signs", 3),      # dense core out_signs
        ("model.layers.1.mlp.experts.2.down_proj.weight", "streams", 99),  # routed expert packed streams
        ("model.layers.1.mlp.experts.2.down_proj.weight", "out_signs", 1),  # routed expert out_signs
        ("model.layers.0.input_layernorm.weight", "data", 5),            # exact native tensor
        ("L0.in.core.k256", "bits", 2),                                  # input signs record
    ]
    for rname, part_field, rel_offset in targets:
        rec = tensors[rname]
        shard = shards[rec["shard"]]
        path, start, end = fitq2_verify._part_extent(output, shard, rec["parts"][part_field])
        assert start + rel_offset < end
        orig = path.read_bytes()
        damaged = bytearray(orig)
        damaged[start + rel_offset] ^= 1
        path.write_bytes(damaged)
        try:
            with pytest.raises(fitq2_verify.Problems, match=rf"{re.escape(rname)}.*tensor_sha256 mismatch"):
                fitq2_verify.verify(output)
        finally:
            path.write_bytes(orig)

    # Also cover plain8 and int8row records.
    plan_p8 = fitq2.Plan(
        [
            fitq2.Int8Row("model.embed_tokens.weight", (VOCAB, HIDDEN), "embed", -1, "native", "embedding"),
            Linear("lm_head.weight", "plain8", (VOCAB, HIDDEN), "head", -1, "core", "head"),
        ],
        names=NAMES,
        model_type="qwen4_moe",
        min_bytes=1,
        max_bytes=200_000,
    )
    recs = Records(seed=19)
    j2 = journaling.Journal(tmp_path / "p8/journal", tmp_path / "p8/out", dict(test="p8"),
                            [f"pkg/{f}" for f in plan_p8.files])
    try:
        w2 = fitq2.Writer(j2, plan_p8, adapter(tmp_path / "p8"), directory="pkg", provenance=dict(schema="test"))
        scales = np.full((VOCAB,), 0.125, dtype="<f2")
        u8 = np.full((VOCAB, HIDDEN), 130, dtype=np.uint8)
        w2.int8row("embed", "model.embed_tokens.weight", scales, u8)
        w2.seal("embed")
        j2.seal("embed")
        w2.linear("head", "lm_head.weight", recs("plain8", (VOCAB, HIDDEN)))
        w2.seal("head")
        j2.seal("head")
        w2.finalize(None)
    finally:
        j2.close()
    p8_out = tmp_path / "p8/out/pkg"
    steps = []
    assert fitq2_verify.verify(p8_out, progress=steps.append)["status"] == "passed"
    assert "tensor_sha256" in steps
    m2 = json.loads((p8_out / fitq2.MANIFEST).read_text())
    for rname, part_field in (("model.embed_tokens.weight", "u8"), ("lm_head.weight", "u8")):
        rec = m2["tensors"][rname]
        shard = m2["meta"]["shards"][rec["shard"]]
        path, start, _ = fitq2_verify._part_extent(p8_out, shard, rec["parts"][part_field])
        orig = path.read_bytes()
        damaged = bytearray(orig)
        damaged[start + 200] ^= 1
        path.write_bytes(damaged)
        try:
            with pytest.raises(fitq2_verify.Problems, match=rf"{re.escape(rname)}.*tensor_sha256 mismatch"):
                fitq2_verify.verify(p8_out)
        finally:
            path.write_bytes(orig)
