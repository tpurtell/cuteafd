"""CPU-only unit tests for Item #96 longctx-v1 dataset packager, schema/2 manifest, and prefix/2 proofs."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))

from fidelity_windows import (  # noqa: E402
    LONGCTX_MAX_TOKENS,
    LONGCTX_PREFIX_PROBE_SCHEMA,
    LONGCTX_PREFIX_SCHEMA,
    LONGCTX_PROFILE,
    LONGCTX_SCORED_ROWS,
    LONGCTX_WINDOWS,
    SET_SCHEMA,
    build_longctx_prefix_probe,
    canonical,
    longctx_bucket,
    set_hash,
    tokens_sha256,
    validate_longctx_prefix_probe,
    validate_longctx_prefix_qualification,
    validate_qualification,
    validate_reference,
    validate_set,
)

spec = importlib.util.spec_from_file_location(
    "reference_packaging_longctx",
    ROOT / "scripts/bench/package-reference-only-fidelity.py",
)
packager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packager)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_local_tokenizer(directory: Path, vocab_size: int = 1025) -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    vocab = {"[UNK]": 0}
    for i in range(1, vocab_size):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_path = directory / "tokenizer.json"
    tok.save(str(tok_path))
    return tok_path, _sha256_bytes(tok_path.read_bytes())


def _make_longctx_panel(
    *,
    constructed: bool = True,
    vocab_size: int = 1025,
    tokenizer_sha: str = "a" * 64,
) -> dict:
    # 8 windows per cell: (A, 16-24K), (A, 24-32K), (B, 16-24K), (B, 24-32K)
    band1_starts = [16384, 16448, 17000, 18000, 19500, 21000, 22500, 24000]
    band2_starts_a = [24576, 24640, 26000, 27500, 29000, 30720, 31500, 32256]
    band2_starts_b = [24640, 25500, 27000, 28500, 29500, 30720, 31400, 32100]

    windows = []
    idx = 0
    for block, domain, b1, b2 in (
        ("A", "long_reasoning_retrieval", band1_starts, band2_starts_a),
        ("B", "long_code", band1_starts, band2_starts_b),
    ):
        for band, starts in (("16-24K", b1), ("24-32K", b2)):
            for cell_i, start in enumerate(starts):
                idx += 1
                total = start + LONGCTX_SCORED_ROWS
                # Unique, deterministic token sequence inside [1, vocab_size - 1]
                base_tok = 1 + (idx % max(vocab_size - 2, 1))
                prompt_tokens = [base_tok] * (start - 2) + [1 + ((idx * 7) % max(vocab_size - 2, 1)), 1 + ((idx * 13) % max(vocab_size - 2, 1))]
                gen_tokens = [1 + ((idx + j) % max(vocab_size - 2, 1)) for j in range(LONGCTX_SCORED_ROWS)]
                tokens = prompt_tokens + gen_tokens
                assert len(tokens) == total
                wid = f"{block.lower()}_{band.lower().replace('-', '_')}_{cell_i:02d}"
                windows.append({
                    "id": wid,
                    "block": block,
                    "domain": domain,
                    "bucket": band,
                    "length_band": band,
                    "prompt_len": start,
                    "generation_limit": LONGCTX_SCORED_ROWS,
                    "score_from": start,
                    "source_prompt_id": f"prompt-{wid}",
                    "source_prompt_sha256": tokens_sha256(prompt_tokens),
                    "tokens": tokens,
                    "roles": ["ctx"] * start + ["gen"] * LONGCTX_SCORED_ROWS,
                })

    snapshot_rev = "1" * 40
    manifest = {
        "schema": SET_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "family": "qwen3_5",
        "checkpoint": "Qwen/Qwen3.5-9B",
        "model": "Qwen/Qwen3.5-9B",
        "tokenizer_sha256": tokenizer_sha,
        "generation_arm": {
            "checkpoint": "Qwen/Qwen3.5-9B",
            "text_source": "local",
            "snapshot_revision": snapshot_rev,
        },
        "reference_snapshot": {
            "checkpoint": "Qwen/Qwen3.5-9B",
            "snapshot_revision": snapshot_rev,
            "precision": "BF16",
            "config_sha256": "2" * 64,
            "tokenizer_sha256": tokenizer_sha,
        },
        "quick_windows": [],
        "windows": windows,
    }
    if constructed:
        manifest["non_quality_constructed_fixture"] = True
    manifest["set_sha256"] = set_hash(manifest)
    return manifest


def _make_prefix2_proof(
    panel: dict,
    identity: dict,
    source_pin: dict,
    *,
    vocab_size: int = 1025,
    band1_wid: str | None = None,
    band2_wid: str | None = None,
    longest_wid: str | None = None,
) -> dict:
    p1 = build_longctx_prefix_probe(
        panel, "16-24K", band1_wid, allow_constructed_fixture=bool(panel.get("non_quality_constructed_fixture"))
    )
    p2 = build_longctx_prefix_probe(
        panel, "24-32K", band2_wid, allow_constructed_fixture=bool(panel.get("non_quality_constructed_fixture"))
    )
    longest = (
        next(w for w in panel["windows"] if w["id"] == longest_wid)
        if longest_wid is not None
        else max(panel["windows"], key=lambda w: len(w["tokens"]))
    )

    def _band_entry(probe: dict, tag: str) -> dict:
        return {
            "length_band": probe["length_band"],
            "source_window": probe["source_window"],
            "source_window_tokens_sha256": probe["source_window_tokens_sha256"],
            "canonical_score_from": probe["canonical_score_from"],
            "proof_score_from": probe["proof_score_from"],
            "lengths": probe["lengths"],
            "slice_tokens_sha256": probe["slice_tokens_sha256"],
            "proof_range_note": probe["proof_range_note"],
            "rows": LONGCTX_SCORED_ROWS,
            "vocab": vocab_size,
            "fixed_rows": 128,
            "passed": True,
            "finite": True,
            "different_rows": [],
            "argmax_disagreements": 0,
            "logits_sha256": [
                _sha256_bytes(f"{tag}-short".encode()),
                _sha256_bytes(f"{tag}-ext".encode()),
            ],
        }

    proof = {
        "schema": LONGCTX_PREFIX_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "family": panel["family"],
        "set_sha256": panel["set_sha256"],
        "snapshot_identity": identity,
        "source_pin": source_pin,
        "fixed_rows": 128,
        "vocab": vocab_size,
        "passed": True,
        "finite": True,
        "bands": {
            "16-24K": _band_entry(p1, "b1"),
            "24-32K": _band_entry(p2, "b2"),
        },
        "longest_boundary": {
            "source_window": longest["id"],
            "source_window_tokens_sha256": tokens_sha256(longest["tokens"]),
            "canonical_score_from": longest["score_from"],
            "length": len(longest["tokens"]),
            "rows": LONGCTX_SCORED_ROWS,
            "vocab": vocab_size,
            "passed": True,
            "finite": True,
            "bit_exact": True,
            "different_rows": [],
            "argmax_disagreements": 0,
            "logits_sha256": _sha256_bytes(b"longest-boundary-logits"),
        },
    }
    if panel.get("non_quality_constructed_fixture") is True:
        proof["non_quality_constructed_fixture"] = True
    return proof


def _stage_longctx_source(
    tmp_path: Path,
    *,
    vocab_size: int = 1025,
    constructed: bool = True,
    ctx_rows_override: int = 0,
) -> tuple[Path, Path, Path, dict]:
    tok_dir = tmp_path / "tok"
    tok_path, tok_sha = _make_local_tokenizer(tok_dir, vocab_size=vocab_size)
    panel = _make_longctx_panel(constructed=constructed, vocab_size=vocab_size, tokenizer_sha=tok_sha)
    identity = copy.deepcopy(panel["reference_snapshot"])
    source_pin = {
        "checkpoint": panel["checkpoint"],
        "revision": identity["snapshot_revision"],
        "modeling_sha256": "3" * 64,
        "source_tree_sha256": "4" * 64,
    }
    proof = _make_prefix2_proof(panel, identity, source_pin, vocab_size=vocab_size)

    src = tmp_path / "source"
    (src / "golden").mkdir(parents=True)
    (src / "full").mkdir(parents=True)

    # Create deterministic F16 log-softmax rows (identical row vector across windows for speed; still real 512 x vocab F16)
    base_row = np.full(vocab_size, -9.0, dtype=np.float64)
    base_row[0] = -1.5
    base_row[1] = -2.0
    base_row -= np.log(np.exp(base_row).sum())
    base_f16 = base_row.astype("<f2")
    raw_block = np.broadcast_to(base_f16, (LONGCTX_SCORED_ROWS, vocab_size)).copy()
    raw_bytes = raw_block.tobytes()
    raw_sha = _sha256_bytes(raw_bytes)

    # Exact F64 NLL from the F16 row on each target token
    norm = float(np.log(np.exp(base_f16.astype(np.float64)).sum()))
    row_logp = base_f16.astype(np.float64) - norm
    total_nll = 0.0
    total_agree = 0
    argmax_tok = int(np.argmax(row_logp))

    row_entries = []
    full_seal_files = []
    for w in panel["windows"]:
        rel_name = f"{w['id']}.f16"
        (src / "full" / rel_name).write_bytes(raw_bytes)
        targets = w["tokens"][w["score_from"]:]
        total_nll += float((-row_logp[targets]).sum())
        total_agree += sum(1 for t in targets if t == argmax_tok)
        row_entries.append({
            "id": w["id"],
            "path": rel_name,
            "positions": list(range(w["score_from"], len(w["tokens"]))),
            "shape": [LONGCTX_SCORED_ROWS, vocab_size],
            "sha256": raw_sha,
        })
        full_seal_files.append({"path": rel_name, "sha256": raw_sha})

    scored_total = LONGCTX_SCORED_ROWS * LONGCTX_WINDOWS
    mean_nll = total_nll / scored_total
    gen_top1 = total_agree / scored_total

    rows_json = {
        "set_sha256": panel["set_sha256"],
        "vocab": vocab_size,
        "dtype": "<f2",
        "kind": "log_softmax",
        "windows": row_entries,
    }
    (src / "full/rows.json").write_bytes(canonical(rows_json) + b"\n")
    full_seal = {"set_sha256": panel["set_sha256"], "files": full_seal_files}
    (src / "full.sha256.json").write_bytes(canonical(full_seal) + b"\n")

    meta = {
        "schema": "cuteafd.fidelity.golden/2",
        "set_sha256": panel["set_sha256"],
        "family": panel["family"],
        "checkpoint": panel["checkpoint"],
        "snapshot_identity": identity,
        "source_pin": source_pin,
        "platform": {"gpu": "CPU-mock"},
        "tokenizers": "0.21.0",
        "torch": "2.6.0",
        "transformers": "4.57.6",
        "attention": "eager",
        "mtp": False,
        "use_cache": False,
        "gates": {"fixed_rows": 128},
        "scored_tokens": scored_total,
        "nll": mean_nll,
        "prefix_qualification": proof,
    }
    if constructed:
        meta["non_quality_constructed_fixture"] = True
    (src / "golden/meta.json").write_bytes(canonical(meta) + b"\n")
    (src / "golden/windows.json").write_bytes(canonical(panel) + b"\n")

    runtime = {
        "schema": "cuteafd.fidelity.platform/1",
        "image": "cuteafd-coordinator-dev:test",
        "image_sha256": "5" * 64,
        "compute_capability": [12, 0],
        "tokenizers_dist_sha256": "6" * 64,
        "tokenizers_hash_kind": "sha256 of canonical RECORD-verified installed file inventory",
        "tokenizers_record_sha256": "7" * 64,
        "tokenizers_native_sha256": "8" * 64,
        "dependency_install": "Pinned Transformers source; RECORD verified",
    }
    (src / "platform.json").write_bytes(canonical(runtime) + b"\n")

    seal_files = [
        {"path": name, "sha256": packager.digest(src / name)}
        for name in ("golden/meta.json", "golden/windows.json", "full/rows.json", "platform.json")
    ]
    golden_seal = {
        "set_sha256": panel["set_sha256"],
        "full_seal_sha256": packager.digest(src / "full.sha256.json"),
        "files": seal_files,
    }
    (src / "golden-seal.json").write_bytes(canonical(golden_seal) + b"\n")

    gen_count = scored_total - ctx_rows_override
    validation = {
        "passed": True,
        "engine_parity": False,
        "set_sha256": panel["set_sha256"],
        "golden_seal_sha256": packager.digest(src / "golden-seal.json"),
        "full_seal_sha256": packager.digest(src / "full.sha256.json"),
        "scored_tokens": scored_total,
        "nll": mean_nll,
        "scored_tokens_gen": gen_count,
        "scored_tokens_ctx": ctx_rows_override,
        "nll_gen": mean_nll,
        "nll_ctx": mean_nll if ctx_rows_override else None,
        "gen_top1": gen_top1,
    }
    if constructed:
        validation["non_quality_constructed_fixture"] = True
    (src / "reference-validation.json").write_bytes(canonical(validation) + b"\n")

    lic = tmp_path / "LICENSE"
    lic.write_text("MIT License\n")
    return src, tok_path, lic, panel


def test_longctx_v1_packager_positive_e2e_constructed_and_real(tmp_path):
    # 1. Constructed mock-test packaging with explicit mock opt-in (vocab=1025 > 1024, W=32)
    src, tok_path, lic, panel = _stage_longctx_source(tmp_path / "mock", vocab_size=1025, constructed=True)
    out = tmp_path / "out_mock"
    cfg = "qwen35-9b-longctx-v1_20261201_mock"
    index = packager.package(
        src, out, cfg, tok_path, lic,
        profile=LONGCTX_PROFILE,
        allow_constructed_fixture=True,
    )
    assert index["non_quality_constructed_fixture"] is True

    dest = out / cfg
    manifest = json.loads((dest / "manifest.json").read_text())
    qualification = json.loads((dest / "qualification.json").read_text())
    readme = (dest / "README.md").read_text()

    # Exact dataset/2 schema & distinct storage vs qualification kind
    assert manifest["schema"] == "cuteafd.fidelity.dataset/2"
    assert manifest["profile"] == LONGCTX_PROFILE
    assert manifest["scope_tokens"] == [16384, 32768]
    assert manifest["kind"] == "reference-top1024-plus-tail"
    assert manifest["vocab"] == 1025
    assert manifest["top_k"] == 1024
    assert len(manifest["files"]) == LONGCTX_WINDOWS == 32
    assert manifest["expect"]["tripwires"] == packager.POLICY_EXPECT["tripwires"]
    assert manifest["non_quality_constructed_fixture"] is True

    assert qualification["schema"] == "cuteafd.fidelity.qualification/2"
    assert qualification["profile"] == LONGCTX_PROFILE
    assert qualification["kind"] == "reference"
    assert qualification["qualifies"] is True
    assert qualification["engine_parity"] is False
    assert qualification["scored_tokens"] == 16384
    assert qualification["scored_tokens_gen"] == 16384
    assert qualification["scored_tokens_ctx"] == 0
    assert qualification["nll_ctx"] is None
    assert "standard_generated_rows" not in qualification
    assert qualification["prefix_qualification"]["schema"] == LONGCTX_PREFIX_SCHEMA
    assert qualification["non_quality_constructed_fixture"] is True

    # Real safetensors payload verification on a 24-32K ceiling window
    ceiling_w = max(panel["windows"], key=lambda w: len(w["tokens"]))
    tensors = load_file(str(dest / f"{ceiling_w['id']}.safetensors"))
    assert tensors["top_ids"].shape == (512, 1024)
    assert tensors["top_log_probs"].shape == (512, 1024)
    assert tensors["roles"].tolist() == [1] * 512
    assert tensors["positions"].tolist() == list(range(ceiling_w["score_from"], len(ceiling_w["tokens"])))

    # Accurate prefix/2 README wording (no 576/640, no quick subset)
    assert "prefix/2" in readme
    assert "16-24K" in readme and "24-32K" in readme
    assert "longest boundary 32768" in readme
    assert "NON-QUALITY CONSTRUCTED FIXTURE" in readme
    assert "576/640" not in readme
    assert "quick subset" not in readme

    # 2. Non-constructed packaging (real path, allow_constructed_fixture=False)
    src_real, tok_real, lic_real, _ = _stage_longctx_source(tmp_path / "real", vocab_size=1025, constructed=False)
    out_real = tmp_path / "out_real"
    cfg_real = "qwen35-9b-longctx-v1_20261201_real"
    idx_real = packager.package(src_real, out_real, cfg_real, tok_real, lic_real, profile=LONGCTX_PROFILE)
    assert "non_quality_constructed_fixture" not in idx_real
    m_real = json.loads((out_real / cfg_real / "manifest.json").read_text())
    q_real = json.loads((out_real / cfg_real / "qualification.json").read_text())
    r_real = (out_real / cfg_real / "README.md").read_text()
    assert "non_quality_constructed_fixture" not in m_real
    assert "non_quality_constructed_fixture" not in q_real
    assert "NON-QUALITY CONSTRUCTED FIXTURE" not in r_real


def test_longctx_v1_refuses_vocab_le_1024(tmp_path):
    panel = _make_longctx_panel(constructed=True, vocab_size=1025)
    identity = copy.deepcopy(panel["reference_snapshot"])
    pin = {"checkpoint": panel["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    for bad_vocab in (256, 1024):
        proof = _make_prefix2_proof(panel, identity, pin, vocab_size=1025)
        proof["vocab"] = bad_vocab
        with pytest.raises(ValueError, match="vocab > 1024"):
            validate_longctx_prefix_qualification(proof, panel, identity, pin, allow_constructed_fixture=True)
        # compact_tensors itself never weakens vocab > 1024
        w = panel["windows"][0]
        full = np.full((512, bad_vocab), -8.0, dtype="<f2")
        with pytest.raises(ValueError, match="invalid full-row geometry"):
            packager.compact_tensors(full, w)


def test_longctx_v1_refuses_block_c_and_non_gen_scored_rows(tmp_path):
    base = _make_longctx_panel(constructed=False)
    validate_set(base)

    # block == "C"
    p_c = copy.deepcopy(base)
    p_c["windows"][0]["block"] = "C"
    p_c["set_sha256"] = set_hash(p_c)
    with pytest.raises(ValueError, match="block C"):
        validate_set(p_c)

    # ctx role inside scored 512 rows
    p_ctx = copy.deepcopy(base)
    p_ctx["windows"][0]["roles"][-1] = "ctx"
    p_ctx["set_sha256"] = set_hash(p_ctx)
    with pytest.raises(ValueError, match="100% role == 'gen'"):
        validate_set(p_ctx)

    # gen role inside prompt prefix
    p_gen = copy.deepcopy(base)
    p_gen["windows"][0]["roles"][0] = "gen"
    p_gen["set_sha256"] = set_hash(p_gen)
    with pytest.raises(ValueError, match="prompt prefix roles must all be ctx"):
        validate_set(p_gen)

    # Non-zero ctx count in reference-validation.json refused by packager
    src, tok_path, lic, _ = _stage_longctx_source(tmp_path / "ctx_val", constructed=False, ctx_rows_override=1)
    with pytest.raises(ValueError, match="zero context rows"):
        packager.package(src, tmp_path / "out_ctx", "cfg-ctx", tok_path, lic, profile=LONGCTX_PROFILE)


def test_longctx_v1_refuses_length_gt_32768_and_band_violations():
    base = _make_longctx_panel(constructed=False)

    # len(tokens) > 32768
    p_over = copy.deepcopy(base)
    w_ceil = max(p_over["windows"], key=lambda w: len(w["tokens"]))
    w_ceil["tokens"].append(1)
    w_ceil["roles"].append("gen")
    p_over["set_sha256"] = set_hash(p_over)
    with pytest.raises(ValueError, match="32768"):
        validate_set(p_over)

    # score_from < 16384
    p_low = copy.deepcopy(base)
    w0 = p_low["windows"][0]
    w0["score_from"] = 16383
    w0["prompt_len"] = 16383
    w0["tokens"] = w0["tokens"][:16383 + 512]
    w0["roles"] = ["ctx"] * 16383 + ["gen"] * 512
    w0["source_prompt_sha256"] = tokens_sha256(w0["tokens"][:16383])
    p_low["set_sha256"] = set_hash(p_low)
    with pytest.raises(ValueError, match="16384"):
        validate_set(p_low)

    # Band mismatch
    p_band = copy.deepcopy(base)
    p_band["windows"][0]["length_band"] = "24-32K"
    p_band["set_sha256"] = set_hash(p_band)
    with pytest.raises(ValueError, match="length_band"):
        validate_set(p_band)

    assert longctx_bucket(16384) == "16-24K"
    assert longctx_bucket(24575) == "16-24K"
    assert longctx_bucket(24576) == "24-32K"
    assert longctx_bucket(32256) == "24-32K"
    with pytest.raises(ValueError):
        longctx_bucket(16383)
    with pytest.raises(ValueError):
        longctx_bucket(32257)


def test_longctx_v1_refuses_wrong_w_unbalanced_cells_and_duplicate_prompts():
    base = _make_longctx_panel(constructed=False)

    # Wrong W != 32
    p_w31 = copy.deepcopy(base)
    p_w31["windows"].pop()
    p_w31["set_sha256"] = set_hash(p_w31)
    with pytest.raises(ValueError, match="exactly 32 windows"):
        validate_set(p_w31)

    # Unbalanced cells (9 in A/16-24K, 7 in B/16-24K)
    p_unbal = copy.deepcopy(base)
    b1 = next(w for w in p_unbal["windows"] if w["block"] == "B" and w["length_band"] == "16-24K")
    b1["block"] = "A"
    b1["domain"] = "long_reasoning_retrieval"
    p_unbal["set_sha256"] = set_hash(p_unbal)
    with pytest.raises(ValueError, match="exactly 8 windows"):
        validate_set(p_unbal)

    # Duplicate source_prompt_id
    p_dup_id = copy.deepcopy(base)
    p_dup_id["windows"][1]["source_prompt_id"] = p_dup_id["windows"][0]["source_prompt_id"]
    p_dup_id["set_sha256"] = set_hash(p_dup_id)
    with pytest.raises(ValueError, match="distinct source_prompt_id"):
        validate_set(p_dup_id)

    # Identical prompt tokens despite distinct prompt IDs
    p_dup_tok = copy.deepcopy(base)
    src_w = p_dup_tok["windows"][0]
    dst_w = p_dup_tok["windows"][1]
    start = src_w["score_from"]
    dst_w["score_from"] = start
    dst_w["prompt_len"] = start
    dst_w["tokens"] = list(src_w["tokens"][:start]) + list(dst_w["tokens"][-512:])
    dst_w["roles"] = ["ctx"] * start + ["gen"] * 512
    dst_w["source_prompt_sha256"] = tokens_sha256(dst_w["tokens"][:start])
    p_dup_tok["set_sha256"] = set_hash(p_dup_tok)
    with pytest.raises(ValueError, match="distinct prompt token hashes"):
        validate_set(p_dup_tok)

    # Non-empty quick_windows refused
    p_quick = copy.deepcopy(base)
    p_quick["quick_windows"] = [p_quick["windows"][0]["id"]]
    p_quick["set_sha256"] = set_hash(p_quick)
    with pytest.raises(ValueError, match="empty quick_windows"):
        validate_set(p_quick)


def test_longctx_v1_prefix2_refuses_out_of_band_starts_and_mismatched_slice_hashes():
    panel = _make_longctx_panel(constructed=False)
    identity = copy.deepcopy(panel["reference_snapshot"])
    pin = {"checkpoint": panel["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}

    # Band 1 window at exact 16384 (< 16448 -> proof_score_from would be 16320 < 16384)
    w_b1_edge = next(w for w in panel["windows"] if w["score_from"] == 16384)
    with pytest.raises(ValueError, match=">= 16448"):
        build_longctx_prefix_probe(panel, "16-24K", w_b1_edge["id"])

    # Band 2 window at exact 24576 (< 24640 -> proof_score_from would be 24512 < 24576)
    w_b2_edge = next(w for w in panel["windows"] if w["score_from"] == 24576)
    with pytest.raises(ValueError, match=">= 24640"):
        build_longctx_prefix_probe(panel, "24-32K", w_b2_edge["id"])

    # Also test validate_longctx_prefix_qualification rejects out-of-band proof directly
    proof = _make_prefix2_proof(panel, identity, pin)
    validate_qualification(proof, panel, identity, source_pin=pin)

    bad_b1 = copy.deepcopy(proof)
    bad_b1["bands"]["16-24K"]["source_window"] = w_b1_edge["id"]
    with pytest.raises(ValueError, match="16448"):
        validate_longctx_prefix_qualification(bad_b1, panel, identity, pin)

    bad_b2 = copy.deepcopy(proof)
    bad_b2["bands"]["24-32K"]["source_window"] = w_b2_edge["id"]
    with pytest.raises(ValueError, match="24640"):
        validate_longctx_prefix_qualification(bad_b2, panel, identity, pin)

    # Mismatched tokens[:L_short] or tokens[:L_ext] hash
    for idx in (0, 1):
        bad_hash = copy.deepcopy(proof)
        bad_hash["bands"]["16-24K"]["slice_tokens_sha256"][idx] = "f" * 64
        with pytest.raises(ValueError, match="mismatched literal prefix"):
            validate_longctx_prefix_qualification(bad_hash, panel, identity, pin)

    # Mismatched longest_boundary (pointing to a shorter window)
    shorter = next(w for w in panel["windows"] if len(w["tokens"]) < LONGCTX_MAX_TOKENS)
    bad_lb = copy.deepcopy(proof)
    bad_lb["longest_boundary"]["source_window"] = shorter["id"]
    with pytest.raises(ValueError, match="longest canonical window"):
        validate_longctx_prefix_qualification(bad_lb, panel, identity, pin)

    # prefix/1 refused on longctx-v1 panel
    prefix1 = {
        "schema": "cuteafd.fidelity.prefix/1",
        "passed": True, "finite": True, "rows": 512, "different_rows": [],
        "argmax_disagreements": 0, "lengths": [576, 640], "score_from": 64,
        "fixed_rows": 128, "family": panel["family"], "set_sha256": panel["set_sha256"],
        "snapshot_identity": identity, "vocab": 1025,
    }
    with pytest.raises(ValueError, match="prefix/2"):
        validate_qualification(prefix1, panel, identity, source_pin=pin)


def test_longctx_v1_two_window_prefix_probe_refused_as_ordinary_panel():
    panel = _make_longctx_panel(constructed=False)
    probe = build_longctx_prefix_probe(panel, "24-32K")
    assert probe["schema"] == LONGCTX_PREFIX_PROBE_SCHEMA
    assert probe["proof_only"] is True
    assert len(probe["windows"]) == 2
    validate_longctx_prefix_probe(probe, panel)

    # Must NEVER pass validate_set as an ordinary panel
    with pytest.raises(ValueError, match="unsupported fidelity set schema"):
        validate_set(probe)
    with pytest.raises(ValueError, match="unsupported fidelity set schema"):
        validate_set(probe, allow_constructed_fixture=True)

    # Even if schema is forged to set/1, validate_set still refuses it
    forged = copy.deepcopy(probe)
    forged["schema"] = SET_SCHEMA
    forged["set_sha256"] = set_hash(forged)
    with pytest.raises(ValueError, match="exactly 32 windows"):
        validate_set(forged)

    # Tampered slice tokens refused by typed proof validator
    tampered = copy.deepcopy(probe)
    tampered["windows"][0]["tokens"][0] ^= 1
    tampered["set_sha256"] = set_hash(tampered)
    with pytest.raises(ValueError, match="canonical literal prefix slice"):
        validate_longctx_prefix_probe(tampered, panel)

    # Wrong parent binding refused
    other_panel = copy.deepcopy(panel)
    other_panel["windows"][0]["tokens"][0] = (other_panel["windows"][0]["tokens"][0] % 1000) + 2
    other_panel["windows"][0]["source_prompt_sha256"] = tokens_sha256(
        other_panel["windows"][0]["tokens"][:other_panel["windows"][0]["score_from"]]
    )
    other_panel["set_sha256"] = set_hash(other_panel)
    with pytest.raises(ValueError, match="parent identity mismatch"):
        validate_longctx_prefix_probe(probe, other_panel)


def test_longctx_v1_constructed_fixture_refused_in_real_paths(tmp_path):
    src, tok_path, lic, panel = _stage_longctx_source(tmp_path, vocab_size=1025, constructed=True)
    meta = json.loads((src / "golden/meta.json").read_text())

    # Refused by validate_set without explicit mock opt-in
    with pytest.raises(ValueError, match="non_quality_constructed_fixture"):
        validate_set(panel)

    # Refused by validate_longctx_prefix_probe without explicit mock opt-in
    probe = build_longctx_prefix_probe(panel, "16-24K", allow_constructed_fixture=True)
    with pytest.raises(ValueError, match="non_quality_constructed_fixture"):
        validate_longctx_prefix_probe(probe, panel)

    # Refused by validate_reference / validate_qualification without explicit mock opt-in
    with pytest.raises(ValueError, match="non_quality_constructed_fixture"):
        validate_reference(meta, panel)

    # Refused by packager.package without explicit mock opt-in
    with pytest.raises(ValueError, match="non_quality_constructed_fixture"):
        packager.package(src, tmp_path / "out_refused", "cfg-refused", tok_path, lic, profile=LONGCTX_PROFILE)

    # Refused by standard profile (cannot smuggle longctx-v1 or constructed fixture into schema/1)
    with pytest.raises(ValueError, match="non-standard panel profile"):
        packager.package(src, tmp_path / "out_std", "cfg-std", tok_path, lic, profile="standard")

    # Refused via CLI without --allow-constructed-fixture-for-mock-test
    cmd = [
        sys.executable, str(ROOT / "scripts/bench/package-reference-only-fidelity.py"),
        "--source", str(src), "--out", str(tmp_path / "out_cli_refused"),
        "--tokenizer", str(tok_path), "--license", str(lic),
        "--config", "cfg-cli-refused", "--profile", LONGCTX_PROFILE,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode != 0
    assert "non_quality_constructed_fixture" in res.stderr
    assert not (tmp_path / "out_cli_refused").exists()


def test_standard_schema1_576_640_validation_remains_unchanged():
    window = {
        "id": "w0", "block": "A", "bucket": "0-2K",
        "tokens": [1] * 640, "roles": ["ctx"] * 64 + ["gen"] * 576, "score_from": 64,
    }
    manifest = {
        "schema": SET_SCHEMA, "family": "qwen3_5", "checkpoint": "Qwen/Qwen3.5-9B",
        "model": "Qwen/Qwen3.5-9B", "generation_arm": {"checkpoint": "Qwen/Qwen3.5-9B"},
        "quick_windows": ["w0"], "windows": [window],
    }
    manifest["set_sha256"] = set_hash(manifest)
    validate_set(manifest)
    identity = {"snapshot_revision": "1" * 40, "checkpoint": "Qwen/Qwen3.5-9B"}
    proof1 = {
        "schema": "cuteafd.fidelity.prefix/1", "passed": True, "finite": True, "rows": 512,
        "different_rows": [], "argmax_disagreements": 0, "lengths": [576, 640], "score_from": 64,
        "fixed_rows": 128, "family": "qwen3_5", "set_sha256": manifest["set_sha256"],
        "snapshot_identity": identity, "vocab": 1025,
    }
    validate_qualification(proof1, manifest, identity)

    # prefix/2 refused on ordinary schema/1 manifest
    with pytest.raises(ValueError, match="prefix-invariance qualification"):
        validate_qualification({**proof1, "schema": LONGCTX_PREFIX_SCHEMA}, manifest, identity)
