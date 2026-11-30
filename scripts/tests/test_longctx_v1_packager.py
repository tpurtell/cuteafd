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

val_spec = importlib.util.spec_from_file_location(
    "validate_fidelity_longctx",
    ROOT / "scripts/bench/validate-fidelity-dataset.py",
)
validator = importlib.util.module_from_spec(val_spec)
val_spec.loader.exec_module(validator)

fin_spec = importlib.util.spec_from_file_location(
    "finalize_fidelity_longctx",
    ROOT / "scripts/bench/finalize-fidelity-dataset.py",
)
finalizer = importlib.util.module_from_spec(fin_spec)
fin_spec.loader.exec_module(finalizer)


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


def _position_logits_f32(positions: list[int], vocab_size: int) -> np.ndarray:
    """Distinct, deterministic F32 logit row per absolute token position (Review #363 #8)."""
    n = len(positions)
    arr = np.full((n, vocab_size), -9.0, dtype="<f4")
    pos_arr = np.asarray(positions, dtype=np.int64)
    c0 = pos_arr % vocab_size
    c1 = (c0 + 1) % vocab_size
    c2 = (c0 + 2) % vocab_size
    c3 = (c0 + 3) % vocab_size
    row_idx = np.arange(n)
    arr[row_idx, c0] = (-1.0 - (pos_arr % 29) * 0.02).astype("<f4")
    arr[row_idx, c1] = (-2.0 - (pos_arr % 19) * 0.015).astype("<f4")
    arr[row_idx, c2] = (-2.6 - (pos_arr % 13) * 0.01).astype("<f4")
    arr[row_idx, c3] = (-3.2 - (pos_arr % 11) * 0.01).astype("<f4")
    return arr


def _stage_raw_real_longctx_source(
    tmp_path: Path,
    *,
    vocab_size: int = 1025,
    source_pin: dict | None = None,
    source_identity_provider: str | None = None,
) -> tuple[Path, Path, Path, dict]:
    """Stage a complete unsealed real (non-constructed) longctx-v1 oracle with distinct position-sensitive F32 logits."""
    tok_dir = tmp_path / "tok"
    tok_path, tok_sha = _make_local_tokenizer(tok_dir, vocab_size=vocab_size)
    panel = _make_longctx_panel(constructed=False, vocab_size=vocab_size, tokenizer_sha=tok_sha)
    identity = copy.deepcopy(panel["reference_snapshot"])
    if source_pin is None:
        source_pin = {
            "checkpoint": panel["checkpoint"],
            "revision": identity["snapshot_revision"],
            "modeling_sha256": "3" * 64,
            "source_tree_sha256": "4" * 64,
        }

    src = tmp_path / "source"
    (src / "golden/windows").mkdir(parents=True)
    (src / "full").mkdir(parents=True)

    top_k = 4
    total_nll = 0.0
    meta_windows = []
    row_entries = []
    compact_windows = []
    longest = max(panel["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    longest_f32_sha = None

    for w in panel["windows"]:
        wid = w["id"]
        positions = list(range(w["score_from"], len(w["tokens"])))
        targets = w["tokens"][w["score_from"]:]
        f32_block = _position_logits_f32(positions, vocab_size)
        f32_bytes = f32_block.tobytes()
        if wid == longest["id"]:
            longest_f32_sha = _sha256_bytes(f32_bytes)

        vals64 = f32_block.astype(np.float64)
        peaks = vals64.max(axis=1, keepdims=True)
        lse = peaks + np.log(np.exp(vals64 - peaks).sum(axis=1, keepdims=True))
        logp = vals64 - lse
        f16_bytes = logp.astype("<f2").tobytes()
        f16_sha = _sha256_bytes(f16_bytes)

        row_idx = np.arange(len(positions))
        target_lps = logp[row_idx, targets]
        w_loss = float((-target_lps).sum())
        w_nll = w_loss / len(positions)
        total_nll += w_loss

        w_dir = src / "golden/windows" / wid
        w_dir.mkdir(parents=True)
        np.asarray(w["tokens"], dtype="<i4").tofile(w_dir / "tokens.bin")
        (w_dir / "logits.bin").write_bytes(f32_bytes)
        w_entry = {
            "id": wid,
            "path": f"windows/{wid}",
            "positions": positions,
            "vocab": vocab_size,
            "scored_tokens": len(positions),
            "nll": w_nll,
        }
        (w_dir / "meta.json").write_bytes(canonical(w_entry) + b"\n")
        meta_windows.append(w_entry)

        rel_f16 = f"{wid}.f16"
        (src / "full" / rel_f16).write_bytes(f16_bytes)
        row_entries.append({
            "id": wid,
            "path": rel_f16,
            "positions": positions,
            "shape": [LONGCTX_SCORED_ROWS, vocab_size],
            "sha256": f16_sha,
        })

        # Compact top-4 per row (strictly distinct c0..c3 per position)
        compact_pos = []
        for i_row, (pos, target) in enumerate(zip(positions, targets)):
            c0 = pos % vocab_size
            order = [c0, (c0 + 1) % vocab_size, (c0 + 2) % vocab_size, (c0 + 3) % vocab_size]
            row_lp = logp[i_row]
            omitted = np.ones(vocab_size, dtype=bool)
            omitted[order] = False
            tail_lp = float(np.log(max(float(np.exp(row_lp[omitted]).sum(dtype=np.float64)), 1e-30)))
            compact_pos.append({
                "pos": pos,
                "next": target,
                "next_lp": float(row_lp[target]),
                "tail_lp": tail_lp,
                "top": [{"id": tid, "lp": float(row_lp[tid])} for tid in order],
            })
        compact_windows.append({
            "id": wid,
            "block": w["block"],
            "bucket": w["bucket"],
            "score_from": w["score_from"],
            "tokens": w["tokens"],
            "roles": w["roles"],
            "top_k": top_k,
            "positions": compact_pos,
        })

    # Stage real raw prefix/2 band probes (16-24K & 24-32K) using the exact same position-sensitive F32 rows
    bands_proof = {}
    for band in ("16-24K", "24-32K"):
        probe = build_longctx_prefix_probe(panel, band)
        probe_dir = src / f"golden/prefix-gate-{band}"
        probe_dir.mkdir(parents=True)
        (probe_dir / "windows.json").write_bytes(canonical(probe) + b"\n")
        probe_meta_windows = []
        probe_logit_hashes = []
        for idx_p, pw in enumerate(probe["windows"]):
            size = probe["lengths"][idx_p]
            p_positions = list(range(probe["proof_score_from"], size))
            p_block = _position_logits_f32(p_positions, vocab_size)
            p_bytes = p_block.tobytes()
            p_sha = _sha256_bytes(p_bytes)
            probe_logit_hashes.append(p_sha)
            sub_dir = probe_dir / pw["id"]
            sub_dir.mkdir(parents=True)
            np.asarray(pw["tokens"], dtype="<i4").tofile(sub_dir / "tokens.bin")
            (sub_dir / "logits.bin").write_bytes(p_bytes)
            probe_meta_windows.append({
                "id": pw["id"],
                "path": pw["id"],
                "positions": p_positions,
                "vocab": vocab_size,
            })
        probe_meta = {
            "set_sha256": probe["set_sha256"],
            "family": panel["family"],
            "checkpoint": panel["checkpoint"],
            "snapshot_identity": identity,
            "source_pin": source_pin,
            "attention": "eager",
            "mtp": False,
            "use_cache": False,
            "windows": probe_meta_windows,
        }
        (probe_dir / "meta.json").write_bytes(canonical(probe_meta) + b"\n")
        bands_proof[band] = {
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
            "logits_sha256": probe_logit_hashes,
        }

    assert longest_f32_sha is not None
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
        "bands": bands_proof,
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
            "logits_sha256": longest_f32_sha,
        },
    }

    scored_total = LONGCTX_SCORED_ROWS * LONGCTX_WINDOWS
    mean_nll = total_nll / scored_total

    rows_json = {
        "schema": "cuteafd.fidelity.rows/1",
        "family": panel["family"],
        "checkpoint": panel["checkpoint"],
        "set_sha256": panel["set_sha256"],
        "vocab": vocab_size,
        "dtype": "<f2",
        "kind": "log_softmax",
        "windows": row_entries,
    }
    (src / "full/rows.json").write_bytes(canonical(rows_json) + b"\n")

    compact_ref = {
        "schema": "cuteafd.fidelity.reference/2",
        "family": panel["family"],
        "checkpoint": panel["checkpoint"],
        "set_sha256": panel["set_sha256"],
        "vocab": vocab_size,
        "quick_windows": [],
        "source": {
            "snapshot_identity": identity,
            "prefix_qualification": proof,
        },
        "windows": compact_windows,
    }
    (src / "reference.json").write_bytes(canonical(compact_ref) + b"\n")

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
        "windows": meta_windows,
    }
    if source_identity_provider is not None:
        meta["source_identity_provider"] = source_identity_provider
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

    lic = tmp_path / "LICENSE"
    lic.write_text("MIT License\n")
    return src, tok_path, lic, panel


def test_longctx_v1_packager_positive_e2e_constructed_and_real(tmp_path):
    # 1. Constructed mock-test packaging with explicit mock opt-in (vocab=1025 > 1024, W=32)
    src, tok_path, lic, panel = _stage_longctx_source(tmp_path / "mock", vocab_size=1025, constructed=True)
    out = tmp_path / "out_mock"
    cfg = "qwen35-9b-longctx-v1_20261201_mock"
    receipt = packager.package(
        src, out, cfg, tok_path, lic,
        profile=LONGCTX_PROFILE,
        allow_constructed_fixture=True,
    )
    assert receipt["non_quality_constructed_fixture"] is True
    assert receipt["qualifies"] is False
    assert receipt["publishable"] is False
    assert receipt["publication_status"] == "CONSTRUCTED_MOCK_ONLY"
    assert (out / "mock-fixture-receipt.json").is_file()
    assert not (out / "config-entry.json").exists()

    dest = out / cfg
    manifest = json.loads((dest / "manifest.json").read_text())
    qualification = json.loads((dest / "qualification.json").read_text())
    readme = (dest / "README.md").read_text()

    # Exact dataset/2 schema & non-qualifying machine-readable mock status
    assert manifest["schema"] == "cuteafd.fidelity.dataset/2"
    assert manifest["profile"] == LONGCTX_PROFILE
    assert manifest["scope_tokens"] == [16384, 32768]
    assert manifest["kind"] == "reference-top1024-plus-tail"
    assert manifest["publication_status"] == "CONSTRUCTED_MOCK_ONLY"
    assert manifest["vocab"] == 1025
    assert manifest["top_k"] == 1024
    assert len(manifest["files"]) == LONGCTX_WINDOWS == 32
    assert manifest["expect"]["tripwires"] == packager.POLICY_EXPECT["tripwires"]
    assert manifest["non_quality_constructed_fixture"] is True

    assert qualification["schema"] == "cuteafd.fidelity.qualification/2"
    assert qualification["profile"] == LONGCTX_PROFILE
    assert qualification["kind"] == "reference"
    assert qualification["qualifies"] is False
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

    # Accurate prefix/2 README wording (separated band probes vs single-length longest boundary; no 576/640)
    assert "prefix/2" in readme
    assert "16-24K" in readme and "24-32K" in readme
    assert "starting 64 tokens before each canonical scored suffix" in readme
    assert "Longest-boundary check (single canonical length 32768" in readme
    assert "NON-QUALITY CONSTRUCTED FIXTURE" in readme
    assert "576/640" not in readme
    assert "quick subset" not in readme

    # 2. Real non-constructed E2E via validate-fidelity-dataset.py::validate_reference_only(seal=True) + packager
    src_real, tok_real, lic_real, _ = _stage_raw_real_longctx_source(tmp_path / "real", vocab_size=1025)
    val_result = validator.validate_reference_only(src_real, seal=True)
    assert val_result["schema"] == "cuteafd.fidelity.reference-validation/2"
    assert val_result["profile"] == LONGCTX_PROFILE
    assert val_result["prefix2_raw_verified"] is True
    (src_real / "reference-validation.json").write_bytes(canonical(val_result) + b"\n")

    out_real = tmp_path / "out_real"
    cfg_real = "qwen35-9b-longctx-v1_20261201_real"
    idx_real = packager.package(src_real, out_real, cfg_real, tok_real, lic_real, profile=LONGCTX_PROFILE)
    assert "non_quality_constructed_fixture" not in idx_real
    assert idx_real["staged_only"] is True
    assert idx_real["publishable"] is False
    assert (out_real / "staged-entry.json").is_file()
    assert not (out_real / "config-entry.json").exists()
    assert not (out_real / "mock-fixture-receipt.json").exists()
    m_real = json.loads((out_real / cfg_real / "manifest.json").read_text())
    q_real = json.loads((out_real / cfg_real / "qualification.json").read_text())
    r_real = (out_real / cfg_real / "README.md").read_text()
    # Review #363 #5: staged-only limits live INSIDE manifest.json, qualification.json, and README.md
    assert m_real["staged_only"] is True
    assert m_real["publishable"] is False
    assert m_real["publication_status"] == "STAGED_ONLY"
    assert q_real["staged_only"] is True
    assert q_real["publishable"] is False
    assert q_real["qualifies"] is False
    assert q_real["reference_checks_passed"] is True
    assert "STAGED ONLY" in r_real
    assert "No engine run is required to finish or publish" not in r_real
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

    # Non-zero ctx count in reference-validation.json refused BEFORE creating --out (Finding #6)
    src, tok_path, lic, _ = _stage_longctx_source(tmp_path / "ctx_val", constructed=True, ctx_rows_override=1)
    out_ctx = tmp_path / "out_ctx"
    with pytest.raises(ValueError, match="zero context rows"):
        packager.package(
            src, out_ctx, "cfg-ctx", tok_path, lic,
            profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
        )
    assert not out_ctx.exists()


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


def test_review_301_finding_1_7_11_validate_reference_hardening():
    panel = _make_longctx_panel(constructed=False)
    identity = copy.deepcopy(panel["reference_snapshot"])
    pin = {"checkpoint": panel["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    proof = _make_prefix2_proof(panel, identity, pin)
    meta = {
        "schema": "cuteafd.fidelity.golden/2",
        "set_sha256": panel["set_sha256"],
        "family": panel["family"],
        "checkpoint": panel["checkpoint"],
        "snapshot_identity": identity,
        "source_pin": pin,
        "attention": "eager",
        "mtp": False,
        "use_cache": False,
        "gates": {"fixed_rows": 128},
        "scored_tokens": LONGCTX_SCORED_ROWS * LONGCTX_WINDOWS,
        "nll": 1.25,
        "prefix_qualification": proof,
    }
    # Valid baseline passes
    validate_reference(meta, panel)

    # Finding #1: missing / None / empty golden source_pin must be refused unconditionally
    for bad_pin in (None, {}, "pin"):
        bad = copy.deepcopy(meta)
        if bad_pin is None:
            bad.pop("source_pin")
        else:
            bad["source_pin"] = bad_pin
        with pytest.raises(ValueError, match="source_pin"):
            validate_reference(bad, panel)

    # Finding #7: geometry="official-full" refused on longctx-v1
    bad_geom = copy.deepcopy(meta)
    bad_geom["geometry"] = "official-full"
    with pytest.raises(ValueError, match="official-full"):
        validate_reference(bad_geom, panel)

    # Finding #11: mismatched family or checkpoint on golden meta refused
    bad_fam = copy.deepcopy(meta)
    bad_fam["family"] = "other_family"
    with pytest.raises(ValueError, match="family/checkpoint"):
        validate_reference(bad_fam, panel)

    bad_ckpt = copy.deepcopy(meta)
    bad_ckpt["checkpoint"] = "Other/Model"
    with pytest.raises(ValueError, match="family/checkpoint"):
        validate_reference(bad_ckpt, panel)


def test_review_301_finding_2_13_14_strict_int_media_and_vocab_bounds():
    panel = _make_longctx_panel(constructed=False, vocab_size=1025)
    identity = copy.deepcopy(panel["reference_snapshot"])
    pin = {"checkpoint": panel["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    proof = _make_prefix2_proof(panel, identity, pin, vocab_size=1025)

    # Finding #2: float/bool in integer fields refused
    probe = build_longctx_prefix_probe(panel, "16-24K")
    bad_probe_tok = copy.deepcopy(probe)
    bad_probe_tok["windows"][0]["tokens"][0] = float(bad_probe_tok["windows"][0]["tokens"][0])
    bad_probe_tok["set_sha256"] = set_hash(bad_probe_tok)
    with pytest.raises(ValueError, match="canonical literal prefix slice|integer"):
        validate_longctx_prefix_probe(bad_probe_tok, panel)

    bad_probe_sf = copy.deepcopy(probe)
    bad_probe_sf["windows"][0]["score_from"] = float(bad_probe_sf["windows"][0]["score_from"])
    bad_probe_sf["set_sha256"] = set_hash(bad_probe_sf)
    with pytest.raises(ValueError, match="canonical literal prefix slice|integer|score_from"):
        validate_longctx_prefix_probe(bad_probe_sf, panel)

    bad_proof_float = copy.deepcopy(proof)
    bad_proof_float["bands"]["16-24K"]["canonical_score_from"] = float(
        bad_proof_float["bands"]["16-24K"]["canonical_score_from"]
    )
    with pytest.raises(ValueError, match="mismatched literal prefix evidence"):
        validate_longctx_prefix_qualification(bad_proof_float, panel, identity, pin)

    bad_proof_bool = copy.deepcopy(proof)
    bad_proof_bool["bands"]["16-24K"]["argmax_disagreements"] = False
    with pytest.raises(ValueError, match="mismatched literal prefix evidence"):
        validate_longctx_prefix_qualification(bad_proof_bool, panel, identity, pin)

    # Finding #13: media: null / false / {} / non-empty refused in panel and probe
    for bad_media in (None, False, {}, ["img.png"]):
        bad_p = copy.deepcopy(panel)
        bad_p["windows"][0]["media"] = bad_media
        bad_p["set_sha256"] = set_hash(bad_p)
        with pytest.raises(ValueError, match="text-only"):
            validate_set(bad_p)

        bad_pr = copy.deepcopy(probe)
        bad_pr["windows"][0]["media"] = bad_media
        bad_pr["set_sha256"] = set_hash(bad_pr)
        with pytest.raises(ValueError, match="text-only"):
            validate_longctx_prefix_probe(bad_pr, panel)

    # Finding #14: out-of-vocab prompt token (>= vocab) refused once vocab is known
    oov_panel = copy.deepcopy(panel)
    oov_panel["windows"][0]["tokens"][0] = 1025  # == vocab -> out of bounds
    oov_panel["windows"][0]["source_prompt_sha256"] = tokens_sha256(
        oov_panel["windows"][0]["tokens"][:oov_panel["windows"][0]["score_from"]]
    )
    oov_panel["set_sha256"] = set_hash(oov_panel)
    oov_proof = _make_prefix2_proof(oov_panel, identity, pin, vocab_size=1025)
    with pytest.raises(ValueError, match="outside vocabulary"):
        validate_longctx_prefix_qualification(oov_proof, oov_panel, identity, pin)


def test_review_301_finding_3_4_strict_constructed_flag_and_parity(tmp_path):
    base = _make_longctx_panel(constructed=False)

    # Finding #3: null, False, 1, 1.0, "true" are ALL refused even with allow_constructed_fixture=True
    for bad_val in (None, False, 1, 1.0, "true"):
        bad = copy.deepcopy(base)
        bad["non_quality_constructed_fixture"] = bad_val
        bad["set_sha256"] = set_hash(bad)
        with pytest.raises(ValueError, match="literal true"):
            validate_set(bad, allow_constructed_fixture=True)

    # Finding #3: meta constructed flag mismatching panel refused by validate_reference
    identity = copy.deepcopy(base["reference_snapshot"])
    pin = {"checkpoint": base["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    proof = _make_prefix2_proof(base, identity, pin)
    meta = {
        "schema": "cuteafd.fidelity.golden/2",
        "set_sha256": base["set_sha256"],
        "family": base["family"],
        "checkpoint": base["checkpoint"],
        "snapshot_identity": identity,
        "source_pin": pin,
        "attention": "eager",
        "mtp": False,
        "use_cache": False,
        "gates": {"fixed_rows": 128},
        "scored_tokens": LONGCTX_SCORED_ROWS * LONGCTX_WINDOWS,
        "nll": 1.25,
        "prefix_qualification": proof,
        "non_quality_constructed_fixture": True,
    }
    with pytest.raises(ValueError, match="constructed-fixture stamp mismatches"):
        validate_reference(meta, base, allow_constructed_fixture=True)

    # Finding #4: constructed flag missing from validation or proof refused by packager
    src, tok_path, lic, _ = _stage_longctx_source(tmp_path / "missing_val_flag", constructed=True)
    val_path = src / "reference-validation.json"
    val_doc = json.loads(val_path.read_text())
    del val_doc["non_quality_constructed_fixture"]
    val_path.write_bytes(canonical(val_doc) + b"\n")
    with pytest.raises(ValueError, match="panel, meta, validation, and prefix_qualification"):
        packager.package(
            src, tmp_path / "out_missing_val", "cfg-mv", tok_path, lic,
            profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
        )
    assert not (tmp_path / "out_missing_val").exists()


def test_review_301_finding_8_9_10_12_snapshot_binding_raw_seal_and_source_pins(tmp_path):
    # Finding #8: golden/proof snapshot_identity must match panel.reference_snapshot
    panel = _make_longctx_panel(constructed=False)
    other_identity = copy.deepcopy(panel["reference_snapshot"])
    other_identity["snapshot_revision"] = "9" * 40
    pin = {"checkpoint": panel["checkpoint"], "revision": "9" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    proof_other = _make_prefix2_proof(panel, other_identity, pin)
    with pytest.raises(ValueError, match="differs from panel pinned snapshot"):
        validate_longctx_prefix_qualification(proof_other, panel, other_identity, pin)

    # Finding #9 & #10: synthetic non-constructed source without raw-verified reference-validation/2 refused
    src_synth, tok_s, lic_s, _ = _stage_longctx_source(tmp_path / "synth_real", constructed=False)
    out_synth = tmp_path / "out_synth"
    with pytest.raises(ValueError, match="raw-verified reference-validation/2"):
        packager.package(src_synth, out_synth, "cfg-synth", tok_s, lic_s, profile=LONGCTX_PROFILE)
    assert not out_synth.exists()

    # Tampering raw probe logits in a real source fails validate_reference_only
    src_bad_raw, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "bad_raw")
    probe_logits = src_bad_raw / "golden/prefix-gate-16-24K"
    first_bin = next(probe_logits.glob("*/logits.bin"))
    data = bytearray(first_bin.read_bytes())
    data[0] ^= 0xFF
    first_bin.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="hash/extent mismatch"):
        validator.validate_reference_only(src_bad_raw, seal=True)

    # Finding #12: descriptive source_pin rejected without expected_source_pins, accepted with expected_source_pins
    descriptive_pin = {
        "checkpoint": "Qwen/Qwen3.5-9B",
        "revision": "1" * 40,
        "runtime_mode": "official-bf16-eager",
        "modeling_sha256": "3" * 64,
    }
    src_desc, tok_d, lic_d, _ = _stage_raw_real_longctx_source(
        tmp_path / "desc_pin", source_pin=descriptive_pin
    )
    val_d = validator.validate_reference_only(src_desc, seal=True)
    (src_desc / "reference-validation.json").write_bytes(canonical(val_d) + b"\n")
    with pytest.raises(ValueError, match="invalid source pin leaf"):
        packager.package(src_desc, tmp_path / "out_desc_fail", "cfg-df", tok_d, lic_d, profile=LONGCTX_PROFILE)
    assert not (tmp_path / "out_desc_fail").exists()
    idx_desc = packager.package(
        src_desc, tmp_path / "out_desc_ok", "cfg-do", tok_d, lic_d,
        expected_source_pins=descriptive_pin, profile=LONGCTX_PROFILE,
    )
    assert (tmp_path / "out_desc_ok/staged-entry.json").is_file()
    assert not (tmp_path / "out_desc_ok/config-entry.json").exists()
    assert idx_desc["name"] == "cfg-do"


def test_review_301_finding_12_finalize_cli_forwards_longctx_profile_and_expected_pins(tmp_path, monkeypatch):
    from types import SimpleNamespace
    source = tmp_path / "source"
    (source / "golden").mkdir(parents=True)
    (source / "golden/meta.json").write_text(json.dumps({"source_pin": {}}))
    (source / "golden/windows.json").write_text(json.dumps({"profile": LONGCTX_PROFILE}))
    calls = []

    class Packaged(Exception):
        pass

    def fake_package(*args, **kwargs):
        calls.append((args, kwargs))
        raise Packaged

    validator_stub = SimpleNamespace(validate_reference_only=lambda *a, **k: {"passed": True})
    packager_stub = SimpleNamespace(package=fake_package, validate_source_pins=lambda *a: None)
    monkeypatch.setattr(finalizer, "load_tool", lambda name: validator_stub if name == "validate-fidelity-dataset" else packager_stub)
    monkeypatch.setattr(finalizer, "expected_source_pins", lambda meta: {"expected": "longctx-pins"})
    monkeypatch.setattr(
        sys, "argv",
        [
            "finalize-fidelity-dataset.py",
            "--source", str(source),
            "--out", str(tmp_path / "out"),
            "--tokenizer", str(tmp_path / "tokenizer.json"),
            "--license", str(ROOT / "LICENSE"),
            "--config", "test-longctx",
            "--profile", LONGCTX_PROFILE,
        ],
    )
    with pytest.raises(Packaged):
        finalizer.main()
    assert len(calls) == 1
    assert calls[0][1]["profile"] == LONGCTX_PROFILE
    assert calls[0][1]["expected_source_pins"] == {"expected": "longctx-pins"}


def test_review_321_findings_1_2_7_12_13_validator_and_sealer_hardening(tmp_path):
    # Finding #1: geometry="official-full" or official_full key refused by BOTH sealer and packager
    src1, tok1, lic1, _ = _stage_raw_real_longctx_source(tmp_path / "f1_geom")
    meta_path = src1 / "golden/meta.json"
    meta = json.loads(meta_path.read_text())
    meta["geometry"] = "official-full"
    meta_path.write_bytes(canonical(meta) + b"\n")
    with pytest.raises(ValueError, match="official-full"):
        validator.validate_reference_only(src1, seal=True)
    assert not (src1 / "golden-seal.json").exists()

    src1b, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "f1_key")
    m1b = json.loads((src1b / "golden/meta.json").read_text())
    m1b["official_full"] = {"schema": "cuteafd.reference.official-full/1"}
    (src1b / "golden/meta.json").write_bytes(canonical(m1b) + b"\n")
    with pytest.raises(ValueError, match="official-full"):
        validator.validate_reference_only(src1b, seal=True)

    # Finding #2: probe meta missing/mismatched source_pin or bad execution policy refused
    src2, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "f2_pin")
    pmeta_path = src2 / "golden/prefix-gate-16-24K/meta.json"
    pmeta = json.loads(pmeta_path.read_text())
    pmeta["source_pin"] = {"checkpoint": "Other/Model", "revision": "9" * 40}
    pmeta_path.write_bytes(canonical(pmeta) + b"\n")
    with pytest.raises(ValueError, match="source_pin"):
        validator.validate_reference_only(src2, seal=True)

    src2b, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "f2_cache")
    pmeta_b = json.loads((src2b / "golden/prefix-gate-16-24K/meta.json").read_text())
    pmeta_b["use_cache"] = True
    (src2b / "golden/prefix-gate-16-24K/meta.json").write_bytes(canonical(pmeta_b) + b"\n")
    with pytest.raises(ValueError, match="execution policy"):
        validator.validate_reference_only(src2b, seal=True)

    # Finding #7: canonical longest_boundary F32 array differing from 24-32K extended probe tail refused
    src7, _, _, panel7 = _stage_raw_real_longctx_source(tmp_path / "f7_lb")
    longest = max(panel7["windows"], key=lambda w: len(w["tokens"]))
    lb_logits_path = src7 / "golden/windows" / longest["id"] / "logits.bin"
    arr = np.frombuffer(lb_logits_path.read_bytes(), dtype="<f4").copy().reshape(LONGCTX_SCORED_ROWS, 1025)
    arr[0, 5] += np.float32(1e-3)
    new_bytes = arr.tobytes()
    lb_logits_path.write_bytes(new_bytes)
    # Update proof's longest_boundary hash to match the altered canonical file so ONLY the cross-run F32 check catches it!
    m7 = json.loads((src7 / "golden/meta.json").read_text())
    m7["prefix_qualification"]["longest_boundary"]["logits_sha256"] = _sha256_bytes(new_bytes)
    (src7 / "golden/meta.json").write_bytes(canonical(m7) + b"\n")
    c7 = json.loads((src7 / "reference.json").read_text())
    c7["source"]["prefix_qualification"]["longest_boundary"]["logits_sha256"] = _sha256_bytes(new_bytes)
    (src7 / "reference.json").write_bytes(canonical(c7) + b"\n")
    with pytest.raises(ValueError, match="independent 24-32K extended probe"):
        validator.validate_reference_only(src7, seal=True)

    # Finding #12: symlinked prefix-gate-* directory pointing outside golden refused before sealing
    src12, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "f12_sym")
    probe_dir = src12 / "golden/prefix-gate-16-24K"
    external = tmp_path / "external_probe"
    probe_dir.rename(external)
    probe_dir.symlink_to(external)
    with pytest.raises(ValueError, match="symlinked"):
        validator.validate_reference_only(src12, seal=True)
    assert not (src12 / "golden-seal.json").exists()

    # Finding #13: vocab mismatch across proof (1025) vs rows/reference (1026) refused BEFORE sealing
    src13, _, _, _ = _stage_raw_real_longctx_source(tmp_path / "f13_vocab", vocab_size=1025)
    r13 = json.loads((src13 / "full/rows.json").read_text())
    r13["vocab"] = 1026
    (src13 / "full/rows.json").write_bytes(canonical(r13) + b"\n")
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        validator.validate_reference_only(src13, seal=True)
    assert not (src13 / "golden-seal.json").exists()
    assert not (src13 / "full.sha256.json").exists()


def test_review_321_findings_3_4_8_9_10_packager_and_finalizer_hardening(tmp_path, monkeypatch):
    # Finding #3: missing license fails atomically without populating --out; retry after fix succeeds!
    src3, tok3, lic3, _ = _stage_longctx_source(tmp_path / "f3_atomic", constructed=True)
    out3 = tmp_path / "out_atomic"
    missing_lic = tmp_path / "does_not_exist_LICENSE"
    with pytest.raises(ValueError, match="missing license"):
        packager.package(
            src3, out3, "cfg-atomic", tok3, missing_lic,
            profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
        )
    assert not out3.exists()
    # Also test mid-staging failure (e.g., validate_public_text failure on README) leaves --out untouched
    monkeypatch.setattr(packager, "validate_public_text", lambda *a, **k: (_ for _ in ()).throw(ValueError("simulated README failure")))
    with pytest.raises(ValueError, match="simulated README failure"):
        packager.package(
            src3, out3, "cfg-atomic", tok3, lic3,
            profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
        )
    assert not out3.exists()
    monkeypatch.undo()
    # Retry with valid inputs now succeeds cleanly!
    receipt = packager.package(
        src3, out3, "cfg-atomic", tok3, lic3,
        profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
    )
    assert receipt["publication_status"] == "CONSTRUCTED_MOCK_ONLY"
    assert out3.is_dir()

    # Finding #4: finalize-fidelity-dataset.py checks --profile against panel BEFORE sealing writes anything!
    src4, tok4, lic4, _ = _stage_raw_real_longctx_source(tmp_path / "f4_profile")
    # Point --profile standard --seal at a longctx-v1 panel -> fails before any seal or validation file is created
    monkeypatch.setattr(
        sys, "argv",
        [
            "finalize-fidelity-dataset.py",
            "--source", str(src4),
            "--out", str(tmp_path / "out_f4"),
            "--tokenizer", str(tok4),
            "--license", str(lic4),
            "--config", "cfg-f4",
            "--profile", "standard",
            "--seal",
        ],
    )
    with pytest.raises(ValueError, match="non-standard panel profile"):
        finalizer.main()
    assert not (src4 / "golden-seal.json").exists()
    assert not (src4 / "full.sha256.json").exists()
    assert not (src4 / "reference-validation.json").exists()

    # Finding #8: deleting or altering a raw probe logits.bin on disk AFTER sealing is caught by package()
    src8, tok8, lic8, _ = _stage_raw_real_longctx_source(tmp_path / "f8_disk")
    val8 = validator.validate_reference_only(src8, seal=True)
    (src8 / "reference-validation.json").write_bytes(canonical(val8) + b"\n")
    probe_bin = next((src8 / "golden/prefix-gate-16-24K").glob("*/logits.bin"))
    probe_bin.unlink()
    out8 = tmp_path / "out_f8"
    with pytest.raises(ValueError, match="missing, altered, or unsealed"):
        packager.package(src8, out8, "cfg-f8", tok8, lic8, profile=LONGCTX_PROFILE)
    assert not out8.exists()

    # Finding #10: standard panel without reference_snapshot or snapshot_revision is NOT rejected by validate_snapshot_binding
    from fidelity_windows import validate_snapshot_binding
    std_panel = {"schema": SET_SCHEMA, "family": "qwen3_5", "checkpoint": "Qwen/Qwen3.5-9B", "generation_arm": {"checkpoint": "Qwen/Qwen3.5-9B"}}
    with pytest.raises(ValueError, match="longctx-v1"):
        validate_snapshot_binding(std_panel, {"snapshot_revision": "1" * 40})


def test_review_321_findings_5_6_11_qualify_prefix_snapshot_pins_and_converter(tmp_path, monkeypatch):
    from types import ModuleType, SimpleNamespace
    from fidelity_windows import load_set, validate_snapshot_binding
    if "torch" not in sys.modules:
        fake_torch = ModuleType("torch")
        fake_torch.einsum = lambda *a, **k: None
        fake_torch.get_default_dtype = lambda: "float32"
        fake_torch.set_default_dtype = lambda d: None
        fake_nn = ModuleType("torch.nn")
        fake_f = ModuleType("torch.nn.functional")
        fake_f.linear = lambda *a, **k: None
        fake_nn.functional = fake_f
        fake_torch.nn = fake_nn
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    si_spec = importlib.util.spec_from_file_location(
        "shape_invariant_longctx_test", ROOT / "python/reference/shape_invariant.py"
    )
    shape_invariant = importlib.util.module_from_spec(si_spec)
    si_spec.loader.exec_module(shape_invariant)

    # Finding #6: longctx-v1 panel pinning only snapshot_revision (missing checkpoint/config/tokenizer) refused
    base = _make_longctx_panel(constructed=False)
    for drop_key in ("checkpoint", "snapshot_revision", "config_sha256", "tokenizer_sha256"):
        bad = copy.deepcopy(base)
        del bad["reference_snapshot"][drop_key]
        bad["set_sha256"] = set_hash(bad)
        with pytest.raises(ValueError, match="reference_snapshot"):
            validate_set(bad)

    # Finding #11: validate_qualification refuses missing source_pin on longctx-v1 unconditionally
    identity = copy.deepcopy(base["reference_snapshot"])
    pin = {"checkpoint": base["checkpoint"], "revision": "1" * 40, "modeling_sha256": "3" * 64, "source_tree_sha256": "4" * 64}
    proof = _make_prefix2_proof(base, identity, pin)
    with pytest.raises(ValueError, match="source_pin"):
        validate_qualification(proof, base, identity)

    # Finding #11: make-fidelity-reference.py::convert_windows refuses mismatched source_pin BEFORE creating rows_dir
    conv_spec = importlib.util.spec_from_file_location("make_fidelity_ref_test", ROOT / "scripts/bench/make-fidelity-reference.py")
    converter = importlib.util.module_from_spec(conv_spec)
    conv_spec.loader.exec_module(converter)
    conv_dir = tmp_path / "conv"
    (conv_dir / "golden").mkdir(parents=True)
    win_file = conv_dir / "windows.json"
    win_file.write_bytes(canonical(base) + b"\n")
    bad_meta = {
        "schema": "cuteafd.fidelity.golden/2",
        "set_sha256": base["set_sha256"],
        "family": base["family"],
        "checkpoint": base["checkpoint"],
        "snapshot_identity": identity,
        "source_pin": {"checkpoint": base["checkpoint"], "revision": "9" * 40},
        "prefix_qualification": proof,
        "windows": [],
    }
    (conv_dir / "golden/meta.json").write_bytes(canonical(bad_meta) + b"\n")
    rows_dir = conv_dir / "rows_out"
    conv_args = SimpleNamespace(
        windows=win_file, golden=conv_dir / "golden", rows_dir=rows_dir,
        top_k=32, out=conv_dir / "ref.json", model=base["checkpoint"],
    )
    with pytest.raises(ValueError, match="source_pin"):
        converter.convert_windows(conv_args)
    assert not rows_dir.exists()

    # Finding #5 + Review #363 #2 & #8: exercise REAL shape_invariant.qualify() -> qualify_prefix()
    # with distinct position-sensitive rows and verify pending -> finish_golden -> finalized proof!
    from fidelity_windows import finish_golden
    vocab_size = 1025
    qual_out = tmp_path / "qual_out"
    qual_out.mkdir()
    panel_path = tmp_path / "panel.json"
    panel_path.write_bytes(canonical(base) + b"\n")

    executed_bands = []

    def fake_golden_execute(probe_args):
        probe_manifest = load_set(probe_args.windows, base["family"])
        assert probe_manifest["schema"] == LONGCTX_PREFIX_PROBE_SCHEMA
        assert len(probe_manifest["windows"]) == 2
        executed_bands.append(probe_manifest["length_band"])
        meta_windows = []
        for pw in probe_manifest["windows"]:
            sub = probe_args.out / pw["id"]
            sub.mkdir(parents=True)
            np.asarray(pw["tokens"], dtype="<i4").tofile(sub / "tokens.bin")
            positions = list(range(pw["score_from"], len(pw["tokens"])))
            block = _position_logits_f32(positions, vocab_size)
            (sub / "logits.bin").write_bytes(block.tobytes())
            meta_windows.append({
                "id": pw["id"], "path": pw["id"],
                "positions": positions, "vocab": vocab_size,
            })
        probe_meta = {
            "set_sha256": probe_manifest["set_sha256"],
            "family": probe_manifest["family"],
            "checkpoint": probe_manifest["checkpoint"],
            "snapshot_identity": identity,
            "source_pin": pin,
            "attention": "eager",
            "mtp": False,
            "use_cache": False,
            "windows": meta_windows,
        }
        (probe_args.out / "meta.json").write_bytes(canonical(probe_meta) + b"\n")

    runner_args = SimpleNamespace(windows=panel_path, out=qual_out, layers=None)
    pending_proof = shape_invariant.qualify(runner_args, base, fake_golden_execute)
    assert executed_bands == ["16-24K", "24-32K"]
    assert pending_proof["schema"] == LONGCTX_PREFIX_SCHEMA
    assert (qual_out / "prefix-qualification.json").is_file()
    # Review #363 #2: BEFORE canonical comparison, longest_boundary is pending (NOT hardcoded passed/bit_exact)!
    assert pending_proof["passed"] is False
    assert pending_proof["longest_boundary"]["passed"] is False
    assert pending_proof["longest_boundary"]["bit_exact"] is False
    assert pending_proof["longest_boundary"]["comparison_status"] == "pending_canonical_comparison"
    with pytest.raises(ValueError, match="provenance|failed"):
        validate_longctx_prefix_qualification(pending_proof, base, identity, pin)

    # Hand-computed expected canonical longest-boundary hash (positions canonical_score_from..len(tokens))
    longest_w = max(base["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    expected_positions = list(range(longest_w["score_from"], len(longest_w["tokens"])))
    expected_canonical_bytes = _position_logits_f32(expected_positions, vocab_size).tobytes()
    expected_canonical_sha = _sha256_bytes(expected_canonical_bytes)
    assert len(expected_positions) == 512
    assert expected_positions[0] == longest_w["score_from"]
    assert expected_positions[-1] == len(longest_w["tokens"]) - 1

    # Stage canonical longest window with WRONG offsets (-1, +1, and start[:512]) -> finish_golden MUST fail!
    lb_dir = qual_out / "windows" / longest_w["id"]
    lb_dir.mkdir(parents=True)
    lb_row_meta = [{
        "id": longest_w["id"], "path": f"windows/{longest_w['id']}",
        "positions": expected_positions, "vocab": vocab_size,
    }]
    for bad_positions in (
        list(range(longest_w["score_from"] - 1, len(longest_w["tokens"]) - 1)),  # -1 offset
        list(range(longest_w["score_from"] + 1, len(longest_w["tokens"]) + 1)),  # +1 offset
        list(range(longest_w["score_from"] - 64, longest_w["score_from"] - 64 + 512)),  # [:512] start!
    ):
        (lb_dir / "logits.bin").write_bytes(_position_logits_f32(bad_positions, vocab_size).tobytes())
        with pytest.raises(ValueError, match="disagree with independent 24-32K extended probe"):
            finish_golden(
                qual_out, base, lb_row_meta,
                snapshot_identity=identity, source_pin=pin,
                prefix_qualification=pending_proof,
                attention="eager", mtp=False, use_cache=False,
            )

    # Exact canonical rows -> finish_golden resolves real bit-exact comparison & validates cleanly!
    (lb_dir / "logits.bin").write_bytes(expected_canonical_bytes)
    finish_golden(
        qual_out, base, lb_row_meta,
        snapshot_identity=identity, source_pin=pin,
        prefix_qualification=pending_proof,
        attention="eager", mtp=False, use_cache=False,
    )
    final_meta = json.loads((qual_out / "meta.json").read_text())
    final_proof = final_meta["prefix_qualification"]
    assert final_proof["passed"] is True
    assert final_proof["longest_boundary"]["bit_exact"] is True
    assert final_proof["longest_boundary"]["logits_sha256"] == expected_canonical_sha
    validate_longctx_prefix_qualification(final_proof, base, identity, pin)

    # Direct load_set() on the written probe outside qualify_prefix STILL fails closed!
    with pytest.raises(ValueError, match="unsupported fidelity set schema"):
        load_set(qual_out / "prefix-gate-16-24K/windows.json")


def test_review_363_important_1_2_3_privacy_converter_and_toctou(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import os

    # Important #1: forbidden LICENSE or forbidden generated file fails BEFORE creating --out (finalize & package)
    src1, tok1, lic1, _ = _stage_raw_real_longctx_source(tmp_path / "imp1")
    val1 = validator.validate_reference_only(src1, seal=True)
    (src1 / "reference-validation.json").write_bytes(canonical(val1) + b"\n")
    bad_lic = tmp_path / "BAD_LICENSE"
    bad_lic.write_text("MIT License — private note for tpurtell\n")
    out1 = tmp_path / "out_imp1"
    monkeypatch.setattr(
        sys, "argv",
        [
            "finalize-fidelity-dataset.py",
            "--source", str(src1), "--out", str(out1),
            "--tokenizer", str(tok1), "--license", str(bad_lic),
            "--config", "cfg-imp1", "--profile", LONGCTX_PROFILE,
        ],
    )
    with pytest.raises(ValueError, match="personal-data"):
        finalizer.main()
    assert not out1.exists()
    assert not list(tmp_path.glob(".out_imp1.staging-*"))
    # Forbidden generated file caught by pre_publish_check BEFORE rename
    def _reject_generated(staged_cfg, _manifest):
        raise ValueError("forbidden generated file check")
    with pytest.raises(ValueError, match="forbidden generated file check"):
        packager.package(
            src1, out1, "cfg-imp1", tok1, lic1,
            profile=LONGCTX_PROFILE, pre_publish_check=_reject_generated,
        )
    assert not out1.exists()
    # Retry with valid license succeeds!
    res1 = packager.package(src1, out1, "cfg-imp1", tok1, lic1, profile=LONGCTX_PROFILE)
    assert res1["publication_status"] == "STAGED_ONLY"
    assert out1.is_dir()

    # Important #2: make-fidelity-reference.py::convert_windows verifies canonical longest_boundary F32 vs 24-32K probe!
    conv_spec = importlib.util.spec_from_file_location("make_fidelity_ref_363", ROOT / "scripts/bench/make-fidelity-reference.py")
    converter = importlib.util.module_from_spec(conv_spec)
    conv_spec.loader.exec_module(converter)
    src2, _, _, panel2 = _stage_raw_real_longctx_source(tmp_path / "imp2_conv")
    longest2 = max(panel2["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    lb_path2 = src2 / "golden/windows" / longest2["id"] / "logits.bin"
    # Wrong offset (-1) with forged proof hash -> converter refuses BEFORE creating rows_dir or ref.json!
    shifted_bytes = _position_logits_f32(
        list(range(longest2["score_from"] - 1, len(longest2["tokens"]) - 1)), 1025
    ).tobytes()
    orig_bytes = lb_path2.read_bytes()
    lb_path2.write_bytes(shifted_bytes)
    m2 = json.loads((src2 / "golden/meta.json").read_text())
    orig_lb_sha = m2["prefix_qualification"]["longest_boundary"]["logits_sha256"]
    m2["prefix_qualification"]["longest_boundary"]["logits_sha256"] = _sha256_bytes(shifted_bytes)
    (src2 / "golden/meta.json").write_bytes(canonical(m2) + b"\n")
    rows_out_bad = tmp_path / "imp2_rows_bad"
    ref_out_bad = tmp_path / "imp2_ref_bad.json"
    with pytest.raises(ValueError, match="disagree with independent 24-32K extended probe"):
        converter.convert_windows(SimpleNamespace(
            windows=src2 / "golden/windows.json", golden=src2 / "golden",
            rows_dir=rows_out_bad, top_k=4, out=ref_out_bad,
            model=[panel2["checkpoint"]], name=None, kl_max=None, top1_min=None, quick_out=None,
        ))
    assert not rows_out_bad.exists()
    assert not ref_out_bad.exists()
    # Restore exact canonical bytes -> converter succeeds and records real longest_boundary_verification!
    lb_path2.write_bytes(orig_bytes)
    m2["prefix_qualification"]["longest_boundary"]["logits_sha256"] = orig_lb_sha
    (src2 / "golden/meta.json").write_bytes(canonical(m2) + b"\n")
    rows_out_ok = tmp_path / "imp2_rows_ok"
    ref_out_ok = tmp_path / "imp2_ref_ok.json"
    converter.convert_windows(SimpleNamespace(
        windows=src2 / "golden/windows.json", golden=src2 / "golden",
        rows_dir=rows_out_ok, top_k=4, out=ref_out_ok,
        model=[panel2["checkpoint"]], name=None, kl_max=None, top1_min=None, quick_out=None,
    ))
    ref_doc = json.loads(ref_out_ok.read_text())
    lb_ver = ref_doc["source"]["longest_boundary_verification"]
    assert lb_ver["passed"] is True and lb_ver["bit_exact"] is True
    assert lb_ver["canonical_logits_sha256"] == orig_lb_sha

    # Important #3: row file swapped on disk after metadata checks -> refused during copy-and-hash with zero output!
    src3, tok3, lic3, panel3 = _stage_longctx_source(tmp_path / "imp3_toctou", constructed=True)
    second_wid = panel3["windows"][1]["id"]
    second_row = src3 / "full" / f"{second_wid}.f16"
    orig_compact = packager.compact_tensors
    swapped = {"done": False}

    def _swap_second_after_first(full_arr, window):
        if not swapped["done"]:
            swapped["done"] = True
            # Overwrite 2nd window's row file with same size but flipped first byte before 2nd window is copied
            raw = bytearray(second_row.read_bytes())
            raw[0] ^= 0xFF
            second_row.write_bytes(bytes(raw))
        return orig_compact(full_arr, window)

    monkeypatch.setattr(packager, "compact_tensors", _swap_second_after_first)
    out3 = tmp_path / "out_imp3"
    with pytest.raises(ValueError, match="full oracle checksum or geometry differs"):
        packager.package(
            src3, out3, "cfg-imp3", tok3, lic3,
            profile=LONGCTX_PROFILE, allow_constructed_fixture=True,
        )
    assert swapped["done"] is True
    assert not out3.exists()
    assert not list(tmp_path.glob(".out_imp3.staging-*"))
    monkeypatch.undo()


def test_review_363_important_4_and_nit_2_standard_umask_and_unpinned_panel(tmp_path, monkeypatch):
    import os
    import stat

    # Build a real minimal Standard schema/1 dataset with an UNPINNED panel (no reference_snapshot,
    # no snapshot_revision — matching `fidelity-set.py --backend probe`), 64 standard windows!
    from fidelity_split import standard_layout
    vocab_size = 1025
    tok_path, tok_sha = _make_local_tokenizer(tmp_path / "std_tok", vocab_size=vocab_size)
    # Exact 64 standard windows matching fidelity_split.json (legacy is block E, 32 decode / 32 prefill)
    spec_blocks = (
        [(f"a{i:02d}", "A") for i in range(26)]
        + [(f"b{i:02d}", "B") for i in range(12)]
        + [(f"c{i:02d}", "C") for i in range(10)]
        + [(f"d{i:02d}", "D") for i in range(6)]
        + [(f"e{i:02d}", "E") for i in range(9)]
        + [("legacy", "E")]
    )
    windows = []
    for idx, (wid, blk) in enumerate(spec_blocks):
        toks = [1 + ((idx + j) % 1020) for j in range(640)]
        roles = ["ctx"] * 64 + ["gen"] * 576
        windows.append({
            "id": wid, "block": blk, "bucket": "0-2K",
            "score_from": 128, "tokens": toks, "roles": roles,
        })
    assert standard_layout(windows)
    panel = {
        "schema": SET_SCHEMA,
        "family": "qwen3_5",
        "checkpoint": "Qwen/Qwen3.5-9B",
        "model": "Qwen/Qwen3.5-9B",
        "tokenizer_sha256": tok_sha,
        # Intentionally NO reference_snapshot and NO snapshot_revision (fidelity-set.py --backend probe)
        "generation_arm": {"checkpoint": "Qwen/Qwen3.5-9B", "text_source": "local"},
        "quick_windows": ["legacy", "a00", "a04", "a08", "a20", "c00", "d00", "e00"],
        "windows": windows,
    }
    panel["set_sha256"] = set_hash(panel)
    validate_set(panel)

    identity = {
        "checkpoint": "Qwen/Qwen3.5-9B",
        "snapshot_revision": "1" * 40,
        "config_sha256": "2" * 64,
        "tokenizer_sha256": tok_sha,
    }
    pin = {
        "checkpoint": "Qwen/Qwen3.5-9B",
        "revision": "1" * 40,
        "modeling_sha256": "3" * 64,
    }
    src = tmp_path / "std_src"
    (src / "golden").mkdir(parents=True)
    (src / "full").mkdir(parents=True)

    base_row = np.full(vocab_size, -9.0, dtype=np.float64)
    base_row[0] = -1.5
    base_row -= np.log(np.exp(base_row).sum())
    base_f16 = base_row.astype("<f2")
    raw_bytes = np.broadcast_to(base_f16, (512, vocab_size)).copy().tobytes()
    raw_sha = _sha256_bytes(raw_bytes)
    norm = float(np.log(np.exp(base_f16.astype(np.float64)).sum()))
    row_logp = base_f16.astype(np.float64) - norm

    total_nll = 0.0
    row_entries, full_seal_files = [], []
    for w in windows:
        rel = f"{w['id']}.f16"
        (src / "full" / rel).write_bytes(raw_bytes)
        targets = w["tokens"][w["score_from"]:]
        total_nll += float((-row_logp[targets]).sum())
        row_entries.append({
            "id": w["id"], "path": rel,
            "positions": list(range(w["score_from"], len(w["tokens"]))),
            "shape": [512, vocab_size], "sha256": raw_sha,
        })
        full_seal_files.append({"path": rel, "sha256": raw_sha})

    scored_total = 512 * len(windows)
    mean_nll = total_nll / scored_total
    (src / "full/rows.json").write_bytes(canonical({
        "set_sha256": panel["set_sha256"], "vocab": vocab_size,
        "dtype": "<f2", "kind": "log_softmax", "windows": row_entries,
    }) + b"\n")
    (src / "full.sha256.json").write_bytes(canonical({
        "set_sha256": panel["set_sha256"], "files": full_seal_files,
    }) + b"\n")
    meta = {
        "schema": "cuteafd.fidelity.golden/2",
        "set_sha256": panel["set_sha256"], "family": panel["family"], "checkpoint": panel["checkpoint"],
        "snapshot_identity": identity, "source_pin": pin,
        "platform": {"gpu": "CPU-mock"}, "tokenizers": "0.21.0", "torch": "2.6.0",
        "transformers": "4.57.6", "attention": "eager", "mtp": False, "use_cache": False,
        "gates": {"fixed_rows": 128}, "scored_tokens": scored_total, "nll": mean_nll,
        "prefix_qualification": {
            "schema": "cuteafd.fidelity.prefix/1", "passed": True, "finite": True,
            "rows": 512, "different_rows": [], "argmax_disagreements": 0,
            "lengths": [576, 640], "score_from": 64, "fixed_rows": 128,
            "family": panel["family"], "set_sha256": panel["set_sha256"],
            "snapshot_identity": identity, "vocab": vocab_size,
        },
    }
    (src / "golden/meta.json").write_bytes(canonical(meta) + b"\n")
    (src / "golden/windows.json").write_bytes(canonical(panel) + b"\n")
    (src / "platform.json").write_bytes(canonical({
        "schema": "cuteafd.fidelity.platform/1", "image": "cuteafd-dev:test", "image_sha256": "5" * 64,
        "compute_capability": [12, 0], "tokenizers_dist_sha256": "6" * 64,
        "tokenizers_hash_kind": "sha256 of canonical RECORD-verified installed file inventory",
        "tokenizers_record_sha256": "7" * 64, "tokenizers_native_sha256": "8" * 64,
        "dependency_install": "Pinned Transformers source; RECORD verified",
    }) + b"\n")
    seal_files = [
        {"path": n, "sha256": packager.digest(src / n)}
        for n in ("golden/meta.json", "golden/windows.json", "full/rows.json", "platform.json")
    ]
    (src / "golden-seal.json").write_bytes(canonical({
        "set_sha256": panel["set_sha256"],
        "full_seal_sha256": packager.digest(src / "full.sha256.json"),
        "files": seal_files,
    }) + b"\n")
    (src / "reference-validation.json").write_bytes(canonical({
        "passed": True, "engine_parity": False, "set_sha256": panel["set_sha256"],
        "golden_seal_sha256": packager.digest(src / "golden-seal.json"),
        "full_seal_sha256": packager.digest(src / "full.sha256.json"),
        "scored_tokens": scored_total, "nll": mean_nll,
        "scored_tokens_gen": scored_total, "scored_tokens_ctx": 0,
        "nll_gen": mean_nll, "nll_ctx": None, "gen_top1": 0.99,
    }) + b"\n")
    lic = tmp_path / "LICENSE"
    lic.write_text("MIT License\n")

    # Test Standard packaging under two explicit umask values (0o022 -> 0o755, 0o027 -> 0o750)
    for mask, expected_dir_mode in ((0o022, 0o755), (0o027, 0o750)):
        old_mask = os.umask(mask)
        try:
            out_dir = tmp_path / f"std_out_{mask:03o}"
            idx = packager.package(src, out_dir, "qwen35-9b-std-test", tok_path, lic, profile="standard")
        finally:
            os.umask(old_mask)
        assert (out_dir / "config-entry.json").is_file()
        assert idx["name"] == "qwen35-9b-std-test"
        assert stat.S_IMODE(out_dir.stat().st_mode) == expected_dir_mode
        assert stat.S_IMODE((out_dir / "qwen35-9b-std-test").stat().st_mode) == expected_dir_mode

    # Reverse of #321 #4: finalize --profile longctx-v1 --seal on this Standard panel fails BEFORE sealing!
    unsealed_std = tmp_path / "std_unsealed"
    (unsealed_std / "golden").mkdir(parents=True)
    (unsealed_std / "golden/windows.json").write_bytes(canonical(panel) + b"\n")
    monkeypatch.setattr(
        sys, "argv",
        [
            "finalize-fidelity-dataset.py",
            "--source", str(unsealed_std), "--out", str(tmp_path / "out_rev4"),
            "--tokenizer", str(tok_path), "--license", str(lic),
            "--config", "cfg-rev4", "--profile", LONGCTX_PROFILE, "--seal",
        ],
    )
    with pytest.raises(ValueError, match='profile="longctx-v1"'):
        finalizer.main()
    assert not (unsealed_std / "golden-seal.json").exists()
    assert not (unsealed_std / "full.sha256.json").exists()
    assert not (unsealed_std / "reference-validation.json").exists()


def test_review_363_important_6_prefix_overlapping_windows_refused():
    base = _make_longctx_panel(constructed=False)
    validate_set(base)  # distinct independent windows pass

    # Exact reviewer example: X[:16896] (score_from=16384) and X[:17000] (score_from=16488)
    # share 408 scored positions with identical tokens and identical earlier context!
    overlap = copy.deepcopy(base)
    w0 = overlap["windows"][0]  # score_from=16384, len=16896
    w1 = overlap["windows"][1]  # Band 1, make score_from=16488, len=17000 sharing prefix X[:16896]
    assert w0["score_from"] == 16384 and len(w0["tokens"]) == 16896
    x_ext = list(w0["tokens"]) + [42] * (17000 - 16896)
    w1["score_from"] = 16488
    w1["prompt_len"] = 16488
    w1["tokens"] = x_ext
    w1["roles"] = ["ctx"] * 16488 + ["gen"] * 512
    w1["source_prompt_sha256"] = tokens_sha256(x_ext[:16488])
    overlap["set_sha256"] = set_hash(overlap)
    with pytest.raises(ValueError, match="repeat scored position context prefix"):
        validate_set(overlap)


def test_review_363_important_7_post_staging_cleanup_all_stages(tmp_path, monkeypatch):
    src, tok, lic, _ = _stage_longctx_source(tmp_path / "imp7", constructed=True)
    # Pre-existing unrelated staging folder from another run must NOT be touched!
    keep_other = tmp_path / ".other-run.staging-keep"
    keep_other.mkdir()
    (keep_other / "sentinel.txt").write_text("keep")

    def _assert_clean(out_path):
        assert not out_path.exists()
        assert not list(out_path.parent.glob(f".{out_path.name}.staging-*"))
        assert (keep_other / "sentinel.txt").read_text() == "keep"

    # 1. Failure during tensor writes AFTER first safetensors file is written inside staging!
    orig_save = packager.save_file
    seen_staging = {"created": False}

    def _fail_second_tensor(tensors, path_str):
        p = Path(path_str)
        if not seen_staging["created"]:
            orig_save(tensors, path_str)
            assert p.is_file()
            seen_staging["created"] = True
            return
        raise RuntimeError("simulated tensor write failure")

    monkeypatch.setattr(packager, "save_file", _fail_second_tensor)
    out_t = tmp_path / "out_fail_tensor"
    with pytest.raises(RuntimeError, match="simulated tensor write failure"):
        packager.package(src, out_t, "cfg-t", tok, lic, profile=LONGCTX_PROFILE, allow_constructed_fixture=True)
    assert seen_staging["created"] is True
    _assert_clean(out_t)
    monkeypatch.undo()

    # 2. Failure during manifest validation AFTER tensors and qualification.json are written!
    orig_vpm = packager.validate_public_metadata
    seen_qual = {"done": False}

    def _fail_on_manifest(val):
        if isinstance(val, dict) and val.get("schema") == "cuteafd.fidelity.dataset/2":
            seen_qual["done"] = True
            raise ValueError("simulated manifest failure")
        return orig_vpm(val)

    monkeypatch.setattr(packager, "validate_public_metadata", _fail_on_manifest)
    out_m = tmp_path / "out_fail_manifest"
    with pytest.raises(ValueError, match="simulated manifest failure"):
        packager.package(src, out_m, "cfg-m", tok, lic, profile=LONGCTX_PROFILE, allow_constructed_fixture=True)
    assert seen_qual["done"] is True
    _assert_clean(out_m)
    monkeypatch.undo()

    # 3. Failure during README validation AFTER windows.json, tensors, qualification.json, and manifest.json are written!
    orig_vpt = packager.validate_public_text
    seen_card = {"done": False}

    def _fail_on_card(text, **kwargs):
        if text.startswith("# cfg-r\n"):
            seen_card["done"] = True
            raise ValueError("simulated README card failure")
        return orig_vpt(text, **kwargs)

    monkeypatch.setattr(packager, "validate_public_text", _fail_on_card)
    out_r = tmp_path / "out_fail_readme"
    with pytest.raises(ValueError, match="simulated README card failure"):
        packager.package(src, out_r, "cfg-r", tok, lic, profile=LONGCTX_PROFILE, allow_constructed_fixture=True)
    assert seen_card["done"] is True
    _assert_clean(out_r)
    monkeypatch.undo()

    # 4. Failure during atomic rename AFTER entire staged output is complete!
    orig_rename = Path.rename
    seen_rename = {"done": False}

    def _fail_rename(self, target):
        if target == tmp_path / "out_fail_rename":
            assert (self / "cfg-rn/manifest.json").is_file()
            assert (self / "mock-fixture-receipt.json").is_file()
            seen_rename["done"] = True
            raise OSError("simulated rename failure")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", _fail_rename)
    out_rn = tmp_path / "out_fail_rename"
    with pytest.raises(OSError, match="simulated rename failure"):
        packager.package(src, out_rn, "cfg-rn", tok, lic, profile=LONGCTX_PROFILE, allow_constructed_fixture=True)
    assert seen_rename["done"] is True
    _assert_clean(out_rn)
    monkeypatch.undo()


def test_review_363_nits_1_3_4_granular_raw_checks_seal_before_import_and_duplicate_keys(tmp_path):
    # NIT 1 & #321 #2: separate failing tests for canonical longest boundary, band probe size/hash,
    # probe execution policy in packager, file-level symlink on logits.bin, and seal mismatch.
    src, tok, lic, panel = _stage_raw_real_longctx_source(tmp_path / "nit1")
    val = validator.validate_reference_only(src, seal=True)
    (src / "reference-validation.json").write_bytes(canonical(val) + b"\n")

    # (a) Canonical longest_boundary logits.bin altered on disk after sealing -> packager refuses!
    longest = max(panel["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    lb_bin = src / "golden/windows" / longest["id"] / "logits.bin"
    orig_lb = lb_bin.read_bytes()
    lb_bin.write_bytes(bytes([orig_lb[0] ^ 0xFF]) + orig_lb[1:])
    with pytest.raises(ValueError, match="longest_boundary raw logits.bin"):
        packager.package(src, tmp_path / "out_lb_alt", "cfg-lb", tok, lic, profile=LONGCTX_PROFILE)
    lb_bin.write_bytes(orig_lb)

    # (b) 24-32K band probe logits.bin truncated -> packager refuses!
    b2_bin = next((src / "golden/prefix-gate-24-32K").glob("*/logits.bin"))
    orig_b2 = b2_bin.read_bytes()
    b2_bin.write_bytes(orig_b2[:-4])
    with pytest.raises(ValueError, match="24-32K raw probe logits.bin"):
        packager.package(src, tmp_path / "out_b2_trunc", "cfg-b2", tok, lic, profile=LONGCTX_PROFILE)
    b2_bin.write_bytes(orig_b2)

    # (c) File-level symlink on probe logits.bin refused by BOTH sealer and packager!
    ext_file = tmp_path / "external_logits.bin"
    ext_file.write_bytes(orig_b2)
    b2_bin.unlink()
    b2_bin.symlink_to(ext_file)
    with pytest.raises(ValueError, match="symlinked"):
        packager.package(src, tmp_path / "out_symfile", "cfg-sym", tok, lic, profile=LONGCTX_PROFILE)
    with pytest.raises(ValueError, match="symlinked"):
        validator.validate_reference_only(src, seal=False)
    b2_bin.unlink()
    b2_bin.write_bytes(orig_b2)

    # (d) Probe meta execution policy (use_cache=True) tampered with matching seal -> packager still refuses!
    pmeta_p = src / "golden/prefix-gate-16-24K/meta.json"
    orig_pmeta = pmeta_p.read_bytes()
    bad_pmeta = json.loads(orig_pmeta)
    bad_pmeta["use_cache"] = True
    bad_pmeta_bytes = canonical(bad_pmeta) + b"\n"
    pmeta_p.write_bytes(bad_pmeta_bytes)
    # Reseal golden-seal.json & reference-validation.json to prove packager ITSELF checks probe execution policy
    orig_seal = (src / "golden-seal.json").read_bytes()
    orig_val = (src / "reference-validation.json").read_bytes()
    seal_doc = json.loads(orig_seal)
    for e in seal_doc["files"]:
        if e["path"] == "golden/prefix-gate-16-24K/meta.json":
            e["sha256"] = _sha256_bytes(bad_pmeta_bytes)
            e["bytes"] = len(bad_pmeta_bytes)
    (src / "golden-seal.json").write_bytes(canonical(seal_doc) + b"\n")
    val_doc = json.loads(orig_val)
    val_doc["golden_seal_sha256"] = packager.digest(src / "golden-seal.json")
    (src / "reference-validation.json").write_bytes(canonical(val_doc) + b"\n")
    with pytest.raises(ValueError, match="execution policy"):
        packager.package(src, tmp_path / "out_pol", "cfg-pol", tok, lic, profile=LONGCTX_PROFILE)
    pmeta_p.write_bytes(orig_pmeta)
    (src / "golden-seal.json").write_bytes(orig_seal)
    (src / "reference-validation.json").write_bytes(orig_val)

    # NIT 3: source_identity_provider MUST NOT be imported when golden/meta.json fails seal verification!
    orig_meta = (src / "golden/meta.json").read_bytes()
    bad_prov_meta = json.loads(orig_meta)
    bad_prov_meta["source_identity_provider"] = "families.nonexistent_should_never_import"
    (src / "golden/meta.json").write_bytes(canonical(bad_prov_meta) + b"\n")
    with pytest.raises(ValueError, match="sealed metadata differs"):
        packager.package(
            src, tmp_path / "out_unsealed_prov", "cfg-up", tok, lic,
            profile=LONGCTX_PROFILE, resolve_source_identity_provider=True,
        )
    (src / "golden/meta.json").write_bytes(orig_meta)

    # NIT 4: duplicate JSON keys in longctx-v1 files refused by load_set, sealer, and packager!
    dup_win = tmp_path / "dup_windows.json"
    dup_win.write_text('{"profile":"longctx-v1","schema":"cuteafd.fidelity.set/1","schema":"cuteafd.fidelity.set/1"}')
    from fidelity_windows import load_set
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_set(dup_win)

    orig_val_bytes = (src / "reference-validation.json").read_bytes()
    (src / "reference-validation.json").write_text('{"passed":false,"passed":true}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        packager.package(src, tmp_path / "out_dup_val", "cfg-dv", tok, lic, profile=LONGCTX_PROFILE)
    (src / "reference-validation.json").write_bytes(orig_val_bytes)


def test_review_384_single_inventory_hash_pass_and_shared_source_pins(tmp_path, monkeypatch):
    # Review #384 [IMPORTANT]: validate_reference_only must hash the dataset inventory ONCE
    # (not 3x for root + 2x for full/) in both seal=True and seal=False longctx modes.
    from collections import Counter
    import fidelity_windows

    src, _tok, _lic, panel = _stage_raw_real_longctx_source(tmp_path / "r384")
    longest = max(panel["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    longest_rel = f"golden/windows/{longest['id']}/logits.bin"

    real_digest = validator.digest
    for seal_flag in (True, False):
        counts = Counter()

        def counting_digest(path):
            rel = str(Path(path).resolve().relative_to(src.resolve()))
            counts[rel] += 1
            return real_digest(path)

        monkeypatch.setattr(validator, "digest", counting_digest)
        val = validator.validate_reference_only(src, seal=seal_flag)
        assert val["passed"] is True
        if seal_flag:
            (src / "reference-validation.json").write_bytes(canonical(val) + b"\n")

        # Every non-longest-boundary canonical logits.bin (~9.7 GB of the 10 GB dataset)
        # MUST be hashed exactly ONCE (single inventory(root) pass, never 3x!).
        non_lb_logits = [
            f"golden/windows/{w['id']}/logits.bin"
            for w in panel["windows"]
            if w["id"] != longest["id"]
        ]
        assert len(non_lb_logits) == LONGCTX_WINDOWS - 1
        for rel in non_lb_logits:
            assert counts[rel] == 1, f"seal={seal_flag}: {rel} hashed {counts[rel]} times (expected 1)"
        # Longest boundary logits.bin: 1x explicit proof check + 1x single inventory pass = 2 (never 4x!).
        assert counts[longest_rel] == 2, f"seal={seal_flag}: longest_boundary hashed {counts[longest_rel]} times"
        # Full F16 row files: 1x row verification loop + 1x single inventory pass = 2 (never 6x!).
        full_row_rels = [k for k in counts if k.startswith("full/") and k.endswith(".f16")]
        assert len(full_row_rels) == LONGCTX_WINDOWS
        for rel in full_row_rels:
            assert counts[rel] == 2, f"seal={seal_flag}: {rel} hashed {counts[rel]} times (expected 2)"
        # Metadata files hashed exactly once by the single inventory(root) pass.
        for rel in ("golden/meta.json", "golden/windows.json", "full/rows.json", "reference.json"):
            assert counts[rel] == 1, f"seal={seal_flag}: {rel} hashed {counts[rel]} times (expected 1)"

    # Verify full.sha256.json files match the exact full/ subset of golden-seal.json.
    full_seal = json.loads((src / "full.sha256.json").read_text())
    golden_seal = json.loads((src / "golden-seal.json").read_text())
    derived_full = [
        {"path": e["path"][len("full/"):], "bytes": e["bytes"], "sha256": e["sha256"]}
        for e in golden_seal["files"]
        if e["path"].startswith("full/")
    ]
    assert full_seal["files"] == derived_full

    # Review #384 [NIT 2]: finalize and packager share the exact single expected_source_pins helper.
    assert finalizer.expected_source_pins is fidelity_windows.expected_source_pins
    assert packager.expected_source_pins_from_meta is fidelity_windows.expected_source_pins


def test_review_394_probe_id_selection_constructed_finish_golden_and_symlink_guard(tmp_path):
    """Cover all 3 Review #394 findings:
    1. [IMPORTANT 1] verify_longctx_longest_boundary_raw selects prefix_extended by id (works when
       probe_meta['windows'] is reversed and rejects wrong/missing ids).
    2. [IMPORTANT 2] finish_golden -> finalize_longctx_longest_boundary -> verify_longctx_longest_boundary_raw
       threads allow_constructed_fixture cleanly for constructed-fixture longctx manifests.
    3. [NIT 1] _qualify_longctx_prefix2 checks unresolved folder and tokens.bin paths for symlinks.
    """
    from types import SimpleNamespace
    from fidelity_windows import (
        LONGCTX_PREFIX_PROBE_SCHEMA,
        finish_golden,
        load_set,
        qualify_prefix,
        verify_longctx_longest_boundary_raw,
    )

    # 1 + 2: Constructed-fixture longctx manifest with REVERSED probe_meta['windows'] order.
    panel = _make_longctx_panel(constructed=True)
    identity = panel["reference_snapshot"]
    pin = {"checkpoint": panel["checkpoint"], "revision": "1" * 40}
    vocab_size = 1025
    qual_out = tmp_path / "constructed_qual_out"
    qual_out.mkdir()
    panel_path = tmp_path / "constructed_panel.json"
    panel_path.write_bytes(canonical(panel) + b"\n")

    def fake_execute_reversed(probe_args):
        probe_manifest = load_set(probe_args.windows, panel["family"])
        assert probe_manifest["schema"] == LONGCTX_PREFIX_PROBE_SCHEMA
        meta_windows = []
        for pw in probe_manifest["windows"]:
            sub = probe_args.out / pw["id"]
            sub.mkdir(parents=True)
            np.asarray(pw["tokens"], dtype="<i4").tofile(sub / "tokens.bin")
            positions = list(range(pw["score_from"], len(pw["tokens"])))
            block = _position_logits_f32(positions, vocab_size)
            (sub / "logits.bin").write_bytes(block.tobytes())
            meta_windows.append({
                "id": pw["id"],
                "path": pw["id"],
                "positions": positions,
                "vocab": vocab_size,
            })
        # Deliberately write windows in REVERSED order ([prefix_extended, prefix_short]).
        meta_windows.reverse()
        assert [w["id"] for w in meta_windows] == ["prefix_extended", "prefix_short"]
        probe_meta = {
            "set_sha256": probe_manifest["set_sha256"],
            "family": probe_manifest["family"],
            "checkpoint": probe_manifest["checkpoint"],
            "snapshot_identity": identity,
            "source_pin": pin,
            "attention": "eager",
            "mtp": False,
            "use_cache": False,
            "windows": meta_windows,
        }
        (probe_args.out / "meta.json").write_bytes(canonical(probe_meta) + b"\n")

    runner_args = SimpleNamespace(windows=panel_path, out=qual_out, layers=None)
    pending_proof = qualify_prefix(runner_args, panel, fake_execute_reversed)
    assert pending_proof["non_quality_constructed_fixture"] is True
    assert pending_proof["passed"] is False

    longest_w = max(panel["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    expected_positions = list(range(longest_w["score_from"], len(longest_w["tokens"])))
    expected_canonical_bytes = _position_logits_f32(expected_positions, vocab_size).tobytes()
    expected_canonical_sha = _sha256_bytes(expected_canonical_bytes)
    lb_dir = qual_out / "windows" / longest_w["id"]
    lb_dir.mkdir(parents=True)
    (lb_dir / "logits.bin").write_bytes(expected_canonical_bytes)
    lb_row_meta = [{
        "id": longest_w["id"],
        "path": f"windows/{longest_w['id']}",
        "positions": expected_positions,
        "vocab": vocab_size,
    }]

    # End-to-end finish_golden succeeds on constructed-fixture manifest + reversed probe_meta['windows']!
    finish_golden(
        qual_out,
        panel,
        lb_row_meta,
        snapshot_identity=identity,
        source_pin=pin,
        prefix_qualification=pending_proof,
        non_quality_constructed_fixture=True,
        attention="eager",
        mtp=False,
        use_cache=False,
    )
    final_meta = json.loads((qual_out / "meta.json").read_text())
    final_proof = final_meta["prefix_qualification"]
    assert final_proof["passed"] is True
    assert final_proof["longest_boundary"]["bit_exact"] is True
    assert final_proof["longest_boundary"]["logits_sha256"] == expected_canonical_sha
    validate_longctx_prefix_qualification(
        final_proof, panel, identity, pin, allow_constructed_fixture=True
    )

    # verify_longctx_longest_boundary_raw refuses constructed fixture when allow_constructed_fixture=False,
    # and accepts it when allow_constructed_fixture=True.
    with pytest.raises(ValueError, match="non_quality_constructed_fixture"):
        verify_longctx_longest_boundary_raw(qual_out, panel, final_meta, allow_constructed_fixture=False)
    verified = verify_longctx_longest_boundary_raw(
        qual_out, panel, final_meta, allow_constructed_fixture=True
    )
    assert verified["bit_exact"] is True

    # Missing/wrong window id in 24-32K probe_meta['windows'] is refused explicitly.
    p24_meta_path = qual_out / "prefix-gate-24-32K/meta.json"
    orig_p24 = p24_meta_path.read_bytes()
    bad_p24 = json.loads(orig_p24)
    bad_p24["windows"][0]["id"] = "unexpected_id"
    p24_meta_path.write_bytes(canonical(bad_p24) + b"\n")
    with pytest.raises(ValueError, match="24-32K probe window coverage mismatch"):
        verify_longctx_longest_boundary_raw(qual_out, panel, final_meta, allow_constructed_fixture=True)
    p24_meta_path.write_bytes(orig_p24)

    # 3. [NIT 1]: _qualify_longctx_prefix2 rejects symlinked probe folder AND symlinked tokens.bin
    # even when the symlink target stays inside the probe output directory!
    for symlink_mode in ("folder", "tokens"):
        sym_out = tmp_path / f"sym_qual_{symlink_mode}"
        sym_out.mkdir()

        def fake_execute_symlink(probe_args, mode=symlink_mode):
            probe_manifest = load_set(probe_args.windows, panel["family"])
            meta_windows = []
            for pw in probe_manifest["windows"]:
                real_sub = probe_args.out / f"real_{pw['id']}"
                real_sub.mkdir(parents=True)
                np.asarray(pw["tokens"], dtype="<i4").tofile(real_sub / "tokens.bin")
                positions = list(range(pw["score_from"], len(pw["tokens"])))
                (real_sub / "logits.bin").write_bytes(_position_logits_f32(positions, vocab_size).tobytes())
                sub = probe_args.out / pw["id"]
                if mode == "folder" and pw["id"] == "prefix_short":
                    sub.symlink_to(real_sub)
                elif mode == "tokens" and pw["id"] == "prefix_short":
                    sub.mkdir(parents=True)
                    (sub / "tokens.bin").symlink_to(real_sub / "tokens.bin")
                    (sub / "logits.bin").write_bytes((real_sub / "logits.bin").read_bytes())
                else:
                    real_sub.rename(sub)
                meta_windows.append({
                    "id": pw["id"],
                    "path": pw["id"],
                    "positions": positions,
                    "vocab": vocab_size,
                })
            probe_meta = {
                "set_sha256": probe_manifest["set_sha256"],
                "family": probe_manifest["family"],
                "checkpoint": probe_manifest["checkpoint"],
                "snapshot_identity": identity,
                "source_pin": pin,
                "attention": "eager",
                "mtp": False,
                "use_cache": False,
                "windows": meta_windows,
            }
            (probe_args.out / "meta.json").write_bytes(canonical(probe_meta) + b"\n")

        with pytest.raises(ValueError, match="symlinked"):
            qualify_prefix(
                SimpleNamespace(windows=panel_path, out=sym_out, layers=None),
                panel,
                fake_execute_symlink,
            )
