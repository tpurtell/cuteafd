//! CPU-only integration tests for Item #96 (`longctx-v1`) Rust loader, `prefix/2` validation,
//! `LONGCTX_PUBLICATIONS` opt-in registry, pre-scoring settings/identity check, and full-profile E2E.
use cuteafd_bench::fidelity::{
    compare_full_longctx_v1, compare_full_longctx_v1_constructed_for_mock_test, compare_full_paired,
    compare_paired, verify_longctx_v1_run_coverage, verify_prescoring_parity,
    verify_prescoring_parity_for_profile, Pairing, PreScoringArm, Run, ScoringPolicy,
};
use cuteafd_bench::fidelity_cli::{self, Action, Args, RunArgs};
use cuteafd_bench::fidelity_dataset::{
    load, load_cached, load_cached_with_pin, load_constructed_fixture_for_mock_test,
    quick_windows, standard_windows, LONGCTX_DATASET_SCHEMA, LONGCTX_PREFIX_SCHEMA,
    LONGCTX_PROFILE, LONGCTX_QUALIFICATION_SCHEMA, LONGCTX_SCORED_ROWS, LONGCTX_WINDOWS,
    REPOSITORY,
};
use cuteafd_bench::fidelity_match::{
    resolve_in, resolve_longctx_in, resolve_longctx_in_with, LONGCTX_PUBLICATIONS, Publication,
};
use cuteafd_bench::fidelity_precision::Precision;
use cuteafd_bench::reference::{Fidelity, Position, Reference, TripwireExpect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn canonical_tokens_sha256(tokens: &[u32]) -> String {
    sha256_hex(&serde_json::to_vec(tokens).unwrap())
}

fn write_safetensors_window(path: &Path, start: usize, tokens: &[u32], all_gen: bool) {
    let n = LONGCTX_SCORED_ROWS;
    assert_eq!(tokens.len(), start + n);

    let mut pos_bytes = Vec::with_capacity(n * 4);
    let mut next_bytes = Vec::with_capacity(n * 4);
    let mut role_bytes = Vec::with_capacity(n);
    let mut top_id_bytes = Vec::with_capacity(n * 1024 * 4);
    let mut top_lp_bytes = Vec::with_capacity(n * 1024 * 2);
    let mut tail_bytes = Vec::with_capacity(n * 4);
    let mut next_lp_bytes = Vec::with_capacity(n * 4);

    // Deterministic F16 log-probabilities: top-0 = -0.5 (f16 bits 0xb800), remaining 1023 = -9.0 (f16 bits 0xc880)
    let f16_top0: u16 = 0xb800; // -0.5
    let f16_rest: u16 = 0xc880; // -9.0
    let tail_f32: f32 = -12.0;
    let next_lp_f32: f32 = -0.5;

    for i in 0..n {
        let pos = (start + i) as u32;
        let next = tokens[start + i];
        pos_bytes.extend_from_slice(&pos.to_le_bytes());
        next_bytes.extend_from_slice(&next.to_le_bytes());
        role_bytes.push(if all_gen || i + 1 < n { 1u8 } else { 0u8 });

        // Place `next` at rank 0 so top-0 is valid & deterministic, followed by 1023 other distinct IDs in 0..1025.
        let mut ids = Vec::with_capacity(1024);
        ids.push(next);
        for candidate in 0u32..1025u32 {
            if candidate != next && ids.len() < 1024 {
                ids.push(candidate);
            }
        }
        for (rank, id) in ids.iter().enumerate() {
            top_id_bytes.extend_from_slice(&id.to_le_bytes());
            let lp_bits = if rank == 0 { f16_top0 } else { f16_rest };
            top_lp_bytes.extend_from_slice(&lp_bits.to_le_bytes());
        }
        tail_bytes.extend_from_slice(&tail_f32.to_le_bytes());
        next_lp_bytes.extend_from_slice(&next_lp_f32.to_le_bytes());
    }

    let tensors: [(&str, &str, Vec<usize>, &[u8]); 7] = [
        ("positions", "U32", vec![n], &pos_bytes),
        ("next_token_ids", "U32", vec![n], &next_bytes),
        ("roles", "U8", vec![n], &role_bytes),
        ("top_ids", "U32", vec![n, 1024], &top_id_bytes),
        ("top_log_probs", "F16", vec![n, 1024], &top_lp_bytes),
        ("tail_log_mass", "F32", vec![n], &tail_bytes),
        ("next_token_log_prob", "F32", vec![n], &next_lp_bytes),
    ];

    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len();
        header.insert(
            name.into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
        );
        body.extend_from_slice(bytes);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut file = Vec::with_capacity(8 + header_bytes.len() + body.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&body);
    std::fs::write(path, file).unwrap();
}

struct BuiltFixture {
    dir: PathBuf,
    manifest: Value,
    manifest_sha256: String,
    commit: String,
    config: String,
}

fn build_longctx_dataset_fixture(
    root: &Path,
    vocab: usize,
    constructed: bool,
    mutate_panel: impl FnOnce(&mut Value),
    mutate_qualification: impl FnOnce(&mut Value),
    mutate_manifest: impl FnOnce(&mut Value),
) -> BuiltFixture {
    let commit = "a".repeat(40);
    let config = "qwen35-9b-longctx-v1_20261201_test".to_owned();
    let dir = root.join(REPOSITORY.replace('/', "--")).join(&commit).join(&config);
    std::fs::create_dir_all(&dir).unwrap();

    let band1_starts = [16384usize, 16448, 17000, 18000, 19500, 21000, 22500, 24000];
    let band2_starts_a = [24576usize, 24640, 26000, 27500, 29000, 30720, 31500, 32256];
    let band2_starts_b = [24640usize, 25500, 27000, 28500, 29500, 30720, 31400, 32100];

    let mut windows = Vec::new();
    let mut files = Vec::new();
    let mut idx = 0u32;

    for (block, domain, b1, b2) in [
        ("A", "long_reasoning_retrieval", band1_starts, band2_starts_a),
        ("B", "long_code", band1_starts, band2_starts_b),
    ] {
        for (band, starts) in [("16-24K", b1), ("24-32K", b2)] {
            for (cell_i, start) in starts.into_iter().enumerate() {
                idx += 1;
                let base_tok = 1 + (idx % ((vocab - 2).max(1) as u32));
                let mut tokens = vec![base_tok; start - 2];
                tokens.push(1 + ((idx * 7) % ((vocab - 2).max(1) as u32)));
                tokens.push(1 + ((idx * 13) % ((vocab - 2).max(1) as u32)));
                for j in 0..LONGCTX_SCORED_ROWS as u32 {
                    tokens.push(1 + ((idx + j) % ((vocab - 2).max(1) as u32)));
                }
                let wid = format!("{}_{}_{cell_i:02}", block.to_lowercase(), band.to_lowercase().replace('-', "_"));
                let st_path = dir.join(format!("{wid}.safetensors"));
                write_safetensors_window(&st_path, start, &tokens, true);
                let st_bytes = std::fs::read(&st_path).unwrap();
                files.push(json!({
                    "window": wid,
                    "path": format!("{wid}.safetensors"),
                    "bytes": st_bytes.len(),
                    "sha256": sha256_hex(&st_bytes),
                    "shape": [512, 1024],
                }));
                let mut roles = vec!["ctx"; start];
                roles.extend(std::iter::repeat_n("gen", LONGCTX_SCORED_ROWS));
                let prompt_sha = canonical_tokens_sha256(&tokens[..start]);
                windows.push(json!({
                    "id": wid,
                    "block": block,
                    "domain": domain,
                    "bucket": band,
                    "length_band": band,
                    "prompt_len": start,
                    "generation_limit": LONGCTX_SCORED_ROWS,
                    "score_from": start,
                    "source_prompt_id": format!("prompt-{wid}"),
                    "source_prompt_sha256": prompt_sha,
                    "tokens": tokens,
                    "roles": roles,
                }));
            }
        }
    }

    let set_sha = "1".repeat(64);
    let mut panel = json!({
        "schema": "cuteafd.fidelity.set/1",
        "profile": LONGCTX_PROFILE,
        "family": "qwen3_5",
        "checkpoint": "Qwen/Qwen3.5-9B",
        "set_sha256": set_sha,
        "quick_windows": [],
        "windows": windows,
    });
    if constructed {
        panel["non_quality_constructed_fixture"] = json!(true);
    }
    mutate_panel(&mut panel);
    let panel_bytes = serde_json::to_vec(&panel).unwrap();
    std::fs::write(dir.join("windows.json"), &panel_bytes).unwrap();

    // Pick Band 1 (>=16448), Band 2 (>=24640), and longest boundary (32768) from panel
    let w_b1 = panel["windows"].as_array().unwrap().iter()
        .find(|w| w["length_band"] == "16-24K" && w["score_from"].as_u64().unwrap_or(0) >= 16448)
        .unwrap();
    let w_b2 = panel["windows"].as_array().unwrap().iter()
        .max_by_key(|w| w["tokens"].as_array().unwrap().len())
        .unwrap();

    let make_band_proof = |w: &Value| -> Value {
        let toks: Vec<u32> = serde_json::from_value(w["tokens"].clone()).unwrap();
        let l_ext = toks.len();
        let l_short = l_ext - 64;
        let proof_score_from = l_short - 512;
        json!({
            "length_band": w["length_band"],
            "source_window": w["id"],
            "source_window_tokens_sha256": canonical_tokens_sha256(&toks),
            "canonical_score_from": w["score_from"],
            "proof_score_from": proof_score_from,
            "lengths": [l_short, l_ext],
            "slice_tokens_sha256": [
                canonical_tokens_sha256(&toks[..l_short]),
                canonical_tokens_sha256(&toks[..l_ext]),
            ],
            "rows": 512,
            "vocab": vocab,
            "fixed_rows": 128,
            "passed": true,
            "finite": true,
            "different_rows": [],
            "argmax_disagreements": 0,
            "logits_sha256": ["2".repeat(64), "3".repeat(64)],
        })
    };

    let lb_toks: Vec<u32> = serde_json::from_value(w_b2["tokens"].clone()).unwrap();
    let snapshot_id = json!({
        "checkpoint": "Qwen/Qwen3.5-9B",
        "snapshot_revision": commit,
        "config_sha256": "4".repeat(64),
        "tokenizer_sha256": "5".repeat(64),
    });
    let source_pin = json!({
        "checkpoint": "Qwen/Qwen3.5-9B",
        "revision": commit,
        "modeling_sha256": "6".repeat(64),
        "source_tree_sha256": "7".repeat(64),
    });
    let mut proof = json!({
        "schema": LONGCTX_PREFIX_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "family": "qwen3_5",
        "set_sha256": set_sha,
        "snapshot_identity": snapshot_id,
        "source_pin": source_pin,
        "fixed_rows": 128,
        "vocab": vocab,
        "passed": true,
        "finite": true,
        "bands": {
            "16-24K": make_band_proof(w_b1),
            "24-32K": make_band_proof(w_b2),
        },
        "longest_boundary": {
            "source_window": w_b2["id"],
            "source_window_tokens_sha256": canonical_tokens_sha256(&lb_toks),
            "canonical_score_from": w_b2["score_from"],
            "length": lb_toks.len(),
            "rows": 512,
            "vocab": vocab,
            "passed": true,
            "finite": true,
            "bit_exact": true,
            "different_rows": [],
            "argmax_disagreements": 0,
            "logits_sha256": "8".repeat(64),
        }
    });
    if constructed {
        proof["non_quality_constructed_fixture"] = json!(true);
    }

    let mut reference_validation = json!({
        "passed": true,
        "engine_parity": false,
        "set_sha256": set_sha,
        "golden_seal_sha256": "9".repeat(64),
        "full_seal_sha256": "b".repeat(64),
        "scored_tokens": 16384,
        "nll": 0.5,
    });
    if !constructed {
        reference_validation["schema"] = json!("cuteafd.fidelity.reference-validation/2");
        reference_validation["profile"] = json!(LONGCTX_PROFILE);
        reference_validation["prefix2_raw_verified"] = json!(true);
        reference_validation["prefix2_proof_sha256"] = json!("d".repeat(64));
    }

    let mut qualification = json!({
        "schema": LONGCTX_QUALIFICATION_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "kind": "reference",
        "qualifies": !constructed,
        "engine_parity": false,
        "set_sha256": set_sha,
        "scored_tokens": 16384,
        "scored_tokens_gen": 16384,
        "scored_tokens_ctx": 0,
        "nll": 0.5,
        "nll_gen": 0.5,
        "nll_ctx": null,
        "gen_top1": 0.99,
        "prefix_qualification": proof,
        "reference_validation": reference_validation,
        "reference_provenance": {
            "snapshot_identity": snapshot_id,
            "source_pin": source_pin,
            "tokenizers": "0.21.0",
            "platform": {"gpu": "CPU-mock"},
            "mtp": false,
            "use_cache": false,
            "attention": "eager",
        },
    });
    if constructed {
        qualification["non_quality_constructed_fixture"] = json!(true);
    }
    mutate_qualification(&mut qualification);
    let qual_bytes = serde_json::to_vec(&qualification).unwrap();
    std::fs::write(dir.join("qualification.json"), &qual_bytes).unwrap();

    let mut manifest = json!({
        "schema": LONGCTX_DATASET_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "scope_tokens": [16384, 32768],
        "kind": "reference-top1024-plus-tail",
        "publication_status": if constructed { "CONSTRUCTED_MOCK_ONLY" } else { "REFERENCE" },
        "config": config,
        "family": "qwen3_5",
        "checkpoint": "Qwen/Qwen3.5-9B",
        "root_checkpoint": {"id": "Qwen/Qwen3.5-9B", "revision": commit},
        "set_sha256": set_sha,
        "vocab": vocab,
        "top_k": 1024,
        "expect": {
            "top1_min": 0.90,
            "kl_max": 0.06,
            "tripwires": {
                "confident_top1_min": 0.96,
                "top3_min": 0.97,
                "confident_drop_margin": 0.01,
                "top3_drop_margin": 0.005,
            },
        },
        "windows_sha256": sha256_hex(&panel_bytes),
        "qualification_sha256": sha256_hex(&qual_bytes),
        "files": files,
    });
    if constructed {
        manifest["non_quality_constructed_fixture"] = json!(true);
    }
    mutate_manifest(&mut manifest);
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(dir.join("manifest.json"), &manifest_bytes).unwrap();
    let manifest_sha256 = sha256_hex(&manifest_bytes);

    BuiltFixture { dir, manifest, manifest_sha256, commit, config }
}

fn realistic_server_settings(kv_format: &str) -> Value {
    json!({
        "build": {"commit": "c".repeat(40)},
        "family": "qwen3_5",
        "model": "Qwen/Qwen3.5-9B",
        "snapshot": format!("/hub/models--Qwen--Qwen3.5-9B/snapshots/{}", "a".repeat(40)),
        "settings": [
            {"name": "gqa-kv-cache", "source": "resolved", "value": kv_format},
            {"name": "pool-tokens", "source": "resolved", "value": "131072"},
            {"name": "max-context-tokens", "source": "resolved", "value": "36864"},
            {"name": "swa-kv-cache", "source": "resolved", "value": "bf16"},
            {"name": "draft-kv-cache", "source": "resolved", "value": "bf16"},
            {"name": "prefill-scoring", "source": "resolved", "value": "streamed"},
        ]
    })
}

fn build_run_from_reference(
    reference: &Reference,
    fixture: &BuiltFixture,
    arm: &str,
    path_shape: &str,
    kv_format: &str,
    constructed: bool,
) -> Run {
    let mut records = Vec::with_capacity(LONGCTX_WINDOWS * LONGCTX_SCORED_ROWS);
    for w in &reference.windows {
        for p in &w.positions {
            let ref_argmax = p.top[0].id;
            records.push(Position {
                window: w.id.clone(),
                block: w.block.clone(),
                bucket: w.bucket.clone(),
                role: "gen".into(),
                position: p.pos,
                agree: true,
                confident: true,
                top3_contained: true,
                agree_text: true,
                finite: true,
                kl: 0.001,
                nll: 0.5,
                ref_nll: 0.5,
                argmax: ref_argmax,
                reference_argmax: ref_argmax,
            });
        }
    }
    let mut dataset = json!({
        "repository": REPOSITORY,
        "revision": fixture.commit,
        "config": fixture.config,
        "qualification": "reference",
        "profile": LONGCTX_PROFILE,
        "scope_tokens": [16384, 32768],
        "root_checkpoint": fixture.manifest["root_checkpoint"],
        "text_checkpoint": "Qwen/Qwen3.5-9B",
    });
    if constructed {
        dataset["non_quality_constructed_fixture"] = json!(true);
    }
    Run {
        schema: "cuteafd.fidelity.run/2".into(),
        arm: arm.into(),
        checkpoint: "Qwen/Qwen3.5-9B".into(),
        family: Some("qwen3_5".into()),
        set_sha256: reference.set_sha256.clone(),
        reference_sha256: fixture.manifest_sha256.clone(),
        tier: "full".into(),
        path_shape: path_shape.into(),
        kl_kind: "reference-top1024-plus-tail".into(),
        verify_rows: Some(8),
        dataset: Some(dataset),
        reference_selection: None,
        standard_balance: None,
        engine: "cuteafd".into(),
        settings: realistic_server_settings(kv_format),
        seconds: 1.0,
        score: Fidelity::from_records(records),
        floor_top1: 0.90,
        floor_kl: 0.06,
        precision: Some(Precision::new(16.0, "BF16", true, "test").unwrap()),
        tripwire_expect: Some(TripwireExpect {
            confident_top1_min: 0.96,
            top3_min: 0.97,
            confident_drop_margin: 0.01,
            top3_drop_margin: 0.005,
        }),
    }
}

#[test]
fn longctx_v1_constructed_e2e_full_profile_passes_with_mock_opt_in() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, true, |_| {}, |_| {}, |_| {});
    let reference = load_constructed_fixture_for_mock_test(&fx.dir, &fx.manifest).unwrap();
    assert!(reference.is_longctx_v1());
    assert_eq!(reference.vocab, 1025);
    assert_eq!(reference.windows.len(), LONGCTX_WINDOWS);
    assert!(reference.windows.iter().all(|w| w.positions.len() == 512));

    let a_dec = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", true);
    let b_dec = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", true);
    let a_pre = build_run_from_reference(&reference, &fx, "fp8", "prefill-shaped", "fp8", true);
    let b_pre = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", true);

    verify_prescoring_parity(&PreScoringArm::from_run(&a_dec), &PreScoringArm::from_run(&b_dec), Pairing::SameCheckpoint).unwrap();
    verify_prescoring_parity(&PreScoringArm::from_run(&a_pre), &PreScoringArm::from_run(&b_pre), Pairing::SameCheckpoint).unwrap();

    let cmp = compare_full_longctx_v1_constructed_for_mock_test(
        &a_dec, &b_dec, &a_pre, &b_pre, &reference, &fx.manifest_sha256, 500, 20260829, Pairing::SameCheckpoint,
    ).unwrap();
    assert!(cmp.pass);
    assert_eq!(cmp.decode.windows, 32);
    assert_eq!(cmp.decode.positions, 16384);
    assert_eq!(cmp.prefill.windows, 32);
    assert_eq!(cmp.prefill.positions, 16384);
    assert!(cmp.decode.tripwires.is_empty());
    assert!(cmp.prefill.tripwires.is_empty());
}

#[test]
fn longctx_v1_constructed_fixture_refused_in_real_loader_and_qualifier() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, true, |_| {}, |_| {}, |_| {});

    // Real loader and cached loader ALWAYS refuse non_quality_constructed_fixture: true.
    let err = load(&fx.dir, &fx.manifest).unwrap_err().to_string();
    assert!(err.contains("non_quality_constructed_fixture"), "got: {err}");
    let err = load_cached_with_pin(tmp.path(), REPOSITORY, &fx.commit, &fx.config, Some(&fx.manifest_sha256))
        .unwrap_err().to_string();
    assert!(err.contains("non_quality_constructed_fixture"), "got: {err}");

    let reference = load_constructed_fixture_for_mock_test(&fx.dir, &fx.manifest).unwrap();
    let a_dec = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", true);
    let b_dec = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", true);
    let a_pre = build_run_from_reference(&reference, &fx, "fp8", "prefill-shaped", "fp8", true);
    let b_pre = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", true);

    // Real qualifier paths MUST refuse constructed fixture runs.
    assert!(compare_full_longctx_v1(
        &a_dec, &b_dec, &a_pre, &b_pre, &reference, &fx.manifest_sha256, 500, 20260829, Pairing::SameCheckpoint
    ).unwrap_err().to_string().contains("non_quality_constructed_fixture"));
    assert!(compare_paired(&a_dec, &b_dec, 0.005, 0.005, 500, 20260829, Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("non_quality_constructed_fixture"));
    assert!(compare_full_paired(&a_dec, &b_dec, &a_pre, &b_pre, 500, 20260829, Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("non_quality_constructed_fixture"));

    // Real non-constructed dataset loads via real loader when pinned, and refuses unpinned self-trust.
    let tmp_real = tempfile::tempdir().unwrap();
    let fx_real = build_longctx_dataset_fixture(tmp_real.path(), 1025, false, |_| {}, |_| {}, |_| {});
    assert!(load_cached(tmp_real.path(), REPOSITORY, &fx_real.commit, &fx_real.config)
        .unwrap_err().to_string().contains("refusing self-trust"));
    let (loaded, sha, ds) = load_cached_with_pin(
        tmp_real.path(), REPOSITORY, &fx_real.commit, &fx_real.config, Some(&fx_real.manifest_sha256),
    ).unwrap().unwrap();
    assert_eq!(sha, fx_real.manifest_sha256);
    assert_eq!(ds["profile"], LONGCTX_PROFILE);
    assert_eq!(ds["qualification"], "reference");
    assert!(loaded.is_longctx_v1());
}

#[test]
fn longctx_v1_refuses_shifted_in_range_position_preserving_w_and_total_count() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, true, |_| {}, |_| {}, |_| {});
    let reference = load_constructed_fixture_for_mock_test(&fx.dir, &fx.manifest).unwrap();

    let mut a_dec = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", true);
    let mut b_dec = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", true);
    let a_pre = build_run_from_reference(&reference, &fx, "fp8", "prefill-shaped", "fp8", true);
    let b_pre = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", true);

    // Shift every position of window 0 down by 1 (still in-range [score_from-1..score_from+511]),
    // keeping exact W=32 and total 16,384 rows identical across both arms!
    let target_wid = reference.windows[0].id.clone();
    for run in [&mut a_dec, &mut b_dec] {
        for rec in &mut run.score.records {
            if rec.window == target_wid {
                rec.position -= 1;
            }
        }
    }
    let err = compare_full_longctx_v1_constructed_for_mock_test(
        &a_dec, &b_dec, &a_pre, &b_pre, &reference, &fx.manifest_sha256, 500, 20260829, Pairing::SameCheckpoint,
    ).unwrap_err().to_string();
    assert!(err.contains("not in sealed panel"), "expected shifted position refusal, got: {err}");

    // Also test wrong role ("ctx") and negative NLL on a single row -> refused.
    let mut bad_role = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", true);
    bad_role.score.records[0].role = "ctx".into();
    assert!(verify_longctx_v1_run_coverage(&bad_role, &reference, &fx.manifest_sha256, true)
        .unwrap_err().to_string().contains("non-gen"));

    let mut bad_nll = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", true);
    bad_nll.score.records[0].nll = -0.01;
    assert!(verify_longctx_v1_run_coverage(&bad_nll, &reference, &fx.manifest_sha256, true)
        .unwrap_err().to_string().contains("negative NLL"));
}

#[test]
fn longctx_v1_prescoring_and_compare_paired_refuse_settings_and_identity_mismatches() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |_| {});
    let reference = load(&fx.dir, &fx.manifest).unwrap();
    let base_run = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", false);
    let base_arm = PreScoringArm::from_run(&base_run);

    // Allowed precision switch (`gqa-kv-cache`) passes pre-scoring and compare_full_longctx_v1
    // (while bare compare_paired refuses longctx-v1 runs per Review #372 #3).
    let cand_ok = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", false);
    let base_pre = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", false);
    let cand_pre = build_run_from_reference(&reference, &fx, "fp8", "prefill-shaped", "fp8", false);
    verify_prescoring_parity(&PreScoringArm::from_run(&cand_ok), &base_arm, Pairing::SameCheckpoint).unwrap();
    assert!(compare_full_longctx_v1(
        &cand_ok, &base_run, &cand_pre, &base_pre,
        &reference, &fx.manifest_sha256, 500, 20260829, Pairing::SameCheckpoint,
    ).unwrap().pass);
    assert!(compare_paired(&cand_ok, &base_run, 0.005, 0.005, 500, 20260829, Pairing::SameCheckpoint).is_err());

    // Every non-precision setting mismatch (`pool-tokens`, `max-context-tokens`, `swa-kv-cache`, `draft-kv-cache`)
    // MUST be refused early by verify_prescoring_parity AND refused by compare_full_longctx_v1.
    for (setting_name, bad_val) in [
        ("pool-tokens", "262144"),
        ("max-context-tokens", "65536"),
        ("swa-kv-cache", "fp8"),
        ("draft-kv-cache", "fp8"),
    ] {
        let mut bad_run = cand_ok.clone();
        let mut bad_pre = cand_pre.clone();
        for run in [&mut bad_run, &mut bad_pre] {
            for entry in run.settings["settings"].as_array_mut().unwrap() {
                if entry["name"] == setting_name {
                    entry["value"] = json!(bad_val);
                }
            }
        }
        assert!(verify_prescoring_parity(&PreScoringArm::from_run(&bad_run), &base_arm, Pairing::SameCheckpoint).is_err(),
            "verify_prescoring_parity should reject {setting_name}");
        assert!(compare_full_longctx_v1(
            &bad_run, &base_run, &bad_pre, &base_pre,
            &reference, &fx.manifest_sha256, 500, 20260829, Pairing::SameCheckpoint,
        ).is_err(), "compare_full_longctx_v1 should reject {setting_name}");
    }

    // Strict max-context-tokens headroom (> 32768) rejected at exact 32768 even when both arms match.
    let mut no_headroom_a = cand_ok.clone();
    let mut no_headroom_b = base_run.clone();
    for run in [&mut no_headroom_a, &mut no_headroom_b] {
        for entry in run.settings["settings"].as_array_mut().unwrap() {
            if entry["name"] == "max-context-tokens" {
                entry["value"] = json!("32768");
            }
        }
    }
    assert!(verify_prescoring_parity(&PreScoringArm::from_run(&no_headroom_a), &PreScoringArm::from_run(&no_headroom_b), Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("strict headroom"));

    // Identity mismatches (build, snapshot, checkpoint, engine) refused early.
    let mut bad_build = PreScoringArm::from_run(&cand_ok);
    bad_build.settings["build"]["commit"] = json!("d".repeat(40));
    assert!(verify_prescoring_parity(&bad_build, &base_arm, Pairing::SameCheckpoint).is_err());

    let mut bad_snap = PreScoringArm::from_run(&cand_ok);
    bad_snap.settings["snapshot"] = json!("/hub/models--Qwen--Qwen3.5-9B/snapshots/other");
    assert!(verify_prescoring_parity(&bad_snap, &base_arm, Pairing::SameCheckpoint).is_err());

    let mut bad_ckpt = PreScoringArm::from_run(&cand_ok);
    bad_ckpt.checkpoint = "Qwen/Other".into();
    assert!(verify_prescoring_parity(&bad_ckpt, &base_arm, Pairing::SameCheckpoint).is_err());

    let mut bad_eng = PreScoringArm::from_run(&cand_ok);
    bad_eng.engine = "other-engine".into();
    assert!(verify_prescoring_parity(&bad_eng, &base_arm, Pairing::SameCheckpoint).is_err());

    // CLI PrecheckPair subcommand end-to-end check.
    let cand_path = tmp.path().join("cand.json");
    let base_path = tmp.path().join("base.json");
    std::fs::write(&cand_path, serde_json::to_vec(&PreScoringArm::from_run(&cand_ok)).unwrap()).unwrap();
    std::fs::write(&base_path, serde_json::to_vec(&base_arm).unwrap()).unwrap();
    assert!(fidelity_cli::execute(Args {
        action: Action::PrecheckPair {
            candidate: cand_path.clone(),
            baseline: base_path.clone(),
            profile: LONGCTX_PROFILE.into(),
            cross_checkpoint: false,
            code_ab: false,
            layout_ab: false,
        }
    }).unwrap());
    std::fs::write(&cand_path, serde_json::to_vec(&bad_build).unwrap()).unwrap();
    assert!(fidelity_cli::execute(Args {
        action: Action::PrecheckPair {
            candidate: cand_path,
            baseline: base_path,
            profile: LONGCTX_PROFILE.into(),
            cross_checkpoint: false,
            code_ab: false,
            layout_ab: false,
        }
    }).is_err());
}

#[test]
fn longctx_v1_refuses_quick_standard_and_derive_standard() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |_| {});
    let reference = load(&fx.dir, &fx.manifest).unwrap();

    assert!(quick_windows(&reference).unwrap_err().to_string().contains("full tier only"));
    assert!(standard_windows(&reference, "decode", true).unwrap_err().to_string().contains("full tier only"));
    assert!(reference.selected_windows(false).unwrap_err().to_string().contains("full tier only"));

    // CLI run_with refuses --profile longctx-v1 with --tier quick or --tier standard.
    for tier in ["quick", "standard"] {
        let args = RunArgs {
            url: "http://127.0.0.1:8000".into(),
            tier: tier.into(),
            profile: LONGCTX_PROFILE.into(),
            arm: "bf16".into(),
            out: tmp.path().join(format!("{tier}.json")),
            reference: None,
            media_root: None,
            dataset: None,
            dataset_revision: Some(fx.commit.clone()),
            dataset_config: Some(fx.config.clone()),
            dataset_cache: Some(tmp.path().to_path_buf()),
            dataset_manifest_sha256: Some(fx.manifest_sha256.clone()),
            rows: None,
            dump_dir: Some(tmp.path().join("dump")),
            score_path: "decode".into(),
            verify_rows: Vec::new(),
            api_key: None,
            api_key_file: None,
        };
        let err = fidelity_cli::run_with(&args, "Qwen/Qwen3.5-9B", &json!({"settings": []}), |_| unreachable!(), |_, _, _| {})
            .unwrap_err().to_string();
        assert!(err.contains("full only"), "tier={tier} err={err}");
    }

    // DeriveStandard refused on longctx-v1 full runs.
    let dec = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", false);
    let pre = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", false);
    let dec_p = tmp.path().join("dec.json");
    let pre_p = tmp.path().join("pre.json");
    std::fs::write(&dec_p, serde_json::to_vec(&dec).unwrap()).unwrap();
    std::fs::write(&pre_p, serde_json::to_vec(&pre).unwrap()).unwrap();
    let err = fidelity_cli::execute(Args {
        action: Action::DeriveStandard {
            full_decode: dec_p,
            full_prefill: pre_p,
            out: tmp.path().join("std.json"),
            verify_direct: None,
            dataset_cache: Some(tmp.path().to_path_buf()),
        }
    }).unwrap_err().to_string();
    assert!(err.contains("DeriveStandard is not permitted on longctx-v1"), "got: {err}");
}

#[test]
fn longctx_v1_publications_opt_in_only_never_auto_selected() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(LONGCTX_PUBLICATIONS.is_empty());
    // Opt-in resolver fails closed until real longctx-v1 references are published.
    assert!(resolve_longctx_in("Qwen/Qwen3.5-9B", None, tmp.path()).is_err());

    // Ordinary 0-16K resolver selects ordinary config, NEVER longctx-v1.
    let ordinary = resolve_in("Qwen/Qwen3.5-9B", None, tmp.path()).unwrap();
    assert!(!ordinary.config.contains("longctx"));

    // Opt-in resolver applies the exact same published-root ancestry check when given a longctx table.
    let synthetic_longctx = [Publication {
        root: "Qwen/Qwen3.5-9B",
        siblings: &["Qwen/Qwen3.5-9B"],
        revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        config: "qwen35-9b-longctx-v1_20261201_own-text-bf16",
    }];
    let direct = resolve_longctx_in_with("Qwen/Qwen3.5-9B", None, tmp.path(), &synthetic_longctx).unwrap();
    assert_eq!(direct.config, "qwen35-9b-longctx-v1_20261201_own-text-bf16");
    assert_eq!(direct.reference_root, "Qwen/Qwen3.5-9B");

    // Quantized child with base_model card resolves through ancestry to the published longctx root.
    let child_snap = tmp.path().join("models--org--Qwen3.5-9B-EXL3/snapshots/1111111111111111111111111111111111111111");
    std::fs::create_dir_all(&child_snap).unwrap();
    std::fs::write(
        child_snap.join("README.md"),
        "---\nbase_model: Qwen/Qwen3.5-9B\nbase_model_relation: quantized\n---\n",
    ).unwrap();
    let child = resolve_longctx_in_with("org/Qwen3.5-9B-EXL3", Some(&child_snap), tmp.path(), &synthetic_longctx).unwrap();
    assert_eq!(child.reference_match, "base_model");
    assert_eq!(child.reference_root, "Qwen/Qwen3.5-9B");
    assert_eq!(child.config, "qwen35-9b-longctx-v1_20261201_own-text-bf16");
}

#[test]
fn scoring_policy_for_family_strict_fails_closed_on_missing_or_unknown() {
    assert!(ScoringPolicy::for_family_strict(None).is_err());
    assert!(ScoringPolicy::for_family_strict(Some("")).is_err());
    assert!(ScoringPolicy::for_family_strict(Some("unknown_family_xyz")).is_err());
    assert!(ScoringPolicy::for_family_strict(Some("dflash2")).is_err());
    assert!(ScoringPolicy::for_family_strict(Some("dspark")).is_err());
    assert_eq!(ScoringPolicy::for_family_strict(Some("minimax_m3")).unwrap(), ScoringPolicy::MiniMaxGeneratedAggregate);
    assert_eq!(ScoringPolicy::for_family_strict(Some("qwen3_5")).unwrap(), ScoringPolicy::CalibratedGenerated);
    assert_eq!(ScoringPolicy::for_family_strict(Some("hy4_flash")).unwrap(), ScoringPolicy::CalibratedGenerated);
}

#[test]
fn longctx_v1_loader_refuses_bad_prefix2_block_c_non_gen_and_schema1_smuggling() {
    // 1. Out-of-band Band 1 proof start (16384 < 16448) -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |q| {
            q["prefix_qualification"]["bands"]["16-24K"]["source_window"] = json!("a_16_24k_00");
        }, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("16448"));
    }

    // 2. Out-of-band Band 2 proof start (24576 < 24640) -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |q| {
            q["prefix_qualification"]["bands"]["24-32K"]["source_window"] = json!("a_24_32k_00");
        }, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("24640"));
    }

    // 3. Tampered literal slice hash in prefix/2 -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |q| {
            q["prefix_qualification"]["bands"]["16-24K"]["slice_tokens_sha256"][0] = json!("f".repeat(64));
        }, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("literal prefix slice"));
    }

    // 4. block == "C" -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |p| {
            p["windows"][0]["block"] = json!("C");
        }, |_| {}, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("forbids block"));
    }

    // 5. Scored role != "gen" -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |p| {
            let roles = p["windows"][0]["roles"].as_array_mut().unwrap();
            *roles.last_mut().unwrap() = json!("ctx");
        }, |_| {}, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("100% role == gen"));
    }

    // 6. Missing expect.tripwires -> refused (no legacy 0.98/0.99 fallback).
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |m| {
            m["expect"].as_object_mut().unwrap().remove("tripwires");
        });
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("tripwires"));
    }

    // 7. qualification.kind == "reference_only" -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |q| {
            q["kind"] = json!("reference_only");
        }, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("invalid longctx-v1 qualification"));
    }

    // 8. schema/1 smuggling profile="longctx-v1" -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |m| {
            m["schema"] = json!("cuteafd.fidelity.dataset/1");
        });
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("profile override"));
    }

    // 9. Review #301 Finding #5: mock fixture claiming qualifies=true or publication_status=REFERENCE -> refused.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, true, |_| {}, |q| {
            q["qualifies"] = json!(true);
        }, |_| {});
        assert!(load_constructed_fixture_for_mock_test(&fx.dir, &fx.manifest)
            .unwrap_err().to_string().contains("qualifies=false"));
    }
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, true, |_| {}, |_| {}, |m| {
            m["publication_status"] = json!("REFERENCE");
        });
        assert!(load_constructed_fixture_for_mock_test(&fx.dir, &fx.manifest)
            .unwrap_err().to_string().contains("CONSTRUCTED_MOCK_ONLY"));
    }
    // Real loader refuses qualifies=false / CONSTRUCTED_MOCK_ONLY / non-raw-verified validation.
    {
        let tmp = tempfile::tempdir().unwrap();
        let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |q| {
            q["reference_validation"]["prefix2_raw_verified"] = json!(false);
        }, |_| {});
        assert!(load(&fx.dir, &fx.manifest).unwrap_err().to_string().contains("raw-verified reference-validation/2"));
    }
}

#[test]
fn review_372_all_five_findings_fail_closed() {
    use clap::Parser;

    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |_| {});
    let reference = load(&fx.dir, &fx.manifest).unwrap();

    // NIT #1: load_cached_with_pin populates dataset["publication_status"] == "REFERENCE" on real longctx-v1
    let (_, _, cached_identity) = load_cached_with_pin(
        tmp.path(), REPOSITORY, &fx.commit, &fx.config, Some(&fx.manifest_sha256),
    ).unwrap().expect("cached dataset");
    assert_eq!(cached_identity["publication_status"], json!("REFERENCE"));

    let dec_a = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", false);
    let dec_b = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", false);
    let pre_a = build_run_from_reference(&reference, &fx, "fp8", "prefill-shaped", "fp8", false);
    let pre_b = build_run_from_reference(&reference, &fx, "bf16", "prefill-shaped", "bf16", false);

    // NIT #1 live guard: CONSTRUCTED_MOCK_ONLY publication_status refused in verify_longctx_v1_run_coverage
    let mut bad_pub = dec_a.clone();
    bad_pub.dataset.as_mut().unwrap()["publication_status"] = json!("CONSTRUCTED_MOCK_ONLY");
    assert!(verify_longctx_v1_run_coverage(&bad_pub, &reference, &fx.manifest_sha256, false)
        .unwrap_err().to_string().contains("CONSTRUCTED_MOCK_ONLY"));

    // IMPORTANT #3: direct compare_paired and compare_full_paired refuse longctx-v1 runs (must use compare_full_longctx_v1)
    let err_pair = compare_paired(&dec_a, &dec_b, 0.005, 0.005, 200, 42, Pairing::SameCheckpoint)
        .unwrap_err().to_string();
    assert!(err_pair.contains("compare_full_longctx_v1"), "got: {err_pair}");
    let err_full = compare_full_paired(&dec_a, &dec_b, &pre_a, &pre_b, 200, 42, Pairing::SameCheckpoint)
        .unwrap_err().to_string();
    assert!(err_full.contains("compare_full_longctx_v1"), "got: {err_full}");

    // IMPORTANT #1: verify_prescoring_parity fails CLOSED when max-context-tokens/max-context is missing or duplicated,
    // and accepts alternate spelling "max-context" > 32768 while refusing <= 32768.
    let base_arm = PreScoringArm::from_run(&dec_b);
    let mut cand_missing_ctx = PreScoringArm::from_run(&dec_a);
    cand_missing_ctx.settings["settings"].as_array_mut().unwrap()
        .retain(|e| e["name"] != "max-context-tokens");
    assert!(verify_prescoring_parity(&cand_missing_ctx, &base_arm, Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("exactly one max-context-tokens/max-context"));

    let mut cand_dup_ctx = PreScoringArm::from_run(&dec_a);
    cand_dup_ctx.settings["settings"].as_array_mut().unwrap()
        .push(json!({"name": "max-context", "source": "resolved", "value": "36864"}));
    assert!(verify_prescoring_parity(&cand_dup_ctx, &base_arm, Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("exactly one max-context-tokens/max-context"));

    let mut cand_alt = PreScoringArm::from_run(&dec_a);
    let mut base_alt = PreScoringArm::from_run(&dec_b);
    for arm in [&mut cand_alt, &mut base_alt] {
        for e in arm.settings["settings"].as_array_mut().unwrap() {
            if e["name"] == "max-context-tokens" {
                e["name"] = json!("max-context");
            }
        }
    }
    verify_prescoring_parity(&cand_alt, &base_alt, Pairing::SameCheckpoint).unwrap();
    for e in cand_alt.settings["settings"].as_array_mut().unwrap() {
        if e["name"] == "max-context" {
            e["value"] = json!("32768");
        }
    }
    assert!(verify_prescoring_parity(&cand_alt, &base_alt, Pairing::SameCheckpoint)
        .unwrap_err().to_string().contains("strict headroom"));

    // IMPORTANT #2: --dataset-manifest-sha256 does NOT conflict with --rows / CUTEAFD_FIDELITY_ROWS in clap
    #[derive(clap::Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }
    let parsed = TestCli::try_parse_from([
        "fidelity", "run",
        "--url", "http://127.0.0.1:8000",
        "--tier", "full",
        "--profile", LONGCTX_PROFILE,
        "--arm", "bf16",
        "--out", "out.json",
        "--dataset-revision", &fx.commit,
        "--dataset-config", &fx.config,
        "--dataset-manifest-sha256", &fx.manifest_sha256,
        "--rows", "/tmp/ambient-rows",
    ]).expect("clap should not reject --dataset-manifest-sha256 alongside ambient --rows");
    assert!(matches!(parsed.args.action, Action::Run(_)));

    // IMPORTANT #1 + #2 + NIT #2 in run_with:
    // (a) ambient rows: Some(...) still resolves default REPOSITORY under longctx-v1,
    // (b) missing/unknown model_record["family"] fails BEFORE any probe fires (probe_calls == 0),
    // (c) missing model_record["max_context"] fails CLOSED before any probe fires!
    let make_args = |tag: &str| RunArgs {
        url: "http://127.0.0.1:8000".into(),
        tier: "full".into(),
        profile: LONGCTX_PROFILE.into(),
        arm: "bf16".into(),
        out: tmp.path().join(format!("{tag}.json")),
        reference: None,
        media_root: None,
        dataset: None,
        dataset_revision: Some(fx.commit.clone()),
        dataset_config: Some(fx.config.clone()),
        dataset_cache: Some(tmp.path().to_path_buf()),
        dataset_manifest_sha256: Some(fx.manifest_sha256.clone()),
        rows: Some(PathBuf::from("/tmp/ambient-rows-should-not-disable-default-repo")),
        dump_dir: Some(tmp.path().join(format!("dump-{tag}"))),
        score_path: "decode".into(),
        verify_rows: Vec::new(),
        api_key: None,
        api_key_file: None,
    };

    let mut probe_calls = 0usize;
    let record_bad_family = json!({
        "family": "unknown_family_xyz",
        "max_context": 36864,
        "settings": realistic_server_settings("bf16")["settings"],
    });
    let err_fam = fidelity_cli::run_with(
        &make_args("bad_fam"), "Qwen/Qwen3.5-9B", &record_bad_family,
        |_| { probe_calls += 1; unreachable!("probe must not fire before family validation") },
        |_, _, _| {},
    ).unwrap_err().to_string();
    assert_eq!(probe_calls, 0);
    assert!(err_fam.contains("unknown or unsupported family"), "got: {err_fam}");

    let record_missing_ctx = json!({
        "family": "qwen3_5",
        "settings": realistic_server_settings("bf16")["settings"],
    });
    let err_ctx = fidelity_cli::run_with(
        &make_args("no_ctx"), "Qwen/Qwen3.5-9B", &record_missing_ctx,
        |_| { probe_calls += 1; unreachable!("probe must not fire without max_context") },
        |_, _, _| {},
    ).unwrap_err().to_string();
    assert_eq!(probe_calls, 0);
    assert!(err_ctx.contains("report max_context"), "got: {err_ctx}");
}

#[test]
fn review_393_all_three_important_findings_fail_closed_and_run_discovers_real_v1_models() {
    use clap::Parser;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let tmp = tempfile::tempdir().unwrap();
    let fx = build_longctx_dataset_fixture(tmp.path(), 1025, false, |_| {}, |_| {}, |_| {});
    let (reference, _manifest_sha, _identity) =
        load_cached_with_pin(tmp.path(), REPOSITORY, &fx.commit, &fx.config, Some(&fx.manifest_sha256))
            .unwrap()
            .unwrap();
    let dec_a = build_run_from_reference(&reference, &fx, "fp8", "decode-shaped", "fp8", false);
    let dec_b = build_run_from_reference(&reference, &fx, "bf16", "decode-shaped", "bf16", false);

    // -------------------------------------------------------------------------
    // Finding #1: PrecheckPair fails CLOSED when --profile longctx-v1 is passed
    // with arms missing `dataset`, or when arm/dataset/CLI profiles disagree.
    // -------------------------------------------------------------------------
    let mut no_ds_cand = PreScoringArm::from_run(&dec_a);
    let mut no_ds_base = PreScoringArm::from_run(&dec_b);
    no_ds_cand.profile = None;
    no_ds_base.profile = None;
    no_ds_cand.dataset = None;
    no_ds_base.dataset = None;
    no_ds_cand.tier = "quick".into();
    no_ds_base.tier = "quick".into();
    no_ds_cand.family = Some("unknown_family_xyz".into());
    no_ds_base.family = Some("unknown_family_xyz".into());
    no_ds_cand.tripwire_expect = None;
    no_ds_base.tripwire_expect = None;
    for arm in [&mut no_ds_cand, &mut no_ds_base] {
        for e in arm.settings["settings"].as_array_mut().unwrap() {
            if e["name"] == "max-context-tokens" {
                e["value"] = json!("8192");
            }
        }
    }

    let cand_no_ds_path = tmp.path().join("cand_no_ds.json");
    let base_no_ds_path = tmp.path().join("base_no_ds.json");
    std::fs::write(&cand_no_ds_path, serde_json::to_vec(&no_ds_cand).unwrap()).unwrap();
    std::fs::write(&base_no_ds_path, serde_json::to_vec(&no_ds_base).unwrap()).unwrap();

    // Standalone CLI PrecheckPair with --profile longctx-v1 MUST refuse arms lacking dataset.
    let err_no_ds = fidelity_cli::execute(Args {
        action: Action::PrecheckPair {
            candidate: cand_no_ds_path.clone(),
            baseline: base_no_ds_path.clone(),
            profile: LONGCTX_PROFILE.into(),
            cross_checkpoint: false,
            code_ab: false,
            layout_ab: false,
        },
    })
    .unwrap_err()
    .to_string();
    assert!(err_no_ds.contains("requires dataset metadata"), "got: {err_no_ds}");

    // Even direct verify_prescoring_parity MUST fail closed when arm.profile == longctx-v1 lacks dataset.
    let mut explicit_prof_cand = no_ds_cand.clone();
    let mut explicit_prof_base = no_ds_base.clone();
    explicit_prof_cand.profile = Some(LONGCTX_PROFILE.into());
    explicit_prof_base.profile = Some(LONGCTX_PROFILE.into());
    let err_prof_no_ds = verify_prescoring_parity(
        &explicit_prof_cand,
        &explicit_prof_base,
        Pairing::SameCheckpoint,
    )
    .unwrap_err()
    .to_string();
    assert!(err_prof_no_ds.contains("requires dataset metadata"), "got: {err_prof_no_ds}");

    // Valid longctx-v1 arms MUST fail under default --profile standard and PASS under --profile longctx-v1.
    let valid_cand = PreScoringArm::from_run(&dec_a);
    let valid_base = PreScoringArm::from_run(&dec_b);
    let valid_cand_path = tmp.path().join("valid_cand.json");
    let valid_base_path = tmp.path().join("valid_base.json");
    std::fs::write(&valid_cand_path, serde_json::to_vec(&valid_cand).unwrap()).unwrap();
    std::fs::write(&valid_base_path, serde_json::to_vec(&valid_base).unwrap()).unwrap();

    let err_std = fidelity_cli::execute(Args {
        action: Action::PrecheckPair {
            candidate: valid_cand_path.clone(),
            baseline: valid_base_path.clone(),
            profile: "standard".into(),
            cross_checkpoint: false,
            code_ab: false,
            layout_ab: false,
        },
    })
    .unwrap_err()
    .to_string();
    assert!(err_std.contains("requires --profile longctx-v1"), "got: {err_std}");

    assert!(fidelity_cli::execute(Args {
        action: Action::PrecheckPair {
            candidate: valid_cand_path,
            baseline: valid_base_path,
            profile: LONGCTX_PROFILE.into(),
            cross_checkpoint: false,
            code_ab: false,
            layout_ab: false,
        },
    })
    .unwrap());

    // Arm profile disagreeing with dataset.profile MUST fail closed.
    let mut mismatched_prof = valid_cand.clone();
    mismatched_prof.profile = Some("standard".into());
    let err_mismatch = verify_prescoring_parity_for_profile(
        &mismatched_prof,
        &valid_base,
        Pairing::SameCheckpoint,
        Some(LONGCTX_PROFILE),
    )
    .unwrap_err()
    .to_string();
    assert!(err_mismatch.contains("disagrees with dataset.profile"), "got: {err_mismatch}");

    // -------------------------------------------------------------------------
    // Finding #2: `--profile longctx-v1 --dataset <repo>` parses cleanly even when
    // `--rows` / `CUTEAFD_FIDELITY_ROWS` is present, while Standard still rejects it.
    // -------------------------------------------------------------------------
    #[derive(clap::Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }
    let parsed_explicit = TestCli::try_parse_from([
        "fidelity",
        "run",
        "--url",
        "http://127.0.0.1:8000",
        "--tier",
        "full",
        "--profile",
        LONGCTX_PROFILE,
        "--arm",
        "bf16",
        "--out",
        "out.json",
        "--dataset",
        "custom/longctx-repo",
        "--dataset-revision",
        &fx.commit,
        "--dataset-config",
        &fx.config,
        "--dataset-manifest-sha256",
        &fx.manifest_sha256,
        "--rows",
        "/tmp/ambient-rows",
    ])
    .expect("clap must allow --profile longctx-v1 --dataset <repo> alongside ambient --rows");
    match parsed_explicit.args.action {
        Action::Run(run_args) => {
            assert_eq!(run_args.dataset.as_deref(), Some("custom/longctx-repo"));
            assert_eq!(run_args.rows.as_deref(), Some(Path::new("/tmp/ambient-rows")));
        }
        other => panic!("expected Action::Run, got {other:?}"),
    }

    // Standard --dataset + --rows fails closed immediately in run() before touching network.
    let std_conflict = RunArgs {
        url: "http://127.0.0.1:1".into(),
        tier: "full".into(),
        profile: "standard".into(),
        arm: "bf16".into(),
        out: tmp.path().join("std_conflict.json"),
        reference: None,
        media_root: None,
        dataset: Some(REPOSITORY.into()),
        dataset_revision: None,
        dataset_config: None,
        dataset_cache: Some(tmp.path().to_path_buf()),
        dataset_manifest_sha256: None,
        rows: Some(PathBuf::from("/tmp/local-rows")),
        dump_dir: Some(tmp.path().join("dump-std-conflict")),
        score_path: "decode".into(),
        verify_rows: Vec::new(),
        api_key: None,
        api_key_file: None,
    };
    let err_std_rows = fidelity_cli::run(&std_conflict).unwrap_err().to_string();
    assert!(err_std_rows.contains("--dataset conflicts with --rows"), "got: {err_std_rows}");

    // -------------------------------------------------------------------------
    // Finding #3: Real `fidelity_cli::run()` HTTP discovery matching exact
    // `cuteafd-api/src/openai.rs::model_record` (`max_context_tokens`, NO `max_context`,
    // NO `family`) + `/v1/bench/status` (`family`, `checkpoint`, `settings`, `prefill_scoring`),
    // paired with `--dataset custom/longctx-repo` AND ambient `--rows` (Findings #2 + #3).
    // -------------------------------------------------------------------------
    // Copy the sealed dataset into the cache slot for `custom/longctx-repo`.
    let custom_repo = "custom/longctx-repo";
    let custom_dir = tmp.path().join(custom_repo.replace('/', "--")).join(&fx.commit).join(&fx.config);
    std::fs::create_dir_all(&custom_dir).unwrap();
    for entry in std::fs::read_dir(&fx.dir).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), custom_dir.join(entry.file_name())).unwrap();
    }

    let spawn_mock_server = |max_context_tokens: Option<u64>, status_family: Option<&str>, expect_probe: bool| {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let probe_hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&probe_hits);
        let family_owned = status_family.map(str::to_owned);
        let expected_requests = if expect_probe { 3 } else { 2 };
        let handle = std::thread::spawn(move || {
            for _ in 0..expected_requests {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let mut content_len = 0usize;
                loop {
                    let mut hdr = String::new();
                    reader.read_line(&mut hdr).unwrap();
                    if hdr == "\r\n" || hdr.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = hdr.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if content_len > 0 {
                    let mut sink = vec![0u8; content_len];
                    reader.read_exact(&mut sink).unwrap();
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("");
                let (status_line, body) = match path {
                    "/v1/models" => {
                        // Exact shape of `cuteafd-api/src/openai.rs::model_record`:
                        // `max_context_tokens`, NO `max_context`, NO `family`.
                        let mut rec = json!({
                            "id": "Qwen/Qwen3.5-9B",
                            "object": "model",
                            "owned_by": "Qwen",
                            "supports_thinking_off": true,
                            "capabilities": {},
                            "max_output_tokens": 8192,
                        });
                        if let Some(ctx) = max_context_tokens {
                            rec["max_context_tokens"] = json!(ctx);
                        }
                        ("HTTP/1.1 200 OK", json!({"object": "list", "data": [rec]}).to_string())
                    }
                    "/v1/bench/status" => {
                        let mut st = json!({
                            "checkpoint": "Qwen/Qwen3.5-9B",
                            "prefill_scoring": "streamed",
                            "snapshot": null,
                            "settings": realistic_server_settings("bf16")["settings"],
                        });
                        if let Some(fam) = family_owned.as_deref() {
                            st["family"] = json!(fam);
                        }
                        ("HTTP/1.1 200 OK", st.to_string())
                    }
                    "/v1/bench/probe" => {
                        hits_bg.fetch_add(1, Ordering::SeqCst);
                        ("HTTP/1.1 418 I'm a teapot", "probe-reached-after-real-discovery".to_owned())
                    }
                    other => panic!("unexpected path: {other}"),
                };
                write!(
                    stream,
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        (url, probe_hits, handle)
    };

    let make_http_args = |url: String, tag: &str| RunArgs {
        url,
        tier: "full".into(),
        profile: LONGCTX_PROFILE.into(),
        arm: "bf16".into(),
        out: tmp.path().join(format!("http-{tag}.json")),
        reference: None,
        media_root: None,
        dataset: Some(custom_repo.into()),
        dataset_revision: Some(fx.commit.clone()),
        dataset_config: Some(fx.config.clone()),
        dataset_cache: Some(tmp.path().to_path_buf()),
        dataset_manifest_sha256: Some(fx.manifest_sha256.clone()),
        rows: Some(PathBuf::from("/tmp/ambient-rows")),
        dump_dir: Some(tmp.path().join(format!("dump-http-{tag}"))),
        score_path: "decode".into(),
        verify_rows: Vec::new(),
        api_key: None,
        api_key_file: None,
    };

    // (a) Real `/v1/models` (`max_context_tokens: 36864`) + `/v1/bench/status` (`family: "qwen3_5"`)
    // passes discovery, loads the explicit `--dataset` repo despite ambient `--rows`, and reaches `/v1/bench/probe`!
    let (url_ok, hits_ok, srv_ok) = spawn_mock_server(Some(36864), Some("qwen3_5"), true);
    let err_ok = fidelity_cli::run(&make_http_args(url_ok, "ok")).unwrap_err().to_string();
    srv_ok.join().unwrap();
    assert_eq!(hits_ok.load(Ordering::SeqCst), 1, "expected discovery to pass and reach /v1/bench/probe; err={err_ok}");
    assert!(err_ok.contains("probe-reached-after-real-discovery"), "got: {err_ok}");

    // (b) Real `/v1/models` with `max_context_tokens: 32768` (no strict > 32K headroom) fails BEFORE probe!
    let (url_tight, hits_tight, srv_tight) = spawn_mock_server(Some(32768), Some("qwen3_5"), false);
    let err_tight = fidelity_cli::run(&make_http_args(url_tight, "tight")).unwrap_err().to_string();
    srv_tight.join().unwrap();
    assert_eq!(hits_tight.load(Ordering::SeqCst), 0);
    assert!(err_tight.contains("strict max_context headroom"), "got: {err_tight}");

    // (c) Real `/v1/bench/status` missing `family` fails CLOSED BEFORE probe!
    let (url_nofam, hits_nofam, srv_nofam) = spawn_mock_server(Some(36864), None, false);
    let err_nofam = fidelity_cli::run(&make_http_args(url_nofam, "nofam")).unwrap_err().to_string();
    srv_nofam.join().unwrap();
    assert_eq!(hits_nofam.load(Ordering::SeqCst), 0);
    assert!(err_nofam.contains("missing family"), "got: {err_nofam}");

    // (d) Real `/v1/models` missing `max_context_tokens` fails CLOSED BEFORE probe!
    let (url_noctx, hits_noctx, srv_noctx) = spawn_mock_server(None, Some("qwen3_5"), false);
    let err_noctx = fidelity_cli::run(&make_http_args(url_noctx, "noctx")).unwrap_err().to_string();
    srv_noctx.join().unwrap();
    assert_eq!(hits_noctx.load(Ordering::SeqCst), 0);
    assert!(err_noctx.contains("report max_context"), "got: {err_noctx}");
}
