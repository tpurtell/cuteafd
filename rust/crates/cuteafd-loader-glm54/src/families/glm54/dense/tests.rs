use super::*;
use crate::families::glm54::testing;
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use serde_json::json;

const INT8: DensePrecision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
const EXACT: DensePrecision = DensePrecision { prefill: Policy::Exact, decode: Policy::Exact };

fn shape(gpus: usize) -> StepShape {
    StepShape { gpus, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 }
}

struct Package {
    _dir: tempfile::TempDir,
    view: CheckpointView,
    catalog: Catalog,
}

fn package(keep: impl Fn(&str) -> bool) -> Package {
    let dir = tempfile::tempdir().unwrap();
    testing::write_with(dir.path(), keep, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir }
}

impl Package {
    fn resolve(&self, gpus: usize, precision: DensePrecision, programs: &Value) -> Result<DenseCore> {
        cuteafd_ffi::program_index::without_search(||
            DenseCore::resolve(&self.catalog, &self.view, programs, &shape(gpus), precision))
    }
}

/// Bytes of the regions whose names `select` picks.
fn sum(arena: &WeightArenaLayout, select: impl Fn(&str) -> bool) -> usize {
    arena.views().iter().filter(|(name, _)| select(name)).map(|(_, view)| view.bytes()).sum()
}

#[test]
fn tp2_slots_only_widen_for_encoded_o() {
    let programs = testing::dense_programs();
    for (mixed, bytes) in [(false, 2), (true, 4)] {
        let package = package(|name| name.ends_with(".self_attn.o_proj.weight")
            && !(mixed && name.ends_with(".layers.2.self_attn.o_proj.weight")));
        let two = package.resolve(2, INT8, &programs).unwrap();
        assert!(two.cards.iter().all(|card| card.partial_bytes() == bytes));
    }
}

#[test]
fn every_dense_weight_is_charged_once_per_card() {
    let package = package(|_| false);
    let programs = testing::dense_programs();
    let one = package.resolve(1, INT8, &programs).unwrap();
    let two = package.resolve(2, INT8, &programs).unwrap();
    assert_eq!((one.cards.len(), two.cards.len()), (1, 2));
    let [whole, lead, other] = [&one.cards[0], &two.cards[0], &two.cards[1]].map(|card| &card.arena);

    // By hand, in bytes: 78 layers, 21 with an indexer, and 2 gates of 6144 weights and a bias.
    for arena in [whole, lead, other] {
        assert_eq!(sum(arena, |name| name.contains("indexer.wq_b")), 21 * 4096 * 2048 * 2);
        assert_eq!(sum(arena, |name| name.ends_with("indexer.kw")), 21 * 160 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.contains("indexer.wk") || name.contains("weights_proj")), 0);
        assert_eq!(sum(arena, |name| name.contains("kv_a_proj")), 78 * 576 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.contains("loop_region_gate")), 2 * (6144 + 1) * 2);
        assert_eq!(sum(arena, |name| name == "cos_sin"), (1 << 20) * 256);
    }
    for (arena, heads) in [(whole, 64), (lead, 32), (other, 32)] {
        assert_eq!(sum(arena, |name| name.ends_with(".w_uk")), 78 * heads * 192 * 512 * 2);
        assert_eq!(sum(arena, |name| name.ends_with(".w_uv")), 78 * heads * 256 * 512 * 2);
    }
    // The embedding, the last norm and the head are on card 0 alone.
    for (arena, there) in [(whole, true), (lead, true), (other, false)] {
        assert_eq!(sum(arena, |name| name == catalog::EMBEDDING), usize::from(there) * 154_880 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.starts_with("lm_head")) > 0, there);
    }
    // No expert, no vision tensor and nothing of the built-in drafter.
    for arena in [whole, lead, other] {
        assert_eq!(sum(arena, |name| name.contains(".experts.") || name.starts_with(catalog::VISION)
            || name.contains("layers.78.")), 0);
    }
}

#[test]
fn stacked_int8_decode_and_its_scratch_are_part_of_the_plan() {
    let package = package(|_| false);
    let programs = testing::dense_programs();
    let int8 = package.resolve(1, INT8, &programs).unwrap();
    // `gate` and `up` of the dense layers: 64 rows of 2 * 12288 BF16 values.
    assert_eq!(int8.cards[0].joined_bytes, 64 * 2 * 12_288 * 2);
    assert_eq!(int8.cards[0].stacks.len(), 78);
    assert!(int8.programs.iter().any(|name| name.contains("gate_up")));
    // A build without a stack is incomplete: it is refused, not run one matrix after the other.
    let mut partial = programs.clone();
    partial["families"]["dense_trellis_k6"]["a8_decode_stacks"].as_array_mut().unwrap().retain(|stack|
        stack["output_widths"] != json!([12_288, 12_288]));
    let error = package.resolve(1, INT8, &partial).unwrap_err().to_string();
    assert!(error.contains("mlp.gate_proj and up_proj") && error.contains("in one launch"), "{error}");
    let exact = package.resolve(1, EXACT, &partial).unwrap();
    assert!(exact.cards[0].joined_bytes == 0 && exact.cards[0].stacks.is_empty());
    assert!(!exact.programs.iter().any(|name| name.contains("_a8")));
    for core in [&int8, &exact] {
        assert!(core.cards[0].scratch.is_some() && core.cards[0].head_scratch.is_some());
    }
    let two = package.resolve(2, INT8, &programs).unwrap();
    assert!(two.cards[1].head_scratch.is_none());
}

#[test]
fn unencoded_matrices_need_their_bf16_programs() {
    let package = package(|name| name.contains("q_a_proj") || name == catalog::HEAD);
    let programs = testing::dense_programs();
    let core = package.resolve(1, INT8, &programs).unwrap();
    assert!(core.cards[0].head_scratch.is_none());
    for name in ["draft_bf16_k6144_n576", "draft_bf16_k6144_n160", "draft_bf16_k2048_n4096", "draft_bf16_k6144_n2048"] {
        assert!(core.programs.contains(name), "{name}");
        let mut lacking = programs.clone();
        lacking["programs"].as_array_mut().unwrap().retain(|program| program["name"] != name);
        let error = package.resolve(1, INT8, &lacking).unwrap_err().to_string();
        assert!(error.contains("BF16 K") && error.contains("missing"), "{error}");
    }
}

#[test]
fn a_missing_int8_program_is_refused_by_tensor() {
    let package = package(|_| false);
    let mut programs = testing::dense_programs();
    for policy in programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        if policy["input_features"] == 2048 && policy["output_features"] == 16_384 { policy["a8_program"] = json!(null); }
    }
    let error = package.resolve(1, INT8, &programs).unwrap_err().to_string();
    assert!(error.contains("q_b_proj") && error.contains("no INT8 prefill program") && error.contains("77 more"), "{error}");
    // `exact` alone would also ask for 16-bit experts, which GLM-5.4 refuses.
    assert!(error.contains("EXL3_PREFILL=core:exact"), "{error}");
    package.resolve(1, EXACT, &programs).unwrap();
}

#[test]
fn stock_2bpw_sub2_dense_codes_resolve_stack_and_hint_when_missing() {
    // Exercises the sub-2-bit rot_out=128 dense-core width assignments from the stock `fitq v2.0.1`
    // GLM-5.4 2.00 bpw width_map (#1411, #37900): L1/3/5 q_b_proj and L2 o_proj in fq1p5,
    // L0/L2 q_b_proj promoted to BF16 exact, dense gate/up in fq1p5 (stacked), plus fq0p5..fq1p75.
    // Note: stock `--head fq6 --vision fq6` (`rot_out=1`, awaiting `#1405` engine wiring) and TP2
    // BF16 `shared_experts.down_proj` under `--protect auto` are separate gaps outside this fixture.
    let dir = tempfile::tempdir().unwrap();
    let keep = |name: &str| {
        name.ends_with("layers.0.self_attn.q_b_proj.weight")
            || name.ends_with("layers.2.self_attn.q_b_proj.weight")
            || name.ends_with("self_attn.q_a_proj.weight")
    };
    let select = |name: &str| match name {
        n if n.ends_with("layers.1.self_attn.q_b_proj.weight")
            || n.ends_with("layers.3.self_attn.q_b_proj.weight")
            || n.ends_with("layers.5.self_attn.q_b_proj.weight")
            || n.ends_with("layers.2.self_attn.o_proj.weight")
            || n.ends_with("layers.0.mlp.gate_proj.weight")
            || n.ends_with("layers.0.mlp.up_proj.weight") => "fq1p5",
        n if n.ends_with("layers.4.self_attn.q_b_proj.weight") => "fq0p5",
        n if n.ends_with("layers.6.self_attn.q_b_proj.weight") => "fq0p75",
        n if n.ends_with("layers.7.self_attn.q_b_proj.weight") => "fq1",
        n if n.ends_with("layers.8.self_attn.q_b_proj.weight") => "fq1p25",
        n if n.ends_with("layers.9.self_attn.q_b_proj.weight") => "fq1p75",
        n if n.ends_with("layers.1.mlp.gate_proj.weight") => "fq2",
        n if n.ends_with("layers.1.mlp.up_proj.weight") => "fq2p5",
        _ => "fq6",
    };
    testing::write_coded(dir.path(), keep, select);
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let pkg = Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir };

    // Default fq6/plain8 PROGRAMS.json refuses and hints every missing extra code cleanly.
    let default_programs = testing::dense_programs();
    let err = pkg.resolve(1, INT8, &default_programs).unwrap_err().to_string();
    assert!(
        err.contains("CUTEAFD_FITQ_DENSE_CODES=\"fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75;fq2;fq2p5\""),
        "{err}"
    );

    // With all extra dense codes installed, both 1-GPU and 2-GPU INT8 and EXACT resolve cleanly.
    let extra = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5"];
    let programs = testing::dense_programs_with(&extra);
    for gpus in [1, 2] {
        let int8 = pkg.resolve(gpus, INT8, &programs).unwrap();
        // Layer 0 gate/up share fq1p5 -> stacked; layer 1 gate/up differ (fq2 vs fq2p5) -> unstacked.
        let l0_gate = "model.language_model.layers.0.mlp.gate_proj";
        let l1_gate = "model.language_model.layers.1.mlp.gate_proj";
        assert_eq!(int8.cards[0].stacks[l0_gate].codebook(), "fitq_fq1p5");
        assert!(!int8.cards[0].stacks.contains_key(l1_gate));
        assert_eq!(int8.cards[0].stacks.len(), 77);
        for book in ["fitq_fq0p5", "fitq_fq0p75", "fitq_fq1", "fitq_fq1p25", "fitq_fq1p5", "fitq_fq1p75"] {
            assert!(int8.programs.iter().any(|p| p.contains(book) && p.ends_with("_a8")), "missing A8 prefill for {book}");
            assert!(int8.programs.iter().any(|p| p.contains(book) && p.ends_with("_a8_decode_live")), "missing live A8 decode for {book}");
        }
        assert!(int8.programs.iter().any(|p| p.contains("gate_up") && p.contains("fitq_fq1p5") && p.ends_with("_a8_decode_live")));
        // Exact packed tile + scale payload bytes for fq1p5 L1 q_b_proj ([16384/gpus, 2048], 48 B/tile).
        let qb = int8.cards[0].staging.iter().find(|s| s.stem == "model.language_model.layers.1.self_attn.q_b_proj").unwrap();
        let n = 16_384 / gpus;
        assert_eq!(qb.payload_bytes, n * 2048 / 256 * 48 + 4 * n);
        let exact = pkg.resolve(gpus, EXACT, &programs).unwrap();
        assert!(exact.cards[0].stacks.is_empty());
        assert!(!exact.programs.iter().any(|p| p.contains("_a8")));
    }
}

#[test]
fn stock_fitq2_325bpw_and_200bpw_resolve_on_tp1_and_tp2_including_standalone_build() {
    let full = crate::families::glm54::GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let protect_auto = |name: &str, recon_guard_2bpw: bool| -> bool {
        if name.contains(".layers.78.") { return false; }
        name.ends_with(".self_attn.q_a_proj.weight")
            || (name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") && !name.contains(".layers.0."))
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
            || (recon_guard_2bpw && (name.ends_with(".layers.0.self_attn.q_b_proj.weight")
                || name.ends_with(".layers.2.self_attn.q_b_proj.weight")))
    };
    let core_200 = |name: &str| match name {
        n if n.ends_with("layers.1.self_attn.q_b_proj.weight")
            || n.ends_with("layers.2.self_attn.o_proj.weight")
            || n.ends_with("layers.0.mlp.gate_proj.weight")
            || n.ends_with("layers.0.mlp.up_proj.weight") => "fq1p5",
        n if n.ends_with("layers.4.self_attn.q_b_proj.weight") => "fq0p75",
        _ => "fq6",
    };
    let extra = ["fq0p75", "fq1p5", "fq4"];
    let union_programs = testing::dense_programs_with(&extra);
    // Standalone `glm54` build: has base `draft_bf16_k1024_n6144` & `draft_bf16_k8192_n6144`,
    // lacks their `_live` twins (those come from `live_programs/glm.py` in union builds).
    let mut standalone_programs = union_programs.clone();
    standalone_programs["programs"].as_array_mut().unwrap().retain(|p| {
        !matches!(p["name"].as_str(), Some("draft_bf16_k1024_n6144_live" | "draft_bf16_k8192_n6144_live"))
    });

    for (label, is_2bpw, core_fn) in [
        ("3.25bpw", false, (|n: &str| if n.ends_with("o_proj.weight") { "fq4" } else { "fq6" }) as fn(&str) -> &'static str),
        ("2.00bpw", true, core_200 as fn(&str) -> &'static str),
    ] {
        let dir = tempfile::tempdir().unwrap();
        // Keep L0 kv_a decoded (rot_out=64) to exercise decoded trunk kv_a alongside --head fq6 and --protect auto!
        testing::write_stock_fitq2(&full, dir.path(), |n| protect_auto(n, is_2bpw), core_fn, testing::expert_code, false, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let pkg = Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir };
        let head_host = Bf16Rows::host_bytes(&pkg.view.fitq2().unwrap().records[catalog::HEAD].kind, [154_880, 6144]).unwrap();
        let kva_host = Bf16Rows::host_bytes(
            &pkg.view.fitq2().unwrap().records["model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight"].kind,
            [576, 6144],
        ).unwrap();

        for gpus in [1, 2] {
            for (build, programs) in [("union", &union_programs), ("standalone", &standalone_programs)] {
                let core = pkg.resolve(gpus, INT8, programs).unwrap();
                assert_eq!(core.cards.len(), gpus, "{label} TP{gpus} {build}");
                assert!(core.cards[0].head_scratch.is_none(), "{label} TP{gpus} {build}: fq6 rot_out=1 head decodes to BF16");
                assert_eq!(
                    core.cards[0].arena.view(catalog::HEAD).unwrap().bytes(),
                    154_880 * 6144 * 2,
                    "{label} TP{gpus} {build}"
                );
                assert_eq!(core.cards[0].decoded_host_bytes, head_host.max(kva_host), "{label} TP{gpus} {build}");
                if gpus == 2 {
                    assert!(core.cards[1].arena.view(catalog::HEAD).is_none());
                    assert_eq!(core.cards[1].decoded_host_bytes, kva_host, "{label} TP2 card 1 decodes L0 kv_a only");
                    assert!(core.programs.contains("draft_bf16_k1024_n6144"), "{label} TP2 {build}");
                    assert_eq!(core.programs.contains("draft_bf16_k1024_n6144_live"), build == "union", "{label} TP2 {build}");
                    assert!(core.programs.contains("draft_bf16_k6144_n1024") && core.programs.contains("draft_bf16_k6144_n1024_live"));
                    for card in &core.cards {
                        assert_eq!(
                            card.arena.view("model.language_model.layers.3.mlp.shared_experts.down_proj.weight").unwrap().bytes(),
                            6144 * 1024 * 2
                        );
                        assert_eq!(
                            card.arena.view("model.language_model.layers.3.mlp.shared_experts.gate_proj.weight").unwrap().bytes(),
                            1024 * 6144 * 2
                        );
                    }
                } else {
                    assert!(core.programs.contains("draft_bf16_k2048_n6144") && core.programs.contains("draft_bf16_k2048_n6144_live"));
                }
            }
        }

        // Negative controls on TP2: missing base `draft_bf16_k1024_n6144` or missing required `draft_bf16_k6144_n1024_live` fail closed.
        let mut no_base = standalone_programs.clone();
        no_base["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "draft_bf16_k1024_n6144");
        let err = pkg.resolve(2, INT8, &no_base).unwrap_err().to_string();
        assert!(err.contains("shared_experts.down_proj") && err.contains("BF16 K1024 N6144"), "{err}");

        let mut no_gate_live = standalone_programs.clone();
        no_gate_live["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "draft_bf16_k6144_n1024_live");
        let err = pkg.resolve(2, INT8, &no_gate_live).unwrap_err().to_string();
        assert!(err.contains("shared_experts.gate_proj") && err.contains("draft_bf16_k6144_n1024_live"), "{err}");
    }
}

fn append_plain8_rot64_programs(programs: &mut serde_json::Value, k: usize, n: usize) {
    use cuteafd_ffi::fitq2_plain8::{
        program_name, scratch_bytes, Fitq2Plain8Phase, Fitq2Plain8Rot64Spec,
        PLAIN8_ROT64_DECODE_MAX_ROWS_A16,
    };
    let arr = programs["programs"].as_array_mut().unwrap();
    let specs = [
        (Fitq2Plain8Phase::Decode, "a16", PLAIN8_ROT64_DECODE_MAX_ROWS_A16, false),
        (Fitq2Plain8Phase::Decode, "a16", PLAIN8_ROT64_DECODE_MAX_ROWS_A16, true),
        (Fitq2Plain8Phase::Prefill, "a8", 4096usize, false),
        (Fitq2Plain8Phase::Prefill, "a16", 4096usize, false),
    ];
    for (phase, precision, max_rows, live_rows) in specs {
        let spec = Fitq2Plain8Rot64Spec {
            k,
            n,
            phase,
            min_rows: max_rows,
            precision,
            output_dtype: "bf16",
            prerotated: false,
            live_rows,
        };
        let mut ptrs = vec!["x", "payload", "suh", "svh", "scratch", "output"];
        if live_rows {
            ptrs.push("live_rows_ptr");
        }
        let scratch = scratch_bytes(max_rows, k, n, phase, precision, false).unwrap();
        let mut geom = serde_json::json!({
            "abi_version": 1,
            "kind": "plain8",
            "rot_in": 128,
            "rot_out": 64,
            "phase": phase.as_str(),
            "precision": precision,
            "input_features": k,
            "output_features": n,
            "max_rows": max_rows,
            "output_dtype": "bf16",
            "prerotated": false,
            "exact_row_cap": max_rows,
        });
        if live_rows {
            geom["live_rows"] = serde_json::json!(true);
        }
        arr.push(serde_json::json!({
            "name": program_name(spec),
            "capacity_rows": max_rows,
            "geometry": geom,
            "pointers": ptrs.into_iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
            "scalars": [serde_json::json!({"type": "int32"}), serde_json::json!({"type": "int32"})],
            "scratch_bytes_at_capacity": {"scratch": scratch},
        }));
    }
}

#[test]
fn native_non128_glm54_reconciles_admission_saves_vram_and_fails_closed() {
    use cuteafd_loader_io::formats::fitq2::{plain8_rot64_payload_bytes, Kind};
    use cuteafd_loader_placement::media::still_tower::StillTowerInventory;

    let full = crate::families::glm54::GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    testing::write_stock_fitq2(
        &full,
        dir.path(),
        |_| false,
        |n| if n.ends_with(".self_attn.kv_a_proj_with_mqa.weight") { "plain8" } else { "fq6" },
        testing::expert_code,
        false,
        |_| {},
    );

    // 1. Default view (`native_non128 = false`) keeps legacy Bf16Rows behavior unchanged.
    let legacy_view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let legacy_cat = Catalog::open(&legacy_view).unwrap();
    assert!(!legacy_cat.has_native_non128());

    // 2. Native `#1405` view (`native_non128 = true`) routes all 78 trunk kv_a -> Plain8Rot64
    //    and all 124 vision GEMMs -> NativeVisionFq6 with zero BF16 retention.
    let native_view = CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true).unwrap();
    let native_cat = Catalog::open(&native_view).unwrap();
    assert!(native_cat.has_native_non128());
    let kva0 = "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight";
    assert!(matches!(
        native_view.fitq2().unwrap().records[kva0].kind,
        Kind::Plain8Rot64 { .. }
    ));
    assert!(matches!(
        native_view.fitq2().unwrap().records["model.visual.blocks.0.attn.qkv.weight"].kind,
        Kind::NativeVisionFq6 { rot_in: 128, .. }
    ));

    let base_programs = testing::dense_programs_with(&[]);
    let mut native_programs = base_programs.clone();
    append_plain8_rot64_programs(&mut native_programs, 6144, 576);

    // 3. Fail-closed when `fitq2_plain8_rot64_*` is absent from PROGRAMS.json.
    let err = DenseCore::resolve(&native_cat, &native_view, &base_programs, &shape(1), INT8)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("fitq2_plain8_rot64_decode_k6144_n576_a16"),
        "missing plain8_rot64 program must fail closed with canonical name: {err}"
    );

    // 4. Exact packed arena savings & admission reconciliation (`other_bytes == 0`) on TP1 and TP2.
    for gpus in [1, 2] {
        let legacy = DenseCore::resolve(&legacy_cat, &legacy_view, &base_programs, &shape(gpus), INT8).unwrap();
        let native = DenseCore::resolve(&native_cat, &native_view, &native_programs, &shape(gpus), INT8).unwrap();
        assert_eq!(native.cards[0].plain8_rot64.len(), 78);
        assert!(native.cards[0].plain8_rot64_scratch > 0);
        // Zero dense BF16 kv_a view retained; packed .trellis/.suh/.svh present instead.
        assert!(native.cards[0].arena.view(kva0).is_none());
        let stem = kva0.strip_suffix(".weight").unwrap();
        assert_eq!(
            native.cards[0].arena.view(&format!("{stem}.trellis")).unwrap().bytes(),
            plain8_rot64_payload_bytes(6144, 576).unwrap()
        );
        assert_eq!(native.cards[0].arena.view(&format!("{stem}.suh")).unwrap().bytes(), 6144 * 2);
        assert_eq!(native.cards[0].arena.view(&format!("{stem}.svh")).unwrap().bytes(), 576 * 2);
        let kva_saved_mib =
            (legacy.cards[0].arena.bytes() - native.cards[0].arena.bytes()) as f64 / (1024.0 * 1024.0);
        assert!(
            (kva_saved_mib - 262.0).abs() < 3.0,
            "GLM-5.4 TP{gpus} kv_a packed arena savings should be ~262 MiB, got {kva_saved_mib:.2} MiB"
        );
        // Resident accounting reconciles every arena byte with zero unaccounted bytes.
        let accounting = cuteafd_loader_placement::placement::fitq2_admission::card_accounting_with_plain8_rot64(
            &native.cards[0].arena,
            &native.cards[0].staging,
            &native.cards[0].plain8_rot64,
            &[],
            "undersized GLM-5.4 dense arena",
        )
        .unwrap();
        assert_eq!(accounting.total_resident_bytes, native.cards[0].arena.bytes() as u64);
        assert!(accounting.dense_matrix_bytes.tiles > 0);
    }

    // 5. Vision arena savings (~748 MiB) + zero decoded host buffer when all 124 GEMMs are native fq6.
    let legacy_ckpt = cuteafd_loader_placement::plan::Checkpoint::open_view(&legacy_view).unwrap();
    let native_ckpt = cuteafd_loader_placement::plan::Checkpoint::open_view(&native_view).unwrap();
    let legacy_vis = StillTowerInventory::from_checkpoint(&legacy_ckpt, 8000).unwrap();
    let native_vis = StillTowerInventory::from_checkpoint(&native_ckpt, 8000).unwrap();
    assert_eq!(native_vis.decoded_host_bytes, 0);
    assert!(native_vis.scratch > legacy_vis.scratch);
    let vis_saved_mib =
        (legacy_vis.arena.bytes() - native_vis.arena.bytes()) as f64 / (1024.0 * 1024.0);
    assert!(
        (vis_saved_mib - 748.0).abs() < 5.0,
        "GLM-5.4 vision fq6 arena savings should be ~748 MiB, got {vis_saved_mib:.2} MiB"
    );

    // 6. Rotation mismatch on GLM-5.4 native fq6 vision GEMM: QKV with rot_in=16 fails closed.
    let mut bad_manifest = native_view.fitq2().unwrap().clone();
    let qkv_name = "model.visual.blocks.0.attn.qkv.weight";
    let sign_in = match &bad_manifest.records[qkv_name].kind {
        Kind::NativeVisionFq6 { sign_in, .. } => sign_in.clone(),
        other => panic!("expected NativeVisionFq6 for {qkv_name}, got {other:?}"),
    };
    bad_manifest.records.get_mut(qkv_name).unwrap().kind = Kind::NativeVisionFq6 {
        marker: cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_MARKER,
        rot_in: 16,
        sign_in,
    };
    let cat_err = crate::families::glm54::catalog::Catalog::from_manifest(full, &bad_manifest)
        .unwrap_err()
        .to_string();
    assert!(
        cat_err.contains(qkv_name) && cat_err.contains("rot_in=128") && cat_err.contains("rot_in=16"),
        "GLM-5.4 Catalog must reject QKV rot_in=16 mismatch, got: {cat_err}"
    );
}

#[test]
fn encoded_loop_indexer_requires_fq4_dense_and_standalone_weights_proj_bf16() {
    let full = crate::families::glm54::GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let loop_idx = |name: &str| {
        [26usize, 30, 34, 38, 42, 46, 50].iter().any(|l| {
            name == format!("model.language_model.layers.{l}.self_attn.indexer.wk.weight")
                || name == format!("model.language_model.layers.{l}.self_attn.indexer.wq_b.weight")
        })
    };
    let keep = |name: &str| {
        if name.contains(".layers.78.") { return false; }
        name.ends_with(".self_attn.q_a_proj.weight")
            || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
            || ((name.ends_with(".self_attn.indexer.wk.weight") || name.ends_with(".self_attn.indexer.wq_b.weight"))
                && !loop_idx(name))
    };
    testing::write_stock_fitq2_with(
        &full,
        dir.path(),
        keep,
        |n| if loop_idx(n) { "fq4" } else { "fq6" },
        testing::expert_code,
        false,
        true,
        |_| {},
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let pkg = Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir };
    let programs = testing::dense_programs_with(&["fq4"]);

    for gpus in [1, 2] {
        let core = pkg.resolve(gpus, INT8, &programs).unwrap();
        assert!(core.programs.contains("draft_bf16_k6144_n32"));
        assert!(core.programs.contains("draft_bf16_k6144_n32_live"));
        assert!(core.programs.contains("draft_bf16_k6144_n160"));
        assert!(core.programs.iter().any(|p| p.contains("k6144_n128") && p.contains("fitq_t4")));
        assert!(core.programs.iter().any(|p| p.contains("k2048_n4096") && p.contains("fitq_t4")));
        for card in &core.cards {
            // Non-looped layer 0 keeps joined `kw` ([160, 6144] BF16); looped layer 26 uses standalone `weights_proj` ([32, 6144]).
            assert_eq!(card.arena.view("model.language_model.layers.0.self_attn.indexer.kw").unwrap().bytes(), 160 * 6144 * 2);
            assert!(card.arena.view("model.language_model.layers.0.self_attn.indexer.weights_proj.weight").is_none());
            assert!(card.arena.view("model.language_model.layers.26.self_attn.indexer.kw").is_none());
            assert_eq!(card.arena.view("model.language_model.layers.26.self_attn.indexer.weights_proj.weight").unwrap().bytes(), 32 * 6144 * 2);
        }
    }

    // Fail closed if standalone `draft_bf16_k6144_n32` is missing.
    let mut no_weights = programs.clone();
    no_weights["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "draft_bf16_k6144_n32");
    let err = pkg.resolve(1, INT8, &no_weights).unwrap_err().to_string();
    assert!(err.contains("indexer.weights_proj.weight") && err.contains("BF16 K6144 N32"), "{err}");

    // Fail closed if `fitq_t4` `(6144, 128, 1)` is missing.
    let mut no_wk = programs.clone();
    no_wk["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap()
        .retain(|p| !(p["input_features"] == 6144 && p["output_features"] == 128 && p["codebook"] == "fitq_t4"));
    let err = pkg.resolve(1, INT8, &no_wk).unwrap_err().to_string();
    assert!(err.contains("indexer.wk.weight") && err.contains("fitq_t4 K6144 N128"), "{err}");
}
