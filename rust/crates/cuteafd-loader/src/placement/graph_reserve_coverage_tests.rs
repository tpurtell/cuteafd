//! Every launchable (family, coordinator ranks) resolves a nonzero decode-graph
//! reserve with graphs on; and
//! each family × ranks envelope equals the maximum of that family's checked-in
//! measured charges, so the fallback table cannot drift from its sources.
use super::*;
use cuteafd_loader_placement::placement::graph_reserve::*;
use cuteafd_loader_placement::placement::AttentionPlacement;
use serde_json::Value;
use std::collections::BTreeSet;

fn repo_root() -> std::path::PathBuf {
    cuteafd_core::paths::repo_root()
}

/// The launcher family each matrix family name or example `MODEL_ID` serves.
fn family_of(name: &str) -> Option<GraphFamily> {
    use GraphFamily::*;
    Some(match name {
        "muse_spark" => Muse, "kimi_k3" => Kimi, "mimo_v2" => Mimo, "qwen3_5" => Qwen35, "step5" => Step5,
        "deepseek_v4" => V4, "deepseek_v41" => V41, "minimax_m3" => MiniMax, "glm5" => Glm5,
        "mistral_large4" => Ml4, "glm5_flash" => GlmFlash, "qwen4" => Qwen4, "hy4_flash" => Hy4Flash,
        "hy4" => Hy4, "inkling2" => Inkling2, "inkling2_mini" => Inkling2Mini, "ernie55_flash" => Ernie55Flash,
        "lfm3" => Lfm3,
        "ergo" => Ergo,
        "nemochonk" => NemoChonk,
        "muse_glimmer" => MuseGlimmer,
        _ => return None,
    })
}

/// Example config classification: calibrated `GraphFamily`, or a private
/// planned family whose decode graphs remain receipt-gated until measured.
enum ExampleGraphFamily {
    Calibrated(GraphFamily),
    ReceiptGated(&'static str),
}

fn model_family(model: &str) -> ExampleGraphFamily {
    let name = model.rsplit('/').next().unwrap().to_ascii_lowercase();
    if name.starts_with("qwen4-35b-a3b") {
        return ExampleGraphFamily::ReceiptGated("qwen4_moe");
    }
    // Their decode graphs are off until a run with real weights has shown their gain.
    for (prefix, family) in [("glm-5.4-", "glm54"), ("ling-3.3-flash-", "ling33")] {
        if name.starts_with(prefix) { return ExampleGraphFamily::ReceiptGated(family); }
    }
    let family = [("muse-spark", "muse_spark"), ("kimi-k3", "kimi_k3"), ("mimo-v2", "mimo_v2"),
        ("step-5", "step5"), ("deepseek-v4.1", "deepseek_v41"), ("deepseek-v4-", "deepseek_v4"),
        ("minimax-m3", "minimax_m3"), ("glm-5.3-flash", "glm5_flash"), ("glm-5.3", "glm5"),
        ("mistral-large-4", "mistral_large4"), ("qwen3.8-flash-next", "qwen4"), ("qwen4-", "qwen4"), ("qwen3.8-27b", "qwen3_5"),
        ("qwen3.5-", "qwen3_5"), ("hy4-flash", "hy4_flash"), ("hy4.1-flash", "hy4_flash"), ("hy4-", "hy4"), ("inkling-2-mini", "inkling2_mini"),
        ("inkling-2-small", "inkling2"), ("ernie-5.5-flash", "ernie55_flash"), ("lfm3-", "lfm3"), ("ergo", "ergo"),
        ("nemochonk-", "nemochonk"), ("muse-glimmer-", "muse_glimmer")].into_iter()
        .find_map(|(prefix, family)| name.starts_with(prefix).then_some(family))
        .unwrap_or_else(|| panic!("example config MODEL_ID {model} has no graph family; add it here"));
    ExampleGraphFamily::Calibrated(family_of(family).unwrap())
}

/// (family, coordinator ranks, Sparks attached) the launcher admits: every
/// `current`/`pending` matrix cell and every live (non-retired) example config.
fn launchable() -> BTreeSet<(String, usize, bool)> {
    let matrix: Value = serde_json::from_slice(&std::fs::read(repo_root().join("benchmarks/current-matrix.json")).unwrap()).unwrap();
    let mut out = BTreeSet::new();
    for cell in matrix["cells"].as_array().unwrap().iter().chain(matrix["supplemental"].as_array().unwrap()) {
        let family = cell["family"].as_str().unwrap();
        // Qwen4 MoE decode graphs stay receipt-gated (its configs set
        // DECODE_GRAPHS=off), as model_family() treats its example configs.
        if family == "qwen4_moe" { continue }
        for (column, ranks) in [("1rtx", 1), ("2rtx", 2)] {
            if matches!(cell[column]["status"].as_str(), Some("current" | "pending")) {
                // ERNIE qualifies exactly one attachment per coordinator rank
                // count. Other matrix cells do not record Spark counts.
                if family == "ernie55_flash" {
                    out.insert((family.to_string(), ranks, ranks == 1));
                } else {
                    out.insert((family.to_string(), ranks, true));
                    out.insert((family.to_string(), ranks, false));
                }
            }
        }
    }
    let retired = matrix["retired"].as_array().unwrap().iter()
        .filter_map(|entry| entry["config"].as_str().map(str::to_string)).collect::<BTreeSet<_>>();
    for entry in std::fs::read_dir(repo_root().join("examples/configs")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "config") { continue }
        let relative = format!("examples/configs/{}", path.file_name().unwrap().to_string_lossy());
        if retired.contains(&relative) { continue }
        let text = std::fs::read_to_string(&path).unwrap();
        let get = |key: &str| text.lines().find_map(|line| line.strip_prefix(&format!("{key}=")).map(str::to_string));
        let model = get("MODEL_ID").unwrap_or_else(|| panic!("{relative}: MODEL_ID"));
        let ranks = get("RTX_GPUS").and_then(|v| v.parse().ok()).unwrap_or(1);
        let sparks = get("SPARK_COUNT").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0;
        let ExampleGraphFamily::Calibrated(family) = model_family(&model) else {
            continue;
        };
        let name = family_of_name(family);
        out.insert((name.to_string(), ranks, sparks));
    }
    out
}

fn family_of_name(family: GraphFamily) -> &'static str {
    ["muse_spark", "kimi_k3", "mimo_v2", "qwen3_5", "step5", "deepseek_v4", "deepseek_v41", "minimax_m3", "glm5",
        "mistral_large4", "glm5_flash", "qwen4", "hy4_flash", "hy4", "inkling2", "inkling2_mini", "ernie55_flash", "lfm3", "ergo", "nemochonk", "muse_glimmer"]
        .into_iter().find(|name| family_of(name) == Some(family)).unwrap()
}

#[test]
fn families_with_graphs_off_by_default_wait_for_a_measured_reserve() {
    for (model, id) in [("wrldsuksgo2mars/GLM-5.4-FITQ2-K4", "glm54"), ("local/Ling-3.3-flash-FITQ2", "ling33")] {
        assert!(matches!(model_family(model), ExampleGraphFamily::ReceiptGated(family) if family == id), "{model}");
    }
}

#[test]
fn qwen4_moe_draft_configs_are_not_aliased_to_flashnext_graph_family() {
    use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve, serving_capacity::qwen_graphs::qwen4_moe_working_set, serving_capacity::qwen_graphs::qwen_resolve_reserve, serving_capacity::qwen_graphs::qwen_working_set, serving_capacity::qwen_graphs::GraphCensusError, serving_capacity::qwen_graphs::QwenGraphShapeKey};
    assert!(matches!(
        model_family("Qwen/Qwen4-35B-A3B-FP8"),
        ExampleGraphFamily::ReceiptGated("qwen4_moe")
    ));
    assert!(matches!(
        model_family("Qwen/Qwen3.8-Flash-Next"),
        ExampleGraphFamily::Calibrated(GraphFamily::Qwen4)
    ));
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        // Single0Spark (#324 PR1) and SingleSparks (#6862) rank 0 resolve their calibrated
        // SM120 working sets (134/4/138 MiB), strictly distinct from FlashNext (126/8/134 MiB).
        for key in [QwenGraphShapeKey::Single0Spark, QwenGraphShapeKey::SingleSparks] {
            let moe_ws = qwen4_moe_working_set(key, 0).expect("single rank 0 calibrated");
            assert_ne!(moe_ws, qwen_working_set(key, 0).unwrap(), "{key:?}");
            let moe = qwen4_moe_resolve_reserve(key, 0).unwrap();
            let flash = qwen_resolve_reserve(key, 0).unwrap();
            assert_eq!(
                (moe.base_bytes, moe.growth_headroom, moe.bytes, moe.source),
                (134 << 20, Some(4 << 20), 138 << 20, "working-set reserve"),
                "{key:?}",
            );
            assert_ne!(moe.bytes, flash.bytes, "{key:?}");
        }

        // Dual0Spark (#6820) and DualSparks (#6862) ranks 0 and 1 return their exact per-rank
        // measurements on the measured 12/28 cut and the cut-safe cross-census upper bound
        // (134/8/142 MiB) when cut is omitted or differs, staying strictly distinct from FlashNext.
        for (key, measured_cut, expected_per_rank) in [
            (
                QwenGraphShapeKey::Dual0Spark,
                cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT,
                [(104u64 << 20, 4u64 << 20, 108u64 << 20), (122u64 << 20, 8u64 << 20, 130u64 << 20)],
            ),
            (
                QwenGraphShapeKey::DualSparks,
                cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT,
                [(106u64 << 20, 8u64 << 20, 114u64 << 20), (122u64 << 20, 8u64 << 20, 130u64 << 20)],
            ),
        ] {
            for (rank, (expected_soft, expected_headroom, expected_hard)) in expected_per_rank.into_iter().enumerate() {
                let cut12_ws = cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen4_moe_working_set_for_cut(
                    key,
                    rank,
                    Some(measured_cut),
                )
                .expect("dual cut=12 rank calibrated");
                assert_ne!(cut12_ws, qwen_working_set(key, rank).unwrap(), "{key:?} rank {rank}");
                let cut12_moe = cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve_for_cut(
                    key,
                    rank,
                    Some(measured_cut),
                )
                .unwrap();
                let dual_flash = qwen_resolve_reserve(key, rank).unwrap();
                assert_eq!(
                    (cut12_moe.base_bytes, cut12_moe.growth_headroom, cut12_moe.bytes, cut12_moe.source),
                    (expected_soft, Some(expected_headroom), expected_hard, "working-set reserve"),
                    "{key:?} rank {rank}",
                );
                assert_ne!(cut12_moe.bytes, dual_flash.bytes, "{key:?} rank {rank}");

                let safe_ws = qwen4_moe_working_set(key, rank)
                    .expect("dual cut-safe bound calibrated");
                assert_ne!(safe_ws, qwen_working_set(key, rank).unwrap(), "{key:?} rank {rank}");
                let safe_moe = qwen4_moe_resolve_reserve(key, rank).unwrap();
                assert_eq!(
                    (safe_moe.base_bytes, safe_moe.growth_headroom, safe_moe.bytes, safe_moe.source),
                    (134 << 20, Some(8 << 20), 142 << 20, "working-set reserve"),
                    "{key:?} rank {rank}",
                );
                assert_ne!(safe_moe.bytes, dual_flash.bytes, "{key:?} rank {rank}");
            }
        }
        // DualSparks rank 0 (#6862: 106/8/114 MiB) stays distinct from Dual0Spark rank 0 (#6820: 104/4/108 MiB).
        assert_ne!(
            cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve_for_cut(
                QwenGraphShapeKey::DualSparks,
                0,
                Some(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT),
            )
            .unwrap()
            .bytes,
            cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve_for_cut(
                QwenGraphShapeKey::Dual0Spark,
                0,
                Some(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT),
            )
            .unwrap()
            .bytes,
        );

        // Out-of-range coordinator ranks across all four shapes fail closed without
        // borrowing FlashNext or valid-rank calibrations.
        for (key, rank) in [
            (QwenGraphShapeKey::Single0Spark, 1),
            (QwenGraphShapeKey::SingleSparks, 1),
            (QwenGraphShapeKey::Dual0Spark, 2),
            (QwenGraphShapeKey::DualSparks, 2),
        ] {
            assert!(qwen4_moe_working_set(key, rank).is_none(), "{key:?} rank {rank}");
            assert_eq!(
                qwen4_moe_resolve_reserve(key, rank),
                Err(GraphCensusError::Uncalibrated { key, rank }),
            );
        }
    });
}

#[test]
fn every_launchable_family_rank_count_has_an_envelope_row() {
    let launchable = launchable();
    assert!(launchable.len() > 20, "launch inventory unexpectedly small: {launchable:?}");
    for (name, ranks, sparks) in launchable {
        let family = family_of(&name).unwrap_or_else(|| panic!("matrix family {name} has no graph family"));
        if family == GraphFamily::Ernie55Flash {
            assert!(matches!((ranks, sparks), (1, true) | (2, false)),
                "unmeasured ERNIE topology in deployment inventory: {ranks}x RTX (Sparks {sparks})");
        }
        let row = ENVELOPES.iter().find(|(f, r, _)| *f == family && *r == ranks)
            .map(|(_, _, bytes)| *bytes)
            // Only Qwen 3.5 2x documents borrowing the 1x row.
            .or_else(|| (family == GraphFamily::Qwen35 && ranks == 2).then(|| {
                ENVELOPES.iter().find(|(f, r, _)| *f == family && *r == 1).unwrap().2
            }))
            .unwrap_or_else(|| panic!("{name} {ranks}x RTX (Sparks {sparks}) has no graph reserve envelope row"));
        for rank in 0..ranks {
            assert!(envelope_bytes(family, ranks, rank) > 0, "{name} {ranks}x rank {rank}");
        }
        assert!(row.iter().all(|&bytes| bytes > 0) && (row.len() == ranks || family == GraphFamily::Qwen35));
    }
}

fn charged(base: u64, tail: u64) -> u64 {
    resolve(None, 0, false, base, tail).unwrap().bytes
}

fn working(measured: WorkingSet) -> u64 {
    resolve_working_set(None, None, None, 0, measured).unwrap().bytes
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("src/serving_capacity").join(name)).unwrap()).unwrap()
}

fn as_vec(value: &Value, ranks: usize) -> Vec<u64> {
    value.as_array().map_or_else(|| vec![value.as_u64().unwrap(); ranks],
        |values| values.iter().map(|v| v.as_u64().unwrap()).collect())
}

/// Per-rank maxima of each family's measured default charges, by rank count.
fn measured_maxima() -> Vec<(GraphFamily, usize, Vec<u64>)> {
    use GraphFamily::*;
    let mut points: Vec<(GraphFamily, usize, Vec<u64>)> = Vec::new();
    let mut push = |family, values: Vec<u64>| points.push((family, values.len(), values));
    for (family, file) in [(Muse, "muse_prewarm.json"), (Kimi, "kimi_prewarm.json"), (Mimo, "mimo_prewarm.json"),
        (Qwen35, "qwen35_prewarm.json"), (V4, "v4_prewarm.json")] {
        let list = json(file);
        let layouts: Vec<Value> = match &list["layouts"] {
            Value::Array(layouts) => layouts.clone(),
            Value::Object(layouts) => layouts.values().cloned().collect(),
            _ => unreachable!(),
        };
        for layout in layouts {
            if layout.get("traced") == Some(&Value::Bool(false)) { continue }
            let base = as_vec(&layout["reserve_base_bytes"], 1);
            let tail = as_vec(&layout["reserve_extra_bytes"], base.len());
            push(family, base.iter().zip(&tail).map(|(&b, &t)| charged(b, t)).collect());
        }
    }
    for trace in json("step5_prewarm.json")["layouts"].as_array().unwrap() {
        push(Step5, trace["ranks"].as_array().unwrap().iter().map(|rank|
            charged(rank["reserve_base_bytes"].as_u64().unwrap(), rank["reserve_extra_bytes"].as_u64().unwrap())).collect());
    }
    for ranks in [1, 2] {
        // V4.1: one lane at 64 and 128 rows, two lanes at 64 (the measured bands), exact
        // rows (the bucketed working set never exceeds them).
        for (lanes, rows) in [(1, 64), (1, 128), (2, 64)] {
            push(V41, (0..ranks).map(|rank| working(v41_working_set(ranks, rank, lanes, rows, false).unwrap())).collect());
        }
        // GLM 5.3 / ML4: exact rows (the bucketed working set never exceeds them).
        for family in [cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::Glm5,
            cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::MistralLarge4] {
            let name = if family == cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::Glm5 { Glm5 } else { Ml4 };
            push(name, (0..ranks).map(|rank| working(cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_default(family, ranks, rank, false))).collect());
        }
        for split in [false, true] {
            push(GlmFlash, (0..ranks).map(|rank| working(cuteafd_loader_glm5_flash::serving_capacity::glmf_graphs::working_set(ranks, split, rank))).collect());
        }
        let key = cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QwenGraphShapeKey::resolve(ranks, false);
        push(Qwen4, (0..ranks).map(|rank| working(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen_working_set(key, rank).unwrap())).collect());
        for sparks in [0, 1, 4] {
            let layout = cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout::resolve(ranks, sparks);
            let values = (0..ranks).map(|rank| cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy(layout, ranks, rank, true).unwrap())
                .filter(|policy| policy.source == "working-set reserve").map(|policy| policy.bytes).collect::<Vec<_>>();
            if values.len() == ranks { push(Hy4Flash, values); }
        }
        let attention = if ranks == 1 { AttentionPlacement::Heads } else { AttentionPlacement::Context };
        let layout = cuteafd_loader_hy4::families::hy4::graph_reserve::Layout::resolve(ranks, if ranks == 1 { 4 } else { 6 }, attention);
        push(Hy4, (0..ranks).map(|rank| cuteafd_loader_hy4::families::hy4::graph_reserve::reserve_policy(layout, ranks, rank, true).unwrap().bytes).collect());
        let sparks = if ranks == 1 { 2 } else { 0 };
        let layout = cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::ErnieGraphLayout::resolve(ranks, sparks, AttentionPlacement::Layers);
        let values = (0..ranks).map(|rank| cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::reserve_policy(layout, ranks, rank, true).unwrap())
            .filter(|policy| policy.source == "working-set reserve").map(|policy| policy.bytes).collect::<Vec<_>>();
        assert_eq!(values.len(), ranks);
        push(Ernie55Flash, values);
        let ergo_values = (0..ranks).map(|rank| cuteafd_loader_ergo::serving_capacity::ergo_graphs::reserve_policy(ranks, rank, true).unwrap().bytes)
            .collect::<Vec<_>>();
        push(Ergo, ergo_values);
        for sparks in [false, true] {
            let nemo_values = (0..ranks)
                .map(|rank| {
                    cuteafd_loader_nemochonk::serving_capacity::nemochonk_graphs::reserve_policy(
                        ranks, sparks, rank, true,
                    )
                    .unwrap()
                    .bytes
                })
                .collect::<Vec<_>>();
            push(NemoChonk, nemo_values);
        }
        push(Inkling2, (0..ranks).map(|rank| cuteafd_loader_inkling2::serving_capacity::inkling2_graphs::policy(rank, ranks, true, false).unwrap().bytes).collect());
        for is_fitq in [false, true] {
            for bucketed in [false, true] {
                let glimmer_values = (0..ranks)
                    .map(|rank| {
                        cuteafd_loader_muse_glimmer::plan::admission::graph_policy(
                            ranks,
                            rank,
                            52,
                            true,
                            bucketed,
                            64,
                            is_fitq,
                            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                        )
                        .unwrap()
                        .0
                        .bytes
                    })
                    .collect::<Vec<_>>();
                push(MuseGlimmer, glimmer_values);
            }
        }
    }
    for (gpus, attention, wire) in [(1, AttentionPlacement::Heads, None), (2, AttentionPlacement::Heads, None),
        (2, AttentionPlacement::Layers, Some(cuteafd_loader_minimax_m3::families::minimax_m3::execution::WirePrecision::F32))] {
        push(MiniMax, (0..gpus).map(|rank| cuteafd_loader_minimax_m3::families::minimax_m3::admission::graph_policy(gpus, 16, rank, attention, wire, true)
            .unwrap().bytes).collect());
    }
    use cuteafd_loader_inkling2::{serving_capacity::inkling2_mini_graphs::policy, serving_capacity::inkling2_mini_graphs::KeySpace};
    push(Inkling2Mini, vec![policy(0, KeySpace::for_config(64, 64, true), true).unwrap().bytes]);
    for ranks in [1, 2] {
        push(Lfm3, (0..ranks).map(|rank| cuteafd_loader_lfm3::serving_capacity::lfm3_graphs::policy(ranks, rank, true).unwrap().bytes).collect());
    }
    let mut maxima: Vec<(GraphFamily, usize, Vec<u64>)> = Vec::new();
    for (family, ranks, values) in points {
        match maxima.iter_mut().find(|(f, r, _)| *f == family && *r == ranks) {
            Some((_, _, max)) => for (m, v) in max.iter_mut().zip(values) { *m = (*m).max(v) },
            None => maxima.push((family, ranks, values)),
        }
    }
    maxima
}

#[test]
fn envelopes_equal_measured_maxima() {
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        let maxima = measured_maxima();
        for (family, ranks, values) in &maxima {
            let row = ENVELOPES.iter().find(|(f, r, _)| f == family && r == ranks)
                .unwrap_or_else(|| panic!("{family:?} {ranks}x measured but has no envelope row")).2;
            assert_eq!(row, values.as_slice(), "{family:?} {ranks}x envelope differs from its measured maximum");
        }
        for (family, ranks, _) in ENVELOPES {
            assert!(maxima.iter().any(|(f, r, _)| f == family && r == ranks), "{family:?} {ranks}x envelope has no source");
        }
    });
}

#[test]
fn reachable_resolver_inputs_never_yield_zero_with_graphs_on() {
    use cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout;
    use cuteafd_loader_inkling2::{serving_capacity::inkling2_mini_graphs::policy, serving_capacity::inkling2_mini_graphs::KeySpace};
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        for ranks in [1, 2] {
            for rank in 0..ranks {
                // Muse: every onboarding count.
                for onboard in 0..=62 {
                    assert!(cuteafd_loader_muse_spark::serving_capacity::muse_graphs::policy(ranks, onboard, rank, true, false).unwrap().bytes > 0);
                }
                // Step-5: traced and untraced (MC views, FP8, NVFP4) layouts.
                use cuteafd_loader_step5::{serving_capacity::step5_graphs::policy as step5, serving_capacity::step5_graphs::Step5GraphLayout::*};
                for layout in [None, Some(Fp8Max), Some(Nvfp4Min), Some(Exl3Min), Some(Exl3Max), Some(Exl3McMin), Some(Exl3McMax)] {
                    assert!(step5(layout, ranks, rank).unwrap().bytes > 0, "Step-5 {layout:?} {ranks}x");
                }
                // V4.1: every lane count and row budget.
                for lanes in [1, 2] {
                    for rows in [1, 64, 96, 128, 192, 256] {
                        for buckets in [false, true] {
                            assert!(v41_current(ranks, rank, lanes, rows, true, buckets).unwrap().bytes > 0);
                        }
                    }
                }
                // Hy4: every Spark count and attention placement.
                for sparks in 0..=8 {
                    for attention in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
                        let layout = cuteafd_loader_hy4::families::hy4::graph_reserve::Layout::resolve(ranks, sparks, attention);
                        assert!(cuteafd_loader_hy4::families::hy4::graph_reserve::reserve_policy(layout, ranks, rank, true).unwrap().bytes > 0);
                    }
                    let layout = Hy4GraphLayout::resolve(ranks, sparks);
                    assert!(cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy(layout, ranks, rank, true).unwrap().bytes > 0,
                        "Hy4-flash {ranks}x + {sparks} Sparks");
                    let ernie = cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::ErnieGraphLayout::resolve(ranks, sparks, AttentionPlacement::Layers);
                    assert!(cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::reserve_policy(ernie, ranks, rank, true).unwrap().bytes > 0,
                        "ERNIE 5.5 Flash {ranks}x + {sparks} Sparks");
                    assert!(cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::reserve_policy(None, ranks, rank, true).unwrap().bytes > 0,
                        "ERNIE 5.5 Flash envelope {ranks}x + {sparks} Sparks");
                }
                assert!(cuteafd_loader_inkling2::serving_capacity::inkling2_graphs::policy(rank, ranks, true, false).unwrap().bytes > 0);
                assert!(cuteafd_loader_ergo::serving_capacity::ergo_graphs::reserve_policy(ranks, rank, true).unwrap().bytes > 0);
                assert_eq!(
                    cuteafd_loader_ergo::serving_capacity::ergo_graphs::reserve_policy(ranks, rank, false).unwrap(),
                    disabled(rank),
                );
                for is_fitq in [false, true] {
                    for bucketed in [false, true] {
                        assert!(
                            cuteafd_loader_muse_glimmer::plan::admission::graph_policy(
                                ranks,
                                rank,
                                52,
                                true,
                                bucketed,
                                64,
                                is_fitq,
                                cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                            )
                            .unwrap()
                            .0
                            .bytes
                                > 0
                        );
                    }
                    assert_eq!(
                        cuteafd_loader_muse_glimmer::plan::admission::graph_policy(
                            ranks,
                            rank,
                            52,
                            false,
                            false,
                            64,
                            is_fitq,
                            cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                        )
                        .unwrap()
                        .0,
                        disabled(rank),
                    );
                }
                for sparks in [false, true] {
                    assert!(
                        cuteafd_loader_nemochonk::serving_capacity::nemochonk_graphs::reserve_policy(
                            ranks, sparks, rank, true,
                        )
                        .unwrap()
                        .bytes
                            > 0
                    );
                    assert_eq!(
                        cuteafd_loader_nemochonk::serving_capacity::nemochonk_graphs::reserve_policy(
                            ranks, sparks, rank, false,
                        )
                        .unwrap(),
                        disabled(rank),
                    );
                }
                // V4: every shape, traced or provisional.
                for sparks in [false, true] {
                    assert!(cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserves(ranks, sparks, true).unwrap()[rank] > 0);
                }
                // Kimi K3: every core view, traced or bootstrap.
                use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::*;
                for core in [Bf16, K6, Trellis, McOriginal, McK6, McK8, McFp8] {
                    let policies = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_policies(core, ranks, true).unwrap();
                    assert!(policies[rank].bytes > 0, "Kimi {core:?} {ranks}x");
                }
                // MiniMax: 1x Heads, 2x Heads and 2x Layers.
                assert!(cuteafd_loader_minimax_m3::families::minimax_m3::admission::graph_policy(ranks, 16, rank, AttentionPlacement::Heads, None, true).unwrap().bytes > 0);
                if ranks == 2 {
                    assert!(cuteafd_loader_minimax_m3::families::minimax_m3::admission::graph_policy(
                        2, 16, rank, AttentionPlacement::Layers,
                        Some(cuteafd_loader_minimax_m3::families::minimax_m3::execution::WirePrecision::F32), true
                    ).unwrap().bytes > 0);
                }
                // MiMo: both checkpoints, with and without Sparks.
                for config in [cuteafd_loader_placement::plan::testing::mimo_flash_mopd_config(), cuteafd_loader_placement::plan::testing::mimo_pro_config()] {
                    let cfg = cuteafd_loader_mimo_v2::families::mimo_v2::config::MimoV2Config::from_hf(&config).unwrap();
                    for sparks in [false, true] {
                        let layout = cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::graph_layout(&cfg, ranks, sparks, true).unwrap();
                        assert!(layout.reserves[rank] > 0, "MiMo {ranks}x sparks={sparks}");
                    }
                }
                // GLM 5.3 / ML4, GLM Flash and Qwen4 always resolve a measured working set.
                for family in [cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::Glm5,
                    cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily::MistralLarge4] {
                    for buckets in [false, true] {
                        assert!(cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_current(family, ranks, rank, true, buckets).unwrap().bytes > 0);
                        assert_eq!(cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_current(family, ranks, rank, false, buckets).unwrap().bytes, 0);
                    }
                }
                for split in [false, true] {
                    assert!(current_working_set(rank, cuteafd_loader_glm5_flash::serving_capacity::glmf_graphs::working_set(ranks, split, rank)).unwrap().bytes > 0);
                }
                for sparks in [false, true] {
                    let key = cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QwenGraphShapeKey::resolve(ranks, sparks);
                    assert!(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen_resolve_reserve(key, rank).unwrap().bytes > 0);
                    assert!(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve(key, rank).unwrap().bytes > 0);
                }
                // Qwen 3.5: traced variant, other checkpoints/KV, two-rank layouts.
                let suffix = if ranks == 2 { format!("-layers-rtx2-rank{rank}") } else { String::new() };
                for variant in ["h5120-l64-bf16-kvfp8-rtx1", "h5120-l64-fp8-kvfp8-rtx1", "h4096-l32-bf16-kvbf16-rtx1"] {
                    assert!(cuteafd_loader_qwen3_5::serving_capacity::qwen35_graphs::reserve(&format!("{variant}{suffix}")).unwrap().bytes > 0);
                }
                assert!(cuteafd_loader_lfm3::serving_capacity::lfm3_graphs::policy(ranks, rank, true).unwrap().bytes > 0);
                // Ling-3.3: an estimate from Ling-3.2 until its own graphs are measured, at both row budgets.
                for rows in [64, 128] {
                    let set = cuteafd_loader_ling33::families::ling33::admission::graph_working_set(ranks, rows);
                    assert!(current_working_set(rank, set).unwrap().bytes > 0, "Ling-3.3 {ranks}x rows={rows}");
                }
            }
        }
        for sequences in 0..=128 {
            for rows in [1, 64, 128] {
                for draft in [false, true] {
                    assert!(policy(0, KeySpace::for_config(sequences, rows, draft), true).unwrap().bytes > 0);
                }
            }
        }
    });
}

#[test]
fn six_newly_wired_families_shipping_cards_match_pre_change_reserves_on_and_zero_off() {
    use cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout;
    use cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat;
    let matrix: Value = serde_json::from_slice(&std::fs::read(repo_root().join("benchmarks/current-matrix.json")).unwrap()).unwrap();
    let smoke: Value = serde_json::from_slice(&std::fs::read(repo_root().join("scripts/bench/release-smoke-v7.json")).unwrap()).unwrap();
    let targets = ["deepseek_v4", "deepseek_v41", "kimi_k3", "minimax_m3", "hy4", "hy4_flash"];
    let mut matrix_cells = BTreeSet::new();
    for cell in matrix["cells"].as_array().unwrap() {
        let family = cell["family"].as_str().unwrap();
        if !targets.contains(&family) { continue; }
        for (column, ranks) in [("1rtx", 1usize), ("2rtx", 2)] {
            if matches!(cell[column]["status"].as_str(), Some("current" | "pending")) {
                matrix_cells.insert((family.to_string(), ranks));
            }
        }
    }
    let mut smoke_cards = BTreeSet::new();
    for entry in smoke["entries"].as_array().unwrap() {
        let family = entry["family"].as_str().unwrap();
        if !targets.contains(&family) { continue; }
        let ranks = entry["gpus"].as_array().unwrap().len();
        let sparks = entry["sparks"].as_array().unwrap().len();
        smoke_cards.insert((family.to_string(), ranks, sparks));
    }
    if let Some(exports) = smoke["export_only_entries"].as_array() {
        for entry in exports {
            let family = entry["family"].as_str().unwrap();
            if !targets.contains(&family) { continue; }
            let raw = std::fs::read_to_string(repo_root().join(entry["config"].as_str().unwrap())).unwrap();
            let mut values = raw.lines()
                .filter_map(|line| line.split('#').next().unwrap_or("").trim().split_once('='))
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect::<std::collections::BTreeMap<_, _>>();
            if let Some(overrides) = entry.get("set").and_then(Value::as_object) {
                for (k, v) in overrides {
                    if let Some(s) = v.as_str() {
                        values.insert(k.clone(), s.to_string());
                    }
                }
            }
            let ranks: usize = values["RTX_GPUS"].parse().unwrap();
            let sparks: usize = values["SPARK_COUNT"].parse().unwrap();
            smoke_cards.insert((family.to_string(), ranks, sparks));
        }
    }
    for family in targets {
        // Hy4-flash EXL3 left current-matrix.json (#1347) and active v7 smoke entries (#1621);
        // release-smoke-v7.json keeps export_only_entries for Hy4.1-flash FITQ2 and Hy4-flash EXL3.
        if family != "hy4_flash" {
            assert!(matrix_cells.iter().any(|(f, _)| f == family), "missing {family} in current-matrix.json");
        }
        assert!(smoke_cards.iter().any(|(f, _, _)| f == family), "missing {family} in release-smoke-v7.json");
    }

    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        // 1. DeepSeek V4: shipping 2x + 6 Sparks (plus 1x/local coverage).
        assert!(smoke_cards.contains(&("deepseek_v4".into(), 2, 6)));
        let v4_list = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_prewarm_list();
        for (gpus, sparks) in [(2, true), (1, true), (2, false)] {
            let layout = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_layout(gpus, sparks).unwrap();
            let entry = &v4_list.layouts[layout.key()];
            let on = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserve_policies(gpus, sparks, true).unwrap();
            let off = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserve_policies(gpus, sparks, false).unwrap();
            let on_bytes = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserves(gpus, sparks, true).unwrap();
            let off_bytes = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserves(gpus, sparks, false).unwrap();
            for rank in 0..gpus {
                let expected = resolve(None, rank, false, entry.reserve_base_bytes[rank], entry.reserve_extra_bytes[rank]).unwrap();
                assert_eq!(on[rank], expected, "V4 {gpus}x sparks={sparks} rank {rank}");
                assert_eq!(on_bytes[rank], expected.bytes);
                assert!(on[rank].bytes > 0);
                assert_eq!(off[rank], disabled(rank));
                assert_eq!(off_bytes[rank], 0);
            }
        }

        // 2. DeepSeek V4.1: shipping 1x + 3 Sparks and 2x + 6 Sparks.
        assert!(smoke_cards.contains(&("deepseek_v41".into(), 1, 3)));
        assert!(smoke_cards.contains(&("deepseek_v41".into(), 2, 6)));
        for (ranks, lanes, rows) in [(1, 1, 64), (1, 1, 128), (2, 1, 64), (2, 2, 64), (2, 2, 128)] {
            for rank in 0..ranks {
                for buckets in [false, true] {
                    let on = v41_current(ranks, rank, lanes, rows, true, buckets).unwrap();
                    let expected = resolve_working_set(None, None, None, rank,
                        v41_working_set(ranks, rank, lanes, rows, buckets).unwrap()).unwrap();
                    assert_eq!(on, expected, "V4.1 {ranks}x lanes={lanes} rows={rows} rank {rank} buckets={buckets}");
                    assert!(on.bytes > 0);
                    let off = v41_current(ranks, rank, lanes, rows, false, buckets).unwrap();
                    assert_eq!(off, disabled(rank));
                    let mode = if buckets { cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto }
                        else { cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off };
                    let owner_on = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(ranks, rank, lanes, rows, true, mode).unwrap();
                    let owner_off = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(ranks, rank, lanes, rows, false, mode).unwrap();
                    assert_eq!(owner_on.bytes, expected.bytes);
                    assert_eq!(owner_off.bytes, 0);
                }
            }
        }

        // 3. Kimi K3: shipping K6 2x + 6 Sparks, K3.1 MC 1x + 6 Sparks and 2x + 6 Sparks.
        assert!(smoke_cards.contains(&("kimi_k3".into(), 1, 6)));
        assert!(smoke_cards.contains(&("kimi_k3".into(), 2, 6)));
        for (core, ranks) in [(KimiCoreFormat::K6, 2), (KimiCoreFormat::McK8, 1), (KimiCoreFormat::McK8, 2), (KimiCoreFormat::McOriginal, 2)] {
            let on = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_policies(core, ranks, true).unwrap();
            let off = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_policies(core, ranks, false).unwrap();
            let demands_off = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(core, ranks, false).unwrap();
            for rank in 0..ranks {
                let (base, tail) = cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::kimi_default(core, ranks, rank);
                let expected = resolve(None, rank, false, base, tail).unwrap();
                assert_eq!(on[rank], expected, "Kimi {core:?} {ranks}x rank {rank}");
                assert!(on[rank].bytes > 0);
                assert_eq!(off[rank], disabled(rank));
                assert_eq!(demands_off[rank].bytes, 0);
            }
        }

        // 4. MiniMax M3.1: shipping 1x + 3 Sparks and 2x + 6 Sparks.
        assert!(smoke_cards.contains(&("minimax_m3".into(), 1, 3)));
        assert!(smoke_cards.contains(&("minimax_m3".into(), 2, 6)));
        for (gpus, attention, wire, expected) in [
            (1, AttentionPlacement::Heads, None, &[88_080_384u64][..]),
            (2, AttentionPlacement::Heads, None, &[168u64 << 20, 132u64 << 20][..]),
            (2, AttentionPlacement::Layers, Some(cuteafd_loader_minimax_m3::families::minimax_m3::execution::WirePrecision::F32), &[128u64 << 20, 88u64 << 20][..]),
        ] {
            for rank in 0..gpus {
                let on = cuteafd_loader_minimax_m3::families::minimax_m3::admission::graph_policy(gpus, 16, rank, attention, wire, true).unwrap();
                assert_eq!(on.bytes, expected[rank], "MiniMax {gpus}x {attention:?} rank {rank}");
                assert!(on.bytes > 0 && on.bytes <= envelope_bytes(GraphFamily::MiniMax, gpus, rank));
                let off = cuteafd_loader_minimax_m3::families::minimax_m3::admission::graph_policy(gpus, 16, rank, attention, wire, false).unwrap();
                assert_eq!(off, disabled(rank));
            }
        }

        // 5. Hy4: shipping 1x + 4 Sparks and 2x + 6 Sparks.
        assert!(smoke_cards.contains(&("hy4".into(), 1, 4)));
        assert!(smoke_cards.contains(&("hy4".into(), 2, 6)));
        for (gpus, sparks, attention) in [(1, 4, AttentionPlacement::Heads), (2, 6, AttentionPlacement::Context)] {
            let layout = cuteafd_loader_hy4::families::hy4::graph_reserve::Layout::resolve(gpus, sparks, attention);
            for rank in 0..gpus {
                let on = cuteafd_loader_hy4::families::hy4::graph_reserve::reserve_policy(layout, gpus, rank, true).unwrap();
                assert!(on.bytes > 0);
                assert_eq!(on.bytes, envelope_bytes(GraphFamily::Hy4, gpus, rank));
                let off = cuteafd_loader_hy4::families::hy4::graph_reserve::reserve_policy(layout, gpus, rank, false).unwrap();
                assert_eq!(off, disabled(rank));
            }
        }

        // 6. Hy4-flash: shipping 1x+0, 2x+0, 1x+1, 1x+4.
        assert!(smoke_cards.contains(&("hy4_flash".into(), 1, 0)));
        assert!(smoke_cards.contains(&("hy4_flash".into(), 2, 0)));
        for (gpus, sparks, tp2_dfly2) in [(1, 0, false), (2, 0, false), (2, 0, true), (1, 1, false), (1, 4, false)] {
            let layout = Hy4GraphLayout::resolve(gpus, sparks);
            for rank in 0..gpus {
                let on = cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy_for(layout, gpus, rank, tp2_dfly2, true).unwrap();
                assert!(on.bytes > 0, "Hy4-flash {gpus}x+{sparks} tp2_dfly2={tp2_dfly2} rank {rank}");
                let off = cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy_for(layout, gpus, rank, tp2_dfly2, false).unwrap();
                assert_eq!(off, disabled(rank));
            }
        }
    });
}
