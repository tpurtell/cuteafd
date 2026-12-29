//! Ling-3.2-flash descriptor and placement tests: a tiny-config checkpoint for
//! every owner and refusal, and the official release's headers (installed).
use super::*;
use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
use crate::{families::ling3::cache::KdaLayout, families::ling3::cache::KdaState, families::ling3::cache::MlaPages};
use cuteafd_loader_placement::placement::planner as p;
use crate::placement::families::ling3 as recipe;
use cuteafd_loader_plan::{plan::testing, plan::PlanInput, plan::PlanOptions};
use serde_json::{json, Value};

const GIB: u64 = 1 << 30;

/// Eight layers (KDA x3 + MLA, twice), one dense layer, 16 experts of 512 in
/// 4 groups, the last two layers clamped, one NextN layer; no vision tower.
fn tiny_config() -> Value {
    let mut config: Value = serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap();
    config.as_object_mut().unwrap().remove("vision_config");
    config.as_object_mut().unwrap().remove("quantization_config");
    let text = &mut config["text_config"];
    for (key, value) in [("num_hidden_layers", json!(8)), ("hidden_size", json!(256)), ("num_attention_heads", json!(4)),
        ("intermediate_size", json!(512)), ("first_k_dense_replace", json!(1)), ("moe_intermediate_size", json!(512)),
        ("moe_shared_expert_intermediate_size", json!(256)), ("num_experts", json!(16)), ("num_experts_per_tok", json!(4)),
        ("n_group", json!(4)), ("topk_group", json!(2)), ("layer_group_size", json!(4)), ("q_lora_rank", json!(128)),
        ("vocab_size", json!(1024)), ("max_position_embeddings", json!(65536)),
        ("expert_swiglu_limit_list", json!([0, 0, 0, 0, 0, 0, 10.0, 10.0])),
        ("share_expert_swiglu_limit_list", json!([0, 0, 0, 0, 0, 0, 10.0, 10.0]))] {
        text[key] = value;
    }
    config
}

fn tiny_tensors(mtp: bool, exl3: bool) -> Vec<testing::Tensor> {
    use testing::{fp8, t};
    let (h, heads, d, v) = (256, 4, 512, 1024);
    let mut out = vec![t("model.word_embeddings.weight", "BF16", &[v, h]), t("lm_head.weight", "BF16", &[v, h]),
        t("model.norm.weight", "BF16", &[h])];
    for layer in 0..8 + usize::from(mtp) {
        let b = format!("model.layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] { out.push(t(format!("{b}.{norm}.weight"), "BF16", &[h])); }
        let a = format!("{b}.attention");
        if layer < 8 && layer % 4 != 3 {
            for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] { out.extend(fp8(&format!("{a}.{proj}"), d, h, None)); }
            out.push(t(format!("{a}.b_proj.weight"), "BF16", &[heads, h]));
            out.extend(fp8(&format!("{a}.o_proj"), h, d, None));
            for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] { out.push(t(format!("{a}.{conv}.weight"), "BF16", &[d, 1, 4])); }
            out.push(t(format!("{a}.A_log"), "F32", &[heads]));
            out.push(t(format!("{a}.dt_bias"), "F32", &[d]));
            out.push(t(format!("{a}.o_norm.weight"), "BF16", &[128]));
        } else {
            out.extend(fp8(&format!("{a}.q_a_proj"), 128, h, None));
            out.extend(fp8(&format!("{a}.q_b_proj"), heads * 192, 128, None));
            out.extend(fp8(&format!("{a}.kv_a_proj_with_mqa"), 576, h, None));
            out.extend(fp8(&format!("{a}.kv_b_proj"), heads * 256, 512, None));
            out.extend(fp8(&format!("{a}.dense"), h, heads * 128, None));
            // The release keeps the target's head gates BF16 and the NextN layer's FP8.
            if layer < 8 { out.push(t(format!("{a}.g_proj.weight"), "BF16", &[heads, h])); }
            else { out.extend(fp8(&format!("{a}.g_proj"), heads, h, None)); }
            out.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[128]));
            out.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[512]));
        }
        let m = format!("{b}.mlp");
        let ffn = |out: &mut Vec<_>, p: String, i: usize, routed: bool| for (proj, n, k) in
            [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
            if routed && exl3 { out.extend(testing::exl3_mul1(&format!("{p}.{proj}"), n, k, 4)); }
            else { out.extend(fp8(&format!("{p}.{proj}"), n, k, None)); }
        };
        if layer == 0 { ffn(&mut out, m, 512, false); continue; }
        out.push(t(format!("{m}.gate.weight"), "BF16", &[16, h]));
        out.push(t(format!("{m}.gate.expert_bias"), "F32", &[16]));
        ffn(&mut out, format!("{m}.shared_experts"), 256, false);
        for expert in 0..16 { ffn(&mut out, format!("{m}.experts.{expert}"), 512, layer < 8); }
        if layer == 8 {
            out.push(t(format!("{b}.eh_proj.weight"), "BF16", &[h, 2 * h]));
            for norm in ["enorm", "hnorm", "final_layernorm"] { out.push(t(format!("{b}.{norm}.weight"), "BF16", &[h])); }
        }
    }
    out
}

fn tiny_snapshot(mtp: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(), &tiny_config(), &tiny_tensors(mtp, false), None);
    dir
}

fn cluster(gpus: usize, sparks: usize) -> PlanOptions {
    let mut options = testing::SimCluster::rtx_pro(gpus, sparks).host_gib(512, 448).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.spark_bytes = 110 * GIB;
    layout.workspace_manifest = Some("/nonexistent/ling3/PROGRAMS.json".into());
    options
}

fn cfg() -> Ling3Config { Ling3Config::from_hf(&tiny_config()).unwrap() }

/// The boot-concurrency matrix's Ling case: the tiny checkpoint on 1 RTX + 2 Sparks.
pub fn concurrency_matrix_case() -> (tempfile::TempDir, PlanOptions) {
    let mut options = cluster(1, 2);
    options.layout.as_mut().unwrap().host_cache_bytes = Some(0);
    (tiny_snapshot(true), options)
}

#[test]
fn kda_storage_stays_typed_through_cache_geometry_and_placement() {
    use cuteafd_loader_placement::{family_options::KdaStateStorage, serving_capacity::CacheOptions};
    let dir = tiny_snapshot(false);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = crate::FAMILIES.iter().find(|family| family.detect(input.checkpoint()))
        .unwrap().open(input.checkpoint()).unwrap();
    let mut options = cluster(1, 2);
    let geometry = |kda_state| model.cache_geometry(CacheOptions {
        coordinator_ranks: 1, kda_state, ..Default::default()
    });
    for (state, width) in [(KdaStateStorage::F32, 4), (KdaStateStorage::Bf16, 2)] {
        let layout = options.layout.as_mut().unwrap();
        layout.concurrency = 16;
        layout.kda_state = state;
        let report = input.plan(&options).unwrap();
        let memory = report.memory_layout.unwrap();
        let bytes = |group| memory.devices[0].items.iter().find(|i| i.group == group).unwrap().bytes;
        let recurrent = bytes("KDA recurrent state (CONCURRENCY slots)");
        assert_eq!(recurrent, 16 * 6 * 4 * 128 * 128 * width);
        let slot = geometry(state).unwrap().unwrap().ranks[0].active_state_per_sequence_bytes;
        assert_eq!(slot * 16, recurrent + bytes("KDA short-conv state (CONCURRENCY slots)"));
    }
    let tile = KdaStateStorage::Bf16Tile;
    assert_eq!(tile.bytes(), KdaStateStorage::Bf16.bytes());
    let reason = "Ling KDA state must be f32 or bf16";
    assert!(geometry(tile).unwrap_err().to_string().contains(reason));
    options.layout.as_mut().unwrap().kda_state = tile;
    assert!(refused_naming(&input.plan(&options).unwrap(), reason));
}

#[test]
fn tiny_checkpoint_detects_opens_and_reports_every_missing_kernel() {
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let family = crate::FAMILIES.iter().copied().find(|f| f.detect(input.checkpoint())).unwrap();
    assert_eq!(family.id(), "ling3");
    let model = family.open(input.checkpoint()).unwrap();
    assert_eq!(model.spec().layers.len(), 8);
    assert!(matches!(model.spec().speculator, Some(SpeculatorSpec::NativeMtp { layers: 1 })));
    assert_eq!(model.spec().moe.as_ref().unwrap().groups, Some((4, 2)));
    assert_eq!(model.activation(5, false), Some(FfnActivation::SiluFp32Once));
    assert_eq!(model.activation(6, false), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
    assert_eq!(model.activation(7, true), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
    let report = input.plan(&PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(2),
        ..Default::default() }).unwrap();
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    for component in &report.components {
        assert_eq!(component.rejected, 0, "{:?}: {:?}", component.component, component.rejections);
    }
    let hints = report.hints.iter().map(|h| format!("{} {}", h.what, h.how)).collect::<Vec<_>>().join("\n");
    for ticket in ["#503", "#504", "#505", "#508"] { assert!(hints.contains(ticket), "{ticket} missing from\n{hints}"); }
    assert!(!report.executable() && !report.wip_launchable());
}

/// The actual shared catalog path, including header-only FP8 config and
/// separate absolute NextN layer semantics. This is not kernel readiness.
#[test]
fn fp8_catalog_preserves_routed_layers_and_activation_classes() {
    use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
    for mtp in [false, true] {
        let dir = tiny_snapshot(mtp);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let shape = catalog.routed_experts();
        assert_eq!((shape.first_layer, shape.layers, shape.experts, shape.intermediate), (1, 8, 16, 512));
        assert_eq!((shape.draft_stages, shape.draft_experts), (0, 0));
        assert!(catalog.exl3().is_none());
        let fp8 = catalog.fp8().unwrap();
        assert_eq!(fp8.format(), ExpertFormat::Fp8Block128);
        assert_eq!(fp8.activation(0), None);
        assert_eq!(fp8.activation(1), Some(FfnActivation::SiluFp32Once));
        assert_eq!(fp8.activation(5), Some(FfnActivation::SiluFp32Once));
        assert_eq!(fp8.activation(6), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
        assert_eq!(fp8.activation(7), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
        assert_eq!(fp8.activation(8), mtp.then_some(FfnActivation::SiluFp32Once));
        assert_eq!(fp8.activation(9), None);
        assert_eq!(fp8.has_layer(8), mtp);
        let groups = fp8.homogeneous_layers(&(1..8).collect::<Vec<_>>()).unwrap();
        assert_eq!(groups.into_iter().map(|(_, ids)| ids).collect::<Vec<_>>(), vec![(1..6).collect::<Vec<_>>(), vec![6, 7]]);
        let report = input.plan(&cluster(1, 2)).unwrap();
        let mut text = cluster(1, 2);
        text.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        assert!(!report.executable());
        assert_eq!(report.wip_launchable(), input.plan(&text).unwrap().wip_launchable());
    }
}

#[test]
fn catalog_refuses_incomplete_mixed_or_orphan_routed_headers() {
    for bad in ["missing_scale", "later_bad_shape", "mixed_k4", "extra_expert", "orphan_mtp", "wrong_mtp_format", "declared_mismatch", "duplicate_format"] {
        let mut config = tiny_config();
        let mut tensors = tiny_tensors(true, false);
        let late = "model.layers.7.mlp.experts.15.gate_proj";
        let draft = "model.layers.8.mlp.experts.0.gate_proj";
        match bad {
            "missing_scale" => tensors.retain(|t| t.0 != format!("{late}.weight_scale_inv")),
            "later_bad_shape" => {
                tensors.retain(|t| !t.0.starts_with(&format!("{late}.")));
                tensors.extend(testing::fp8(late, 256, 256, None));
            }
            "mixed_k4" | "duplicate_format" => {
                if bad == "mixed_k4" { tensors.retain(|t| !t.0.starts_with(&format!("{late}."))); }
                tensors.extend(testing::exl3_mul1(late, 512, 256, 4));
            }
            "extra_expert" => tensors.extend(testing::fp8("model.layers.7.mlp.experts.16.gate_proj", 512, 256, None)),
            "orphan_mtp" => tensors.retain(|t| t.0 != "model.layers.8.eh_proj.weight"),
            "wrong_mtp_format" => {
                tensors.retain(|t| !t.0.starts_with(&format!("{draft}.")));
                tensors.extend(testing::exl3_mul1(draft, 512, 256, 4));
            }
            "declared_mismatch" => config["quantization_config"] = json!({"quant_method": "exl3", "format":"exl3", "bits":4, "codebook":"mul1"}),
            _ => unreachable!(),
        }
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        let rejected = match PlanInput::open_with_families(dir.path(), crate::FAMILIES) {
            Ok(input) => input.expert_catalog().is_err(),
            Err(_) => true,
        };
        assert!(rejected, "{bad} admitted");
    }
}

#[test]
fn tiny_text_layouts_fit_rankwise_and_gate_mtp_on_one_gpu() {
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for (gpus, sparks) in [(1, 2), (2, 2), (1, 0), (2, 0)] {
        let mut options = cluster(gpus, sparks);
        options.layout.as_mut().unwrap().native_mtp_layers = 1;
        let report = input.plan(&options).unwrap();
        assert!(report.fits && report.placement_supported && report.sizing_admitted,
            "{gpus} RTX + {sparks}: {:?}", report.hints);
        assert!(!report.executable(), "planned family must not launch in release");
        assert_eq!(report.wip_launchable(), gpus == 1, "NextN requires one RTX");
        let memory = report.memory_layout.as_ref().unwrap();
        assert_eq!(memory.devices.len(), gpus + sparks);
        assert_eq!(report.onboard_layers, Some(if sparks == 0 { 7 } else { report.onboard_layers.unwrap() }));
        let groups: Vec<_> = memory.devices[0].items.iter().map(|i| i.group.clone()).collect();
        for group in ["KDA recurrent state (CONCURRENCY slots)", "KDA short-conv state (CONCURRENCY slots)",
            "KDA verify replay records (DECODE_ROWS)", "MLA records"] {
            assert!(groups.iter().any(|g| g == group), "{group} missing from {groups:?}");
        }
    }
}

fn settings(cfg: &Ling3Config, slots: u64, marks: u64, decode_rows: u64, record: cuteafd_core::MlaKvLayout) -> recipe::Settings {
    recipe::Settings { context: p::Context::resolve(cfg.max_position, None), pool: None, target: None, slots, marks,
        prefill_members: Default::default(),
        device_sampling: true, target_head: p::serving::BlasHead::TensorLt,
        decode_rows, prefill: p::PrefillShape { rows: 1024, waves: 2 }, record, state: KdaState::F32,
        onboard: p::Pin::Auto, mtp_depth: 3, vision: false, graphs: true, graph_buckets: BucketsMode::Auto, host_prefix: None,
        replies: Default::default(), spark_ingress: cuteafd_core::SparkIngress::Bf16,
        weight_limit: None, peer_diagnostics: false }
}

#[test]
fn census_requires_the_measured_layout() {
    let config = serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap();
    let cfg = Ling3Config::from_hf(&config).unwrap();
    let mut s = settings(&cfg, 16, 20, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.prefill = p::PrefillShape { rows: 2752, waves: 3 };
    s.mtp_depth = 0;
    let measured = |request: &recipe::Settings| recipe::measured_graph_layout(&cfg, 1, 4, true, request).is_some();
    assert!(measured(&s));
    assert!(measured(&recipe::Settings { device_sampling: false, marks: 0, ..s.clone() }));
    assert!(!measured(&recipe::Settings { target_head: p::serving::BlasHead::Gemm, ..s.clone() }));
    assert!(measured(&recipe::Settings { graph_buckets: BucketsMode::Off, ..s.clone() }));
    for (ranks, sparks, k4) in [(2, 4, true), (1, 3, true), (1, 4, false)] {
        assert!(recipe::measured_graph_layout(&cfg, ranks, sparks, k4, &s).is_none());
    }
    let nextn = recipe::Settings { mtp_depth: 3, ..s.clone() };
    let census = recipe::measured_graph_layout(&cfg, 1, 4, true, &nextn).unwrap();
    let policy = cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, 0, census).unwrap();
    assert_eq!((census.w1, policy.base_bytes, policy.bytes), (1790 << 20, 2148 << 20, 2192 << 20));
    for mtp_depth in 1..=2 {
        assert!(!measured(&recipe::Settings { mtp_depth, ..s.clone() }));
    }
    assert!(!measured(&recipe::Settings { graphs: false, ..s.clone() }));
    assert!(!measured(&recipe::Settings { vision: true, ..s.clone() }));
    assert!(!measured(&recipe::Settings { slots: 4, ..s.clone() }));
    assert!(!measured(&recipe::Settings { decode_rows: 128, ..s.clone() }));
    assert!(!measured(&recipe::Settings { prefill: p::PrefillShape { rows: 64, waves: 3 }, ..s.clone() }));
    assert!(!measured(&recipe::Settings { record: cuteafd_core::MlaKvLayout::Bf16, ..s.clone() }));
    assert!(!measured(&recipe::Settings { context: p::Context::automatic(1 << 20), ..s.clone() }));
    assert!(!measured(&recipe::Settings { graph_buckets: BucketsMode::On, ..s }));
}

#[test]
#[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT"]
fn installed_k4_census_tracks_the_selected_onboard_count() {
    let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").unwrap();
    let input = PlanInput::open_with_families(std::path::Path::new(&snapshot), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let cfg = model.cfg();
    for (depth, hard, margin) in [(0, 538, 40), (3, 2192, 44)] {
        check_census(cfg, &input, depth, hard, margin);
    }
}

fn check_census(cfg: &Ling3Config, input: &PlanInput, depth: usize, hard: u64, margin: u64) {
    use cuteafd_loader_placement::placement::graph_reserve;
    let inv = placement::header_inventory(cfg, input, depth > 0, 1, 4).unwrap();
    let mut s = settings(cfg, 16, 20, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.prefill = p::PrefillShape { rows: 2752, waves: 3 };
    s.mtp_depth = depth;
    // Also run in isolated processes with a 512 MiB total or 4 MiB extra/cap.
    let total = std::env::var_os("CUTEAFD_GPU_GRAPH_RESERVE").is_some();
    let extra = std::env::var_os("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA").is_some();
    let cap = std::env::var_os("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP").is_some();
    for (pin, expected) in [(p::Pin::Auto, 0), (p::Pin::Exact(0), 0), (p::Pin::Exact(4), 4)] {
        s.onboard = pin;
        let result = recipe::solve(cfg, &inv, &s, budgets(1, 4, 110 * GIB));
        if expected == 0 && (extra || cap) {
            assert!(result.unwrap_err().to_string().contains("not supported with working-set graph sizing"));
            continue;
        }
        let solved = result.unwrap();
        let placed = recipe::execution(cfg, &inv, &s, &solved).unwrap();
        assert_eq!(placed.onboard_layers, expected);
        let policy = recipe::graph_policy(cfg, &inv, &s, 0, placed.onboard_layers).unwrap();
        let mut owners = solved.facts.allowances.iter().filter(|a| graph_reserve::is_source(&a.source));
        let charged = owners.next().unwrap();
        assert!(owners.next().is_none());
        assert_eq!(charged.bytes, policy.bytes);
        assert_eq!(charged.assumed, expected > 0 && !total);
        assert_eq!(policy.is_user_total(), total);
        let mib = if total { 512 } else if expected == 0 { hard } else if extra { 1540 } else { 1536 };
        assert_eq!(policy.bytes, mib << 20);
        assert_eq!(policy.growth_headroom, (expected == 0).then_some(margin << 20));
    }
}

fn budgets(gpus: usize, sparks: usize, spark_bytes: u64) -> Vec<p::Budget> {
    let mut budgets: Vec<_> = (0..gpus).map(|g| recipe::planned_budget(g as u8, 96 * GIB)).collect();
    budgets.extend((0..sparks).map(|r| recipe::spark_budget(r as u8, spark_bytes)));
    budgets.push(p::Budget { id: "host".into(), locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: 512 * GIB, logical_bytes: 512 * GIB, headroom: 0,
        baseline: p::Baseline::Forecast { occupied: 0, source: "fixture host".into(), assumed: false } });
    budgets
}

fn solve(gpus: usize, sparks: usize, s: &recipe::Settings, spark_bytes: u64) -> Result<p::ResolvedPlan, p::Refusal> {
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inv = placement::inventory(&model, &input, gpus, sparks, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    recipe::solve(model.cfg(), &inv, s, budgets(gpus, sparks, spark_bytes))
}

/// The engine's allocation tests use the same generated checkpoint and fixed budgets
/// as the planner tests, with the requested wave shape and optional NextN layer.
pub fn staging_case(gpus: usize, record: cuteafd_core::MlaKvLayout, prefill: p::PrefillShape, mtp: bool)
    -> Result<(Ling3Config, p::ResolvedPlan), p::Refusal> {
    let cfg = cfg();
    let mut s = settings(&cfg, 16, 0, 64, record);
    s.pool = Some(cfg.max_position);
    s.prefill = prefill;
    s.mtp_depth = usize::from(mtp);
    Ok((cfg, solve(gpus, 2, &s, 110 * GIB)?))
}

fn owner(plan: &p::ResolvedPlan, id: &str) -> u64 {
    plan.facts.allocations.iter().find(|a| a.id == id).unwrap_or_else(|| panic!("{id} not charged")).bytes
}

#[test]
fn packed_text_charges_every_wave_and_refuses_incompatible_owners() {
    use crate::families::ling3::workspace::{PrefillMembers, RankStep};
    let cfg = cfg();
    let mut s = settings(&cfg, 2, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.mtp_depth = 0;
    s.context = p::Context::pinned(65536);
    let solve_pair = |s: &recipe::Settings| solve(2, 2, s, 110 * GIB);
    let single = solve_pair(&s).unwrap();
    s.prefill_members = PrefillMembers::qualification(2);
    let pair = solve_pair(&s).unwrap();
    for gpu in 0..2 {
        let step = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, 2, s.state).unwrap(), ranks: 2,
            mla: true, context: s.context.maximum, drafter: false };
        for wave in 0..s.prefill.waves {
            let id = format!("ling3.r{gpu}.unit.{wave}");
            assert_eq!(owner(&single, &id), step.unit_bytes(s.prefill.rows).unwrap());
            assert_eq!(owner(&pair, &id), step.total(s.prefill_members.phase(), s.prefill.rows).unwrap());
            assert!(owner(&pair, &id) > owner(&single, &id));
        }
    }
    for bad in [
        recipe::Settings { mtp_depth: 3, ..s.clone() }, recipe::Settings { vision: true, ..s.clone() },
        recipe::Settings { record: cuteafd_core::MlaKvLayout::I4m, ..s.clone() },
        recipe::Settings { slots: 1, ..s },
    ] {
        assert!(solve_pair(&bad).unwrap_err().to_string().contains("Ling packed prefill"));
    }
}

#[test]
fn eager_ready_accounts_for_streams_and_shared_small_requests_without_prefix() {
    let mut request = settings(&cfg(), 4, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
    request.graphs = false;
    request.mtp_depth = 0;
    request.onboard = p::Pin::Exact(0);
    request.prefill = p::PrefillShape { rows: 64, waves: 3 };
    for device in [false, true] {
        request.device_sampling = device;
        let plan = solve(1, 2, &request, 110 * GIB).unwrap();
        let ready = |life: p::Lifetime| life.contains(p::Phase::Ready, plan.facts.phase_order);
        let gpu = p::Location::coordinator(0);
        let small: u64 = plan.facts.allocations.iter().filter(|a| a.location == gpu && ready(a.lifetime)
            && a.view.is_none() && !p::independent_request(a.bytes)).map(|a| a.bytes).sum();
        let charge = |prefix: &str| plan.facts.allowances.iter().filter(|a|
            a.location == gpu && ready(a.lifetime) && a.source.starts_with(prefix)).map(|a| a.bytes).sum::<u64>();
        assert!(small > 0);
        assert_eq!(charge(p::SUB_MIB_POOL_GROUP), small.next_multiple_of(2 << 20) - small);
        assert_eq!(charge("ling3/driver-stream-slabs"), 2 << 20);
        assert_eq!(charge("graph reserve:"), 0);
        assert!(!plan.facts.allocations.iter().any(|a| a.id.ends_with(".kda.marks")));
        let row = plan.phases.iter().find(|r| r.budget == "rtx0" && r.phase == p::Phase::Ready).unwrap();
        p::reconcile_usage(&plan, "rtx0", p::Phase::Ready, row.owned + row.opaque).unwrap();
    }
}

#[test]
fn blas_occupancy_follows_the_shared_target_and_nextn_head() {
    for head in [p::serving::BlasHead::TensorLt, p::serving::BlasHead::Gemm] {
        for depth in [0, 3] {
            let mut s = settings(&cfg(), 16, 20, 64, cuteafd_core::MlaKvLayout::Fp8);
            s.target_head = head;
            s.mtp_depth = depth;
            let plan = solve(2, 2, &s, 110 * GIB).unwrap();
            for rank in [0, 1] {
                let ready = plan.facts.allocations.iter().filter(|a| a.location == p::Location::coordinator(rank)
                    && a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order) && p::serving::is_blas_occupancy(a));
                assert_eq!(ready.clone().filter(|a| a.group.starts_with(p::serving::CUBLAS_HANDLE_OWNER)).count(),
                    usize::from(rank == 1 && head.gemm()));
                assert_eq!(ready.map(|a| a.bytes).sum::<u64>(), u64::from(rank == 1) * ((2 + 64 * u64::from(head.gemm())) << 20));
            }
        }
    }
}

#[test]
fn graphs_off_ready_charges_one_shared_table_tail_per_rank() {
    let mut settings = settings(&cfg(), 16, 20, 64, cuteafd_core::MlaKvLayout::Fp8);
    settings.graphs = false;
    for gpus in [1, 2] {
        for chunks in [0, 17, 128] {
            settings.host_prefix = (chunks != 0).then_some((chunks * (256 << 20), 256 << 20));
            let plan = solve(gpus, 2, &settings, 110 * GIB).unwrap();
            for gpu in 0..gpus {
                let location = p::Location::coordinator(gpu as u8);
                let live = plan.facts.driver_page_tables.iter().filter(|m| m.location == location
                    && m.lifetime.contains(p::Phase::Ready, plan.facts.phase_order));
                let logical = live.clone().map(|m| m.bytes()).sum::<u64>();
                assert_eq!(live.filter(|m| m.backing.starts_with("ling3.host-prefix.")).count() as u64, chunks);
                let tables = plan.items(location).unwrap().into_iter()
                    .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(tables, logical.next_multiple_of(2 << 20));
                eprintln!("Ling graphs off, {gpus} GPU, rank {gpu}, {chunks} chunks, tables {logical} -> {tables}, pool {}", plan.pool_tokens);
            }
        }
    }
}

/// Every KDA/MLA owner is charged per rank from the layout objects, at
/// C64 with 80 retained marks and both verify widths; the two-RTX head split
/// halves each KDA owner and gives each MLA layer one owner.
#[test]
fn owners_bind_exact_layouts_per_rank_and_reconcile() {
    let cfg = cfg();
    for (gpus, rows) in [(1usize, 64u64), (1, 128), (2, 64), (2, 128)] {
        let s = settings(&cfg, 64, 80, rows, cuteafd_core::MlaKvLayout::Fp8);
        let plan = solve(gpus, 2, &s, 110 * GIB).unwrap();
        assert_eq!(owner(&plan, "ling3.head.blas"), cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64);
        assert!(!plan.facts.allocations.iter().any(|a| a.id.ends_with(".hops")));
        assert!(recipe::spark_execution_owners(&plan, 2, 0).is_err(), "no execution receipt from FP8 forecasts");
        let kda = KdaLayout::new(&cfg, gpus, KdaState::F32).unwrap();
        // Six KDA layers x heads/rank x 128 x 128 x 4 per slot.
        assert_eq!(kda.recurrent_slot_bytes().unwrap(), 6 * (4 / gpus as u64) * 128 * 128 * 4);
        for gpu in 0..gpus {
            let graph = cuteafd_loader_placement::placement::graph_reserve::current_envelope_bytes(gpu,
                recipe::PROVISIONAL_GRAPHS[gpus - 1]).unwrap();
            let charged: u64 = plan.facts.allowances.iter().filter(|a| a.location == p::Location::coordinator(gpu as u8)
                && cuteafd_loader_placement::placement::graph_reserve::is_source(&a.source)).map(|a| a.bytes).sum();
            assert_eq!(charged, graph.bytes);
            let at = |name: &str| format!("ling3.r{gpu}.{name}");
            assert_eq!(owner(&plan, &at("kda.state")), 64 * kda.recurrent_slot_bytes().unwrap());
            assert_eq!(owner(&plan, &at("kda.conv")), 64 * kda.conv_slot_bytes().unwrap());
            assert_eq!(owner(&plan, &at("kda.marks")), 80 * kda.slot_bytes().unwrap());
            assert_eq!(owner(&plan, &at("kda.replay")), kda.replay_bytes(rows).unwrap());
            let mla = MlaPages::new(&cfg, gpu, gpus, s.record);
            assert_eq!(mla.layers, if gpus == 1 { 2 } else { 1 });
            let pages = plan.pool_tokens / 64;
            let curve = recipe::mla_curve(mla.page_bytes(), mla.layers, pages);
            assert_eq!(owner(&plan, &at("mla.pages")), curve.at(pages).unwrap());
        }
        assert!(plan.facts.allocations.iter().any(|a| a.id == "ling3.mtp.pages"));
        assert!(plan.facts.allocations.iter().any(|a| a.id.starts_with("ling3.spark1.experts.")));
        // The memory report reconciles: one receipt per Ready owner, views at backing + offset.
        let ready: Vec<_> = plan.facts.allocations.iter()
            .filter(|a| a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order)).cloned().collect();
        let mut address = 0x1000_0000u64;
        let mut bases = std::collections::BTreeMap::new();
        let receipts: Vec<p::Receipt> = ready.iter().filter(|a| a.view.is_none()).map(|allocation| {
            let receipt = p::Receipt { allocation: allocation.clone(), address };
            bases.insert(allocation.id.clone(), address);
            address += allocation.bytes.next_multiple_of(1 << 21);
            receipt
        }).collect::<Vec<_>>().into_iter().chain(ready.iter().filter_map(|a| {
            let view = a.view.as_ref()?;
            Some(p::Receipt { allocation: a.clone(), address: bases[&view.backing] + view.offset })
        })).collect();
        p::reconcile(&plan, p::Phase::Ready, &receipts).unwrap();
        let mut wrong = receipts.clone();
        let state = wrong.iter_mut().find(|r| r.allocation.id == "ling3.r0.kda.state").unwrap();
        state.allocation.bytes += 1;
        assert!(p::reconcile(&plan, p::Phase::Ready, &wrong).is_err());
    }
}

#[test]
fn refusals_name_the_missing_owner() {
    let cfg = cfg();
    // BMS pages stage one 64-row page per request: DECODE_ROWS 128 is refused with its owner named.
    let error = solve(1, 2, &settings(&cfg, 16, 2, 128, cuteafd_core::MlaKvLayout::I4m), 110 * GIB).unwrap_err().to_string();
    assert!(error.contains(cuteafd_core::KV_BMS_STAGING_OWNER) && error.contains("DECODE_ROWS 128"), "{error}");
    let bms = solve(1, 2, &settings(&cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::I4m), 110 * GIB).unwrap();
    assert!(bms.facts.allocations.iter().any(|a| a.id.starts_with("ling3.r0.bms.")));
    // A Spark rank too small for its slices: the capacity refusal names the Spark owners.
    let error = solve(1, 2, &settings(&cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8), 64 << 20).unwrap_err().to_string();
    assert!(error.contains("spark") && error.contains("ling3.spark"), "{error}");
    // An explicit onboarding count beyond the routed layers is refused.
    let mut s = settings(&cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.onboard = p::Pin::Exact(99);
    assert!(solve(1, 2, &s, 110 * GIB).is_err());
    // Without Sparks every routed layer must onboard.
    s.onboard = p::Pin::Exact(3);
    assert!(solve(1, 0, &s, 110 * GIB).is_err());
    s.onboard = p::Pin::Exact(7);
    assert_eq!(solve(1, 0, &s, 110 * GIB).unwrap().decisions.onboard_layers[0].len(), 7);
    // Context-split attention is not an executor.
    let dir = tiny_snapshot(false);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut options = cluster(2, 2);
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Context);
    let report = input.plan(&options).unwrap();
    assert!(!report.fits && report.hints.iter().any(|h| h.what.contains("context")), "{:?}", report.hints);
}

/// EXL3 K4 MUL1 routed experts (the plain package, #515) open beside the FP8
/// core and slice by their own headers.
fn tiny_k4_config() -> Value {
    let mut config = tiny_config();
    config["quantization_config"] = json!({"quant_method": "exl3", "format": "exl3", "bits": 4, "codebook": "mul1",
        "native_quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128], "modules_to_not_convert": []}});
    config
}

#[test]
fn exl3_k4_missing_routed_layer_is_rejected_before_placement() {
    let config = tiny_k4_config();
    let mut tensors = tiny_tensors(true, true);
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let mut catalog = Ling3.read_expert_catalog(dir.path(), &config, None).unwrap().unwrap();
    let manifest = catalog.exl3_mut().unwrap();
    let cfg = Ling3Config::from_hf(&config).unwrap();
    // Warm all resident byte counts before removing an interior layer. Cached
    // layouts must never bypass projection validation on the next plan.
    weights::routed_layers(&cfg, &[], 2, Some(manifest)).unwrap();
    let prefix = "model.layers.4.mlp.experts.";
    manifest.projections.retain(|name, _| !name.starts_with(prefix));
    let err = weights::routed_layers(&cfg, &[], 2, Some(manifest)).unwrap_err();
    assert!(format!("{err:#}").contains("missing EXL3 resident projection"), "{err:#}");

    // Reject the same omission at the checkpoint boundary, with core, shared
    // experts and the native NextN layer still present.
    tensors.retain(|t| !t.0.starts_with(prefix));
    let broken = tempfile::tempdir().unwrap();
    testing::write_snapshot(broken.path(), &config, &tensors, None);
    let err = Ling3.read_expert_catalog(broken.path(), &config, None).unwrap().unwrap_err();
    assert!(format!("{err:#}").contains(&format!("checkpoint lacks {prefix}")), "{err:#}");
}

#[test]
fn exl3_k4_routed_experts_are_accepted_and_sliced_from_headers() {
    let dir = tempfile::tempdir().unwrap();
    let config = tiny_k4_config();
    testing::write_snapshot(dir.path(), &config, &tiny_tensors(true, true), None);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let catalog = input.expert_catalog().unwrap();
    let manifest = catalog.exl3().unwrap();
    assert_eq!(manifest.codebook(), Exl3Codebook::Mul1);
    assert_eq!(manifest.decoder_tiers, vec![4, 5]);
    assert_eq!(manifest.projections.len(), 7 * 16 * 3);
    assert!(manifest.projections.values().all(|p| p.bits == 4));
    assert_eq!(manifest.experts.first_layer, 1);
    assert_eq!(manifest.experts.layers, 8);
    assert_eq!(manifest.experts.draft_stages, 0);
    assert!(catalog.fp8().is_none());
    assert!(catalog.tensor("model.layers.8.mlp.experts.0.gate_proj.weight").is_ok());
    assert_eq!(model.activation(8, false), Some(FfnActivation::SiluFp32Once));
    let inv = placement::inventory(&model, &input, 1, 2, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    for layer in &inv.routed {
        let id = cuteafd_loader_placement::V41Exl3Layer::Backbone(layer.layer);
        for (world, packed) in [(1, layer.whole), (2, layer.halves)] {
            for rank in 0..world {
                let resident = catalog.exl3_spark_residency(id, world, rank).unwrap();
                assert_eq!(resident.tiers, [4]);
                assert_eq!(packed.bytes(), resident.device_arena_layout().unwrap().1 as u64);
            }
        }
        assert_eq!(layer.spark.iter().map(|packed| packed.bytes()).collect::<Vec<_>>(),
            manifest.resident_arena_bytes_all_ranks(id, 2, true).unwrap());
    }
    let s = settings(&cfg(), 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    recipe::solve(model.cfg(), &inv, &s, budgets(1, 2, 110 * GIB)).unwrap();
}

/// Compare the admitted RTX prefix with the packed regions mounted by LingExl3::load.
#[test]
#[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT"]
fn installed_k4_onboarding_matches_decoder_arenas() {
    use cuteafd_loader_placement::{serving_capacity::WeightArenaLayout, V41Exl3Layer::Backbone};
    let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").unwrap();
    let input = PlanInput::open_with_families(std::path::Path::new(&snapshot), crate::FAMILIES).unwrap();
    let catalog = input.expert_catalog().unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let cfg = model.cfg();
    let mut s = settings(cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.mtp_depth = 0;
    s.onboard = p::Pin::Exact(4);
    for gpus in [1, 2] {
        let inv = placement::header_inventory(cfg, &input, false, gpus, 4).unwrap();
        let solved = recipe::solve(cfg, &inv, &s, budgets(gpus, 4, 110 * GIB)).unwrap();
        let placed = recipe::execution(cfg, &inv, &s, &solved).unwrap();
        assert_eq!(placed.onboard_layers, 4);
        for rank in 0..gpus {
            let id = format!("ling3.r{rank}.experts.4");
            let regions = cfg.routed_layers().into_iter().take(4).map(|layer| {
                let resident = catalog.exl3_spark_residency(Backbone(layer), gpus, rank).unwrap();
                assert_eq!(resident.tiers, [4]);
                (layer.to_string(), resident.device_arena_layout().unwrap().1)
            });
            let expected = WeightArenaLayout::new(id.clone(), regions).unwrap().bytes() as u64;
            let peak = placed.tp2.as_ref().map_or(placed.expert_ranges[rank].peak_bytes, |pair| pair.peak_bytes[rank]);
            let mut owners = solved.facts.allocations.iter().filter(|a| a.id == id);
            let admitted = owners.next().unwrap();
            assert!(owners.next().is_none(), "duplicate {id}");
            assert_eq!(admitted.location, p::Location::coordinator(rank as u8));
            assert_eq!(admitted.lifetime, p::Lifetime::RESIDENT);
            eprintln!("TP{gpus} {id}: admitted {}, decoder {expected}", admitted.bytes);
            assert_eq!(admitted.bytes, expected);
            assert_eq!(peak, expected);
        }
    }
}

fn official_snapshot() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required"))
        .join("hub/models--inclusionAI--Ling-3.2-flash/snapshots/e3042e5f03c61d012b1574a0956bb03b16f464fc")
}

/// One plan at the family standard (FP8 MLA records, MTP and vision on,
/// DECODE_ROWS 128 wherever C x 4 reaches it), with a one-line summary.
fn standard_plan(input: &PlanInput, gpus: usize, sparks: usize, concurrency: u64, marks: Option<u64>)
    -> cuteafd_loader_plan::plan::PlanReport {
    let mut options = cluster(gpus, sparks);
    let layout = options.layout.as_mut().unwrap();
    layout.concurrency = concurrency;
    layout.prefix_slots = marks;
    layout.mla_kv = cuteafd_core::MlaKvLayout::Fp8;
    layout.native_mtp_layers = 1;
    layout.decode_rows = if concurrency >= 32 { 128 } else { 64 };
    let report = input.plan(&options).unwrap();
    let memory = report.memory_layout.as_ref();
    eprintln!("{gpus} RTX + {sparks} Sparks C{concurrency} marks {marks:?}: fits {} onboard {:?} pool {} used {:?}",
        report.fits, report.onboard_layers, memory.map_or(0, |m| m.pool_tokens),
        memory.map(|m| m.devices.iter().map(|d| format!("{:.1}/{:.1}", d.used_bytes() as f64 / GIB as f64,
            d.capacity_bytes as f64 / GIB as f64)).collect::<Vec<_>>()));
    report
}

fn refused_naming(report: &cuteafd_loader_plan::plan::PlanReport, owner: &str) -> bool {
    !report.fits && report.hints.iter().any(|h| h.what.contains("placement refused") && h.what.contains(owner))
}

/// The official FP8 release (headers only): the minimum and maximum layouts
/// from bound owners at the family standard, and what the minimum admits.
#[test]
fn installed_ling3_min_and_max_layouts_from_bound_owners() {
    let input = PlanInput::open_with_families(&official_snapshot(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    assert_eq!(model.cfg().mla_layers().len(), 9);
    let inventory = placement::inventory(&model, &input, 2, 6, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    let routed: u64 = inventory.routed.iter().map(|l| l.whole.bytes()).sum();
    assert!((540..560).contains(&(routed / 1_000_000_000)), "FP8 routed experts {routed}");
    let plan = |gpus, sparks, c, marks| standard_plan(&input, gpus, sparks, c, marks);
    // Max: 2 RTX + 6 Sparks holds C64 with 80 device marks at 128 verify rows (MTP and vision on).
    let max = plan(2, 6, 64, Some(80));
    assert!(max.fits && max.sizing_admitted && !max.executable(), "max: {:?}", max.hints);
    assert!(!max.wip_launchable());
    assert_eq!(max.bytes_by_owner["ling3.vision.weights"], 903_927_880);
    assert_eq!(max.bytes_by_owner["ling3.vision.scratch"], 791_153_920);
    assert!(max.bytes_by_owner["ling3.r0.image_uploads"] > 0);
    assert!(max.memory_layout.as_ref().unwrap().pool_tokens >= 2 << 20);
    // Min: one RTX needs five Sparks for the FP8 experts (509 GiB fits on 5x110 GiB Sparks with
    // onboard=0); four Sparks with MTP+vision on 1 RTX refuses naming the Spark expert owner,
    // while 2 RTX + 4 Sparks fits by automatically onboarding the Spark overflow onto the RTX pair.
    let min = plan(1, 5, 16, None);
    assert!(min.fits && min.sizing_admitted && min.onboard_layers == Some(0), "min: {:?}", min.hints);
    assert!(refused_naming(&plan(1, 4, 16, None), "ling3.spark0.experts.{n}"));
    let overflow = plan(2, 4, 16, None);
    assert!(overflow.fits && overflow.sizing_admitted && overflow.onboard_layers.unwrap_or(0) > 0,
        "2 RTX + 4 Sparks FP8 auto must onboard Spark overflow onto 2x RTX: {:?}", overflow.hints);
    // Six Sparks already hold all 68 FP8 layers, so auto keeps 0 onboarded layers at both C16 and
    // C64 with 80 device marks (36.7 GiB of KDA), preserving maximum RTX KV pool.
    assert_eq!(plan(1, 6, 16, None).onboard_layers, Some(0));
    let c64 = plan(1, 6, 64, Some(80));
    assert!(c64.fits && c64.onboard_layers == Some(0), "{:?}", c64.hints);
}

/// The plain EXL3-K4 package (#515), synthesized from the release's own headers
/// (every routed expert as MUL1 K4, the FP8 core and MTP layer byte for byte).
#[test]
fn installed_ling3_k4_package_min_and_max_layouts() {
    let source = PlanInput::open_with_families(&official_snapshot(), crate::FAMILIES).unwrap();
    let cfg = Ling3Config::from_hf(&source.checkpoint().config).unwrap();
    let mut config = source.checkpoint().config.clone();
    let native = config["quantization_config"].clone();
    config["quantization_config"] = json!({"quant_method": "exl3", "format": "exl3", "bits": 4, "codebook": "mul1",
        "native_quantization_config": native});
    let dtype = |dtype: &cuteafd_core::DType| match dtype {
        cuteafd_core::DType::Bf16 => "BF16", cuteafd_core::DType::F32 => "F32", cuteafd_core::DType::F8E4M3 => "F8_E4M3",
        other => panic!("unexpected release dtype {other:?}") };
    let mut tensors = Vec::new();
    for tensor in &source.checkpoint().tensors {
        let name = &tensor.meta.name;
        match weights::part(&cfg, name) {
            Some(weights::Part::Routed { .. }) => {
                if let Some(stem) = name.strip_suffix(".weight") {
                    let [n, k] = tensor.meta.shape[..] else { panic!("{name}") };
                    tensors.extend(testing::exl3_mul1(stem, n, k, 4));
                }
            }
            _ => tensors.push(testing::t(name.clone(), dtype(&tensor.meta.dtype), &tensor.meta.shape)),
        }
    }
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inventory = placement::inventory(&model, &input, 1, 3, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    let routed: u64 = inventory.routed.iter().map(|l| l.whole.bytes()).sum();
    assert!((270..285).contains(&(routed / 1_000_000_000)), "K4 routed experts {routed}");
    let plan = |gpus, sparks, c, marks| standard_plan(&input, gpus, sparks, c, marks);
    // Min: one RTX (about 15 onboarded K4 layers) + two Sparks; one Spark refuses naming its expert owner.
    let min = plan(1, 2, 16, None);
    assert!(min.fits && min.sizing_admitted, "K4 min: {:?}", min.hints);
    assert!(min.onboard_layers.unwrap_or(0) > 0, "1 RTX + 2 Sparks K4 auto must onboard overflow layers");
    assert!(refused_naming(&plan(1, 1, 16, None), "ling3.spark0.experts.{n}"));
    // Automatic onboarding keeps 0 layers wherever Sparks already fit all 68 K4 layers (1 RTX + 4 Sparks),
    // preserving the ~12M KV pool of existing configs while still allowing explicit RTX_EXPERT_LAYERS=N.
    let auto_1x4 = {
        let mut options = cluster(1, 4);
        options.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        let layout = options.layout.as_mut().unwrap();
        layout.native_mtp_layers = 0;
        layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Auto);
        input.plan(&options).unwrap()
    };
    assert!(auto_1x4.fits && auto_1x4.wip_launchable(), "1x4 auto: {:?}", auto_1x4.hints);
    assert_eq!(auto_1x4.onboard_layers, Some(0), "1 RTX + 4 Sparks auto must keep 0 onboarded layers");
    assert!(auto_1x4.memory_layout.as_ref().unwrap().pool_tokens > 10_000_000,
        "1 RTX + 4 Sparks auto must preserve full KV pool, got {}",
        auto_1x4.memory_layout.as_ref().unwrap().pool_tokens);
    let explicit_4 = {
        let mut options = cluster(1, 4);
        options.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        let layout = options.layout.as_mut().unwrap();
        layout.native_mtp_layers = 0;
        layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(4));
        input.plan(&options).unwrap()
    };
    assert!(explicit_4.fits && explicit_4.wip_launchable(), "1x4 explicit 4: {:?}", explicit_4.hints);
    assert_eq!(explicit_4.onboard_layers, Some(4));
    // C64 with 80 device marks needs a third Spark on one RTX; two RTX + four Sparks is the max layout.
    for (gpus, sparks, c, marks) in [(1, 2, 64, Some(80)), (1, 3, 64, Some(80)), (2, 2, 64, Some(80)), (2, 4, 64, Some(80))] {
        plan(gpus, sparks, c, marks);
    }
    let max = plan(2, 4, 64, Some(80));
    assert!(max.fits && max.sizing_admitted, "K4 max: {:?}", max.hints);
    assert!(plan(1, 3, 64, Some(80)).fits);

    // The first served layout: every routed layer on four Sparks. Its workers open their class
    // banks from the role kit, so the deployment names no generic package directory.
    let mut options = cluster(1, 4);
    options.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    let layout = options.layout.as_mut().unwrap();
    layout.native_mtp_layers = 0;
    layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let mut served = input.plan(&options).unwrap();
    assert!(served.fits, "served: {:?}", served.hints);
    let deployment = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 1, speculator: "off".into(),
        peers: (0..4).map(|rank| format!("worker-{rank}:19441")).collect(), ..Default::default() };
    let spec = serde_json::to_value(cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&served, &deployment).unwrap()).unwrap();
    assert_eq!(spec["spark_expert_world"], 4);
    assert_eq!((&spec["prefill_unit_rows"], &spec["prefill_waves"]), (&json!(2752), &json!(3)));
    assert_eq!(spec["artifact_requirements"]["spark_packages"], json!({}));
    assert_eq!(spec["spark_roles"][0]["layers"].as_array().unwrap().len(), 68);
    assert_eq!((&spec["executable"], &spec["wip_launchable"]), (&json!(false), &json!(true)), "Planned: WIP launches only");
    // Layouts served by #768 + #508: 1 or 2 RTX, RTX onboarding (including TP2 and 1-RTX MTP), and official FP8.
    use cuteafd_loader_plan::{plan::MediaMode::Auto, plan::MediaMode::Off};
    for (gpus, sparks, onboard, mtp) in [(1, 4, 1, 0), (1, 4, 1, 1), (2, 4, 0, 0), (2, 4, 2, 0)] {
        let mut options = cluster(gpus, sparks);
        options.vision = Off;
        let layout = options.layout.as_mut().unwrap();
        (layout.native_mtp_layers, layout.onboard) = (mtp, Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(onboard)));
        let report = input.plan(&options).unwrap();
        assert!(report.sizing_admitted && report.wip_launchable(),
            "{gpus} RTX + {sparks} Sparks onboard {onboard} mtp {mtp}: {:?}", report.hints);
        assert_eq!(report.onboard_layers, Some(onboard));
        assert_eq!(report.attention_placement, if gpus == 1 {
            cuteafd_loader_placement::placement::AttentionPlacement::Heads
        } else {
            cuteafd_loader_placement::placement::AttentionPlacement::Layers
        });
    }
    // Layouts serve binds no owners for (2-RTX MTP, vision) stay sizing-only.
    for (gpus, sparks, onboard, mtp, vision) in [(2, 4, 0, 1, Off), (1, 4, 0, 0, Auto)] {
        let mut options = cluster(gpus, sparks);
        options.vision = vision;
        let layout = options.layout.as_mut().unwrap();
        (layout.native_mtp_layers, layout.onboard) = (mtp, Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(onboard)));
        let report = input.plan(&options).unwrap();
        assert!(report.sizing_admitted && !report.wip_launchable(), "{gpus} RTX onboard {onboard} mtp {mtp} vision {vision:?}: {:?}", report.hints);
    }
    // Serve runs BF16 replies however they were asked for, and neither compressed replies nor BMS records.
    use cuteafd_core::{spark_reply::{SparkReplyFormat, SparkReplyFormats}, MlaKvLayout};
    let launchable = |replies, record| {
        let mut options = cluster(1, 4);
        options.vision = Off;
        let layout = options.layout.as_mut().unwrap();
        layout.native_mtp_layers = 0;
        layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        (layout.spark_reply_formats, layout.mla_kv) = (replies, record);
        let report = input.plan(&options).unwrap();
        assert!(report.sizing_admitted, "{replies:?} {record:?}: {:?}", report.hints);
        report.wip_launchable()
    };
    let (bf16, compressed) = (Some(SparkReplyFormat::Bf16), Some(SparkReplyFormat::Fp8));
    let formats = |prefill, decode| SparkReplyFormats { prefill, decode };
    for replies in [formats(None, None), formats(bf16, None), formats(None, bf16), formats(bf16, bf16)] {
        assert!(launchable(replies, MlaKvLayout::Fp8), "{replies:?}");
    }
    for replies in [formats(compressed, None), formats(None, compressed)] {
        assert!(!launchable(replies, MlaKvLayout::Fp8), "{replies:?}");
    }
    for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        assert!(!launchable(SparkReplyFormats::default(), record), "{record:?}");
    }
    // Official FP8 class banks are admitted in deployment alongside EXL3 K4; unknown packages stay refused.
    served.experts.as_mut().unwrap().package = super::PACKAGE_FP8.into();
    let fp8_spec = serde_json::to_value(
        cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&served, &deployment).unwrap()
    ).unwrap();
    assert_eq!(fp8_spec["spark_expert_world"], 4);
    assert_eq!(fp8_spec["artifact_requirements"]["spark_packages"], json!({}));
    served.experts.as_mut().unwrap().package = "ling3:unknown".into();
    let refusal = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&served, &deployment).err().unwrap();
    assert_eq!(refusal.downcast_ref::<cuteafd_loader_placement::plan::experts_core::SparkRecipeRefusal>(),
        Some(&cuteafd_loader_placement::plan::experts_core::SparkRecipeRefusal::UnknownPackage("ling3:unknown".into())));
    // Official FP8 inventory on 2x RTX + 8 Sparks admits with auto=0 (8 Sparks hold all 68 layers)
    // and Layers attention, while 2x RTX + 4 Sparks automatically onboards overflow layers onto 2x RTX.
    let mut fp8_opts = cluster(2, 8);
    fp8_opts.vision = Off;
    let fp8_layout = fp8_opts.layout.as_mut().unwrap();
    fp8_layout.native_mtp_layers = 0;
    fp8_layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Auto);
    let fp8_report = source.plan(&fp8_opts).unwrap();
    assert!(fp8_report.fits && fp8_report.sizing_admitted && fp8_report.wip_launchable(),
        "FP8 2xRTX + 8 Sparks: {:?}", fp8_report.hints);
    assert_eq!(fp8_report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    assert_eq!(fp8_report.onboard_layers, Some(0), "8 Sparks already fit all 68 FP8 layers");
    let mut fp8_overflow = cluster(2, 4);
    fp8_overflow.vision = Off;
    let fp8_ov_layout = fp8_overflow.layout.as_mut().unwrap();
    fp8_ov_layout.native_mtp_layers = 0;
    fp8_ov_layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Auto);
    let fp8_ov_report = source.plan(&fp8_overflow).unwrap();
    assert!(fp8_ov_report.fits && fp8_ov_report.sizing_admitted && fp8_ov_report.wip_launchable(),
        "FP8 2xRTX + 4 Sparks: {:?}", fp8_ov_report.hints);
    assert!(fp8_ov_report.onboard_layers.unwrap_or(0) > 0, "4 Sparks overflow auto-onboards onto 2x RTX");

    // Official FP8 Spark launches admit exact execution & staging owners (not provisional forecasts),
    // and onboarded RTX expert workspace stays fixed at the m80 EXL3 / m64 FP8 brick across PREFILL_ROWS=64 and 2752.
    let release_cfg = Ling3Config::from_hf(&source.checkpoint().config).unwrap();
    for (label, plan_input, is_exl3, prefill_cases) in [
        ("exl3", &input, true, vec![64u64, 2752u64]),
        ("fp8", &source, false, vec![64u64]),
    ] {
        for gpus in [1usize, 2] {
            let sparks = if is_exl3 { 4 } else { 6 };
            let inv = header_inventory(&release_cfg, plan_input, false, gpus, sparks).unwrap();
            for &prefill_rows in &prefill_cases {
                let mut s = settings(&release_cfg, 16, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
                s.mtp_depth = 0;
                s.prefill = p::PrefillShape { rows: prefill_rows, waves: 3 };
                s.onboard = p::Pin::Exact(4);
                s.spark_ingress = if is_exl3 {
                    cuteafd_core::SparkIngress::Bf16
                } else {
                    cuteafd_core::SparkIngress::Fp8K32
                };
                let solved = recipe::solve(&release_cfg, &inv, &s, budgets(gpus, sparks, 110 * GIB)).unwrap();
                let width = (release_cfg.moe_intermediate / gpus) as u64;
                let expected_ws = if is_exl3 {
                    crate::families::ling3::workspace::rtx_exl3_workspace(&release_cfg, width, 1)
                } else {
                    let (scratch, out) = crate::families::ling3::workspace::rtx_fp8_workspace_for(&release_cfg, width);
                    scratch + out
                };
                for gpu in 0..gpus {
                    assert_eq!(recipe::rtx_expert_workspace(&solved, gpu, 4).unwrap(), expected_ws,
                        "{label} TP{gpus} gpu{gpu} prefill={prefill_rows}");
                }
                let spark_owners = recipe::spark_execution_owners(&solved, sparks, 4).unwrap();
                assert_eq!(spark_owners.len(), sparks, "{label} TP{gpus} prefill={prefill_rows}");
            }
        }
    }
}

// Review #1483 R1 findings, one named test each.

/// R1 #1: tying is refused at either level, not only on the wrapper.
#[test]
fn tied_embeddings_are_refused_at_wrapper_and_text_config() {
    for nested in [false, true] {
        let mut config = tiny_config();
        let level = if nested { &mut config["text_config"] } else { &mut config };
        level["tie_word_embeddings"] = json!(true);
        let error = Ling3Config::from_hf(&config).unwrap_err().to_string();
        assert!(error.contains("tie_word_embeddings must be false"), "nested={nested}: {error}");
    }
}

/// R1 #2: a hidden width whose whole, /16 or /128 size equals an expert axis
/// would make the slice axis ambiguous; admission refuses it by name.
#[test]
fn expert_width_aliasing_hidden_is_refused_at_admission() {
    // Whole width (both 256), and the 16-wide tile (4096 / 16 == 256).
    for (hidden, heads, moe) in [(256, 4, 256), (4096, 64, 256)] {
        let mut config = tiny_config();
        config["text_config"]["hidden_size"] = json!(hidden);
        config["text_config"]["num_attention_heads"] = json!(heads);
        config["text_config"]["moe_intermediate_size"] = json!(moe);
        let error = Ling3Config::from_hf(&config).unwrap_err().to_string();
        assert!(error.contains("aliases hidden_size"), "hidden {hidden} moe {moe}: {error}");
    }
    // The release geometry (4096 / 1280) and the tiny one (256 / 512) do not alias.
    Ling3Config::from_hf(&tiny_config()).unwrap();
    Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap())
        .unwrap();
}

/// R1 #3: the step workspace budgets the wider of the shared expert and the
/// dense FFN (only when dense layers exist), split over the coordinator ranks.
#[test]
fn step_workspace_budgets_the_widest_shared_or_dense_ffn() {
    use crate::{families::ling3::workspace::Phase, families::ling3::workspace::RankStep};
    for (shared, dense, first_dense, width) in [(1024, 512, 1, 1024), (256, 512, 1, 512), (256, 4096, 0, 256)] {
        let mut config = tiny_config();
        let text = &mut config["text_config"];
        text["moe_shared_expert_intermediate_size"] = json!(shared);
        text["intermediate_size"] = json!(dense);
        text["first_k_dense_replace"] = json!(first_dense);
        let cfg = Ling3Config::from_hf(&config).unwrap();
        for ranks in [1u64, 2] {
            let kda = KdaLayout::new(&cfg, ranks as usize, KdaState::F32).unwrap();
            let step = RankStep { cfg: &cfg, kda, ranks, mla: false, context: 65_536, drafter: true };
            assert_eq!(step.ffn_width(), width / ranks, "shared {shared} dense {dense} first_dense {first_dense}");
            // The prefill quantizer reads the widest K, the FFN's when it is wider than hidden and KDA.
            let k = [256, kda.channels(), width / ranks].into_iter().max().unwrap();
            assert_eq!(step.projection_scratch(Phase::NATIVE_PREFILL), 4096 * k + 4096 * (k / 128) * 4);
        }
    }
}

/// R1 #4 & #768 R1 #3: two RTX always alternate whole MLA layers (explicit Heads refused),
/// while one RTX keeps whole-owned layers (explicit Layers refused rather than rewritten to Heads).
#[test]
fn explicit_heads_attention_on_two_rtx_is_refused() {
    let dir = tiny_snapshot(false);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut options = cluster(2, 2);
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads);
    let report = input.plan(&options).unwrap();
    assert!(!report.fits && report.hints.iter().any(|h| h.what.contains("alternating whole layers")),
        "{:?}", report.hints);
    for requested in [None, Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers)] {
        options.attention_placement = requested;
        let report = input.plan(&options).unwrap();
        assert!(report.fits, "{requested:?}: {:?}", report.hints);
        assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    }
    // One RTX accepts automatic and explicit Heads, and fails closed on explicit Layers.
    let mut options = cluster(1, 2);
    for requested in [None, Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads)] {
        options.attention_placement = requested;
        let report = input.plan(&options).unwrap();
        assert!(report.fits, "{requested:?}: {:?}", report.hints);
        assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Heads);
    }
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    let refused = input.plan(&options).unwrap();
    assert!(!refused.fits && refused.hints.iter().any(|h| h.what.contains("layers") && h.what.contains("two")),
        "{:?}", refused.hints);
}

/// #768 R1 #4: native serving admission distinguishes coordinator exported decode shapes (64/128)
/// from Spark export ceilings (m80 EXL3 / m64 FP8) and applies compressed-reply restrictions only
/// when Sparks actually serve.
#[test]
fn native_serving_admission_checks_coordinator_shapes_and_spark_only_replies() {
    use cuteafd_core::spark_reply::{SparkReplyFormat, SparkReplyFormats};
    let exl3_dir = tempfile::tempdir().unwrap();
    let exl3_cfg = tiny_k4_config();
    testing::write_snapshot(exl3_dir.path(), &exl3_cfg, &tiny_tensors(false, true), None);
    let fp8_dir = tiny_snapshot(false);

    let compressed_prefill = SparkReplyFormats { prefill: Some(SparkReplyFormat::Fp8), decode: None };
    let compressed_decode = SparkReplyFormats { prefill: None, decode: Some(SparkReplyFormat::Nvfp4) };

    for (label, path) in [("fp8", fp8_dir.path()), ("exl3", exl3_dir.path())] {
        let input = PlanInput::open_with_families(path, crate::FAMILIES).unwrap();
        let plan_report = |gpus: usize, sparks: usize, decode_rows: u32, concurrency: u64, replies: SparkReplyFormats| {
            let mut options = cluster(gpus, sparks);
            // Text-only checkpoints must remain launchable with the default automatic vision policy.
            options.vision = cuteafd_loader_plan::plan::MediaMode::Auto;
            options.decode_rows = Some(decode_rows);
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = 0;
            layout.concurrency = concurrency;
            layout.decode_rows = decode_rows;
            layout.spark_reply_formats = replies;
            layout.onboard = Some(if sparks == 0 {
                cuteafd_loader_placement::placement::OnboardSetting::All
            } else {
                cuteafd_loader_placement::placement::OnboardSetting::Layers(0)
            });
            input.plan(&options).unwrap()
        };

        for gpus in [1usize, 2] {
            // All-local (0 Sparks): compressed replies do not reject admission; 64 and 128 are exported,
            // while non-exported shapes < 64 (32, 48) size but stay sizing-only and 65..127 (72, 80, 96) fail check_record.
            for replies in [SparkReplyFormats::default(), compressed_prefill, compressed_decode] {
                for (rows, conc) in [(64u32, 16u64), (128, 32)] {
                    let report = plan_report(gpus, 0, rows, conc, replies);
                    assert!(report.sizing_admitted && report.wip_launchable(),
                        "{label} {gpus}xRTX local m{rows} {replies:?}: {:?}", report.hints);
                }
            }
            for sub_export in [32u32, 48] {
                let report = plan_report(gpus, 0, sub_export, 16, SparkReplyFormats::default());
                assert!(report.sizing_admitted && !report.wip_launchable(),
                    "{label} {gpus}xRTX local m{sub_export} is not an exported coordinator decode shape");
            }
            for mid_unexported in [72u32, 80, 96] {
                let report = plan_report(gpus, 0, mid_unexported, 32, SparkReplyFormats::default());
                assert!(!report.sizing_admitted && !report.wip_launchable(),
                    "{label} {gpus}xRTX local m{mid_unexported} must be refused");
            }

            // Spark-served: compressed replies are rejected, only coordinator-exported 64 fits both
            // coordinator and Spark contracts, non-exported shapes (<64 and 65..=80) are rejected,
            // and wide 128 sizes but exceeds Spark export ceilings (m80 EXL3 / m64 FP8).
            let spark64 = plan_report(gpus, 2, 64, 16, SparkReplyFormats::default());
            assert!(spark64.sizing_admitted && spark64.wip_launchable(),
                "{label} {gpus}xRTX spark m64: {:?}", spark64.hints);
            for replies in [compressed_prefill, compressed_decode] {
                let report = plan_report(gpus, 2, 64, 16, replies);
                assert!(report.sizing_admitted && !report.wip_launchable(),
                    "{label} {gpus}xRTX spark compressed {replies:?}: {:?}", report.hints);
            }
            for sub_export in [32u32, 48] {
                let report = plan_report(gpus, 2, sub_export, 16, SparkReplyFormats::default());
                assert!(report.sizing_admitted && !report.wip_launchable(),
                    "{label} {gpus}xRTX spark m{sub_export} must not be native-serving-admitted");
            }
            for mid_unexported in [72u32, 80] {
                let report = plan_report(gpus, 2, mid_unexported, 32, SparkReplyFormats::default());
                assert!(!report.sizing_admitted && !report.wip_launchable(),
                    "{label} {gpus}xRTX spark m{mid_unexported} must be refused");
            }
            let spark128 = plan_report(gpus, 2, 128, 32, SparkReplyFormats::default());
            assert!(spark128.sizing_admitted && !spark128.wip_launchable(),
                "{label} {gpus}xRTX spark m128 must exceed Spark export ceiling: {:?}", spark128.hints);
        }
    }
}

/// R1 #5: a capacity witness names only owners live in the failing phase, and
/// marks owners only some candidates charge (onboarding/Spark homes) as such.
#[test]
fn capacity_witness_names_phase_live_owners_and_marks_choice_owners() {
    let cfg = cfg();
    let s = settings(&cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    let capacity = |refusal: p::Refusal| match refusal {
        p::Refusal::FullContextShortfall { limiting, .. } => *limiting,
        other => other,
    };
    let refusal = capacity(solve(1, 2, &s, 64 << 20).unwrap_err());
    let p::Refusal::Capacity { budget, phase, owners, .. } = refusal else { panic!("{refusal:?}") };
    assert!(budget.starts_with("spark"), "{budget}");
    assert!(!owners.is_empty());
    // Every Spark expert slice is count-indexed by the onboarding choice.
    assert!(owners.iter().any(|o| o.starts_with("ling3.spark0.experts.{n}") && o.ends_with("(if selected)")),
        "{owners:?}");
    // MTP owners exist only from DraftLoad; a Load-phase witness never names them.
    if phase == p::Phase::Load {
        assert!(owners.iter().all(|o| !o.contains(".mtp.")), "{phase:?}: {owners:?}");
    }
    // A coordinator witness before DraftLoad: shrink the RTX until Load fails.
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inv = placement::inventory(&model, &input, 1, 2, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    let mut tight = budgets(1, 2, 110 * GIB);
    let context = cuteafd_loader_placement::placement::ArchContext::coordinator(96 * GIB, None).context_bytes;
    tight[0] = recipe::planned_budget(0, context + cuteafd_loader_placement::placement::reserve::gpu("ling3") + (1 << 20));
    let mut pinned = s.clone();
    pinned.pool = Some(512);
    let refusal = capacity(recipe::solve(&cfg, &inv, &pinned, tight).unwrap_err());
    let p::Refusal::Capacity { budget, phase, owners, .. } = refusal else { panic!("{refusal:?}") };
    assert_eq!((budget.as_str(), phase), ("rtx0", p::Phase::Load), "{owners:?}");
    assert!(owners.iter().all(|o| !o.contains(".mtp.") && !o.contains("graphs")), "{owners:?}");
    assert!(owners.iter().any(|o| !o.ends_with("(if selected)")), "{owners:?}");
}

/// R1 #7: a malformed layer count or overflowing widths are named errors,
/// checked before any per-layer schedule is allocated.
#[test]
fn malformed_geometry_is_a_named_error_before_allocation() {
    let mut config = tiny_config();
    config["text_config"]["num_hidden_layers"] = json!(u64::MAX / 2);
    let error = Ling3Config::from_hf(&config).unwrap_err().to_string();
    assert!(error.contains("entries for"), "{error}");
    let mut config = tiny_config();
    config["text_config"]["num_attention_heads"] = json!(u64::MAX / 4);
    let error = Ling3Config::from_hf(&config).unwrap_err().to_string();
    assert!(error.contains("KDA width"), "{error}");
    let mut config = tiny_config();
    config["text_config"]["mrope_section"] = json!([u64::MAX, 2]);
    let error = Ling3Config::from_hf(&config).unwrap_err().to_string();
    assert!(error.contains("mrope_section"), "{error}");
    let mut config: Value = serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap();
    config["vision_config"]["spatial_merge_size"] = json!(u64::MAX / 2);
    let error = format!("{:#}", Ling3Config::from_hf(&config).unwrap_err());
    assert!(error.contains("spatial_merge_size"), "{error}");
}

/// The scheduler can begin the third unit before committing the first. Each
/// needs a private launch-row and slot-table slice until its page seals finish.
#[test]
fn bms_interleaved_prefill_charges_every_live_wave() {
    use cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape;
    let cfg = cfg();
    for record in [cuteafd_core::MlaKvLayout::I4m, cuteafd_core::MlaKvLayout::I4mRopeI8] {
        for fp8 in [false, true] {
            let prefill = prefill_shape(2, prefill_limits_for(2, fp8), Default::default()).unwrap();
            assert_eq!(prefill.waves, 3);
            let mut s = settings(&cfg, 16, 2, 64, record);
            s.prefill = p::PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };
            s.mtp_depth = 0;
            let plan = solve(2, 2, &s, 110 * GIB).unwrap();
            for gpu in 0..2 {
                let bytes = |name| owner(&plan, &format!("ling3.r{gpu}.bms.{name}"));
                assert_eq!(bytes(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER), prefill.span_rows * 512 * 2);
                assert_eq!(bytes(cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER), (64 + prefill.span_rows) * 4);
                assert_eq!(bytes(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), (16 + prefill.span_rows / 64) * 16);
                assert_eq!(owner(&plan, &format!("ling3.r{gpu}.mla.open_marks")), 2 * 64 * 512 * 2);
                // Open pages belong to requests, regardless of wave depth.
                assert_eq!(bytes(cuteafd_core::KV_BMS_STAGING_OWNER), 16 * 64 * 512 * 2);
            }
        }
    }
}

/// R1 #8: with BMS records and native MTP, the NextN layer carries its own
/// staging and seal owners on the head GPU for the draft lifetime.
#[test]
fn bms_with_mtp_charges_the_draft_layers_private_owners() {
    let cfg = cfg();
    for gpus in [1usize, 2] {
        let s = settings(&cfg, 16, 2, 64, cuteafd_core::MlaKvLayout::I4m);
        let plan = solve(gpus, 2, &s, 110 * GIB).unwrap();
        // The target splits two MLA layers, the drafter owns one.
        let expected = |layers: u64, launch_rows: u64| [
            (cuteafd_core::KV_BMS_STAGING_OWNER, 16 * layers * 64 * 512 * 2),
            (cuteafd_core::KV_BMS_SEAL_LIST_OWNER, (16 + launch_rows / 64) * 16),
            (cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, launch_rows * 512 * 2),
            (cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, (64 + launch_rows) * 4),
        ];
        for gpu in 0..gpus {
            for (name, bytes) in expected(2 / gpus as u64, 2 * 1024) {
                let id = format!("ling3.r{gpu}.bms.{name}");
                assert_eq!(owner(&plan, &id), bytes, "{id}");
            }
        }
        assert_eq!(plan.facts.allocations.iter().filter(|a| a.id.contains(".bms.")).count(), (gpus + 1) * 4);
        for (name, bytes) in expected(1, 64) {
            let id = format!("ling3.mtp.bms.{name}");
            let allocation = plan.facts.allocations.iter().find(|a| a.id == id)
                .unwrap_or_else(|| panic!("{id} not charged"));
            assert_eq!(allocation.bytes, bytes, "{id}");
            assert_eq!(allocation.location, p::Location::coordinator(placement_head(gpus)));
            assert_eq!(allocation.lifetime.first, p::Phase::DraftLoad);
        }
        let mut off = s.clone();
        off.mtp_depth = 0;
        let plan = solve(gpus, 2, &off, 110 * GIB).unwrap();
        assert!(plan.facts.allocations.iter().all(|a| !a.id.starts_with("ling3.mtp.")));
    }
}

/// The drafter pins one buffer per plane the host writes, each mapped once on the GPU, and pins
/// nothing without the drafter.
#[test]
fn the_drafter_charges_each_pinned_upload_and_its_mapping() {
    let mut s = settings(&cfg(), 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    let charged = |s: &recipe::Settings| solve(1, 2, s, 110 * GIB).unwrap().facts.allocations.into_iter()
        .filter(|a| a.id.starts_with("ling3.mtp.uploads.")).collect::<Vec<_>>();
    let plan = solve(1, 2, &s, 110 * GIB).unwrap();
    let uploads = charged(&s);
    let pages = s.context.maximum / 64;
    assert_eq!(uploads.iter().map(|a| (a.id.trim_start_matches("ling3.mtp.uploads."), a.bytes)).collect::<std::collections::BTreeMap<_, _>>(),
        [("tokens", 64 * 4), ("mla.slots", 64 * 8), ("positions", 64 * 24), ("page_table", 64 * pages * 4),
            ("seqlens", 64 * 4), ("cu_seqlens", 65 * 4)].into());
    for upload in &uploads {
        assert_eq!((upload.location, upload.lifetime.first), (p::Location::PINNED, p::Phase::DraftLoad), "{}", upload.id);
        let mapped = plan.facts.driver_page_tables.iter().filter(|m| m.backing == upload.id)
            .map(|m| (m.location, m.mapped_bytes)).collect::<Vec<_>>();
        assert_eq!(mapped, [(p::Location::coordinator(0), upload.bytes)], "{}", upload.id);
    }
    s.mtp_depth = 0;
    assert!(charged(&s).is_empty());
}

fn placement_head(gpus: usize) -> u8 { crate::families::ling3::weights::head_rank(gpus) as u8 }

#[test]
fn ling_k4_layer_rotation_catalog_and_residency_agree() {
    use crate::families::ling3::routed::*;
    use cuteafd_loader_placement::V41Exl3Layer::Backbone;
    let dir = tempfile::tempdir().unwrap();
    let config = tiny_k4_config();
    testing::write_snapshot(dir.path(), &config, &tiny_tensors(true, true), None);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let catalog = input.expert_catalog().unwrap();
    let manifest = catalog.exl3().unwrap();
    let cfg = Ling3Config::from_hf(&config).unwrap();
    let layers = (1..8).collect::<Vec<_>>();
    for world in 1..=4 {
        for &layer in &layers {
            let bytes = manifest.resident_arena_bytes_all_ranks(Backbone(layer), world, true).unwrap();
            for rank in 0..world {
                let slice = crate::families::ling3::routed::layer_slice(&cfg, layer, world, rank).unwrap();
                let resident = manifest.balanced_residency(Backbone(layer), world, rank).unwrap();
                assert_eq!(resident.ling_slice, Some(slice));
                assert_eq!((resident.intermediate_start, resident.intermediate), (slice.first, slice.width));
                assert!(resident.unit_map.is_none());
                assert_eq!(resident.projection_counts, vec![[16; 3]]);
                assert_eq!(resident.tiers, [4]);
                let payload = 16 * 256 * slice.width / 2;
                assert_eq!(resident.buffers[0].bytes, 2 * payload);
                assert_eq!(resident.buffers[1].bytes, payload);
                assert!(resident.buffers.iter().all(|b| !b.name.starts_with("tier1")));
                let (_, arena) = resident.device_arena_layout().unwrap();
                assert_eq!(arena as u64, bytes[rank]);
                assert_eq!(resident.buffers[2].bytes, 16 * 256 * 2);
                assert_eq!(resident.buffers[5].bytes, 16 * slice.width * 6);
                for load in &resident.loads {
                    let source = catalog.exl3_tensor_slice_for_ling(&load.tensor, slice).unwrap();
                    assert_eq!(source.bytes(), load.bytes);
                    let down = load.tensor.contains(".down_proj.");
                    let suffix = load.tensor.rsplit_once('.').unwrap().1;
                    let expected_offset = match suffix {
                        "trellis" if down => slice.first / 16 * (256 / 16) * 128,
                        "trellis" => slice.first / 16 * 128,
                        "suh" if down => slice.first * 2,
                        "svh" if !down => slice.first * 2,
                        _ => 0,
                    };
                    assert_eq!(source.column_start_bytes, expected_offset);
                }
                // Existing repo header fixture; test bounded raw source read, not numerical fidelity.
                let name = &resident.loads[0].tensor;
                let source = catalog.exl3_tensor_slice_for_ling(name, slice).unwrap();
                let mut bytes = vec![0u8; source.bytes()];
                let mut scratch = vec![0u8; source.scratch_bytes()];
                assert_eq!(catalog.read_exl3_tensor_into_slice(name, slice, &mut bytes, &mut scratch).unwrap(), source.bytes());
                for wrong_world in [world, 4] {
                    assert!(catalog.exl3_tensor_slice(name, wrong_world, rank).is_err());
                    assert!(catalog.exl3_tensor_bytes(name, wrong_world, rank).is_err());
                    assert!(catalog.read_exl3_tensor_into(name, wrong_world, rank, &mut bytes, &mut scratch).is_err());
                }
                assert!(catalog.device_tensor_bytes(name, Some(rank)).is_err());
                assert!(catalog.read_device_tensor_into(name, Some(rank), &mut bytes, &mut scratch).is_err());
                let mut bad = slice;
                bad.class = if slice.class == LingRoutedClass::Once0 { LingRoutedClass::Post10 } else { LingRoutedClass::Once0 };
                assert!(catalog.exl3_tensor_slice_for_ling(name, bad).is_err());
                let other = crate::families::ling3::routed::layer_slice(&cfg, if layer == 1 { 2 } else { 1 }, world, rank).unwrap();
                assert!(catalog.exl3_tensor_slice_for_ling(name, other).is_err());
                let mut unbound = manifest.balanced_residency(Backbone(layer), world, rank).unwrap();
                unbound.ling_slice = None;
                assert!(unbound.scratch_bytes(&catalog).is_err());
            }
        }
    }
    // Push metadata consumers also require the same typed bound descriptor.
    use cuteafd_loader_placement::{push_load::builder::Builder, push_load::builder::Destination};
    let resident = manifest.balanced_residency(Backbone(6), 3, 0).unwrap();
    let slice = resident.ling_slice.unwrap();
    let (offsets, arena_bytes) = resident.device_arena_layout().unwrap();
    let target = Destination { rank: 0, offset: 0, bytes: arena_bytes as u64 };
    let mut actual = Builder::new(dir.path(), vec![arena_bytes as u64]);
    actual.exl3_residency(&catalog, &resident, &offsets, target).unwrap();
    let mut expected = Builder::new(dir.path(), vec![arena_bytes as u64]);
    for load in &resident.loads {
        let s = catalog.exl3_tensor_slice_for_ling(&load.tensor, slice).unwrap();
        for &(buffer, relative) in &load.destinations {
            let dst = Destination { offset: (offsets[buffer] + relative) as u64, bytes: load.bytes as u64, ..target };
            expected.rows(&Builder::v41_source(&catalog, &load.tensor).unwrap(), s.column_start_bytes as u64,
                s.rows as u32, s.selected_row_bytes as u32, s.source_row_bytes as u64,
                s.selected_row_bytes as u64, dst).unwrap();
        }
    }
    assert_eq!(serde_json::to_vec(&actual.finish().unwrap().plan).unwrap(),
        serde_json::to_vec(&expected.finish().unwrap().plan).unwrap());
    let mut bad = manifest.balanced_residency(Backbone(6), 3, 0).unwrap();
    bad.world = 4;
    assert!(Builder::new(dir.path(), vec![arena_bytes as u64])
        .exl3_residency(&catalog, &bad, &offsets, target).is_err());
    bad.world = 3;
    bad.ling_slice = None;
    assert!(Builder::new(dir.path(), vec![arena_bytes as u64])
        .exl3_residency(&catalog, &bad, &offsets, target).is_err());

    assert!(cuteafd_loader_placement::plan::experts_core::spark_serving_recipe("ling3:exl3-k4", 512, 3).is_err());
}

#[test]
fn tiny_ling_catalog_does_not_authorize_official_packages() {
    use crate::plan::experts::ling::{LingHome, checkpoint_ling_bank_recipe};
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let layers = cfg().routed_layers();
    let error = checkpoint_ling_bank_recipe(input.checkpoint(), LingHome::default(),
        LingHome { world: 2, layers: &layers }).unwrap_err();
    assert!(error.to_string().contains("Ling packages require"), "{error:#}");
    assert!(cuteafd_loader_placement::plan::experts_core::spark_serving_recipe("ling3:fp8", 512, 2).is_err());
}

#[test]
fn serving_breakdown_names_all_owners_and_reserves_only_the_selected_sampler() {
    use cuteafd_core::memory_policy::DeviceKind;
    let mut s = settings(&cfg(), 16, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.mtp_depth = 0;
    for device_sampling in [true, false] {
        s.device_sampling = device_sampling;
        let plan = solve(1, 4, &s, 110 * GIB).unwrap();
        for budget in &plan.budgets {
            let location = budget.locations[0];
            let kind = match location.device {
                p::Device::Coordinator(_) => DeviceKind::Gpu,
                p::Device::Spark(_) => DeviceKind::Spark,
                p::Device::Host => continue,
            };
            let items = plan.items_at(location, p::Phase::Growth).unwrap();
            let owners = cuteafd_loader_placement::placement::reserve::breakdown(&budget.id, kind, budget.physical_bytes, budget.headroom, &items);
            assert_eq!(owners.other_bytes, 0, "{}", budget.id);
        }
        assert_eq!(owner(&plan, "selector.output"), 64 * 12);
        assert_eq!(owner(&plan, "selector.landing"), 64 * 12);
        assert_eq!(plan.facts.allocations.iter().any(|a| a.id.starts_with("selector.sampler.")), device_sampling);
    }
}

#[test]
fn ling3_reserve_overrides_keep_physical_allowances_and_drop_provisional_spark_reserve() {
    use cuteafd_core::memory_policy::MemoryPolicy;
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inv = placement::inventory(&model, &input, 1, 2, cuteafd_loader_plan::plan::MediaMode::Auto).unwrap();
    let settings = recipe::Settings {
        context: p::Context::pinned(4096), pool: Some(4096), target: None, slots: 4, marks: 8,
        prefill_members: Default::default(),
        device_sampling: true, target_head: p::serving::BlasHead::TensorLt,
        decode_rows: 64, prefill: p::PrefillShape { rows: 256, waves: 1 },
        record: cuteafd_core::MlaKvLayout::Bf16, state: KdaState::F32, onboard: p::Pin::Exact(0),
        mtp_depth: 3, vision: false, graphs: true, graph_buckets: BucketsMode::Auto, host_prefix: None,
        replies: Default::default(), spark_ingress: cuteafd_core::SparkIngress::Bf16,
        weight_limit: None, peer_diagnostics: false,
    };
    let baseline = recipe::solve(model.cfg(), &inv, &settings, budgets(1, 2, 110 * GIB)).unwrap();
    assert!(baseline.facts.allowances.iter().any(|a|
        a.source.contains("ling3 provisional Spark execution owners")));
    assert!(baseline.facts.allowances.iter().any(|a|
        cuteafd_loader_placement::placement::graph_reserve::is_source(&a.source)));
    let expected_slabs: Vec<_> = baseline.facts.allowances.iter()
        .filter(|a| a.source.starts_with("ling3/driver-stream-slabs")).cloned().collect();
    assert!(!expected_slabs.is_empty());
    let expected_pooled: Vec<_> = baseline.facts.allowances.iter()
        .filter(|a| a.source.starts_with(p::SUB_MIB_POOL_GROUP)).cloned().collect();
    assert!(!expected_pooled.is_empty());
    // SPARK_RESERVE replaces Ling3's provisional Spark execution allowance while
    // GPU_RESERVE keeps its stream slabs, pooled sub-MiB rounding, and graph reserve.
    for reserve in [0u64, 256 << 20] {
        let plan = MemoryPolicy { gpu_reserve: Some(reserve), spark_reserve: Some(reserve), ..Default::default() }
            .scoped(|| recipe::solve(model.cfg(), &inv, &settings, budgets(1, 2, 110 * GIB)).unwrap());
        assert!(!plan.facts.allowances.iter().any(|a|
            a.source.contains("ling3 provisional Spark execution owners")),
            "provisional Spark allowance must be dropped under SPARK_RESERVE={reserve}");
        assert!(plan.facts.allowances.iter().any(|a|
            cuteafd_loader_placement::placement::graph_reserve::is_source(&a.source)),
            "graph reserve must persist under GPU_RESERVE={reserve}");
        let actual_slabs: Vec<_> = plan.facts.allowances.iter()
            .filter(|a| a.source.starts_with("ling3/driver-stream-slabs")).cloned().collect();
        assert_eq!(actual_slabs, expected_slabs, "stream slabs must persist under GPU_RESERVE={reserve}");
        let actual_pooled: Vec<_> = plan.facts.allowances.iter()
            .filter(|a| a.source.starts_with(p::SUB_MIB_POOL_GROUP)).cloned().collect();
        assert_eq!(actual_pooled, expected_pooled, "pooled rounding must persist under GPU_RESERVE={reserve}");
        assert_eq!(plan.budgets[0].headroom, reserve);
    }
}

#[test]
fn worker_transport_matches_admission_once_per_rank() {
    let release = Ling3Config::from_hf(&serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap();
    let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
        slot_bytes: 8 << 20, alignment: 4096 };
    for ranks in [2, 3, 4] {
        let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: vec![], spark_layers: release.routed_layers(),
            spark_ranks: ranks, prefill_lanes: 1 };
        for (capacity, expected) in [(64, [134_217_728, 528_384, 256, 384]),
            (2752, [363_823_104, 22_720_512, 11_008, 11_136])] {
            let endpoint = cuteafd_core::SparkEndpoint { capacity, ring_depth: None,
                ingress: cuteafd_core::SparkIngress::Bf16, partial_reply_bytes: None };
            for rank in 0..ranks {
                let owners = recipe::worker_transport(&working, rank, recipe::geometry(&release), &[endpoint], rings).unwrap();
                assert_eq!(owners.map(|(_, bytes)| bytes), expected);
            }
            let mut s = settings(&cfg(), 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
            s.prefill.rows = u64::from(capacity);
            let plan = solve(1, ranks, &s, 110 * GIB).unwrap();
            for rank in 0..ranks {
                let prefix = format!("ling3.spark{rank}.io.");
                assert_eq!(plan.facts.allocations.iter().filter(|a| a.id.starts_with(&prefix)).count(), 4);
            }
        }
    }
}

#[test]
fn tp2_peer_charges_each_wave_and_decode_slot_and_one_abort_word() {
    let mut s = settings(&cfg(), 16, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.prefill = p::PrefillShape { rows: 2752, waves: 3 };
    s.peer_diagnostics = true;
    let plan = solve(2, 2, &s, 110 * GIB).unwrap();
    for rank in 0..2 {
        let id = format!("ling3.r{rank}.peer");
        let slot = 2752 * 256 * 4;
        assert_eq!(owner(&plan, &format!("{id}.recv")), 8 * slot);
        assert_eq!(owner(&plan, &format!("{id}.control")), 256);
        assert_eq!(owner(&plan, &format!("{id}.abort")), 256);
        assert!(owner(&plan, &format!("{id}.progress")) >= 256);
        let tail = plan.facts.allocation_granularity.iter().find(|o| o.id == format!("{id}.recv.tail")).unwrap();
        assert_eq!(tail.requests(), vec![slot; 8]);
        let gpu = p::Location::coordinator(rank);
        p::assert_pooled_small_rounding(&plan, gpu);
        assert_eq!(p::assert_tails_bind(&plan, &[&tail.id], gpu), 8 * ((4 << 20) - slot));
    }
}

#[test]
fn tp2_stream_slabs_charge_peer_abort_stream_on_both_coordinator_gpus() {
    let dir = tiny_snapshot(false);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let c = cfg();
    // Exact live stream counts per GPU across 1x/2x RTX, 0/4 Sparks, host prefix off/on.
    assert_eq!(recipe::live_streams(1, 0, 4, true), 6);
    assert_eq!(recipe::live_streams(1, 0, 4, false), 4);
    assert_eq!(recipe::live_streams(1, 0, 0, true), 5);
    assert_eq!(recipe::live_streams(2, 0, 4, true), 7);
    assert_eq!(recipe::live_streams(2, 1, 4, true), 6);
    assert_eq!(recipe::live_streams(2, 0, 4, false), 5);
    assert_eq!(recipe::live_streams(2, 1, 4, false), 4);
    assert_eq!(recipe::live_streams(2, 0, 0, true), 6);
    assert_eq!(recipe::live_streams(2, 1, 0, true), 6);
    // In 2x RTX + 4 Sparks + host prefix, GPU 1 crosses the 5 -> 6 stream slab boundary (4 MiB).
    let inv = header_inventory(&c, &input, false, 2, 4).unwrap();
    let mut s = settings(&c, 16, 4, 64, cuteafd_core::MlaKvLayout::Fp8);
    s.host_prefix = Some((64 << 20, 16 << 20));
    let contract = recipe::contract(&c, &inv, &s, 1024).unwrap();
    for (gpu, expected_streams, expected_mib) in [(0usize, 7u64, 4u64), (1, 6, 4)] {
        let allowance = contract.components.iter().find_map(|component| match &component.kind {
            p::ComponentKind::PhysicalAllowance(a) if a.location == p::Location::coordinator(gpu as u8)
                && a.source.starts_with("ling3/driver-stream-slabs/") => Some(a),
            _ => None,
        }).unwrap_or_else(|| panic!("missing stream-slab allowance for gpu {gpu}"));
        assert!(allowance.source.contains(&format!("({expected_streams} live streams)")), "{}", allowance.source);
        assert_eq!(allowance.bytes, expected_mib << 20, "gpu {gpu}");
    }
}

#[test]
fn cache_geometry_matches_record_and_replay_admission() {
    use cuteafd_core::MlaKvLayout::{Fp8, I4m, I4mRopeI8};
    use cuteafd_loader_placement::family_options::KdaStateStorage;
    let dir = tiny_snapshot(true);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for ranks in [1, 2] {
        for (record, rows, supported) in [
            (I4m, 64, true), (I4mRopeI8, 64, true), (Fp8, 128, true), (Fp8, 32, true),
            (I4m, 128, false), (I4mRopeI8, 128, false), (Fp8, 96, false),
        ] {
            let mut options = cluster(ranks, 0);
            options.decode_rows = Some(rows);
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = 1;
            layout.concurrency = 32;
            layout.mla_kv = record;
            layout.kda_state = KdaStateStorage::Bf16;
            let report = input.plan(&options).unwrap();
            let cache = report.cache_requirements.unwrap();
            assert_eq!(report.sizing_admitted, supported, "{record} {rows}: {:?}", report.hints);
            if !supported {
                assert!(cache.target_only_layouts.is_empty());
                assert_eq!(cache.unavailable_layouts.len(), 2);
                continue;
            }
            assert!(cache.unavailable_layouts.is_empty());
            let geometry = cache.target_only_layouts.iter().find(|g| g.ranks.len() == ranks).unwrap();
            let memory = report.memory_layout.unwrap();
            for (rank, cost) in geometry.ranks.iter().enumerate() {
                let bytes = |group| memory.devices[rank].items.iter().find(|i| i.group == group).unwrap().bytes;
                let state = bytes("KDA recurrent state (CONCURRENCY slots)") + bytes("KDA short-conv state (CONCURRENCY slots)");
                assert_eq!(cost.active_state_per_sequence_bytes * u64::from(cache.state_slots), state);
                assert_eq!(cost.speculative_replay_bytes, bytes("KDA verify replay records (DECODE_ROWS)"));
                let mla = MlaPages::new(&cfg(), rank, ranks, record);
                assert_eq!(cost.persistent_unit_bytes, mla.page_bytes());
            }
        }
    }
}

#[test]
fn installed_ling3_vision_charges_only_the_selected_rank_and_refuses_one_byte_short() {
    use cuteafd_loader_plan::plan::MediaMode;
    let input = PlanInput::open_with_families(&official_snapshot(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let cfg = model.cfg();
    let inventory = |mode| placement::inventory(&model, &input, 2, 6, mode);
    let inv = inventory(MediaMode::Auto).unwrap();
    let mut request = settings(cfg, 16, 0, 64, cuteafd_core::MlaKvLayout::Fp8);
    request.onboard = p::Pin::Exact(0);
    request.mtp_depth = 0;
    request.graphs = false;
    request.pool = Some(65536);
    request.context = p::Context::resolve(cfg.max_position, Some(65536));
    let mut limits = budgets(2, 6, 110 * GIB);
    let off = recipe::solve(cfg, &inv, &request, limits.clone()).unwrap();
    request.vision = true;
    let on = recipe::solve(cfg, &inv, &request, limits.clone()).unwrap();
    let spark = |rank| p::Location { device: p::Device::Spark(rank), domain: p::Domain::Managed };
    let owners = [("ling3.vision.weights", 903_927_880, p::Lifetime::RESIDENT),
        ("ling3.vision.scratch", 791_153_920, p::Lifetime::TARGET)];
    for (id, bytes, life) in owners {
        let mut matching = on.facts.allocations.iter().filter(|a| a.id == id);
        let a = matching.next().unwrap();
        assert_eq!((a.location, a.bytes, a.lifetime), (spark(0), bytes, life));
        assert!(matching.next().is_none());
        assert!(off.facts.allocations.iter().all(|a| a.id != id));
    }
    let staging = crate::families::ling3::workspace::IMAGE_UPLOAD_OWNER;
    let shape = crate::families::ling3::workspace::image_uploads(cfg.hidden, request.prefill.rows, request.prefill.waves).unwrap();
    let bytes = shape.capacity_bytes().unwrap() as u64;
    let uploads = on.facts.allocations.iter().filter(|a| a.id == staging)
        .map(|a| (a.location,a.bytes,a.lifetime)).collect::<Vec<_>>();
    assert_eq!(uploads, [(p::Location::PINNED,bytes,p::Lifetime::TARGET)]);
    assert!(off.facts.allocations.iter().all(|a| a.id != staging));
    for rank in 0..2 {
        let mappings = on.facts.driver_page_tables.iter().filter(|m| m.backing == staging
            && m.location == p::Location::coordinator(rank)).map(|m| m.mapped_bytes).collect::<Vec<_>>();
        assert_eq!(mappings,[bytes]);
    }
    let vision_dpt: u64 = on.facts.driver_page_tables.iter()
        .filter(|m| m.location == spark(0)
            && m.model == cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena
            && matches!(m.backing.as_str(), "ling3.vision.weights" | "ling3.vision.scratch"))
        .map(|m| m.bytes()).sum();
    assert_eq!(
        vision_dpt,
        cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(903_927_880)
            + cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(791_153_920)
    );
    let mut peak = 0;
    for phase in &on.phases {
        let prior = off.phases.iter().find(|r| r.budget == phase.budget && r.phase == phase.phase).unwrap();
        let delta: u64 = owners.iter().filter(|(_, _, lifetime)| phase.budget == "spark0"
            && lifetime.contains(phase.phase, on.facts.phase_order)).map(|(_, bytes, _)| bytes).sum();
        let host = if phase.budget == "host" && p::Lifetime::TARGET.contains(phase.phase, on.facts.phase_order) {
            bytes
        } else { 0 };
        let mappings = |plan:&p::ResolvedPlan| limits.iter().find(|budget|budget.id==phase.budget).unwrap()
            .locations.iter().map(|&loc| plan.facts.driver_page_tables.iter().filter(|m| m.location==loc
                && m.model == cuteafd_core::memory_layout::DriverPageTableModel::Sm120Portable
                && m.lifetime.contains(phase.phase,plan.facts.phase_order)).map(|m|m.bytes()).sum::<u64>()
                .next_multiple_of(2<<20)).sum::<u64>();
        assert_eq!(phase.owned, prior.owned + delta + host + mappings(&on) - mappings(&off), "{} {:?}", phase.budget, phase.phase);
        if phase.budget == "spark0" { peak = peak.max(phase.owned + phase.opaque); }
    }
    let exact = peak + limits[2].headroom;
    limits[2] = recipe::spark_budget(0, exact);
    recipe::solve(cfg, &inv, &request, limits.clone()).unwrap();
    limits[2] = recipe::spark_budget(0, exact - 1);
    let short = recipe::solve(cfg, &inv, &request, limits).unwrap_err();
    let reason = match short {
        p::Refusal::FullContextShortfall { limiting, .. } => *limiting,
        other => other,
    };
    let p::Refusal::Capacity { budget, owners, .. } = reason else { panic!("{reason:?}") };
    assert_eq!(budget, "spark0");
    assert!(owners.iter().any(|o| o.contains("ling3.vision.scratch")), "{owners:?}");
    eprintln!("Ling still Spark 0 exact {exact}, refused {}, peak {peak}", exact - 1);
    let text = inventory(MediaMode::Off).unwrap();
    assert!(text.vision.is_none());
    let missing = recipe::solve(cfg, &text, &request, budgets(2, 6, 110 * GIB)).unwrap_err();
    assert!(missing.to_string().contains("missing Ling still tower inventory"), "{missing}");
    let local = placement::inventory(&model, &input, 2, 0, MediaMode::Auto).unwrap();
    assert_eq!(local.vision.unwrap().0, p::Location::coordinator(0));
    let mut replicas = cluster(2, 6);
    replicas.layout.as_mut().unwrap().vision_replicas = 2;
    let refused = input.plan(&replicas).unwrap();
    assert!(!refused.fits && refused.hints.iter().any(|h| h.what.contains("one vision encoder")),
        "{:?}", refused.hints);
    assert!(inventory(MediaMode::Spark(Some(6))).is_err());
    assert!(inventory(MediaMode::Rtx(Some(2))).is_err());
    for (mode, expected) in [(MediaMode::Spark(Some(2)), spark(2)),
        (MediaMode::Rtx(Some(1)), p::Location::coordinator(1))] {
        let chosen = inventory(mode).unwrap();
        let plan = recipe::solve(cfg, &chosen, &request, budgets(2, 6, 110 * GIB)).unwrap();
        let scratch = plan.facts.allocations.iter().find(|a| a.id == "ling3.vision.scratch").unwrap();
        assert_eq!(scratch.location, expected);
        let handles = plan.facts.allocations.iter().filter(|a| a.group.starts_with(p::serving::CUBLAS_HANDLE_OWNER)
            && a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order)).map(|a| a.location)
            .chain(plan.facts.allowances.iter().filter(|a| a.source.starts_with(p::serving::CUBLAS_HANDLE_OWNER)
                && a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order)).map(|a| a.location));
        assert_eq!(handles.collect::<Vec<_>>(), [expected]);
    }
}

#[test]
fn ling3_automatic_pool_with_sampled_card_memory_does_not_double_count() {
    use cuteafd_loader_plan::plan::card_memory::CardMemorySamples;
    const OCCUPIED: u64 = 680_787_968;
    for (gpus, sparks) in [(1usize, 2usize), (2, 2)] {
        let dir = tiny_snapshot(true);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let mut opts = cluster(gpus, sparks);
        let layout = opts.layout.as_mut().unwrap();
        layout.pool_tokens = None;
        let totals = layout.rtx_bytes.clone();
        let log: String = (0..gpus).map(|d| format!(
            "runtime inventory device={d} family=\"ling3\" total_bytes={} free_bytes={} context_bytes={OCCUPIED} sms=188 phase=PreWeight\n",
            totals[d], totals[d] - OCCUPIED
        )).collect();
        layout.card_memory_samples = Some(CardMemorySamples::parse_log("ling3.log", &log).unwrap());
        let report = input.plan(&opts).unwrap();
        assert!(report.fits && report.placement_supported, "ling3 {gpus}+{sparks}: {:?}", report.hints);
        let mem = report.memory_layout.as_ref().expect("memory_layout");
        assert!(mem.pool_tokens > 0);
        for dev in mem.devices.iter().filter(|d| d.capacity_bytes > 0) {
            assert!(dev.used_bytes() <= dev.capacity_bytes,
                "ling3 {gpus}+{sparks} {}: used {} > cap {}", dev.name(), dev.used_bytes(), dev.capacity_bytes);
            assert!(dev.items.iter().all(|i| i.group != "pre-weight card occupancy"));
        }
    }
}
