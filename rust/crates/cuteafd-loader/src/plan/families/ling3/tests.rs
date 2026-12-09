//! Ling-3.2-flash descriptor and placement tests: a tiny-config checkpoint for
//! every owner and refusal, and the official release's headers (installed).
use super::*;
use crate::families::ling3::cache::{KdaLayout, KdaState, MlaPages};
use crate::placement::{families::ling3 as recipe, planner as p};
use crate::plan::{testing, PlanInput, PlanOptions};
use serde_json::{json, Value};

const GIB: u64 = 1 << 30;

/// Eight layers (KDA x3 + MLA, twice), one dense layer, 16 experts of 512 in
/// 4 groups, the last two layers clamped, one NextN layer; no vision tower.
fn tiny_config() -> Value {
    let mut config: Value = serde_json::from_str(include_str!("../../../families/ling3/fixtures/config.json")).unwrap();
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
            out.push(t(format!("{a}.g_proj.weight"), "BF16", &[heads, h]));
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
pub(crate) fn concurrency_matrix_case() -> (tempfile::TempDir, PlanOptions) {
    let mut options = cluster(1, 2);
    options.layout.as_mut().unwrap().host_cache_bytes = Some(0);
    (tiny_snapshot(true), options)
}

#[test]
fn tiny_checkpoint_detects_opens_and_reports_every_missing_kernel() {
    let dir = tiny_snapshot(true);
    let input = PlanInput::open(dir.path()).unwrap();
    let family = crate::plan::family::detect(input.checkpoint()).unwrap();
    assert_eq!(family.id(), "ling3");
    let model = family.open(input.checkpoint()).unwrap();
    assert_eq!(model.spec().layers.len(), 8);
    assert!(matches!(model.spec().speculator, Some(SpeculatorSpec::NativeMtp { layers: 1 })));
    assert_eq!(model.spec().moe.as_ref().unwrap().groups, Some((4, 2)));
    assert_eq!(model.activation(5, false), Some(FfnActivation::SiluBf16Product { limit: None }));
    assert_eq!(model.activation(6, false), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
    assert_eq!(model.activation(7, true), Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }));
    let report = input.plan(&PlanOptions { placement: crate::plan::ExpertPlacement::from_spark_ranks(2),
        ..Default::default() }).unwrap();
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    for component in &report.components {
        assert_eq!(component.rejected, 0, "{:?}: {:?}", component.component, component.rejections);
    }
    let hints = report.hints.iter().map(|h| format!("{} {}", h.what, h.how)).collect::<Vec<_>>().join("\n");
    for ticket in ["#503", "#504", "#505", "#508"] { assert!(hints.contains(ticket), "{ticket} missing from\n{hints}"); }
    assert!(!report.executable() && !report.wip_launchable());
}

#[test]
fn tiny_layouts_fit_rankwise_and_stay_sizing_only() {
    let dir = tiny_snapshot(true);
    let input = PlanInput::open(dir.path()).unwrap();
    for (gpus, sparks) in [(1, 2), (2, 2), (1, 0), (2, 0)] {
        let mut options = cluster(gpus, sparks);
        options.layout.as_mut().unwrap().native_mtp_layers = 1;
        let report = input.plan(&options).unwrap();
        assert!(report.fits && report.placement_supported && report.sizing_admitted,
            "{gpus} RTX + {sparks}: {:?}", report.hints);
        assert!(!report.executable() && !report.wip_launchable(), "planned family must not launch");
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
        decode_rows, prefill: p::PrefillShape { rows: 1024, waves: 2 }, record, state: KdaState::F32,
        onboard: p::Pin::Auto, mtp: true, vision: false, graphs: true, host_prefix: None,
        replies: Default::default(), weight_limit: None, peer_diagnostics: false }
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
    let input = PlanInput::open(dir.path()).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inv = placement::inventory(&model, &input, gpus, sparks).unwrap();
    recipe::solve(model.cfg(), &inv, s, budgets(gpus, sparks, spark_bytes))
}

fn owner(plan: &p::ResolvedPlan, id: &str) -> u64 {
    plan.facts.allocations.iter().find(|a| a.id == id).unwrap_or_else(|| panic!("{id} not charged")).bytes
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
        let kda = KdaLayout::new(&cfg, gpus, KdaState::F32).unwrap();
        // Six KDA layers x heads/rank x 128 x 128 x 4 per slot.
        assert_eq!(kda.recurrent_slot_bytes().unwrap(), 6 * (4 / gpus as u64) * 128 * 128 * 4);
        for gpu in 0..gpus {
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
    let input = PlanInput::open(dir.path()).unwrap();
    let mut options = cluster(2, 2);
    options.attention_placement = Some(crate::placement::AttentionPlacement::Context);
    let report = input.plan(&options).unwrap();
    assert!(!report.fits && report.hints.iter().any(|h| h.what.contains("context")), "{:?}", report.hints);
}

/// EXL3 K4 MUL1 routed experts (the plain package, #515) open beside the FP8
/// core and slice by their own headers.
#[test]
fn exl3_k4_routed_experts_are_accepted_and_sliced_from_headers() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = tiny_config();
    config["quantization_config"] = json!({"quant_method": "exl3", "format": "exl3", "bits": 4, "codebook": "mul1",
        "native_quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128], "modules_to_not_convert": []}});
    testing::write_snapshot(dir.path(), &config, &tiny_tensors(true, true), None);
    let input = PlanInput::open(dir.path()).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inv = placement::inventory(&model, &input, 1, 2).unwrap();
    // Gate/up: trellis [16, 32, 64] and svh [512] slice; suh [256] and the marker
    // stay whole. Down: trellis [32, 16, 64] and suh [512] slice; svh [256] stays.
    // Each region pads to 256: 65536 + 512 + 1024 + 256 whole, 32768 + 512 + 512 + 256 half.
    let layer = &inv.routed[0];
    assert_eq!(layer.whole.padded, 16 * 3 * 67_328);
    assert!(layer.whole.padded - layer.whole.bytes() < 256);
    assert_eq!(layer.halves.padded, 16 * 3 * 34_048);
    assert_eq!(layer.spark, vec![layer.halves; 2]);
    let s = settings(&cfg(), 16, 2, 64, cuteafd_core::MlaKvLayout::Fp8);
    recipe::solve(model.cfg(), &inv, &s, budgets(1, 2, 110 * GIB)).unwrap();
}

fn official_snapshot() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required"))
        .join("hub/models--inclusionAI--Ling-3.2-flash/snapshots/e3042e5f03c61d012b1574a0956bb03b16f464fc")
}

/// One plan at the family standard (FP8 MLA records, MTP and vision on,
/// DECODE_ROWS 128 wherever C x 4 reaches it), with a one-line summary.
fn standard_plan(input: &PlanInput, gpus: usize, sparks: usize, concurrency: u64, marks: Option<u64>)
    -> crate::plan::PlanReport {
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

fn refused_naming(report: &crate::plan::PlanReport, owner: &str) -> bool {
    !report.fits && report.hints.iter().any(|h| h.what.contains("placement refused") && h.what.contains(owner))
}

/// The official FP8 release (headers only): the minimum and maximum layouts
/// from bound owners at the family standard, and what the minimum admits.
#[test]
fn installed_ling3_min_and_max_layouts_from_bound_owners() {
    let input = PlanInput::open(&official_snapshot()).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    assert_eq!(model.cfg().mla_layers().len(), 9);
    let inventory = placement::inventory(&model, &input, 2, 6).unwrap();
    let routed: u64 = inventory.routed.iter().map(|l| l.whole.bytes()).sum();
    assert!((540..560).contains(&(routed / 1_000_000_000)), "FP8 routed experts {routed}");
    let plan = |gpus, sparks, c, marks| standard_plan(&input, gpus, sparks, c, marks);
    // Max: 2 RTX + 6 Sparks holds C64 with 80 device marks at 128 verify rows (MTP and vision on).
    let max = plan(2, 6, 64, Some(80));
    assert!(max.fits && max.sizing_admitted && !max.executable(), "max: {:?}", max.hints);
    assert!(max.memory_layout.as_ref().unwrap().pool_tokens >= 2 << 20);
    // Min: one RTX needs five Sparks for the FP8 experts; four refuse naming the Spark expert owner.
    let min = plan(1, 5, 16, None);
    assert!(min.fits && min.sizing_admitted, "min: {:?}", min.hints);
    assert!(refused_naming(&plan(1, 4, 16, None), "ling3.spark0.experts.{n}"));
    // One RTX + 6 Sparks still admits C64 with 80 device marks (36.7 GiB of KDA) by onboarding fewer layers.
    let c64 = plan(1, 6, 64, Some(80));
    assert!(c64.fits && c64.onboard_layers < plan(1, 6, 16, None).onboard_layers, "{:?}", c64.hints);
}

/// The plain EXL3-K4 package (#515), synthesized from the release's own headers
/// (every routed expert as MUL1 K4, the FP8 core and MTP layer byte for byte).
#[test]
fn installed_ling3_k4_package_min_and_max_layouts() {
    let source = PlanInput::open(&official_snapshot()).unwrap();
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
    let input = PlanInput::open(dir.path()).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();
    let inventory = placement::inventory(&model, &input, 1, 3).unwrap();
    let routed: u64 = inventory.routed.iter().map(|l| l.whole.bytes()).sum();
    assert!((270..285).contains(&(routed / 1_000_000_000)), "K4 routed experts {routed}");
    let plan = |gpus, sparks, c, marks| standard_plan(&input, gpus, sparks, c, marks);
    // Min: one RTX (about 15 onboarded K4 layers) + two Sparks; one Spark refuses naming its expert owner.
    let min = plan(1, 2, 16, None);
    assert!(min.fits && min.sizing_admitted, "K4 min: {:?}", min.hints);
    assert!(refused_naming(&plan(1, 1, 16, None), "ling3.spark0.experts.{n}"));
    // C64 with 80 device marks needs a third Spark on one RTX; two RTX + four Sparks is the max layout.
    for (gpus, sparks, c, marks) in [(1, 2, 64, Some(80)), (1, 3, 64, Some(80)), (2, 2, 64, Some(80)), (2, 4, 64, Some(80))] {
        plan(gpus, sparks, c, marks);
    }
    let max = plan(2, 4, 64, Some(80));
    assert!(max.fits && max.sizing_admitted, "K4 max: {:?}", max.hints);
    assert!(plan(1, 3, 64, Some(80)).fits);
}
