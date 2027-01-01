use super::*;
use crate::families::inkling2_mini::config::tests::release_config;
use crate::{families::inkling2_mini::weight_layout::CONTROLLER_STREAMS, families::inkling2_mini::weight_layout::CROSS_PASS_KV_QUERIES, families::inkling2_mini::weight_layout::CROSS_PASS_QUERIES};
use cuteafd_loader_plan::{plan::testing::*, plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};

fn mini_snapshot_tensors() -> Vec<(&'static str, String, Vec<usize>)> {
    let mut out: Vec<(&'static str, String, Vec<usize>)> = Vec::new();
    let mut push = |dtype: &'static str, name: String, shape: Vec<usize>| {
        out.push((dtype, name, shape));
    };
    let (h, v, d, heads, kv_heads, d_rel, rel_ext, win, k, e, i) =
        (2304, 201024, 128, 24, 8, 16, 1024, 1024, 4, 128, 1152);
    push("BF16", format!("{TEXT}embed.weight"), vec![v, h]);
    push("BF16", format!("{TEXT}unembed.weight"), vec![v, h]);
    push("BF16", format!("{TEXT}embed_norm.weight"), vec![h]);
    push("BF16", format!("{TEXT}norm.weight"), vec![h]);
    push("F32", format!("{TEXT}attn_res.output_query"), vec![h]);
    push("F32", CROSS_PASS_QUERIES.into(), vec![24, h]);
    push("F32", CROSS_PASS_KV_QUERIES.into(), vec![24, h]);

    let globals = [5usize, 11, 17, 23];
    for layer in 0..24usize {
        let local = !globals.contains(&layer);
        let base = format!("{TEXT}layers.{layer}");
        let a = format!("{base}.attn");
        for (proj, n, cols) in [
            ("wq_du", heads * d, h),
            ("wr_du", heads * d_rel, h),
            ("wk_dv", kv_heads * d, h),
            ("wv_dv", kv_heads * d, h),
            ("gate_attn", heads * d, h),
            ("attn_sink_proj", heads, h),
            ("wo_ud", h, heads * d),
        ] {
            push("BF16", format!("{a}.{proj}.weight"), vec![n, cols]);
        }
        push("BF16", format!("{a}.q_l2_clip.scale"), vec![heads, d]);
        push("BF16", format!("{a}.rel_l2_clip.scale"), vec![heads, d_rel]);
        push("BF16", format!("{a}.rel_logits_proj.proj"), vec![d_rel, if local { win } else { rel_ext }]);
        for name in ["k", "v"] {
            if local {
                push("BF16", format!("{a}.{name}_sconv.weight"), vec![kv_heads * d, 1, k]);
            } else {
                push("BF16", format!("{a}.{name}_sconv.static_w"), vec![k, kv_heads * d]);
                push("BF16", format!("{a}.{name}_sconv.weight_proj"), vec![kv_heads * k, h]);
            }
        }
        for name in ["attn_sconv", "mlp_sconv"] {
            push("BF16", format!("{base}.{name}.weight"), vec![h, 1, k]);
        }
        let norms: &[&str] = if local {
            &["attn_norm"]
        } else {
            &["q_input_norm", "k_input_norm", "v_input_norm"]
        };
        for norm in norms.iter().chain(["mlp_norm"].iter()) {
            push("BF16", format!("{base}.{norm}.weight"), vec![h]);
        }
        push("BF16", format!("{base}.mlp.gate.weight"), vec![e, h]);
        push("F32", format!("{base}.mlp.gate.bias"), vec![e]);
        push("F32", format!("{TEXT}attn_res.mlp_queries.{layer}"), vec![h]);
        if layer > 0 {
            push(
                "F32",
                format!("{TEXT}attn_res.attn_queries.{}", layer - 1),
                if local { vec![h] } else { vec![3, h] },
            );
        }
        if (6..18).contains(&layer) {
            for stream in CONTROLLER_STREAMS {
                let c = format!("{base}.controllers.{stream}");
                push("BF16", format!("{c}.down_weight"), vec![64, 2 * h]);
                push("BF16", format!("{c}.forget_weight"), vec![h, 64]);
                push("BF16", format!("{c}.gain_weight"), vec![h, 64]);
            }
        }
        let w13 = expert_stem(layer, "w13");
        let w2 = expert_stem(layer, "w2");
        if layer < 20 {
            push("U8", format!("{w13}_weight"), vec![e, 2 * i, h / 2]);
            push("F8_E4M3", format!("{w13}_weight_scale"), vec![e, 2 * i, h / 16]);
            push("F32", format!("{w13}_weight_amax"), vec![e]);
            push("F32", format!("{w13}_weight_outer_scale_denominator"), vec![1]);
            push("U8", format!("{w2}_weight"), vec![e, h, i / 2]);
            push("F8_E4M3", format!("{w2}_weight_scale"), vec![e, h, i / 16]);
            push("F32", format!("{w2}_weight_amax"), vec![e]);
            push("F32", format!("{w2}_weight_outer_scale_denominator"), vec![1]);
        } else {
            push("F8_E4M3", format!("{w13}_weight"), vec![e, 2 * i, h]);
            push("U8", format!("{w13}_weight_scale"), vec![e, 2 * i, h / 32]);
            push("F8_E4M3", format!("{w2}_weight"), vec![e, h, i]);
            push("U8", format!("{w2}_weight_scale"), vec![e, h, i / 32]);
        }
    }
    out
}

pub fn mini_test_checkpoint() -> anyhow::Result<(crate::families::inkling2_mini::Inkling2MiniConfig, tempfile::TempDir, cuteafd_loader_placement::plan::Checkpoint)> {
    let dir = tempfile::tempdir()?;
    let raw = mini_snapshot_tensors();
    let specs: Vec<_> = raw
        .iter()
        .map(|(dtype, name, shape)| t(name.clone(), dtype, shape))
        .collect();
    write_snapshot(dir.path(), &release_config(), &specs, None);
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?;
    let cfg = crate::families::inkling2_mini::Inkling2MiniConfig::from_hf(&checkpoint.config)?;
    Ok((cfg, dir, checkpoint))
}

#[test]
fn mini_plan_detects_classifies_and_accepts_every_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let raw = mini_snapshot_tensors();
    let specs: Vec<_> = raw
        .iter()
        .map(|(dtype, name, shape)| t(name.clone(), dtype, shape))
        .collect();
    write_snapshot(dir.path(), &release_config(), &specs, None);
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = PlanOptions::default();
    opts.placement = ExpertPlacement::Local;
    opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    opts.layout = Some(cuteafd_loader_plan::plan::layout::LayoutOptions::default());
    let report = input.plan(&opts).unwrap();
    assert_eq!(report.family.as_deref(), Some("inkling2_mini"));
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    for comp in &report.components {
        assert_eq!(comp.rejected, 0, "{:?}: {:?}", comp.component, comp.rejections);
    }
    let layout = report.memory_layout.as_ref().expect("TP1 memory layout");
    assert_eq!(layout.devices.len(), 1, "hints={:?} notes={:?}", report.hints, layout.notes);
    assert!(layout.pool_tokens >= 262_144, "pool_tokens={}", layout.pool_tokens);

    // Explicit DECODE_ROWS=128 plans cleanly and charges decode scratch, head logits, and graph reserve once.
    let mut wide_opts = PlanOptions::default();
    wide_opts.placement = ExpertPlacement::Local;
    wide_opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    let mut wide_layout_opts = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
    wide_layout_opts.decode_rows = 128;
    wide_opts.layout = Some(wide_layout_opts);
    let wide_report = input.plan(&wide_opts).unwrap();
    assert!(wide_report.config_error.is_none(), "{:?}", wide_report.config_error);
    let wide_layout = wide_report.memory_layout.as_ref().expect("TP1 128-row layout");
    assert_eq!(wide_layout.devices.len(), 1, "hints={:?} notes={:?}", wide_report.hints, wide_layout.notes);
    assert!(wide_layout.pool_tokens >= 262_144, "pool_tokens={}", wide_layout.pool_tokens);
    let group_bytes = |layout: &cuteafd_core::memory_layout::MemoryLayout, group: &str| -> u64 {
        layout.devices[0]
            .items
            .iter()
            .filter(|i| i.group == group)
            .map(|i| i.bytes)
            .sum()
    };
    let base_head = group_bytes(layout, "Inkling 2 Mini bounded vocabulary head rows");
    let wide_head = group_bytes(wide_layout, "Inkling 2 Mini bounded vocabulary head rows");
    assert!(base_head > 0);
    assert_eq!(wide_head - base_head, 64 * (4 + 2304 * 2 + 200_058 * 4));
}

#[test]
fn mini_plan_charges_key_space_scaled_graph_reserve_once() {
    use crate::families::inkling2_mini::execution::DECODE_ROWS;
    use crate::{serving_capacity::inkling2_mini_graphs, serving_capacity::inkling2_mini_graphs::KeySpace};

    let (_cfg, dir, _checkpoint) = mini_test_checkpoint().unwrap();
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let charge = |concurrency: u64, decode_rows: u32| -> (u64, usize) {
        let mut opts = PlanOptions::default();
        opts.placement = ExpertPlacement::Local;
        opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        layout.concurrency = concurrency;
        layout.decode_rows = decode_rows;
        layout.inkling_dspark = false;
        opts.layout = Some(layout);
        let report = input.plan(&opts).unwrap();
        assert!(report.fits && report.placement_supported, "C{concurrency} rows={decode_rows}: hints={:?}", report.hints);
        let placed = report.memory_layout.as_ref().expect("TP1 memory layout");
        let graph_items: Vec<_> = placed.devices[0]
            .items
            .iter()
            .filter(|item| item.group.contains("inkling2_mini.graphs.0"))
            .collect();
        (graph_items.iter().map(|i| i.bytes).sum(), graph_items.len())
    };
    for concurrency in [1u64, 16, 64] {
        let (bytes, count) = charge(concurrency, DECODE_ROWS as u32);
        let expected = inkling2_mini_graphs::policy(0, KeySpace::for_config(concurrency, DECODE_ROWS, false), true)
            .unwrap()
            .bytes;
        assert_eq!(count, 1, "graph reserve must be charged exactly once at C{concurrency}");
        assert_eq!(bytes, expected, "graph reserve mismatch at C{concurrency}");
    }
    assert_eq!(charge(64, 128), charge(64, DECODE_ROWS as u32));
    assert!(charge(64, 64).0 > charge(16, 64).0 && charge(16, 64).0 > charge(1, 64).0);
}

#[test]
fn mini_default_i8_allows_bare_header_only_plan_while_manifest_and_non_default_int_fail_closed() {
    use cuteafd_core::GqaRowServingLayout as Layout;

    let (_cfg, dir, _checkpoint) = mini_test_checkpoint().unwrap();
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    // Default bare header-only plan (no manifest) uses i8/i8 and admits cleanly.
    let mut opts = PlanOptions::default();
    opts.placement = ExpertPlacement::Local;
    opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    opts.layout = Some(cuteafd_loader_plan::plan::layout::LayoutOptions::default());
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.placement_supported, "hints={:?}", report.hints);
    let layout = report.memory_layout.as_ref().expect("default i8/i8 TP1 layout");
    assert!(layout.notes.iter().any(|note| note.contains(", i8)")), "notes={:?}", layout.notes);

    // Non-default integer combinations without a manifest must still fail closed.
    for (global, swa) in [(Layout::I8I4, Layout::I8), (Layout::I4, Layout::I8), (Layout::I8, Layout::Bf16), (Layout::Fp8, Layout::I8)] {
        let mut non_default = opts.clone();
        let lo = non_default.layout.as_mut().unwrap();
        lo.inkling_kv = global;
        lo.inkling_swa_kv = swa;
        let refused = input.plan(&non_default).unwrap();
        assert!(!refused.placement_supported, "expected fail-closed for {global}/{swa}");
        assert!(refused.hints.iter().any(|h| h.what.contains("requires a native program manifest")),
            "{global}/{swa}: {:?}", refused.hints);
    }

    // Manifest-backed planning with missing i8 exports must still fail closed even for default i8/i8.
    let empty_manifest = dir.path().join("EMPTY_PROGRAMS.json");
    std::fs::write(&empty_manifest, r#"{"programs":[]}"#).unwrap();
    let mut with_manifest = opts.clone();
    with_manifest.layout.as_mut().unwrap().workspace_manifest = Some(empty_manifest);
    let refused = input.plan(&with_manifest).unwrap();
    assert!(!refused.placement_supported, "expected manifest-backed default i8/i8 to fail closed");
    assert!(refused.hints.iter().any(|h| h.what.contains("missing selected target export")),
        "{:?}", refused.hints);
}

#[test]
fn mini_pre_weight_sample_is_one_owner_and_admits_the_forecast_plan() -> anyhow::Result<()> {
    use crate::{families::inkling2_mini::admission::gather, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest};
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::{placement::sampled_baseline::testing::assert_charged_once, placement::sampled_baseline::testing::sampled};

    let (cfg, dir, checkpoint) = mini_test_checkpoint()?;
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let opts = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let planned = gather(&FactsRequest {
        vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
        checkpoint: &checkpoint, catalog: input.expert_catalog()?, cfg: &cfg,
        kv_format: opts.inkling_kv, swa_format: opts.inkling_swa_kv, drafter: None, dflash: None,
        manifest_path: None, manifest: None,
        coordinator: Coordinator::Planned { card: cuteafd_loader_placement::placement::CoordinatorCard::planned(opts.rtx_bytes[0], None) },
        prefill, decode_graphs: true, decode_graph_buckets: false, decode_rows: opts.decode_rows, context_tokens: 0, pool_tokens: None,
        target_pool_tokens: None, sequences: opts.resolved_concurrency("inkling2_mini"),
        host: cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, host_cache_bytes: None,
        prefix_entries: opts.prefix_entries("inkling2_mini"), prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        head: opts.bf16_target_head, expert_usage: false,
        resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
    }).map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    let request = shared::request(planned.context, None, planned.routed.len(), prefill, Operation::Serving,
        planned.resident_weight_limit);
    let (budgets, samples) = sampled(&planned.budgets);
    assert_eq!(samples.len(), 1);
    let live = shared::MiniInputs { budgets, ..planned.clone() };
    let forecast = planned.admit(request.clone())?;
    let measured = live.admit(request)?;
    assert_charged_once(&forecast.solved, &measured.solved, &samples);
    cuteafd_loader_placement::placement::sampled_baseline::testing::assert_ledger_gains_owner(&forecast.placement.items, &measured.placement.items, &samples);
    Ok(())
}

#[test]
fn mini_bms_opt_in_full_solver() -> anyhow::Result<()> {
    use crate::{families::inkling2::bms_plan, families::inkling2::draft::prefix_mark_slots};
    use crate::{families::inkling2_mini::admission, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest, families::inkling2_mini::admission::SelectedWeights};
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Recipe, placement::planner::ComponentKind};
    use cuteafd_core::GqaRowServingLayout as L;
    let (cfg,dir,checkpoint)=mini_test_checkpoint()?;
    let input=PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let manifest=bms_plan::test_manifest()?;
    let shape=PrefillShape {rows:256,waves:1};
    for global in [L::I4m,L::I8I4m] {
        let request=FactsRequest {
            vision:cuteafd_loader_plan::plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
            checkpoint:&checkpoint,catalog:input.expert_catalog()?,cfg:&cfg,kv_format:global,swa_format:L::I8,
            drafter:None,dflash:None,manifest_path:None,manifest:Some(manifest.clone()),
            coordinator:Coordinator::Planned {card:cuteafd_loader_placement::placement::CoordinatorCard::planned(96<<30,None)},
            prefill:shape,decode_graphs:false,decode_graph_buckets:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),target_pool_tokens:None,
            sequences:4,host:(512<<30,480<<30),host_cache_bytes:Some(0),prefix_entries:8,prefix_mark_budget:2<<30,
            head:cuteafd_loader_plan::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
            resident_weight_limit:cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
        };
        let weights=||SelectedWeights::new(&checkpoint,&cfg,false);
        let mut refused = FactsRequest { host_cache_bytes: Some(9*(256<<20)), ..request };
        assert!(admission::gather_with_weights(&refused,weights()?).is_err());
        refused.host_cache_bytes = Some(0);
        refused.decode_graphs = true;
        assert!(admission::gather_with_weights(&refused,weights()?).is_err());
        refused.decode_graphs = false;
        let prepared=admission::gather_with_weights(&refused,weights()?)?;
        assert_eq!(prepared.host_prefix.quota_bytes,0);
        let req=shared::request(prepared.context,Some(8192),prepared.routed.len(),shape,
            Operation::Serving,prepared.resident_weight_limit);
        let contract=prepared.prepare(&req)?;
        let solved=cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
            .scoped(|| prepared.admit(req))?;
        let candidate=solved.bms_candidate().unwrap();
        assert_eq!(prepared.prefix_mark_slots,prefix_mark_slots(4,8,candidate.mark_budget_bytes,0,2<<30,false)?);
        let page=candidate.ranks[0].bms.geometry.page.stride() as u64;
        let component=contract.components.iter().find(|c|matches!(&c.kind,ComponentKind::Allocation {template,..}
            if template.id=="inkling2_mini.kv.5.0.records")).unwrap();
        assert_eq!(component.bytes.at(97)?,cuteafd_loader_placement::placement::planner::sm120_request_backing(97*page)?);
        candidate.validate_solved(&solved.solved)?;
        let plan = &solved.solved;
        let slabs = plan.facts.allowances.iter().filter(|owner|
            owner.source.starts_with("inkling2_mini/driver-stream-slabs/gpu0")).collect::<Vec<_>>();
        assert_eq!(slabs.len(), 1);
        assert_eq!(slabs[0].bytes, 2 << 20);
        assert!(slabs[0].source.contains("serve 4"));
        assert!(!plan.facts.allocations.iter().any(|a| a.id.starts_with("host.prefix.")));
        assert!(!plan.facts.driver_page_tables.iter().any(|m| m.backing.starts_with("host.prefix.")));
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
            .scoped(|| cuteafd_loader_placement::placement::reserve::log_plan(plan, "inkling2_mini"));
        let report = cuteafd_ffi::memory_ledger::fault::inputs();
        assert_eq!(report["family"], "inkling2_mini");
        assert_eq!(report["kv_geometry"]["pages"], plan.pool_tokens / 64);
        assert_eq!(report["kv_geometry"]["tokens_per_page"], 64);
        let domains = report["memory_dashboard_plan"]["domains"].as_array().unwrap();
        let items = domains.iter().flat_map(|domain| domain["items"].as_array().unwrap()).collect::<Vec<_>>();
        assert_eq!(items.iter().filter(|item| item["group"].as_str().is_some_and(|name|
            name.starts_with("inkling2_mini/driver-stream-slabs/gpu0"))).count(), 1);
        let mut bad=solved.solved.clone();
        bad.facts.allocations.retain(|a|a.id!="inkling2_mini.cache.0.bms_seal_list.upload");
        assert!(candidate.validate_solved(&bad).is_err());
        assert_eq!(solved.solved.pool_tokens,8192);

        // Run this same solver test with and without the WIP feature and opt-in.
        let mut host = FactsRequest {
            host_cache_bytes: Some(4 << 30), prefix_entries: 4,
            prefill: PrefillShape { rows: 64, waves: 1 }, ..refused
        };
        let inputs = admission::gather_with_weights(&host, weights()?);
        if cfg!(feature = "dev-mini-bms-host-qualification")
            && std::env::var("CUTEAFD_PRIVATE_MINI_G9").as_deref() == Ok("1")
        {
            let inputs = inputs?;
            assert_eq!(inputs.host_prefix.quota_bytes, 4 << 30);
            assert_eq!(inputs.host_prefix.chunk_bytes, 256 << 20);
            let req = shared::request(inputs.context, host.pool_tokens, inputs.routed.len(),
                host.prefill, Operation::Serving, inputs.resident_weight_limit);
            let admitted = inputs.admit(req)?;
            admitted.bms_candidate().unwrap().validate_solved(&admitted.solved)?;
            let ledger = cuteafd_loader_placement::placement::planner::serving::host_ledger(
                &admitted.solved, 4 << 30, "Mini G9")?;
            assert_eq!(ledger.shortfall_bytes, 0);
        } else {
            assert!(inputs.is_err());
        }
        host.prefix_entries += 1;
        assert!(admission::gather_with_weights(&host, weights()?).is_err());
    }
    Ok(())
}

#[test]
fn mini_opt_in_refusals_are_typed() -> anyhow::Result<()> {
    use crate::families::inkling2_mini::admission::require_bms_options as check;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    use cuteafd_loader_plan::plan::MediaMode;
    use cuteafd_core::{GqaRowServingLayout as L,GqaPlaneKvLayout as D,BmsEngineNotWired,BmsError};
    let p=PrefillShape {rows:64,waves:1};
    for kv in [L::I4m,L::I8I4m] {
        assert!(check(kv,L::I8,false,MediaMode::Off,None,false,Some(0),64,p)?.is_some());
        assert!(check(kv,L::I8,false,MediaMode::Off,Some(D::Fp8),false,Some(0),64,p)?.is_some());
        for err in [
            check(kv,L::I8,true,MediaMode::Off,None,false,Some(0),64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,None,false,None,64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,Some(D::Fp8),false,Some(4<<30),64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,None,true,Some(4<<30),64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,None,true,Some(0),64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,Some(D::Bf16),false,Some(0),64,p).unwrap_err(),
            check(kv,L::Bf16,false,MediaMode::Off,None,false,Some(0),64,p).unwrap_err(),
            check(kv,L::Fp8,false,MediaMode::Off,None,false,Some(0),64,p).unwrap_err(),
            check(kv,L::I8,false,MediaMode::Off,None,false,Some(0),64,PrefillShape {rows:64,waves:2}).unwrap_err(),
        ] { assert!(err.downcast_ref::<BmsEngineNotWired>().is_some(),"{err:#}"); }
        assert_eq!(check(kv,L::I8,false,MediaMode::Off,None,false,Some(0),128,p).unwrap_err()
            .downcast_ref::<BmsError>(),Some(&BmsError::DecodeRows(128)));
    }
    Ok(())
}

#[test]
fn mini_ordinary_host_mapping_admission_is_unchanged() -> anyhow::Result<()> {
    use crate::{families::inkling2_mini::admission::gather, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest};
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
    let (cfg,dir,checkpoint)=mini_test_checkpoint()?;
    let input=PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let shape=PrefillShape {rows:256,waves:1};
    let facts=gather(&FactsRequest {
        vision:cuteafd_loader_plan::plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
        checkpoint:&checkpoint,catalog:input.expert_catalog()?,cfg:&cfg,
        kv_format:cuteafd_core::GqaRowServingLayout::I8,swa_format:cuteafd_core::GqaRowServingLayout::I8,
        drafter:None,dflash:None,manifest_path:None,manifest:None,
        coordinator:Coordinator::Planned {card:cuteafd_loader_placement::placement::CoordinatorCard::planned(96<<30,None)},
        prefill:shape,decode_graphs:false,decode_graph_buckets:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),
        target_pool_tokens:None,sequences:4,host:(512<<30,480<<30),
        host_cache_bytes:Some(9*(256<<20)),prefix_entries:8,prefix_mark_budget:2<<30,
        head:cuteafd_loader_plan::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
        resident_weight_limit:cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
    })?;
    let req=shared::request(facts.context,Some(8192),facts.routed.len(),shape,
        Operation::Serving,facts.resident_weight_limit);
    let admitted=cuteafd_core::memory_policy::MemoryPolicy {gpu_reserve:Some(0),..Default::default()}
        .scoped(||facts.admit(req))?;
    assert!(admitted.bms_candidate().is_none());
    let plan=&admitted.solved;
    let prefix:Vec<_>=plan.facts.allocations.iter().filter(|a|a.id.starts_with("host.prefix.")).collect();
    assert_eq!(prefix.len(),9);
    let maps:Vec<_>=plan.facts.driver_page_tables.iter().filter(|m|m.backing.starts_with("host.prefix.")).collect();
    assert_eq!(maps.len(),prefix.len());
    for backing in prefix {
        let matched:Vec<_>=maps.iter().filter(|row|row.backing==backing.id).collect();
        assert_eq!(matched.len(),1);
        assert_eq!(matched[0].mapped_bytes,backing.bytes);
        assert_eq!(matched[0].bytes(),(256<<20)/512);
    }
    assert_eq!(maps.iter().map(|row|row.bytes()).sum::<u64>(),4_718_592);
    Ok(())
}

/// Sub-MiB device requests share SM120 driver blocks: each phase charges one
/// rounding over every live small request on the GPU. Measured Mini 1x RTX
/// min runs (2026-12-10, w47 and w49): 15,192,320 B of small requests (the
/// device sampler's 15 planes among them) took 1,584,896 B the plan lacked.
#[test]
fn mini_sub_mib_requests_charge_the_shared_driver_block_rounding() -> anyhow::Result<()> {
    use crate::{families::inkling2_mini::admission::gather, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest};
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape};
    let (cfg,dir,checkpoint)=mini_test_checkpoint()?;
    let input=PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let shape=PrefillShape {rows:256,waves:1};
    let facts=gather(&FactsRequest {
        vision:cuteafd_loader_plan::plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
        checkpoint:&checkpoint,catalog:input.expert_catalog()?,cfg:&cfg,
        kv_format:cuteafd_core::GqaRowServingLayout::I8,swa_format:cuteafd_core::GqaRowServingLayout::I8,
        drafter:None,dflash:None,manifest_path:None,manifest:None,
        coordinator:Coordinator::Planned {card:cuteafd_loader_placement::placement::CoordinatorCard::planned(96<<30,None)},
        prefill:shape,decode_graphs:false,decode_graph_buckets:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),
        target_pool_tokens:None,sequences:4,host:(512<<30,480<<30),
        host_cache_bytes:None,prefix_entries:8,prefix_mark_budget:2<<30,
        head:cuteafd_loader_plan::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
        resident_weight_limit:cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
    })?;
    let req=shared::request(facts.context,Some(8192),facts.routed.len(),shape,
        Operation::Serving,facts.resident_weight_limit);
    // Default policy: a GPU reserve override drops anonymous allowances.
    let plan=cuteafd_core::memory_policy::MemoryPolicy::default().scoped(||facts.admit(req))?.solved;
    let gpu=Location::coordinator(0);
    assert!(plan.facts.allocations.iter().any(|owner| owner.id.contains(".sampler.") && owner.location==gpu),
        "the device sampler planes are planned");
    assert!(cuteafd_loader_placement::placement::planner::assert_pooled_small_rounding(&plan,gpu)>0);
    Ok(())
}

/// CPU-only actual bundled checkpoint header/manifest, fixed injected budgets.
/// No DSO, CUDA, payload fetch or private BMS activation.
#[test]
#[ignore = "requires CUTEAFD_MINI_G8_SNAPSHOT and CUTEAFD_MINI_G8_PROGRAMS"]
fn mini_actual_bundled_draft_pinned_uploads_are_admitted_once() -> anyhow::Result<()> {
    use crate::families::inkling2::draft::Selection;
    use crate::{families::inkling2_mini::admission::gather, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest};
    use crate::families::inkling2::recurrent_draft::runtime::ORDERED_UPLOAD_PLANES;
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Location, placement::planner::Lifetime, placement::planner::Phase};
    use cuteafd_core::{GqaRowServingLayout, GqaPlaneKvLayout};
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_MINI_G8_SNAPSHOT")?);
    let manifest_path = std::path::PathBuf::from(std::env::var("CUTEAFD_MINI_G8_PROGRAMS")?);
    let manifest = std::sync::Arc::new(serde_json::from_slice::<serde_json::Value>(&std::fs::read(&manifest_path)?)?);
    assert_eq!(manifest["sparkinfer_revision"], crate::families::inkling2::bms_plan::pinned_revision()?);
    let input = PlanInput::open_with_families(&snapshot, crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let cfg = crate::families::inkling2_mini::Inkling2MiniConfig::from_hf(&checkpoint.config)?;
    let prefill = PrefillShape { rows: 64, waves: 1 };
    for global in [GqaRowServingLayout::I8,GqaRowServingLayout::I4m,GqaRowServingLayout::I8I4m] {
    let facts = gather(&FactsRequest {
        checkpoint, catalog: input.expert_catalog()?, cfg: &cfg,
        vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
        kv_format: global, swa_format: GqaRowServingLayout::I8,
        drafter: Some(Selection { kv_cache: GqaPlaneKvLayout::Fp8, sms: 188 }), dflash: None,
        manifest_path: Some(&manifest_path), manifest: Some(manifest.clone()),
        coordinator: Coordinator::Planned { card: cuteafd_loader_placement::placement::CoordinatorCard::planned(96<<30,None) },
        prefill, decode_graphs: false, decode_graph_buckets: false, decode_rows: 64, context_tokens: 2048, pool_tokens: Some(8192),
        target_pool_tokens: None, sequences: 4, host:(512<<30,480<<30),
        host_cache_bytes: Some(0), prefix_entries: 8, prefix_mark_budget: 2<<30,
        head: cuteafd_loader_plan::plan::layout::LayoutOptions::default().bf16_target_head, expert_usage: false,
        resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
    }).map_err(|r| anyhow::anyhow!("{}: {}", r.what,r.how))?;
    let draft = &facts.drafter.as_ref().unwrap().layout;
    assert_eq!(draft.config.transformer.block, 8);
    let rank = &draft.runtime[0];
    let mut expected = std::collections::BTreeMap::new();
    for (name, bytes) in &rank.buffers {
        if ORDERED_UPLOAD_PLANES.contains(&name.as_str()) || name == "rotary.frequencies" {
            expected.insert(format!("rank.{name}"), *bytes as u64);
        }
    }
    assert_eq!(expected.len(), 7);
    expected.insert("rank.derived.fuse_alpha".into(), 32);
    expected.insert("verify.table".into(), 64*12);
    assert!(facts.prefix_mark_slots > 0);
    for mark in 0..facts.prefix_mark_slots {
        expected.insert(format!("mark.{mark}.header"), 16);
    }
    let req = shared::request(facts.context, Some(8192), facts.routed.len(), prefill, Operation::Serving, facts.resident_weight_limit);
    let solved = cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
        .scoped(|| facts.admit(req))?;
    if let Some(candidate)=solved.bms_candidate() {
        candidate.validate_solved(&solved.solved)?;
        let rank=&candidate.ranks[0];
        let cache=rank.mini_cache_layout(&cfg)?;
        assert_eq!(cache.global_slots.len(),8);
        assert_eq!(cache.page_bytes,64*rank.bms.geometry.page.record+4*rank.bms.geometry.page.header);
        assert_eq!(cache.sequence_bytes,rank.base_mark_bytes+rank.bms.staging.slot_bytes()?);
    }
    assert_eq!(solved.bms_candidate().is_some(),global.bms_layout().is_some());
    let solved=solved.solved;
    assert_eq!(solved.pool_tokens, 8192);
    let pins = solved.facts.allocations.iter().filter(|a| a.id.starts_with("inkling2_mini.draft.pinned.")).collect::<Vec<_>>();
    assert_eq!(pins.len(), expected.len());
    for pin in pins {
        let key = pin.id.strip_prefix("inkling2_mini.draft.pinned.").unwrap();
        assert_eq!(expected.remove(key), Some(pin.bytes));
        assert_eq!(pin.location, Location::PINNED);
        assert_eq!(pin.lifetime, Lifetime { first: Phase::DraftLoad, last: Phase::Growth });
        let mapping = solved.facts.driver_page_tables.iter().filter(|m| m.backing == pin.id).collect::<Vec<_>>();
        assert_eq!(mapping.len(), 1);
        assert_eq!(mapping[0].mapped_bytes, pin.bytes);
    }
    assert!(expected.is_empty());
    }
    Ok(())
}

/// Explicit offline replay of real header inventory + installed manifest, with
/// recorded fixed memory inputs; no live GPU inventory or data/weight load.
#[test]
#[ignore = "requires the separately supplied Mini/DFlash2 snapshots and PROGRAMS manifest"]
fn mini_dflash_real_headers_fixed_budget() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{placement::planner::serving::BlasHead, placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
    use std::path::PathBuf;

    let target = PathBuf::from(std::env::var("CUTEAFD_MINI526_TARGET")?);
    let draft = PathBuf::from(std::env::var("CUTEAFD_MINI526_DFLASH")?);
    let manifest = PathBuf::from(std::env::var("CUTEAFD_MINI526_PROGRAMS")?);
    // Fixed, recorded inputs from the #9968 dry-run (not a live capacity probe).
    let gpu_bytes = 101_973_491_712;
    let host = (197_356_064_768, 163_934_642_176);
    let input = PlanInput::open_with_families(&target, crate::FAMILIES)?;
    for (head, dflash) in [
        (BlasHead::TensorLt, false),
        (BlasHead::TensorLt, true),
        (BlasHead::Gemm, true),
    ] {
        let mut opts = PlanOptions::default();
        opts.placement = ExpertPlacement::Local;
        opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        opts.audio = cuteafd_loader_plan::plan::MediaMode::Off;
        opts.decode_rows = Some(64);
        opts.coordinator_gpu_budget_bytes = gpu_bytes;
        opts.coordinator_budget_bytes = gpu_bytes;
        opts.inventory_host_memory = Some(host);
        opts.inventory_workspace_manifest = Some(manifest.clone());
        opts.mapped_scale_host_budget_bytes = Some(host.1);

        let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        layout.rtx_bytes = vec![gpu_bytes];
        layout.physical_sms = Some(188);
        layout.host_memory = Some(host);
        layout.concurrency = 64;
        layout.decode_rows = 64;
        layout.prefill_rows = 4096;
        layout.prefill_unit_rows = Some(4096);
        layout.prefill_waves = 1;
        layout.context_tokens = 1_048_576;
        layout.pool_tokens = None;
        layout.target_pool_tokens = Some(2_097_152);
        layout.inkling_kv = GqaRowServingLayout::I8;
        layout.inkling_swa_kv = GqaRowServingLayout::I8;
        layout.draft_kv_cache = GqaPlaneKvLayout::Fp8;
        layout.inkling_dspark = false;
        layout.inkling_mini_dflash = dflash.then(|| draft.clone());
        layout.decode_graphs = true;
        layout.workspace_manifest = Some(manifest.clone());
        layout.bf16_target_head = head;
        layout.weight_budget_bytes = gpu_bytes;
        opts.layout = Some(layout);

        let report = input.plan(&opts)?;
        assert!(report.fits && report.placement_supported, "{head:?} {dflash}: {:?}", report.hints);
        let layout = report.memory_layout.as_ref().expect("TP1 planner layout");
        let ledger = report.phase_ledger.as_ref().expect("solved phase ledger");
        assert_eq!(layout.devices.len(), 1);
        assert!(layout.pool_tokens >= 2_097_152);
        let items = &layout.devices[0].items;
        let init = items.iter().filter(|i| i.group.starts_with(BLAS_INITIALIZATION_OWNER)).collect::<Vec<_>>();
        let handles = items.iter().filter(|i| i.group.starts_with(CUBLAS_HANDLE_OWNER)).collect::<Vec<_>>();
        assert_eq!(init.len(), 1);
        assert_eq!(init[0].bytes, 2 << 20);
        let expected = usize::from(dflash || head.gemm());
        assert_eq!(handles.len(), expected);
        assert_eq!(handles.iter().map(|i| i.bytes).sum::<u64>(), (expected as u64) * (64 << 20));
        for phase in &ledger.phases {
            assert!(phase.owned + phase.opaque <= phase.available, "{phase:?}");
        }
        println!("CPU_SIMULATED_CAPACITY head={head:?} dflash={dflash} pool={} context={} host={} init={} handles={} min_margin={}",
            layout.pool_tokens, ledger.served_context_tokens, report.host_budget_bytes,
            init[0].bytes, handles.iter().map(|i| i.bytes).sum::<u64>(),
            ledger.phases.iter().map(|p| p.available - p.owned - p.opaque).min().unwrap());
    }
    Ok(())
}

#[test]
fn mini_physical_driver_allowances_persist_under_gpu_reserve_override() -> anyhow::Result<()> {
    use crate::{families::inkling2_mini::admission::gather, families::inkling2_mini::admission::Coordinator, families::inkling2_mini::admission::FactsRequest};
    use crate::placement::families::inkling2_mini as shared;
    use cuteafd_loader_placement::{placement::planner::serving::BlasHead, placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER, placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let (cfg, dir, checkpoint) = mini_test_checkpoint()?;
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let shape = PrefillShape { rows: 256, waves: 1 };
    let admit = |reserve: Option<u64>| -> anyhow::Result<_> {
        MemoryPolicy { gpu_reserve: reserve, ..Default::default() }.scoped(|| {
            let facts = gather(&FactsRequest {
                vision: cuteafd_loader_plan::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
                checkpoint: &checkpoint, catalog: input.expert_catalog()?, cfg: &cfg,
                kv_format: cuteafd_core::GqaRowServingLayout::I8, swa_format: cuteafd_core::GqaRowServingLayout::I8,
                drafter: None, dflash: None, manifest_path: None, manifest: None,
                coordinator: Coordinator::Planned { card: cuteafd_loader_placement::placement::CoordinatorCard::planned(96 << 30, None) },
                prefill: shape, decode_graphs: false, decode_graph_buckets: false, decode_rows: 64, context_tokens: 4096, pool_tokens: Some(8192),
                target_pool_tokens: None, sequences: 4, host: (512 << 30, 480 << 30),
                host_cache_bytes: Some(0), prefix_entries: 8, prefix_mark_budget: 2 << 30,
                head: BlasHead::Gemm, expert_usage: false,
                resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
            })?;
            let req = shared::request(facts.context, Some(8192), facts.routed.len(), shape,
                Operation::Serving, facts.resident_weight_limit);
            Ok(facts.admit(req)?.solved)
        })
    };
    let baseline = admit(None)?;
    let pick = |plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan, prefix: &str| -> Vec<_> {
        plan.facts.allowances.iter().filter(|a| a.source.starts_with(prefix)).cloned().collect()
    };
    let expected_slabs = pick(&baseline, "inkling2_mini/driver-stream-slabs/gpu0");
    let expected_code = pick(&baseline, "Inkling 2 Mini selected-program loaded code");
    let expected_handles = pick(&baseline, CUBLAS_HANDLE_OWNER);
    let expected_init = pick(&baseline, BLAS_INITIALIZATION_OWNER);
    assert_eq!(expected_slabs.len(), 1);
    assert_eq!(expected_code.len(), 1);
    assert!(!expected_handles.is_empty());
    assert!(!expected_init.is_empty());
    for reserve in [0u64, 256 << 20] {
        let solved = admit(Some(reserve))?;
        assert_eq!(solved.budgets[0].headroom, reserve);
        assert_eq!(pick(&solved, "inkling2_mini/driver-stream-slabs/gpu0"), expected_slabs, "reserve={reserve}");
        assert_eq!(pick(&solved, "Inkling 2 Mini selected-program loaded code"), expected_code, "reserve={reserve}");
        assert_eq!(pick(&solved, CUBLAS_HANDLE_OWNER), expected_handles, "reserve={reserve}");
        assert_eq!(pick(&solved, BLAS_INITIALIZATION_OWNER), expected_init, "reserve={reserve}");
    }
    Ok(())
}

#[test]
fn inkling2_mini_plan_and_gather_refuse_undersized_host_cache_and_accept_zero_and_minimum() -> anyhow::Result<()> {
    let (_cfg, dir, _checkpoint) = mini_test_checkpoint()?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let run = |host_cache_bytes| {
        let mut opts = PlanOptions::default();
        opts.placement = ExpertPlacement::Local;
        opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        layout.host_memory = Some((256 << 30, 200 << 30));
        layout.mimo_prefix_entries = 8;
        layout.host_cache_bytes = host_cache_bytes;
        opts.layout = Some(layout);
        input.plan(&opts)
    };
    let off = run(Some(0))?;
    assert!(off.fits && off.placement_supported, "{:?}", off.hints);
    for (bad, size_text) in [(1u64, "1 B"), (511 << 20, "511 MiB")] {
        let msg = match run(Some(bad)) {
            Err(err) => format!("{err:#}"),
            Ok(report) => {
                assert!(!report.fits || !report.placement_supported, "inkling2_mini must refuse {bad}");
                report.hints.iter().map(|h| format!("{}: {}", h.what, h.how)).collect::<Vec<_>>().join(" | ")
            }
        };
        assert!(
            msg.contains(size_text)
                && msg.contains("HOST_CACHE_BYTES to at least 512 MiB")
                && msg.contains("or to 0 to turn it off"),
            "inkling2_mini bad={bad}: {msg}"
        );
    }
    let at_min = run(Some(512 << 20))?;
    assert!(at_min.fits && at_min.placement_supported, "{:?}", at_min.hints);
    // Auto on a 1 GiB host cleanly disables the host tier instead of failing as undersized.
    let mut small_opts = PlanOptions::default();
    small_opts.placement = ExpertPlacement::Local;
    small_opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    let mut small_layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
    small_layout.host_memory = Some((1 << 30, 900 << 20));
    small_layout.mimo_prefix_entries = 8;
    small_layout.host_cache_bytes = None;
    small_opts.layout = Some(small_layout);
    let small_auto = input.plan(&small_opts)?;
    assert_eq!(small_auto.host_budget_bytes, 0);
    assert!(
        small_auto.hints.iter().all(|h| !h.what.contains("can store nothing") && !h.what.contains("resolves to zero")),
        "{:?}",
        small_auto.hints
    );
    Ok(())
}
