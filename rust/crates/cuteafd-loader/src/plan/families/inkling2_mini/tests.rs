use super::*;
use crate::families::inkling2_mini::config::tests::release_config;
use crate::families::inkling2_mini::weight_layout::{
    CONTROLLER_STREAMS, CROSS_PASS_KV_QUERIES, CROSS_PASS_QUERIES,
};
use crate::plan::{testing::*, ExpertPlacement, PlanInput, PlanOptions};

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

pub(crate) fn mini_test_checkpoint() -> anyhow::Result<(crate::families::inkling2_mini::Inkling2MiniConfig, tempfile::TempDir, crate::plan::Checkpoint)> {
    let dir = tempfile::tempdir()?;
    let raw = mini_snapshot_tensors();
    let specs: Vec<_> = raw
        .iter()
        .map(|(dtype, name, shape)| t(name.clone(), dtype, shape))
        .collect();
    write_snapshot(dir.path(), &release_config(), &specs, None);
    let checkpoint = crate::plan::Checkpoint::open(dir.path())?;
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
    let input = PlanInput::open(dir.path()).unwrap();
    let mut opts = PlanOptions::default();
    opts.placement = ExpertPlacement::Local;
    opts.vision = crate::plan::MediaMode::Off;
    opts.layout = Some(crate::plan::layout::LayoutOptions::default());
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
    wide_opts.vision = crate::plan::MediaMode::Off;
    let mut wide_layout_opts = crate::plan::layout::LayoutOptions::default();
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
    use crate::serving_capacity::inkling2_mini_graphs::{self, KeySpace};

    let (_cfg, dir, _checkpoint) = mini_test_checkpoint().unwrap();
    let input = PlanInput::open(dir.path()).unwrap();
    let charge = |concurrency: u64, decode_rows: u32| -> (u64, usize) {
        let mut opts = PlanOptions::default();
        opts.placement = ExpertPlacement::Local;
        opts.vision = crate::plan::MediaMode::Off;
        let mut layout = crate::plan::layout::LayoutOptions::default();
        layout.concurrency = concurrency;
        layout.decode_rows = decode_rows;
        layout.inkling_dspark = false;
        opts.layout = Some(layout);
        let report = input.plan(&opts).unwrap();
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
    let input = PlanInput::open(dir.path()).unwrap();

    // Default bare header-only plan (no manifest) uses i8/i8 and admits cleanly.
    let mut opts = PlanOptions::default();
    opts.placement = ExpertPlacement::Local;
    opts.vision = crate::plan::MediaMode::Off;
    opts.layout = Some(crate::plan::layout::LayoutOptions::default());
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
    assert!(refused.hints.iter().any(|h| h.what.contains("missing selected integer target export")),
        "{:?}", refused.hints);
}

#[test]
fn mini_pre_weight_sample_is_one_owner_and_admits_the_forecast_plan() -> anyhow::Result<()> {
    use crate::families::inkling2_mini::admission::{gather, Coordinator, FactsRequest};
    use crate::placement::families::inkling2_mini as shared;
    use crate::placement::planner::{Operation, PrefillShape};
    use crate::placement::sampled_baseline::testing::{assert_charged_once, sampled};

    let (cfg, dir, checkpoint) = mini_test_checkpoint()?;
    let input = PlanInput::open(dir.path())?;
    let opts = crate::plan::layout::LayoutOptions::default();
    let prefill = PrefillShape { rows: 2048, waves: 1 };
    let planned = gather(&FactsRequest {
        vision: crate::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
        checkpoint: &checkpoint, catalog: input.expert_catalog()?, cfg: &cfg,
        kv_format: opts.inkling_kv, swa_format: opts.inkling_swa_kv, drafter: None, dflash: None,
        manifest_path: None, manifest: None,
        coordinator: Coordinator::Planned { card: crate::placement::CoordinatorCard::planned(opts.rtx_bytes[0], None) },
        prefill, decode_graphs: true, decode_rows: opts.decode_rows, context_tokens: 0, pool_tokens: None,
        target_pool_tokens: None, sequences: opts.resolved_concurrency("inkling2_mini"),
        host: crate::plan::testing::SimulatedHost::raptor().host_ram, host_cache_bytes: None,
        prefix_entries: opts.prefix_entries("inkling2_mini"), prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        head: opts.bf16_target_head, expert_usage: false,
        resident_weight_limit: crate::placement::ResidentWeights(u64::MAX),
    }).map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    let request = shared::request(planned.context, None, planned.routed.len(), prefill, Operation::Serving,
        planned.resident_weight_limit);
    let (budgets, samples) = sampled(&planned.budgets);
    assert_eq!(samples.len(), 1);
    let live = shared::MiniInputs { budgets, ..planned.clone() };
    let forecast = planned.admit(request.clone())?;
    let measured = live.admit(request)?;
    assert_charged_once(&forecast.solved, &measured.solved, &samples);
    crate::placement::sampled_baseline::testing::assert_ledger_gains_owner(&forecast.placement.items, &measured.placement.items, &samples);
    Ok(())
}

#[test]
fn fp8_swa_private_reconciliation_captures_mini_physical_contract() -> anyhow::Result<()> {
    use crate::families::inkling2_mini::admission::{self, Coordinator, FactsRequest, SelectedWeights};
    use crate::placement::families::{inkling2::assert_captured_swa_curves, inkling2_mini as shared};
    use crate::placement::planner::{Operation, PrefillShape, Recipe, ComponentKind};
    use cuteafd_core::GqaRowServingLayout as L;
    let (cfg,dir,checkpoint)=mini_test_checkpoint()?;
    let input=PlanInput::open(dir.path())?;
    let manifest: serde_json::Value=serde_json::from_str(include_str!("../../../../tests/fixtures/inkling2_fp8_swa_records.json"))?;
    let shape=PrefillShape {rows:256,waves:1};
    let request=FactsRequest {
        vision:crate::plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
        checkpoint:&checkpoint,catalog:input.expert_catalog()?,cfg:&cfg,kv_format:L::I8,swa_format:L::Fp8,
        drafter:None,dflash:None,manifest_path:None,manifest:Some(manifest.clone().into()),
        coordinator:Coordinator::Planned {card:crate::placement::CoordinatorCard::planned(96<<30,None)},
        prefill:shape,decode_graphs:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),target_pool_tokens:None,
        sequences:4,host:(512<<30,480<<30),host_cache_bytes:Some(512<<20),prefix_entries:8,prefix_mark_budget:2<<30,
        head:crate::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
        resident_weight_limit:crate::placement::ResidentWeights(u64::MAX),
    };
    let inputs=admission::gather_with_weights(&request,SelectedWeights::new(&checkpoint,&cfg,false)?)?;
    let req=shared::request(inputs.context,Some(8192),inputs.routed.len(),shape,
        Operation::Serving,inputs.resident_weight_limit);
    // This is the exact public reprepare error observed at physical startup.
    assert!(inputs.prepare(&req).unwrap_err().to_string().contains("Inkling SWA"));
    assert!(inputs.admit(req.clone()).is_err());
    let (admitted,contract)=inputs.admit_fp8_swa_fixture(req, &manifest)?;
    assert_eq!(inputs.swa_format,L::Fp8);
    assert_eq!(admitted.solved.pool_tokens,8192);
    assert_captured_swa_curves(&contract,&admitted.solved,"inkling2_mini")?;
    // Expected active rings from the actual native export descriptor, not i8.
    let record=manifest["programs"].as_array().unwrap().iter().find(|p|p["name"]=="inkling2_mini_local_attention_decode_fp8_v2_m64").unwrap();
    let bytes=record["geometry"]["record_bytes"].as_u64().unwrap()
        *record["geometry"]["ring_rows"].as_u64().unwrap()*40*inputs.sequences;
    let active=contract.components.iter().find(|c|matches!(&c.kind,ComponentKind::Allocation {template,..}
        if template.id=="inkling2_mini.cache.0.active")).unwrap();
    assert_eq!(active.bytes.0[0].bytes_at_first,bytes);
    // Absent linked-candidate descriptor coverage is a refusal even in the
    // fixture path; the runtime's separate actual table guard remains required.
    let mut missing=manifest.clone();
    missing["programs"].as_array_mut().unwrap().retain(|p|p["name"]!="inkling2_mini_local_attention_decode_fp8_v2_m64");
    assert!(inputs.admit_fp8_swa_fixture(admitted.solved.request.clone(),&missing).is_err());
    Ok(())
}

#[test]
fn inkling_bms_private_full_solver_mini() -> anyhow::Result<()> {
    use crate::families::inkling2::{bms_plan,draft::prefix_mark_slots};
    use crate::families::inkling2_mini::admission::{self, Coordinator, FactsRequest, SelectedWeights};
    use crate::placement::families::inkling2_mini as shared;
    use crate::placement::planner::{Operation, PrefillShape, Recipe, ComponentKind};
    use cuteafd_core::GqaRowServingLayout as L;
    let (cfg,dir,checkpoint)=mini_test_checkpoint()?;
    let input=PlanInput::open(dir.path())?;
    let manifest=bms_plan::test_manifest()?;
    let revision=bms_plan::pinned_revision()?;
    let shape=PrefillShape {rows:256,waves:1};
    for global in [L::I4m,L::I8I4m] {
        let request=FactsRequest {
            vision:crate::plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
            checkpoint:&checkpoint,catalog:input.expert_catalog()?,cfg:&cfg,kv_format:global,swa_format:L::I8,
            drafter:None,dflash:None,manifest_path:None,manifest:Some(manifest.clone()),
            coordinator:Coordinator::Planned {card:crate::placement::CoordinatorCard::planned(96<<30,None)},
            prefill:shape,decode_graphs:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),target_pool_tokens:None,
            sequences:4,host:(512<<30,480<<30),host_cache_bytes:Some(512<<20),prefix_entries:8,prefix_mark_budget:2<<30,
            head:crate::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
            resident_weight_limit:crate::placement::ResidentWeights(u64::MAX),
        };
        let weights=||SelectedWeights::new(&checkpoint,&cfg,false);
        assert!(admission::gather_with_weights(&request,weights()?).is_err());
        let prepared=admission::gather_bms_with_weights(&request,weights()?,&revision)?;
        let candidate=prepared.prototype();
        let geom=cuteafd_core::prefix::HostCacheGeometry {unit_rows:64,page_bytes:candidate.host_page_bytes,
            mark_bytes:candidate.host_mark_bytes,draft_bytes:0,draft_page_bytes:0};
        let quota=geom.resolve(request.host_cache_bytes,4096,4,512<<30,geom.chunk_bytes()).unwrap();
        assert_eq!(prepared.inputs().host_prefix.quota_bytes,quota);
        assert_eq!(prepared.inputs().prefix_mark_slots,prefix_mark_slots(4,8,candidate.mark_budget_bytes,0,2<<30,true)?);
        let req=shared::request(prepared.inputs().context,Some(8192),prepared.inputs().routed.len(),shape,
            Operation::Serving,prepared.inputs().resident_weight_limit);
        let contract=prepared.prepare(&req)?;
        let page=candidate.ranks[0].bms.geometry.page.stride() as u64;
        let component=contract.components.iter().find(|c|matches!(&c.kind,ComponentKind::Allocation {template,..}
            if template.id=="inkling2_mini.kv.5.0.records")).unwrap();
        assert_eq!(component.bytes.at(97)?,crate::placement::planner::sm120_request_backing(97*page)?);
        let solved=prepared.admit(req)?;
        solved.candidate().validate_solved(solved.solved())?;
        let mut bad=solved.solved().clone();
        bad.facts.allocations.retain(|a|a.id!="inkling2_mini.cache.0.bms_seal_list.upload");
        assert!(solved.candidate().validate_solved(&bad).is_err());
        assert_eq!(solved.solved().pool_tokens,8192);
    }
    Ok(())
}

/// Private G9 sizing preflight only: actual checkpoint headers and immutable
/// staged native metadata, fixed budgets, no driver, host allocation or model run.
#[test]
#[ignore = "requires CUTEAFD_INKLING_G9_SNAPSHOT and CUTEAFD_INKLING_G9_PROGRAMS"]
fn inkling_bms_private_actual_mini_host_prefix_owners() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use crate::families::inkling2::{bms_plan, draft::prefix_mark_slots};
    use crate::families::inkling2_mini::admission::{self, Coordinator, FactsRequest, SelectedWeights};
    use crate::placement::families::inkling2_mini as shared;
    use crate::placement::planner::{Location, Operation, PrefillShape, ResolvedPlan, serving::{HostPrefixOwners, ServingOwners}};
    use cuteafd_core::{GqaRowServingLayout as L, prefix::HostCacheGeometry};
    use sha2::{Digest, Sha256};

    let path = |name| -> anyhow::Result<std::path::PathBuf> {
        Ok(std::env::var_os(name).with_context(|| format!("missing {name}"))?.into())
    };
    let snapshot = path("CUTEAFD_INKLING_G9_SNAPSHOT")?;
    let manifest_path = path("CUTEAFD_INKLING_G9_PROGRAMS")?;
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    // Immutable Mini own-text native checkpoint identity and Batch3 manifest.
    assert_eq!(snapshot.file_name().and_then(|n| n.to_str()), Some("7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"));
    assert_eq!(digest(&std::fs::read(snapshot.join("config.json"))?), "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2");
    assert_eq!(digest(&std::fs::read(snapshot.join("tokenizer.json"))?), "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6");
    let bytes = std::fs::read(manifest_path)?;
    assert_eq!(digest(&bytes), "451182ad2b52e9da5e68f032bb4a27af2e3e79522d02bba2d3fe76ce5d119886");
    let manifest = std::sync::Arc::new(serde_json::from_slice::<serde_json::Value>(&bytes)?);
    let revision = bms_plan::pinned_revision()?;
    assert_eq!(revision, "32c99937849040ce89c5b7dacd3b4258fbd44c93");
    assert_eq!(manifest["sparkinfer_revision"].as_str(), Some(revision.as_str()));
    let input = PlanInput::open(&snapshot)?;
    let checkpoint = input.checkpoint();
    let cfg = crate::families::inkling2_mini::Inkling2MiniConfig::from_hf(&checkpoint.config)?;
    let catalog = input.expert_catalog()?;
    let shape = PrefillShape { rows: 64, waves: 1 };

    // An explicit host cache quota can legally buy zero complete snapshots in
    // the ordinary planner. This *qualification fixture* refuses such a quota,
    // and validates the actual selected slab allocations, not just a total.
    let require_complete_host_snapshot = |geom: HostCacheGeometry, owners: HostPrefixOwners,
        context: u64, solved: &ResolvedPlan| -> anyhow::Result<()> {
        ensure!(owners.chunk_bytes > 0 && geom.conversations(owners.quota_bytes, context, owners.chunk_bytes) > 0,
            "private G9 quota cannot hold one complete prefix snapshot");
        let expected = owners.allocations("host.prefix", ServingOwners::LIFETIME)?;
        let selected = solved.facts.allocations.iter().filter(|a| a.id.starts_with("host.prefix.")).collect::<Vec<_>>();
        ensure!(selected.len() == expected.len(), "private G9 host slab count differs");
        for e in &expected {
            let mut entries = selected.iter().filter(|a| a.id == e.id);
            let got = entries.next().context("private G9 host slab missing")?;
            ensure!(entries.next().is_none() && got.bytes == e.bytes && got.location == Location::PINNED
                && got.lifetime == e.lifetime && got.category == e.category && got.view.is_none(),
                "private G9 host slab differs: {}", e.id);
        }
        Ok(())
    };

    for format in [L::I4m, L::I8I4m] {
        let request = |quota| FactsRequest {
            vision: crate::plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
            checkpoint, catalog, cfg: &cfg, kv_format: format, swa_format: L::I8,
            drafter: None, dflash: None, manifest_path: None, manifest: Some(manifest.clone()),
            coordinator: Coordinator::Planned { card: crate::placement::CoordinatorCard::planned(96<<30,None) },
            prefill: shape, decode_graphs: false, decode_rows: 64, context_tokens: 8192,
            pool_tokens: Some(8192), target_pool_tokens: None, sequences: 4,
            host: (512<<30, 480<<30), host_cache_bytes: quota, prefix_entries: 8, prefix_mark_budget: 2<<30,
            head: crate::plan::layout::LayoutOptions::default().bf16_target_head, expert_usage: false,
            resident_weight_limit: crate::placement::ResidentWeights(u64::MAX),
        };
        let weights = || SelectedWeights::new(checkpoint, &cfg, false);
        assert!(admission::gather_with_weights(&request(None), weights()?).is_err());
        let prepared = admission::gather_bms_with_weights(&request(None), weights()?, &revision)?;
        let admitted_context = prepared.inputs().context.maximum;
        assert_eq!(admitted_context, 8192);
        let host = prepared.inputs().host_prefix;
        let req = shared::request(prepared.inputs().context, Some(8192), prepared.inputs().routed.len(), shape,
            Operation::Serving, prepared.inputs().resident_weight_limit);
        let solved = prepared.admit(req)?;
        let candidate = solved.candidate();
        candidate.validate_solved(solved.solved())?;
        let rank = &candidate.ranks[0];
        let cache = rank.mini_cache_layout(&cfg)?;
        assert_eq!(candidate.ranks.len(), 1);
        assert_eq!(cache.global_slots.len(), 8);
        let page = rank.bms.geometry.page;
        assert!(page.header > 0);
        assert_eq!(page.headers(), 4);
        assert_eq!(cache.page_bytes, 64 * page.record + 4 * page.header);
        let page_bytes = (cache.global_slots.len() * cache.page_bytes) as u64;
        let staging = rank.bms.staging.slot_bytes()?;
        assert_eq!(cache.sequence_bytes, rank.base_mark_bytes + staging);
        assert_eq!(rank.mark_offset, rank.base_mark_bytes);
        assert_eq!(candidate.host_page_bytes, page_bytes);
        assert_eq!(candidate.host_mark_bytes, cache.sequence_bytes as u64);
        assert_eq!(candidate.mark_budget_bytes, candidate.host_mark_bytes); // TP1, no replication
        let geom = HostCacheGeometry { unit_rows: 64, page_bytes,
            mark_bytes: cache.sequence_bytes as u64, draft_bytes: 0, draft_page_bytes: 0 };
        assert_eq!(host.quota_bytes, geom.resolve(None, admitted_context, 4, 512<<30, geom.chunk_bytes()).unwrap());
        assert_eq!(host.chunk_bytes, geom.chunk_bytes());
        let marks = prefix_mark_slots(4, 8, candidate.mark_budget_bytes, 0, 2<<30, true)?;
        assert_eq!(rank.shape.mark_slots, marks);
        let find = |id: &str| -> anyhow::Result<_> {
            let mut rows = solved.solved().facts.allocations.iter().filter(|a| a.id == id);
            let a = rows.next().context("private G9 owner missing")?;
            ensure!(rows.next().is_none() && a.view.is_none(), "private G9 duplicate or aliased owner {id}");
            Ok(a)
        };
        for slot in &cache.global_slots {
            let a = find(&format!("inkling2_mini.kv.{slot}.0.records"))?;
            assert_eq!((a.location, a.bytes), (Location::coordinator(0),
                crate::placement::planner::sm120_request_backing((cache.page_bytes * cache.pool_pages) as u64)?));
        }
        assert_eq!(find("inkling2_mini.cache.0.marks")?.bytes, (cache.sequence_bytes * marks) as u64);
        assert_eq!(find("inkling2_mini.cache.0.bms_staging")?.bytes, (staging * rank.shape.sequences) as u64);
        assert_eq!(find("inkling2_mini.cache.0.bms_seal_list.upload")?.location, Location::PINNED);
        require_complete_host_snapshot(geom, host, admitted_context, solved.solved())?;

        let mut bad = solved.solved().clone();
        let slab = bad.facts.allocations.iter_mut().find(|a| a.id == "host.prefix.0").unwrap();
        slab.bytes -= 1;
        assert!(require_complete_host_snapshot(geom, host, admitted_context, &bad).unwrap_err().to_string().contains("host slab differs"));
        let mut bad = solved.solved().clone();
        let marks = bad.facts.allocations.iter_mut().find(|a| a.id == "inkling2_mini.cache.0.marks").unwrap();
        marks.bytes -= staging as u64;
        assert!(candidate.validate_solved(&bad).is_err());
        let short = admission::gather_bms_with_weights(&request(Some(page_bytes - 1)), weights()?, &revision)?;
        assert_eq!(geom.conversations(short.inputs().host_prefix.quota_bytes, admitted_context,
            short.inputs().host_prefix.chunk_bytes), 0);
        assert!(require_complete_host_snapshot(geom, short.inputs().host_prefix, admitted_context, solved.solved())
            .unwrap_err().to_string().contains("cannot hold one complete prefix snapshot"));
        eprintln!("Mini {format:?}: pages={} page={} mark={} staging/slot={} marks={} host quota={} chunk={} complete contexts={}",
            cache.pool_pages, page_bytes, geom.mark_bytes, staging, rank.shape.mark_slots, host.quota_bytes, host.chunk_bytes,
            geom.conversations(host.quota_bytes, admitted_context, host.chunk_bytes));
    }
    Ok(())
}
