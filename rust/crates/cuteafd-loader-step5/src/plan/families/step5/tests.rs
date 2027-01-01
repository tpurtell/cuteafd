use super::*;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_plan::{plan::testing, plan::testing::Tensor as FixtureTensor, plan::*};
#[cfg(test)]
use cuteafd_loader_placement::plan::format;
#[cfg(test)]
use cuteafd_loader_plan::plan;
use serde_json::Value;

fn fixture(kind: &str) -> (Value, Vec<FixtureTensor>) { testing::step5_fixture(kind) }

pub fn snapshot(kind: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let (config,tensors) = fixture(kind);
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    dir
}

fn native_manifest(dir: &std::path::Path) -> std::path::PathBuf { testing::step5_native_manifest(dir) }

fn report(dir: &std::path::Path, gpus: usize, gib: u64, ranks: usize, pool: Option<u64>) -> PlanReport {
    report_context(dir, gpus, gib, ranks, pool, 0)
}

fn report_context(dir: &std::path::Path, gpus: usize, gib: u64, ranks: usize, pool: Option<u64>, context: u64) -> PlanReport {
    let manifest = native_manifest(dir);
    cuteafd_loader_plan::plan::testing::plan_with_families(dir, &report_options(&manifest, gpus, gib, ranks, pool, context), crate::FAMILIES).unwrap()
}

fn report_options(manifest: &std::path::Path, gpus: usize, gib: u64, ranks: usize, pool: Option<u64>, context: u64) -> PlanOptions {
    PlanOptions { placement: ExpertPlacement::from_spark_ranks(ranks),
        draft_ownership: Some(spec::DraftOwnership::None), vision: MediaMode::Off,
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![gib<<30;gpus], pool_tokens: pool, context_tokens: context,
            workspace_manifest: Some(manifest.to_path_buf()), ..Default::default() }),
        ..Default::default() }
}

#[test]
fn coordinator_headers_include_native_mtp_only_when_selected() -> anyhow::Result<()> {
    use std::collections::BTreeSet;
    let fixture = snapshot("fp8");
    let check = |path: &std::path::Path| -> anyhow::Result<()> {
        let off = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, path, false, false)?;
        let on = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, path, false, true)?;
        let inventory = Checkpoint::inventory(path)?;
        let model = Model::open(&inventory)?;
        let names = |cp: &Checkpoint| cp.tensors.iter()
            .map(|tensor| tensor.meta.name.clone()).collect::<BTreeSet<_>>();
        let off_names = names(&off);
        let on_names = names(&on);
        let expected_off = inventory.tensor_names().filter(|name| {
            model.tensors.get(*name).is_some_and(|tensor| !matches!(tensor.role.component,
                Component::Speculator | Component::SpeculatorExpert | Component::RoutedExpert
                    | Component::Vision | Component::Audio))
        }).map(str::to_owned).collect::<BTreeSet<_>>();
        assert_eq!(off_names, expected_off, "MTP-off target resident set changed");
        let predictors = inventory.tensor_names().filter(|name| {
            (92..95).any(|layer| name.starts_with(&format!("model.layers.{layer}.")))
        }).map(str::to_owned).collect::<BTreeSet<_>>();
        assert!(!predictors.is_empty());
        assert_eq!(on_names.difference(&off_names).cloned().collect::<BTreeSet<_>>(), predictors);
        assert!(off_names.is_subset(&on_names));
        assert_eq!(off.weight_map, on.weight_map);
        for stage in 0..3 {
            let layout = coordinator::RankWeightLayout::for_mtp_stage(&on, stage)?;
            assert_eq!(layout.operands.len(), 16);
            for operand in &layout.operands {
                assert!(!operand.sources.is_empty(), "native operand must retain source headers");
                for source in &operand.sources {
                    let header = on.tensors.iter().find(|tensor| tensor.meta.name == source.meta.name)
                        .expect("indexed predictor source must resolve to its own shard header");
                    assert_eq!(on.weight_map.get(&source.meta.name), Some(&header.shard));
                    assert!(!off_names.contains(&source.meta.name));
                }
            }
        }
        assert_eq!(names(&cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, path, false, false)?), off_names);
        eprintln!("Step-5 coordinator headers: target={} predictor={} stages=3 index_bound=true mtp_off_unchanged=true",
            off_names.len(), predictors.len());
        Ok(())
    };
    check(fixture.path())?;
    if let Some(snapshot) = std::env::var_os("CUTEAFD_STEP5_HEADER_SNAPSHOT") {
        check(std::path::Path::new(&snapshot))?;
    }
    Ok(())
}

#[test]
fn native_mtp_contract_accepts_only_validated_predictor_headers() -> anyhow::Result<()> {
    let fixture = snapshot("fp8");
    let check = |path: &std::path::Path| -> anyhow::Result<()> {
        let cp = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, path, false, true)?;
        let model = Model::open(&cp)?;
        let groups = format::group_by_stem(&cp.tensors);
        let scale = format::TensorScale { encoding: format::ScaleEncoding::F32, direction: format::ScaleDirection::Multiply };
        let mut count = 0;
        for (stem, members) in &groups {
            let Some(role) = STEP5.classify(model.spec(), stem) else { continue; };
            if role.component != Component::Speculator { continue; }
            let operand = format::detect(members)?;
            assert!(model.accepts(&role, stem, &mut operand.clone()).is_ok(), "{stem}");
            for mutation in 0..8 {
                let mut wrong = operand.clone();
                match mutation {
                    0 => wrong.logical[0] -= 1,
                    1 => wrong.stored[0] -= 1,
                    2 => wrong.encoding = format::Encoding::F16,
                    3 => wrong.global_scale = Some(scale),
                    4 => wrong.input_scale = Some(scale),
                    5 => wrong.scale = Some(format::BlockScale {
                        tensor: "weight_scale_inv".into(), encoding: format::ScaleEncoding::F32,
                        direction: format::ScaleDirection::Multiply,
                        rows: format::RowTiling::Uniform { rows: 128 }, cols: 128, grid: vec![1, 1],
                    }),
                    6 => wrong.container = "F16".into(),
                    _ => wrong.companions.push("bias".into()),
                }
                assert!(model.accepts(&role, stem, &mut wrong).is_err(), "{stem} mutation {mutation}");
            }
            for wrong in [TensorRole::layer(Component::Speculator, 91),
                TensorRole::layer(Component::Speculator, 95), TensorRole::layer(Component::Attention, role.layer.unwrap())] {
                assert!(model.accepts(&wrong, stem, &mut operand.clone()).is_err(), "{stem} {wrong:?}");
            }
            let unknown = format!("model.layers.{}.unvalidated", role.layer.unwrap());
            assert!(model.accepts(&role, &unknown, &mut operand.clone()).is_err());
            count += 1;
        }
        assert_eq!(count, 51, "only the qualified 17 operands per stage may be admitted");
        assert!(STEP5.component_hint(Component::Speculator).is_none());
        Ok(())
    };
    check(fixture.path())?;
    if let Some(snapshot) = std::env::var_os("CUTEAFD_STEP5_HEADER_SNAPSHOT") {
        check(std::path::Path::new(&snapshot))?;
    }
    Ok(())
}

#[test]
fn full_context_mtp_forecast_charges_private_predictors_before_allocation() -> anyhow::Result<()> {
    assert_full_context_mtp_forecast(false)
}

#[test]
fn full_context_no_mtp_forecast_matches_public_plan() -> anyhow::Result<()> {
    assert_full_context_mtp_forecast(true)
}

fn assert_full_context_mtp_forecast(no_mtp: bool) -> anyhow::Result<()> {
    use cuteafd_loader_placement::{placement::inventory, placement::inventory::ArchContext, placement::*};
    use super::admission::{self, MarkRule, RuntimeInputs};
    let fixture = snapshot("fp8");
    let checkpoint_path = std::env::var_os("CUTEAFD_STEP5_FORECAST_SNAPSHOT")
        .map(std::path::PathBuf::from).unwrap_or_else(|| fixture.path().to_path_buf());
    let input = testing::BudgetedPlanInput::open_with_families(&checkpoint_path, crate::FAMILIES)?;
    let cp = input.checkpoint();
    let cfg = Config::parse(cp)?;
    let contract = coordinator::CoordinatorContract::from_checkpoint(cp)?;
    let manifest_path = std::env::var_os("CUTEAFD_STEP5_FORECAST_MANIFEST")
        .map(std::path::PathBuf::from).unwrap_or_else(|| native_manifest(fixture.path()));
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let programs = ProgramSet::from_manifest(&manifest, &["step5", "step52"]);
    let capacity = inventory::PRO_TOTAL_BYTES;
    let spark_catalog = input.expert_catalog()?;
    let arch = ArchContext::coordinator(capacity, None);
    for kv_format in [cuteafd_core::GqaPlaneKvLayout::Bf16,
        cuteafd_core::GqaPlaneKvLayout::Fp8] {
        if no_mtp && kv_format != cuteafd_core::GqaPlaneKvLayout::Bf16 { continue; }
        let mut inputs = RuntimeInputs { decode: super::decode::DecodeShape::for_rows(64)?, vision: None, spark_owners: Vec::new(), spark_bytes: cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().layout().spark_capacities(8), graph_layout: None, decode_graphs: false, bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            host: Default::default(), resident_weight_limit: None, spark_reply_formats: Default::default(),
            full_format: kv_format.into(), kv_format: kv_format.into(),
            inventory: Inventory { gpus: vec![GpuBudget { capacity_bytes: capacity,
                baseline: Baseline::Planned { context_bytes: arch.context_bytes, loaded_bytes: 0 },
                reserve_bytes: 1 << 30 }; 2], spark_ranks: 6, peer_access: true },
            rows: 256, waves: 1, unit: 0, sequences: 16, context: 1_048_576, serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(1_048_576),
            requested_pool: Some(1_048_576), target_pool: None,
            marks: MarkRule { lanes: 16, entries: 20, budget_bytes: 2 << 30, host: true },
            pending_code: (0..2).map(|rank| inventory::loaded_code_allowance(
                "step5", "step5:fp8", true, rank, &arch, Some(&programs)).bytes).collect(),
            peer_diagnostics: false, onboard: None,
        };
        inputs.spark_owners = admission::spark_owners(spark_catalog, &inputs)?;
        let depth = if no_mtp { 0 } else if kv_format == cuteafd_core::GqaPlaneKvLayout::Bf16 { 3 } else { 1 };
        {
            let admitted = if kv_format == cuteafd_core::GqaPlaneKvLayout::Bf16 && !no_mtp {
                // Keep one direct public forecast and compare it with the plan.
                admission::forecast_mtp(cp, &inputs, depth)?
            } else { admission::admit_mtp_with_contract(cp, &inputs, depth, &contract)? };
            assert_eq!(admitted.cache.context, 1_048_576);
            assert_eq!(admitted.placement.pool_tokens, 1_048_576);
            assert_eq!(admitted.marks, 2);
            assert_eq!(admitted.cache.ranks[0].mtp_stage_hidden.len(), depth);
            assert!(admitted.cache.ranks[1].mtp_stage_hidden.is_empty());
            let uploads = admitted.solved.facts.allocations.iter()
                .filter(|owner| owner.id == "step5.host.mtp.uploads")
                .map(|owner| owner.bytes).sum::<u64>();
            assert_eq!(uploads, native::mtp_host_staging_bytes(inputs.unit_rows(), depth, inputs.sequences)?);
            let scratch = native::mtp_native_scratch_from_contract(cp, &contract, depth, inputs.unit_rows())?;
            for rank in 0..2 {
                let target = native::rank_admission_from_contract(&contract, &cfg, &admitted.ownership, rank, inputs.unit_rows(), inputs.rows, inputs.logit_rows())?;
                let item = |group| admitted.fixed.iter().find(|item| item.gpu == rank as u8 && item.group == group)
                    .expect("native charge").bytes;
                assert_eq!(item("Step-5 private native scratch"), target.immutable);
                assert_eq!(item("Step-5 MTP native scratch"), if rank == 0 { scratch } else { 0 });
                assert!(!admitted.fixed.iter().any(|item| item.group == "Step-5 GPU embedding"
                    || item.group == "Step-5 native target and head"));
                let workspace = if rank == 0 {
                    native::with_arena_phase(target.workspace, target.projection_bytes,
                        native::mtp_forecast_workspace(inputs.unit_rows(), depth, kv_format)?)?
                } else { target.workspace };
                assert_eq!(item("Step-5 native workspace"), workspace);
                let mut arenas = target.weight_arenas.clone();
                if rank == usize::from(admitted.ownership.execution().spec().head_gpu) && depth > 0 {
                    let predictor = coordinator::RankWeightLayout::mtp_from_contract(cp, &contract, depth)?;
                    arenas.push((predictor.mtp_arena(rank as i32)?, ResidentWeights(predictor.resident_bytes), cuteafd_core::memory_layout::MemoryKind::DrafterWeights));
                }
                for (arena, logical, kind) in arenas {
                    let roots = admitted.solved.facts.allocations.iter().filter(|owner| owner.id == arena.id())
                        .collect::<Vec<_>>();
                    assert_eq!(roots.len(), 1, "one backing per arena");
                    assert_eq!(roots[0].bytes, arena.bytes() as u64);
                    assert_eq!(roots[0].category, kind.category());
                    let tail = admitted.solved.facts.allocation_granularity.iter()
                        .find(|owner| owner.id == format!("{}.tail", arena.id())).expect("arena tail");
                    assert_eq!(tail.requests(), [arena.bytes() as u64]);
                    assert_eq!(tail.bytes()?, (arena.bytes() as u64).div_ceil(2 << 20) * (2 << 20)
                        - arena.bytes() as u64);
                    assert_eq!(admitted.solved.facts.resident_weights.iter()
                        .find(|owner| owner.id == arena.id()).expect("arena logical weights").weights, logical);
                    eprintln!("Step-5 arena charge {}", serde_json::json!({
                        "kv": format!("{kv_format:?}"), "depth": depth, "rank": rank, "id": arena.id(),
                        "old": arena.bytes(), "old_rounding": "no", "backing": arena.bytes(),
                        "tail": tail.bytes()?, "new": arena.bytes() as u64 + tail.bytes()?,
                        "logical_weights": logical.0 }));
                }
                assert_eq!(item("Step-5 exact retained marks"), admitted.reservations[rank].marks as u64);
                assert_eq!(item("Step-5 active sequence state"), admitted.reservations[rank].active as u64);
            }
            let planned = input.plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(6),
                draft_ownership: if depth == 0 { Some(spec::DraftOwnership::None) } else { None },
                layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![capacity; 2], pool_tokens: inputs.requested_pool, step5_kv: kv_format.into(),
                    context_tokens: inputs.context, concurrency: inputs.sequences as u64,
                    prefill_rows: inputs.unit_rows() as u64, prefill_lanes: inputs.waves as u64,
                    native_mtp_layers: depth, workspace_manifest: Some(manifest_path.clone()),
                    mimo_prefix_entries: inputs.marks.entries as u64,
                    mimo_prefix_mark_bytes: inputs.marks.budget_bytes,
                    ..Default::default()
                }), ..Default::default()
            })?;
            assert!(planned.wip_launchable(), "depth {depth}: {:?}", planned.hints);
            let host = planned.host_ledger.as_ref().expect("admitted Step-5 host owners");
            assert_eq!(host.deferred_bytes, 64 * cfg.vocab as u64 * 4);
            assert_eq!(host.items.iter().filter(|item| item.group == "Step-5 MTP host uploads")
                .map(|item| item.bytes).sum::<u64>(), uploads);
            let memory = planned.memory_layout.as_ref().expect("depth-aware Step-5 layout");
            assert_eq!(memory.pool_tokens, admitted.placement.pool_tokens);
            for rank in 0..2 {
                let device = &memory.devices[rank];
                for category in [cuteafd_core::memory_layout::Category::Weights,
                    cuteafd_core::memory_layout::Category::Kv,
                    cuteafd_core::memory_layout::Category::Prefix,
                    cuteafd_core::memory_layout::Category::Workspace] {
                    let expected = admitted.placement.items[rank].iter()
                        .filter(|item| item.category == category).map(|item| item.bytes).sum::<u64>();
                    let actual = device.items.iter().filter(|item| item.category == category)
                        .map(|item| item.bytes).sum::<u64>();
                    assert_eq!(actual, expected, "depth {depth}, rank {rank}, {category:?}");
                }
            }
            let charged = |a: &admission::Admission, rank: usize| a.placement.items[rank].iter()
                .map(|item| item.bytes).sum::<u64>();
            let by_category = (0..2).map(|rank| {
                let mut categories = std::collections::BTreeMap::new();
                for item in &admitted.placement.items[rank] {
                    *categories.entry(format!("{:?}", item.category)).or_insert(0u64) += item.bytes;
                }
                serde_json::json!({"rank": rank, "charged": charged(&admitted, rank),
                    "context": arch.context_bytes, "headroom": 1u64 << 30,
                    "remaining": capacity - arch.context_bytes - (1 << 30) - charged(&admitted, rank),
                    "categories": categories})
            }).collect::<Vec<_>>();
            eprintln!("Step-5 full-context forecast {}", serde_json::json!({
                "depth": depth, "context": admitted.cache.context, "pool": admitted.placement.pool_tokens,
                "sequences": inputs.sequences, "rows": inputs.rows,
                "marks": admitted.marks, "predictor_weights": coordinator::RankWeightLayout::mtp_weight_charge(cp, &contract, depth)?,
                "owners": admitted.ownership.execution().modes().iter().map(|mode| format!("{mode:?}")).collect::<Vec<_>>(),
                "ranks": by_category }));
        }
        assert!(admission::admit_mtp_with_contract(cp, &inputs, 4, &contract).is_err());
    }
    Ok(())
}

#[test]
fn execution_owners_bind_native_weights_cache_and_exact_snapshots() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    use cuteafd_loader_placement::serving_capacity::KvPlacement;
    use crate::serving_capacity::step5::Step5CacheLayout;
    use super::{coordinator::RankWeightLayout, ownership::{self, ExecutionOwnership}};
    for quant in ["fp8", "nvfp4"] {
        let dir = snapshot(quant);
        let cp = Checkpoint::open(dir.path()).unwrap();
        let cfg = Config::parse(&cp).unwrap();
        let diagnostic = Step5CacheLayout::new(&cfg, 1, 1024, 0, 64, 64, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
        // Exercise unequal owner counts, a rank with no CSA, and owned SWA.
        for (ranks, policy) in [(1, 0), (2, 0), (2, 1), (2, 2)] {
            let modes: Vec<_> = (0..cfg.layers).map(|l| {
                if ranks == 2 && !cfg.full[l] && policy != 2 { LayerMode::HeadSplit }
                else { LayerMode::Whole { gpu: if ranks == 1 || policy != 0 { 0 }
                    else { ((l / 4) % 2) as u8 }, ffn: FfnMode::Owner } }
            }).collect();
            if ranks == 2 && policy == 2 {
                let alternating: Vec<_> = (0..cfg.layers).map(|layer|
                    LayerMode::Whole { gpu: ((layer / 4) % 2) as u8, ffn: FfnMode::Owner }).collect();
                let error = ExecutionOwnership::new(&cfg, ranks, ownership::plan(&alternating, 0, 1))
                    .unwrap_err().to_string();
                assert!(error.contains("without an intervening head exchange"), "{error}");
            }
            let head = if ranks == 1 { 0 } else { 1 };
            let owners = ExecutionOwnership::new(&cfg, ranks, ownership::plan(&modes, 0, head)).unwrap();
            assert_eq!(owners.routed_endpoints().unwrap(), 1);
            let layout = Step5CacheLayout::for_execution(&cfg, &owners, 1024, 0, 64, 64, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
            assert_eq!(layout.geometry.placement, if ranks == 1 { KvPlacement::SingleDevice }
                else { KvPlacement::PartitionedLayers });
            assert_eq!(layout.geometry.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(),
                diagnostic.geometry.ranks[0].persistent_unit_bytes);
            let weights: Vec<_> = (0..ranks).map(|rank| RankWeightLayout::for_execution(&cp, rank, &owners).unwrap()).collect();
            for rank in 0..ranks {
                let rows = owners.execution().spec().rows as usize;
                let attention = (0..cfg.layers).filter_map(|layer| {
                    let local = owners.layer(layer, rank).unwrap();
                    (local.query_heads > 0).then(|| native::attention_bytes(
                        rows, cfg.full[layer], local.query_heads).unwrap())
                }).collect::<Vec<_>>();
                let layer_bytes = attention.iter().map(|bytes| bytes + native::ffn_region_bytes(rows, rows).unwrap())
                    .collect::<Vec<_>>();
                let logits = native::head_rows(rows);
                let head_bytes = if rank == usize::from(head) { native::plane_bytes(&native::head_planes(logits).unwrap()).unwrap() } else { 0 };
                let expected = layer_bytes.iter().copied().max().unwrap_or(0).max(head_bytes);
                assert_eq!(native::rank_admission(&cp, &owners, rank, rows, rows, logits).unwrap().workspace, expected);
                if layer_bytes.len() > 1 { assert!(expected < layer_bytes.iter().sum::<u64>() + head_bytes); }
            }
            for (layer, &mode) in modes.iter().enumerate() {
                let mut attention = Vec::new();
                let mut ffns = Vec::new();
                for rank in 0..ranks {
                    let local = owners.layer(layer, rank).unwrap();
                    let state = &layout.ranks[rank];
                    let prefix = format!("model.layers.{layer}.");
                    let operands: Vec<_> = weights[rank].operands.iter()
                        .filter(|o| o.name.starts_with(&prefix)).collect();
                    let q = operands.iter().find(|o| o.name.ends_with("self_attn.q_proj.weight"));
                    assert_eq!(q.is_some(), local.query_heads > 0);
                    if let Some(q) = q {
                        attention.push(rank as u8);
                        assert_eq!(q.shape, [local.query_heads * 192, 4096]);
                    }
                    let ffn = operands.iter().any(|o| o.name.ends_with("post_attention_layernorm.weight"));
                    assert_eq!(ffn, local.ffn);
                    assert_eq!(local.routed_wave, cfg.moe[layer] && match mode {
                        LayerMode::Whole { gpu, .. } => rank == gpu as usize,
                        LayerMode::HeadSplit => rank == 0,
                        LayerMode::ContextSplit => unreachable!(),
                    });
                    if ffn { ffns.push(rank); }
                    let branch = if cfg.moe[layer] { "share_expert" } else { "mlp" };
                    assert_eq!(operands.iter().any(|o| o.name.ends_with(&format!("{branch}.gate_up_proj.weight"))), local.ffn);
                    assert_eq!(operands.iter().any(|o| o.name.ends_with("moe.gate.weight")), local.ffn && cfg.moe[layer]);
                    if cfg.full[layer] {
                        let region = state.regions.iter().find(|r| r.layer == layer);
                        assert_eq!(region.is_some(), local.query_heads > 0);
                        if let Some(region) = region {
                            assert_eq!(region.query_heads, 64);
                            assert_eq!((region.key_page_bytes, region.value_page_bytes), (64 * 4 * 192 * 2, 64 * 4 * 192 * 2));
                            assert_eq!(region.summaries.unwrap().bytes, 128 * 256);
                            assert!(operands.iter().any(|o| o.name.ends_with("sparse_indexer_q.weight")));
                            assert!(operands.iter().all(|o| o.slice == coordinator::WeightSlice::Replicated));
                        } else { assert!(operands.is_empty()); }
                    } else {
                        let ring = state.sliding.iter().find(|s| s.layer == layer);
                        assert_eq!(ring.is_some(), local.query_heads > 0);
                        if let Some(ring) = ring {
                            assert_eq!(ring.query_heads, local.query_heads);
                            assert_eq!(ring.key.bytes, layout.ring.rows * local.kv_heads as u64 * 192 * 2);
                        }
                    }
                }
                owners.execution().validate_state_owners(layer, &attention).unwrap();
                assert_eq!(ffns, match mode { LayerMode::Whole { gpu, .. } => vec![gpu as usize], _ => vec![0, 1] });
            }
            for rank in 0..ranks {
                let state = &layout.ranks[rank];
                let cost = layout.geometry.ranks[rank];
                assert_eq!(cost.persistent_unit_bytes, state.regions.iter().map(|r| r.persistent_page_bytes()).sum::<u64>());
                assert_eq!(cost.active_state_per_sequence_bytes, state.bytes);
                assert_eq!(cost.retained_mark_bytes, state.mark_bytes);
                assert_eq!(weights[rank].resident_bytes, weights[rank].operands.iter().map(|o| o.allocation_bytes).sum::<u64>());
                assert_eq!(weights[rank].operands.iter().any(|o| o.name == "model.embed_tokens.weight"), rank == 0);
                assert_eq!(weights[rank].operands.iter().any(|o| o.name == "lm_head.weight"), rank == head as usize);
                for frontier in [0, 63, 64, 65, 575, 576, 1024] {
                    let spans = layout.snapshot_spans(rank, frontier, &vec![0; state.mtp_lengths.len()]).unwrap();
                    let expected = 8 + state.sliding.iter().map(|s| 2 * frontier.min(512) * s.key.bytes / layout.ring.rows).sum::<u64>()
                        + state.regions.len() as u64 * (2 * 8 * 256 * 2);
                    assert_eq!(spans.iter().map(|s| s.bytes).sum::<u64>(), expected);
                    let copies = layout.snapshot_copies(rank, frontier, &[], 3, 2, 4, 3).unwrap();
                    assert_eq!(copies.iter().map(|s| s.active.bytes).sum::<u64>(), expected);
                    assert!(copies.iter().all(|c| c.active.offset + c.active.bytes <= state.bytes * 3
                        && c.mark.offset >= state.mark_bytes * 3 && c.mark.offset + c.mark.bytes <= state.mark_bytes * 4));
                    assert_eq!(layout.csa_tail_bytes(rank, frontier % 64).unwrap(), state.regions.iter().map(|r| (r.key_page_bytes + r.value_page_bytes) / 64 * (frontier % 64) + if r.summaries.is_some() { frontier % 64 / 8 * 256 } else { 0 }).sum::<u64>());
                }
            }
            let mtp = Step5CacheLayout::for_execution(&cfg, &owners, 1024, 3, 64, 64, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
            for (rank, state) in mtp.ranks.iter().enumerate() {
                assert_eq!(state.mtp_hidden.is_some(), rank == head as usize);
                assert_eq!(state.mtp_stage_hidden.len(), if rank == head as usize { 3 } else { 0 });
                assert_eq!(state.sliding.iter().filter(|s| s.mtp).count(), if rank == head as usize { 3 } else { 0 });
            }
        }
    }
}

#[test]
fn execution_ownership_refuses_unbound_modes_and_checkpoint_changes() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    use super::ownership::{self, ExecutionOwnership};
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Config::parse(&cp).unwrap();
    let whole = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
    let modes = vec![whole; 92];
    let owners = ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 0)).unwrap();
    assert!(owners.layer(92, 0).is_err());
    assert!(owners.layer(0, 2).is_err());
    for ranks in [0, 3] { assert!(ExecutionOwnership::new(&cfg, ranks, ownership::plan(&modes, 0, 0)).is_err()); }
    assert!(ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes[..91], 0, 0)).is_err());
    for (layer, mode, ranks) in [(3, LayerMode::HeadSplit, 2), (0, LayerMode::HeadSplit, 1),
        (0, LayerMode::ContextSplit, 2), (3, LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }, 2),
        (0, LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner }, 1)] {
        let mut changed = modes.clone();
        changed[layer] = mode;
        assert!(ExecutionOwnership::new(&cfg, ranks, ownership::plan(&changed, 0, 0)).is_err());
    }
    assert!(ExecutionOwnership::new(&cfg, 1, ownership::plan(&modes, 0, 1)).is_err());
    let mut changed = cfg.clone();
    changed.full[3] = false;
    assert!(owners.validate_config(&changed).is_err());
    assert!(crate::serving_capacity::step5::Step5CacheLayout::for_execution(&changed, &owners, 1024, 0, 64, 64, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
}

#[test]
fn routed_replication_admission_requires_a_consumer_ordered_head_exchange() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode, placement::LayerPlanError, placement::RoutedReplication};
    use super::ownership;
    let whole = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
    let copy = |slot, storage| Some(RoutedReplication { source: 0, slot, storage });
    let check = |modes: &[LayerMode], copies: &[Option<RoutedReplication>]| {
        ownership::plan(modes, 0, 0).validate_routed_replications(copies)
    };
    // Different slots do not protect an aliased allocation; different buffers
    // do not protect a publication flag whose next value can pass its reader.
    for copies in [[copy(4, 1), copy(4, 2)], [copy(4, 1), copy(5, 1)]] {
        assert!(matches!(check(&[whole, whole], &copies), Err(LayerPlanError::ReplicationReuse { layer: 1, previous: 0 })));
    }
    // Two unique destinations/flags still race on the next request, even when
    // the planner supplies an exit hop. Context and one-way hops are no proof.
    for modes in [vec![whole, whole], vec![whole, LayerMode::ContextSplit]] {
        assert!(matches!(check(&modes, &[copy(4, 1), copy(5, 2)]), Err(LayerPlanError::ReplicationReuse { .. })));
    }
    assert!(check(&[whole], &[copy(4, 1)]).is_err());
    assert!(check(&[whole, LayerMode::HeadSplit, whole], &[copy(4, 1), None, copy(4, 1)]).is_err(),
        "in-pass exchange cannot excuse unsafe wraparound reuse");
    check(&[LayerMode::HeadSplit, whole, LayerMode::HeadSplit, whole],
        &[None, copy(4, 1), None, copy(4, 1)]).unwrap();
    check(&[LayerMode::HeadSplit, whole, whole], &[None, copy(4, 1), copy(5, 2)]).unwrap();
    let plan = ownership::plan(&[whole], 0, 0);
    for invalid in [vec![], vec![copy(usize::MAX, 1)], vec![copy(4, 0)],
        vec![Some(RoutedReplication { source: 2, slot: 4, storage: 1 })]] {
        assert_eq!(plan.validate_routed_replications(&invalid), Err(LayerPlanError::ReplicationBindings));
    }
}

#[test]
fn step5_routed_replication_bindings_are_single_wave_and_disjoint_from_heads() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    use super::ownership::{self, ExecutionOwnership};
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Config::parse(&cp).unwrap();
    let modes: Vec<_> = (0..cfg.layers).map(|layer| if cfg.full[layer] {
        LayerMode::Whole { gpu: ((layer / 4) % 2) as u8, ffn: FfnMode::Owner }
    } else { LayerMode::HeadSplit }).collect();
    let ownership = ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 0)).unwrap();
    let copies = ownership.routed_replications().unwrap();
    assert_eq!(copies.iter().flatten().count(), 77);
    for (layer, copy) in copies.iter().enumerate().filter_map(|(l, c)| c.map(|c| (l, c))) {
        assert_eq!(copy.source, 0);
        assert_eq!(copy.slot, if cfg.full[layer] { 5 } else { 4 });
        assert_eq!(copy.storage, layer + 1);
        assert!(cfg.moe[layer]);
    }
    ownership.execution().validate_routed_replications(&copies).unwrap();
    assert_eq!(ownership.routed_endpoints().unwrap(), 1);
}

#[test]
fn predictor_histories_are_private_charged_and_snapshotted_without_append_slack() {
    use crate::serving_capacity::step5::Step5CacheLayout;
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Config::parse(&cp).unwrap();
    for kv_format in [cuteafd_core::GqaPlaneKvLayout::Bf16, cuteafd_core::GqaPlaneKvLayout::Fp8] {
    for depth in 0..=3 {
        let layout = Step5CacheLayout::new(&cfg, 2, 1 << 20, depth, 256, 256, kv_format).unwrap();
        let state = &layout.ranks[0];
        assert_eq!(state.mtp_stage_hidden.len(), depth);
        assert!(layout.ranks[1].mtp_stage_hidden.is_empty());
        if depth == 0 {
            assert_eq!(layout.mtp_hidden_rows, 0);
            assert!(state.mtp_hidden.is_none());
            continue;
        }
        assert_eq!(layout.mtp_hidden_rows, 832);
        let histories = state.mtp_stage_hidden.iter().copied().chain(state.mtp_hidden)
            .collect::<Vec<_>>();
        assert_eq!(histories.iter().map(|span| span.bytes).sum::<u64>(),
            832 * 4096 * (4 * depth as u64 + 2));
        for (index, span) in histories.iter().enumerate() {
            assert!(histories[index + 1..].iter().all(|other|
                span.offset + span.bytes <= other.offset || other.offset + other.bytes <= span.offset));
            assert!(span.offset + span.bytes <= state.bytes);
        }
        for frontier in [0u64, 511, 512, 831, 832, 1 << 20] {
            let stages: Vec<_> = (0..depth).map(|stage| frontier.saturating_sub(stage as u64 + 1)).collect();
            let copies = layout.snapshot_copies(0, frontier, &stages, 16, 15, 32, 31).unwrap();
            for (component, end) in std::iter::once((state.mtp_hidden.unwrap(), frontier))
                .chain(state.mtp_stage_hidden.iter().copied().zip(stages.iter().copied())) {
                let at = component.offset * 16 + component.bytes * 15;
                let retained = copies.iter().filter(|c| c.active.offset >= at
                    && c.active.offset < at + component.bytes).map(|c| c.active.bytes).sum::<u64>();
                assert_eq!(retained, end.min(512 + depth as u64 + 1) * component.bytes / layout.mtp_hidden_rows);
                assert!(retained < component.bytes, "proposal slack must not enter a mark");
            }
            assert!(layout.snapshot_spans(0, frontier, &stages).is_ok());
        }
        // An entire proposed wave must not overwrite any history needed by
        // the previous frontier, including all shifted teacher-forced inputs.
        let retained = 512 + depth as u64 + 1;
        for base in [retained, 831, 832, 2 * 832, 1 << 20] {
            let old = (base - retained..base).map(|p| p % layout.mtp_hidden_rows)
                .collect::<std::collections::BTreeSet<_>>();
            assert!((base..base + 256).all(|p| !old.contains(&(p % layout.mtp_hidden_rows))));
        }
    }
    }
}

#[test]
fn predictor_marks_validate_independent_frontiers_and_ignore_rejected_rows() {
    use crate::serving_capacity::step5::Step5CacheLayout;
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Config::parse(&cp).unwrap();
    for kv_format in [cuteafd_core::GqaPlaneKvLayout::Bf16, cuteafd_core::GqaPlaneKvLayout::Fp8] {
    let layout = Step5CacheLayout::new(&cfg, 1, 1024, 3, 64, 64, kv_format).unwrap();
    let state = &layout.ranks[0];
    for stages in [[600, 0, 0], [600, 598, 0], [600, 598, 597]] {
        let copies = layout.snapshot_copies(0, 603, &stages, 1, 0, 1, 0).unwrap();
        for (stage, &end) in stages.iter().enumerate() {
            let ring = state.sliding.iter().find(|s| s.layer == 92 + stage).unwrap();
            for (component, rows, keep) in [(ring.key, layout.ring.rows, 512),
                (ring.value, layout.ring.rows, 512),
                (state.mtp_stage_hidden[stage], layout.mtp_hidden_rows, 516)] {
                let stride = component.bytes / rows;
                let mut retained = Vec::new();
                for copy in copies.iter().filter(|c| c.active.offset >= component.offset
                    && c.active.offset < component.offset + component.bytes) {
                    assert_eq!(copy.active.bytes % stride, 0);
                    for row in 0..copy.active.bytes / stride {
                        let source = (copy.active.offset - component.offset) / stride + row;
                        let canonical = (copy.mark.offset - state.mark_component(component).unwrap().offset) / stride + row;
                        retained.push((canonical, source));
                    }
                }
                retained.sort_unstable();
                let expected: Vec<_> = (end.saturating_sub(keep)..end).enumerate()
                    .map(|(canonical, logical)| (canonical as u64, logical % rows)).collect();
                assert_eq!(retained, expected);
                let proposed: std::collections::BTreeSet<_> = (end..end + 64).map(|p| p % rows).collect();
                assert!(retained.iter().all(|(_, source)| !proposed.contains(source)),
                    "rejected rows may never enter a canonical mark");
            }
        }
    }
    for invalid in [vec![], vec![600], vec![603, 0, 0], vec![600, 601, 0], vec![600, 598, 599]] {
        assert!(layout.snapshot_spans(0, 603, &invalid).is_err());
    }
    }
}

#[test]
fn mixed_integer_csa_retains_distinct_k_and_v_planes_and_legacy_swa() {
    use cuteafd_core::{GqaPlaneKvLayout, GqaPlaneServingLayout, KvRecords, GqaPlaneIntKvLayout};
    use crate::{serving_capacity::step5::Step5CacheLayout, serving_capacity::step5::PAGE_ROWS, serving_capacity::step5::SUMMARY_PAGE_BYTES};
    let dir = snapshot("fp8");
    let cfg = Model::open(&Checkpoint::open(dir.path()).unwrap()).unwrap().cfg;
    for ranks in [1, 2] {
        let old = Step5CacheLayout::new(&cfg, ranks, 16384, 3, 64, 64, GqaPlaneKvLayout::Bf16).unwrap();
        let mixed = Step5CacheLayout::with_full_format(&cfg, ranks, 16384, 3, 64, 64,
            GqaPlaneServingLayout::I8I4, GqaPlaneKvLayout::Bf16).unwrap();
        let groups = cfg.groups / ranks;
        let k = GqaPlaneIntKvLayout::I8I4.k_plane(groups, cfg.dim).record_bytes as u64;
        let v = GqaPlaneIntKvLayout::I8I4.v_plane(groups, cfg.dim).record_bytes as u64;
        assert_ne!(k, v);
        for rank in 0..ranks {
            let state = &mixed.ranks[rank];
            assert_eq!(state.sliding, old.ranks[rank].sliding);
            assert_eq!(state.mark_bytes, old.ranks[rank].mark_bytes);
            for region in &state.regions {
                assert_eq!([region.key_page_bytes, region.value_page_bytes], [PAGE_ROWS * k, PAGE_ROWS * v]);
                assert_eq!(region.persistent_page_bytes(), PAGE_ROWS * (k + v)
                    + if region.summaries.is_some() { SUMMARY_PAGE_BYTES } else { 0 });
            }
            assert_eq!(mixed.target_pack_formats(rank).unwrap(),
                vec![(state.regions[0].query_heads, GqaPlaneServingLayout::I8I4)]);
            for sliding in state.sliding.iter().filter(|s| !s.mtp) {
                assert_eq!(mixed.target_record_layout(rank, sliding.layer).unwrap(), GqaPlaneServingLayout::Bf16);
            }
            for region in &state.regions {
                assert_eq!(mixed.target_record_layout(rank, region.layer).unwrap(), GqaPlaneServingLayout::I8I4);
            }
            assert_eq!(mixed.target_pack_planes(rank).unwrap(), [64 * k as usize, 64 * v as usize]);
            assert_eq!(mixed.csa_tail_bytes(rank, 7).unwrap(), 7 * (k + v) * state.regions.len() as u64);
        }
        let scaled_ring = Step5CacheLayout::with_full_format(&cfg, ranks, 16384, 3, 64, 64,
            GqaPlaneServingLayout::I8I4, GqaPlaneKvLayout::Fp8).unwrap();
        for rank in 0..ranks {
            let shapes = scaled_ring.target_pack_formats(rank).unwrap();
            assert!(shapes.iter().any(|(_, format)| *format == GqaPlaneServingLayout::I8I4));
            assert!(shapes.iter().any(|(_, format)| *format == GqaPlaneServingLayout::Fp8));
            let expected = shapes.into_iter().map(|(heads, format)| format.plane_record_bytes(heads / 16, cfg.dim))
                .fold([0usize; 2], |max, [k, v]| [max[0].max(k), max[1].max(v)]).map(|row| row * 64);
            assert_eq!(scaled_ring.target_pack_planes(rank).unwrap(), expected);
        }
        let native_ring = Step5CacheLayout::with_formats(&cfg, ranks, 16384, 3, 64, 64,
            GqaPlaneServingLayout::I8I4, GqaPlaneServingLayout::I8).unwrap();
        for rank in &native_ring.ranks {
            for ring in &rank.sliding {
                let record = GqaPlaneServingLayout::I8.plane_record_bytes(ring.query_heads / 16, cfg.dim)[0] as u64;
                let rows = if ring.mtp { native_ring.mtp_ring.rows } else { native_ring.ring.rows };
                assert_eq!(ring.key.bytes, rows * record);
                assert_eq!(ring.value.bytes, rows * record);
            }
        }
        assert_eq!(native_ring.prefix_identity().swa,
            Some(KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8, cfg.groups, cfg.dim)));
        assert_eq!(crate::plan::families::step5::native::mtp_compact_planes(64, GqaPlaneServingLayout::I8).unwrap(),
            GqaPlaneServingLayout::I8.plane_record_bytes(cfg.groups, cfg.dim).map(|row| row * 64));
        for format in [GqaPlaneServingLayout::I4, GqaPlaneServingLayout::I8I4] {
            assert!(Step5CacheLayout::with_formats(&cfg, ranks, 16384, 3, 64, 64,
                GqaPlaneServingLayout::I8I4, format).is_err());
            assert!(crate::plan::families::step5::native::mtp_compact_planes(64, format).is_err());
        }
        assert_ne!(mixed.prefix_identity(), old.prefix_identity());
        assert_eq!(mixed.prefix_identity().swa, Some(KvRecords::gqa_planes(GqaPlaneKvLayout::Bf16, cfg.groups, cfg.dim)));
        assert_eq!(mixed.prefix_identity().kv,
            KvRecords::gqa_serving_planes(GqaPlaneServingLayout::I8I4, cfg.groups, cfg.dim));
        assert_eq!(old.prefix_identity().swa, None, "legacy identity unchanged");
    }
}

#[test]
fn exact_cache_layout_charges_dense_summaries_and_every_retained_byte() {
    use crate::{serving_capacity::step5::Step5CacheLayout, serving_capacity::step5::PAGE_ROWS, serving_capacity::step5::REGION_ROWS};
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Model::open(&cp).unwrap().cfg;
    for kv_format in [cuteafd_core::GqaPlaneKvLayout::Bf16, cuteafd_core::GqaPlaneKvLayout::Fp8] {
    for ranks in [1, 2] {
        let layout = Step5CacheLayout::new(&cfg, ranks, 1 << 20, 3, 64, 64, kv_format).unwrap();
        assert_eq!(layout.mtp_hidden_rows, 640);
        assert_eq!(layout.ranks[0].mtp_stage_hidden.len(), 3);
        assert!(layout.ranks[0].mtp_stage_hidden.iter().all(|span| span.bytes == 640 * 4096 * 4));
        assert_eq!(layout.window(), 512);
        assert_eq!(layout.kv_format, kv_format.into());
        for state in &layout.ranks {
            for ring in &state.sliding {
                let groups = if ring.mtp { 4 } else { 4 / ranks };
                let row = kv_format.plane_record_bytes(groups, 192) as u64;
                assert_eq!(ring.key.bytes, layout.ring.rows * row);
                assert_eq!(ring.value.bytes, layout.ring.rows * row);
            }
            assert!(state.regions.iter().all(|r|
                [r.key_page_bytes, r.value_page_bytes] == [PAGE_ROWS * kv_format.plane_record_bytes(4 / ranks, 192) as u64; 2]));
        }
        assert_eq!(layout.capture_reach(), 0);
        assert_eq!(layout.geometry.logical_unit_rows, PAGE_ROWS);
        let summaries: u64 = layout.ranks[0].regions.iter().map(|r| r.summaries.unwrap().bytes).sum();
        assert_eq!(summaries, 736 << 20);
        assert_eq!(layout.ranks[0].sliding.len(), 72);
        assert_eq!(layout.ranks[0].regions.len(), 23);
        if ranks == 2 {
            assert_eq!(layout.ranks[1].sliding.len(), 69);
            assert!(layout.ranks[1].regions.iter().all(|r| r.summaries.is_none()));
            assert!(layout.ranks[1].mtp_hidden.is_none());
        }
        for (rank, state) in layout.ranks.iter().enumerate() {
            let geometry = layout.geometry.ranks[rank];
            assert_eq!(geometry.retained_mark_bytes, state.mark_bytes);
            assert_eq!(geometry.active_state_per_sequence_bytes, state.bytes);
            for frontier in [0, 1, 7, 8, 63, 64, 65, 511, 512, 513, 1 << 20] {
                let spans = layout.snapshot_spans(rank, frontier, &vec![0; state.mtp_lengths.len()]).unwrap();
                assert!(spans.iter().all(|s| s.offset.checked_add(s.bytes).unwrap() <= state.bytes));

                let maximum: u64 = layout.snapshot_spans(rank, 1 << 20, &vec![0; state.mtp_lengths.len()]).unwrap().iter().map(|s| s.bytes).sum();
                let missing_rings: u64 = state.sliding.iter().filter(|s| !s.mtp)
                    .map(|s| 2 * (512 - frontier.min(512)) * s.key.bytes / layout.ring.rows).sum();
                let missing_history = state.mtp_hidden.map_or(0, |span|
                    (516 - frontier.min(516)) * span.bytes / layout.mtp_hidden_rows);
                let expected = maximum - missing_rings - missing_history;
                assert_eq!(spans.iter().map(|s| s.bytes).sum::<u64>(), expected);
                assert!(state.regions.iter().all(|region| spans.contains(&region.pending_key)
                    && spans.contains(&region.pending_z)));
                for ring in &state.sliding {
                    for component in [ring.key, ring.value] {
                        let retained: u64 = spans.iter().filter(|s| s.offset >= component.offset
                            && s.offset < component.offset + component.bytes).map(|s| s.bytes).sum();
                        assert_eq!(retained, if ring.mtp { 0 }
                            else { frontier.min(512) * component.bytes / layout.ring.rows });
                    }
                }
                for region in &state.regions {
                    assert!(!spans.contains(&region.next_key) && !spans.contains(&region.next_z));
                }
                assert_eq!(layout.csa_tail_bytes(rank, frontier % PAGE_ROWS).unwrap(),
                    state.regions.iter().map(|r| (r.key_page_bytes + r.value_page_bytes) / PAGE_ROWS * (frontier % PAGE_ROWS) + if r.summaries.is_some() { frontier % PAGE_ROWS / REGION_ROWS * 256 } else { 0 }).sum::<u64>());
            }
        }
        let (slots, arena) = layout.prefix_arena_bytes(16, 20, 2 << 30).unwrap();
        assert_eq!(slots, (2 << 30) / layout.ranks.iter().map(|r| r.mark_bytes).sum::<u64>());
        assert!(arena.iter().sum::<u64>() <= 2 << 30);
        assert_eq!(arena[0], slots * layout.ranks[0].mark_bytes);
        assert_eq!(layout.prefix_arena_bytes(16, 0, 2 << 30).unwrap(), (0, vec![0; ranks]));
        assert!(layout.snapshot_spans(ranks, 0, &[]).is_err());
        assert!(layout.snapshot_spans(0, (1 << 20) + 1, &[0; 3]).is_err());
        assert!(layout.csa_tail_bytes(0, 65).is_err());
        let mut occupied = Vec::new();
        for sequence in 0..3 {
            let copies = layout.snapshot_copies(0, 65, &[0; 3], 3, sequence, 4, sequence).unwrap();
            let spans = layout.snapshot_spans(0, 65, &[0; 3]).unwrap();
            assert_eq!(copies.len(), spans.len());
            for (copy, span) in copies.iter().zip(spans) {
                assert!(copy.mark.offset >= sequence * layout.ranks[0].mark_bytes
                    && copy.mark.offset + copy.mark.bytes <= (sequence + 1) * layout.ranks[0].mark_bytes);
                assert_eq!(copy.active.bytes, span.bytes);
                assert_eq!(copy.mark.bytes, span.bytes);
                occupied.push((copy.active.offset, copy.active.offset + copy.active.bytes));
            }
            let summary = layout.ranks[0].regions[0].summaries.unwrap();
            assert!(layout.ranks[0].mark_component(summary).is_err());
            assert!(copies.iter().all(|c| c.active.offset < summary.offset * 3 || c.active.offset >= (summary.offset + summary.bytes) * 3));
        }
        occupied.sort_unstable();
        assert!(occupied.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        assert!(layout.snapshot_copies(0, 0, &[0; 3], 3, 3, 4, 0).is_err());
        assert!(layout.snapshot_copies(0, 0, &[0; 3], 3, 0, 4, 4).is_err());
        assert!(layout.snapshot_copies(0, 0, &[0; 3], u64::MAX, 0, 4, 0).is_err());
    }
    assert!(Step5CacheLayout::new(&cfg, 3, 1024, 0, 64, 64, kv_format).is_err());
    assert!(Step5CacheLayout::new(&cfg, 1, 0, 0, 64, 64, kv_format).is_err());
    assert!(Step5CacheLayout::new(&cfg, 1, 1024, 4, 64, 64, kv_format).is_err());
    }
}

#[test]
fn official_nested_inventory_separates_target_tail_mtp_vision() {
    let dir = snapshot("fp8");
    // Poisoned sidecar must have no effect on config/header-only planning.
    std::fs::write(dir.path().join("fp8_vit_sidecar_ready.json"), "not JSON").unwrap();
    let cp = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&cp).unwrap();
    assert_eq!(model.spec.layers.len(),92);
    assert_eq!(model.spec.moe_layers(),88);
    assert_eq!(model.cfg.full.iter().filter(|v| **v).count(),23);
    assert_eq!(model.cfg.activation.len(),95);
    assert_eq!(model.activation(94,false),Some(FfnActivation::SiluPostClampFp32Product { limit:7.0 }));
    assert_eq!(model.spec.layers[91].ffn,FfnKind::Dense { intermediate:13824 });
    assert_eq!(model.spec.layers[3].rope,Some(RopeSpec { dims:64,theta:10_000_000.0 }));
    assert_eq!(model.spec.layers[0].rope,Some(RopeSpec { dims:192,theta:10_000.0 }));
    assert_eq!(model.bytes.values().sum::<u64>(),641_367_461_632);
    assert_eq!(model.bytes[&Component::RoutedExpert],604_721_627_136);
    assert_eq!(model.bytes[&Component::Speculator],5_031_842_304);
    assert_eq!(model.bytes[&Component::Vision],3_962_029_568);
    for layer in 88..91 {
        assert_eq!(model.tensors[&format!("model.layers.{layer}.moe.gate_proj.weight")].dtype,DType::Bf16);
    }
    let result = report(dir.path(),1,96,6,Some(262_144));
    assert!(result.config_error.is_none(),"{:?}",result.config_error);
    assert!(result.unclassified.is_empty(),"{:?}",result.unclassified);
    assert!(result.executable() && result.wip_launchable() && result.native_serving_admitted);
    assert_eq!(result.onboard_layers, Some(0));
    assert!(result.memory_layout.as_ref().unwrap().notes.iter()
        .any(|note| note.contains("unimplemented (#2429)")));
    assert_eq!(result.min_spark_ranks,Some(6));
}

#[test]
fn native_formats_use_executor_counts_and_memory_not_card_or_fidelity_allowlists() {
    for (kind, gpus, ranks) in [("nvfp4", 1, 6)] {
        let dir = snapshot(kind);
        let manifest = native_manifest(dir.path());
        let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let admitted = input.plan(&report_options(&manifest, gpus, 96, ranks, None, 0)).unwrap();
        assert!(admitted.native_serving_admitted && admitted.executable(), "{kind}: {:?}", admitted.hints);
        let capped = input.plan(&report_options(&manifest, gpus, 32, ranks, None, 0)).unwrap();
        assert!(!capped.hints.iter().any(|hint| hint.what.contains("5090")
            || hint.what.contains("unqualified") || hint.what.contains("coordinator/Spark count")), "{:?}", capped.hints);
        assert!(capped.native_serving_admitted || capped.hints.iter().any(|hint|
            hint.what.contains("memory budget") || hint.what.contains("rtx")), "{:?}", capped.hints);
    }
}

#[test]
fn card_memory_conclusions_and_request_vs_pool_extent() {
    let dir = snapshot("fp8");
    let manifest = native_manifest(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let plan = |gpus, gib, ranks, pool, context| input.plan(&report_options(&manifest, gpus, gib, ranks, pool, context)).unwrap();
    let r = plan(2, 96, 6, Some(262_144), 0);
    assert!(r.wip_launchable(), "{:?}", r.hints);
    assert_eq!((r.prefill_unit_rows, r.prefill_waves, r.prefill_span_rows),
        (Some(2752), Some(3), Some(8256)));
    assert!(r.executable(), "{:?}", r.hints);
    assert!(r.native_serving_admitted);
    assert_eq!(r.memory_layout.as_ref().unwrap().pool_tokens, 262_144);
    assert!(r.memory_layout.as_ref().unwrap().devices.iter().all(|d| d.used_bytes() <= d.capacity_bytes));
    assert_eq!(r.phase_ledger.as_ref().unwrap().served_context_tokens, 262_144);
    assert_eq!(r.memory_layout.as_ref().unwrap().pool_tokens, 262_144);
    let pinned = plan(2, 96, 6, Some(262_144), 1_048_576);
    assert!(!pinned.wip_launchable());
    assert!(pinned.hints.iter().any(|h| h.what.contains("explicit KV pool of 262144 tokens is below the compiled/max-context floor of 1048576 tokens")), "{:?}", pinned.hints);
    // The joint solver can fit TP4 by moving 19 routed layers to the RTX pair.
    // The KV target is not a floor: 369216 tokens still covers a 256K request
    // after the Step-5 x 2 RTX graph reserve envelope (this FP8 TP4 layout has no trace).
    let tp4 = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(4),
        vision: MediaMode::Off, draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions {
            spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(0),
            host_memory: Some(testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![96 << 30; 2],
            workspace_manifest: Some(manifest.clone()), ..Default::default()
        }), ..Default::default() }).unwrap();
    assert!(tp4.wip_launchable() && tp4.native_serving_admitted, "{:?}", tp4.hints);
    assert_eq!(tp4.onboard_layers, Some(19));
    let memory = tp4.memory_layout.as_ref().unwrap();
    assert_eq!(memory.pool_tokens, 369_216);
    assert!(memory.notes.iter().any(|n| n.contains("decode graphs true")));
    assert!(memory.notes.iter().any(|n| n.contains("compiled extent 1048576")));
    let sparks = memory.devices.iter().filter(|device|
        device.kind == cuteafd_core::memory_layout::DeviceKind::Spark).collect::<Vec<_>>();
    assert_eq!(sparks.len(), 4);
    for device in sparks {
        // BF16 intake is included in the execution owners.
        assert_eq!(device.used_bytes(), 123_716_288_416);
        assert!(device.used_bytes() <= device.capacity_bytes);
    }
    for (gpus, gib, ranks) in [(1,32,6), (2,96,0)] {
        let r = plan(gpus, gib, ranks, None, 0);
        assert!(!r.wip_launchable() && !r.native_serving_admitted, "{gpus} RTX x{gib}GiB +{ranks}: {:?}", r.hints);
        if ranks == 0 {
            assert!(r.hints.iter().any(|h| h.what.contains("no local expert package for step5")), "{:?}", r.hints);
            assert!(r.hints.iter().any(|h| h.what.contains("memory budget 'rtx0'")), "{:?}", r.hints);
        } else {
            assert!(r.hints.iter().any(|h| h.what.contains("memory budget") || h.what.contains("Spark") || h.what.contains("rtx") || h.what.contains("routed experts")), "{:?}", r.hints);
        }
    }
    let r = plan(2, 96, 6, Some(32_768), 0);
    assert!(!r.wip_launchable());
    assert!(r.hints.iter().any(|h| h.what.contains("at least 256K")));
}

#[test]
fn card_explicit_context_and_unbounded_pool_complement() {
    let dir = snapshot("fp8");
    let manifest = native_manifest(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let pinned = input.plan(&report_options(&manifest, 2, 96, 6, Some(262_144), 262_144)).unwrap();
    assert!(pinned.wip_launchable(), "{:?}", pinned.hints);
    assert_eq!(pinned.phase_ledger.as_ref().unwrap().served_context_tokens, 262_144);
    assert_eq!(pinned.memory_layout.as_ref().unwrap().pool_tokens, 262_144);
    let r = input.plan(&report_options(&manifest, 2, 96, 6, None, 0)).unwrap();
    let memory = r.memory_layout.unwrap();
    assert!(memory.pool_tokens >= 262_144);
    assert!(memory.notes.iter().any(|n| n.contains("decode graphs true")));
    assert!(memory.notes.iter().any(|n| n.contains("compiled extent 1048576")));
}

#[test]
fn nvfp4_min_card_admits_native_w4a4_and_bf16_root_stays_reference_only() {
    let dir = snapshot("nvfp4");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&cp).unwrap();
    assert_eq!(model.bytes.values().sum::<u64>(),394_164_831_232);
    for (stem,members) in format::group_by_stem(&cp.tensors) {
        let operand = format::detect(&members).unwrap_or_else(|e|panic!("{stem}: {e}"));
        if stem == "model.layers.3.moe.gate_proj" {
            assert!(operand.is_nvfp4());
            assert_eq!(operand.logical,vec![352,1536,4096]);
            assert_eq!(operand.scale.unwrap().grid,vec![352,1536,256]);
        }
    }
    for (context, pool) in [(262_144, Some(262_144)), (1_048_576, None)] {
        let result = report_context(dir.path(), 1, 96, 4, pool, context);
        assert!(result.config_error.is_none(), "{:?}", result.config_error);
        assert!(result.wip_launchable() && result.native_serving_admitted, "{:?}", result.hints);
        assert!(result.executable());
        assert_eq!(result.min_spark_ranks, Some(4));
        let rendered = plan::render(&result);
        let routed = rendered.lines().find(|line| line.starts_with("routed_expert")).unwrap();
        assert!(routed.contains("nvfp4-g16") && routed.contains("bf16"), "{routed}");
        assert!(result.experts.as_ref().unwrap().package.contains("step5:nvfp4"));
        let memory = result.memory_layout.unwrap();
        assert_eq!(memory.devices.len(), 5);
        if let Some(tokens) = pool {
            assert_eq!(memory.pool_tokens, tokens);
        } else {
            assert!(memory.pool_tokens >= context);
            // More free capacity grows the same default-format pool without a policy cap.
            let roomy = report_context(dir.path(), 1, 160, 4, None, context);
            assert!(roomy.wip_launchable(), "{:?}", roomy.hints);
            assert!(roomy.memory_layout.unwrap().pool_tokens > memory.pool_tokens);
        }
        assert!(memory.devices.iter().all(|d| d.used_bytes() <= d.capacity_bytes));
        // The endpoint's frames hold one unit; the intake holds the three
        // slots, with one scratch owner.
        let rows = result.prefill_unit_rows.expect("planned prefill unit rows");
        assert_eq!(rows, 2752);
        assert_eq!(result.prefill_waves, Some(3));
        let span = result.prefill_span_rows.expect("planned prefill span rows");
        assert_eq!(span, 3 * rows);
        let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: rows as u32, ingress: cuteafd_core::SparkIngress::Bf16, partial_reply_bytes: None };
        let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20,
            depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        let lane_rings = endpoint.ring_bytes(cuteafd_core::ExpertGeometry::STEP5, rings).unwrap();
        for device in &memory.devices[1..] {
            assert_eq!(device.kind, cuteafd_core::memory_layout::DeviceKind::Spark);
            let experts: u64 = device.items.iter().filter(|item|
                item.category == cuteafd_core::memory_layout::Category::Experts).map(|item| item.bytes).sum();
            assert!(experts > 0, "{} has no admitted expert weights", device.name());
            eprintln!("Step-5 NVFP4 {}: expert_bytes={experts} total_bytes={}", device.name(), device.used_bytes());
            let mapped = device.items.iter().find(|item| item.group == "rdma rings").unwrap();
            assert_eq!(mapped.bytes, lane_rings as u64, "one main transport endpoint");
        }
    }
    for (gpus, gib, ranks) in [(1, 32, 4), (1, 96, 0)] {
        let result = report(dir.path(), gpus, gib, ranks, None);
        assert!(!result.wip_launchable() && !result.native_serving_admitted);
        if ranks == 0 {
            assert!(result.hints.iter().any(|h| h.what.contains(
                "no local expert package for step5: missing RTX expert export step5:bf16")),
                "{:?}", result.hints);
        } else {
            assert!(result.hints.iter().any(|h| h.what.contains("memory budget") || h.what.contains("Spark") || h.what.contains("rtx")), "{:?}", result.hints);
        }
    }
    let dir = snapshot("bf16");
    let r = report(dir.path(),2,96,6,None);
    assert!(r.config_error.is_none(),"{:?}",r.config_error);
    assert!(r.hints.iter().any(|h| h.what.contains("BF16 routed experts: no native BF16 expert execution kernel")));
}

#[test]
fn native_owner_shares_scratch_and_sums_quant_and_bf16_tail_io() -> anyhow::Result<()> {
    use cuteafd_loader_plan::plan::layout::spark_slots::owner_bytes;
    use cuteafd_loader_placement::placement::SparkWorkingSet;
    let prefill = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: 4096, compiled: 4096, staging_rows: 2752, buffered_units: 3 };
    for (format, ranks, quant_scratch) in [("fp8", 6, 538_279_936), ("nvfp4", 4, 464_821_248)] {
        let dir = snapshot(format);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let mut working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: ranks,
            prefill_lanes: 2, ..Default::default() };
        let quant = owner_bytes(&input, &working, "step5", 0)?(prefill)?;
        working.spark_layers = vec![88];
        let tail = owner_bytes(&input, &working, "step5", 0)?(prefill)?;
        working.spark_layers = vec![3, 88];
        let mixed = owner_bytes(&input, &working, "step5", 0)?(prefill)?;
        // One BF16 tail layer adds its own I/O planes; the owner's scratch is
        // the larger group package, shared on one stream.
        // The census bound is the maximum over every installed TP package.
        let tail_scratch = 580_747_264;
        let geometry = input.expert_catalog()?.routed_experts().geometry()?;
        // Both quant groups merge waves: FP8 streams and NVFP4 W4A4 BF16 rows.
        let width = geometry.intermediate / u32::try_from(ranks)?;
        let arithmetic = if format == "fp8" {
            cuteafd_core::spark_executions::SegmentArithmetic::Stream { act_row_bytes: width * 2 }
        } else { cuteafd_core::spark_executions::SegmentArithmetic::Nvfp4A4 { slice: width } };
        let segmented = cuteafd_core::spark_executions::segment_scratch_bytes(
            geometry.hidden, geometry.experts, geometry.topk, arithmetic,
            prefill.segment_rows().unwrap(), cuteafd_core::spark_executions::SEGMENT_MAX_ROWS).unwrap();
        let quant_scratch = segmented.max(quant_scratch);
        assert_eq!(quant.scratch, quant_scratch);
        assert_eq!(mixed.scratch, quant.scratch.max(tail.scratch));
        assert_eq!(mixed.scratch, tail_scratch.max(quant_scratch));
        assert_eq!(mixed.io, quant.io + tail.io);
        assert_eq!(mixed.pinned_staging, quant.pinned_staging + tail.pinned_staging);
        let segment_addresses = u64::from(prefill.staging_rows) * 16;
        assert_eq!(mixed.pinned_staging,
            2 * u64::from(prefill.staging_rows) * u64::from(geometry.topk) * 8 + segment_addresses);
    }
    Ok(())
}

#[test]
fn malformed_headers_missing_tensors_and_arrays_fail_with_names() {
    let (config,tensors) = fixture("fp8");
    for key in ["layer_types","rope_theta","partial_rotary_factors","swiglu_limits","swiglu_limits_shared"] {
        let mut config = config.clone();
        config["text_config"][key].as_array_mut().unwrap().pop();
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(),&config,&tensors,None);
        let r = report(dir.path(),1,96,6,None);
        assert!(r.config_error.unwrap().contains(key));
    }
    for (key, value) in [("moe_top_k", serde_json::json!(16)),
        ("head_dim_full_attention", serde_json::json!(128)),
        ("moe_router_scaling_factor", serde_json::json!(1.0))] {
        let mut config = config.clone();
        config["text_config"][key] = value;
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        assert!(report(dir.path(), 1, 96, 6, None).config_error.unwrap().contains(key));
    }
    for (name,change) in [("model.layers.3.moe.gate_proj.weight",0),
        ("model.layers.3.self_attn.ssmax_s",1),("model.layers.92.transformer.shared_head.output.weight",2),
        ("vision_model.vit_downsampler2.weight",2),("model.layers.3.moe.gate_proj.weight_scale_inv",1)] {
        let mut tensors = tensors.clone();
        if change == 2 { tensors.retain(|t| t.0 != name); }
        else { let t = tensors.iter_mut().find(|t|t.0 == name).unwrap();
            if change == 0 { t.1 = "BF16"; } else { t.2[0] += 1; }
        }
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(),&config,&tensors,None);
        let r = report(dir.path(),1,96,6,None);
        assert!(r.config_error.unwrap().contains(name),"missing diagnostic for {name}");
    }
}

#[test]
fn shared_format_detector_checks_each_expert_scale_axis() {
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let groups = format::group_by_stem(&cp.tensors);
    let fp8 = format::detect(&groups["model.layers.3.moe.gate_proj"]).unwrap();
    assert!(fp8.is_fp8_block(128,&[format::ScaleEncoding::F32]));
    assert_eq!(fp8.logical,vec![352,1536,4096]);
    // Existing arbitrary-rank per-tensor FP8 remains a single global scale.
    let mut global = cp.tensors.clone();
    global.iter_mut().find(|t| t.meta.name == "model.layers.3.moe.gate_proj.weight_scale_inv")
        .unwrap().meta.shape.clear();
    let groups = format::group_by_stem(&global);
    let scalar = format::detect(&groups["model.layers.3.moe.gate_proj"]).unwrap();
    assert_eq!(scalar.logical, vec![352,1536,4096]);
    assert!(scalar.scale.unwrap().grid.is_empty());
    let mut bad = cp.tensors.clone();
    let scale = bad.iter_mut().find(|t| t.meta.name == "model.layers.3.moe.gate_proj.weight_scale_inv").unwrap();
    scale.meta.shape[0] -= 1;
    let groups = format::group_by_stem(&bad);
    let error = format::detect(&groups["model.layers.3.moe.gate_proj"]).unwrap_err();
    assert!(error.tensor.ends_with("weight_scale_inv"));
    assert!(error.reason.contains("expert axis"));
}

#[test]
fn missing_headers_stale_index_and_direct_text_detection() {
    let dir = snapshot("fp8");
    let index_path = dir.path().join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
    index["metadata"] = serde_json::json!({"total_size":644_100_979_280u64});
    std::fs::write(&index_path,serde_json::to_vec(&index).unwrap()).unwrap();
    let cp = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&cp).unwrap();
    assert!(model.spec.notes.iter().any(|n|n.contains("stale index") && n.contains("641367461632")));
    let mut config = cp.config["text_config"].clone();
    config["architectures"] = serde_json::json!(["Step5ForCausalLM"]);
    let mut cp = cp;
    cp.config = config;
    cp.tensors.retain(|t| !t.meta.name.starts_with("vision_model.") && !t.meta.name.starts_with("vit_large_projector."));
    cp.weight_map.retain(|name, _| !name.starts_with("vision_model.") && !name.starts_with("vit_large_projector."));
    assert!(STEP5.detect(&cp));
    assert_eq!(Model::open(&cp).unwrap().cfg.layers,92);
    cp.tensors.retain(|t|t.meta.name != "model.layers.3.moe.gate_proj.weight");
    let input = PlanInput::from_checkpoint_with_families(cp, crate::FAMILIES);
    let result = input.plan(&PlanOptions { placement:ExpertPlacement::Sparks { ranks:6 },
        layout:Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }), ..Default::default() }).unwrap();
    assert!(!result.executable() && !result.wip_launchable() && !result.native_serving_admitted);
    assert!(result.hints.iter().any(|h| h.what.contains("missing safetensors headers")));
}

#[test]
fn unknown_tensor_and_context_ownership_fail_closed() {
    let (config,mut tensors) = fixture("fp8");
    tensors.push(testing::t("vision_model.unexpected.weight","BF16",&[1]));
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(),&config,&tensors,None);
    assert!(report(dir.path(),1,96,6,None).config_error.unwrap().contains("vision_model.unexpected.weight"));
    let dir = snapshot("fp8");
    let r = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions { placement:ExpertPlacement::Sparks { ranks:6 },
        attention_placement:Some(cuteafd_loader_placement::placement::AttentionPlacement::Context),
        layout:Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes:vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;2], ..Default::default() }),
        ..Default::default() }, crate::FAMILIES).unwrap();
    assert!(!r.wip_launchable() && !r.native_serving_admitted);
    assert!(r.config_error.as_deref().is_some_and(|e| e.contains("context")));
    assert!(r.hints.iter().any(|h|h.what.contains("executor not implemented")));
}

#[test]
fn planner_rejects_all_whole_swa_before_serving_admission() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let dir = snapshot("fp8");
    let manifest = native_manifest(dir.path());
    for (attention, head_split) in [(Some(AttentionPlacement::Layers), true), (None, false)] {
        let result = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 6 },
            draft_ownership: Some(spec::DraftOwnership::None),
            attention_placement: attention,
            layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                head_split, workspace_manifest: Some(manifest.clone()), ..Default::default() }),
            ..Default::default()
        }, crate::FAMILIES).unwrap();
        assert!(!result.wip_launchable() && !result.native_serving_admitted);
        assert!(result.hints.iter().any(|hint| hint.what.contains(
            "attention placement other than heads: SWA uses split heads and CSA uses whole owners")),
            "{:?}", result.hints);
    }
}

// Consolidated native routed-catalog and worker-assignment contracts sharing one
// snapshot + catalog open per format (fp8, nvfp4, bf16).
#[test]
fn native_routed_catalog_and_worker_assignments_preserve_formats_and_units() {
    use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
    use cuteafd_loader_placement::{placement::SparkAssignment, placement::SparkResidentLayout, placement::SparkWorkingSet};
    use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
    let endpoints = [SparkEndpoint { ring_depth: None, capacity: 64, ingress: SparkIngress::Bf16, partial_reply_bytes: None }];
    let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
    for kind in ["fp8", "nvfp4", "bf16"] {
        let dir = snapshot(kind);
        let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let tensors = catalog.fp8().unwrap();
        assert_eq!(catalog.routed_experts().first_layer, 3);
        assert_eq!(catalog.routed_experts().layers, 91);
        assert_eq!(catalog.routed_experts().draft_stages, 0);
        assert!(!tensors.has_layer(91) && !tensors.has_layer(92));
        assert_eq!(tensors.layer_format(3).unwrap(), match kind {
            "fp8" => ExpertFormat::Fp8Block128, "nvfp4" => ExpertFormat::Nvfp4, _ => ExpertFormat::Bf16 });
        for layer in [88, 89, 90] {
            let tail = tensors.for_layer(layer).unwrap();
            assert_eq!(tail.format(), ExpertFormat::Bf16);
            assert_eq!(tail.slice_bytes(Fp8Projection::Gate, 6).unwrap(), (256 * 4096 * 2, 0));
            assert_eq!(tail.activation(layer), Some(FfnActivation::SiluPostClampFp32Product { limit: 7.0 }));
        }
        for world in [4, 6] {
            let working = SparkWorkingSet { spark_layers: vec![3, 88, 89, 90],
                spark_ranks: world, prefill_lanes: 1, ..Default::default() };
            // Exercise either exact unit chosen from a mixed checkpoint's headers.
            for block in [16, 128] {
                for rank in 0..world {
                    let assignment = SparkAssignment::from_catalog(&catalog, &working, rank,
                        SparkResidentLayout::Fp8 { world, rank, slicing: Slicing::Blocks(block) },
                        &endpoints, rings).unwrap();
                    let mut resident = 0u64;
                    for slice in &assignment.slices {
                        let view = tensors.for_layer(slice.layer as usize).unwrap();
                        let slicing = view.slicing_for_directory(std::path::Path::new(&format!("tp{world}")), world);
                        assert_eq!(slicing, Slicing::Blocks(view.block()));
                        let map = view.unit_map(world, rank, slicing).unwrap();
                        assert_eq!(slice.unit_map, Some(map.fingerprint()),
                            "{kind} TP{world} rank{rank} layer{} inputK{block}", slice.layer);
                        let (first, width) = view.rank_range_with(world, rank, slicing).unwrap();
                        assert_eq!((slice.first as usize, slice.width as usize, slice.stored_width as usize),
                            (first, width, view.rank_width(world, rank, slicing).unwrap()));
                        resident += (view.weight_read_bytes_with(world, rank, slicing).unwrap()
                            * view.shape().experts) as u64;
                    }
                    assert_eq!(assignment.resident_bytes, resident);
                }
            }
        }
        cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(
            &mut catalog,
            &super::STEP5,
            cuteafd_loader_plan::plan::spec::DraftOwnership::None,
        )
        .unwrap();
    }
}

#[test]
fn mixed_native_onboarding_prices_actual_formats_and_excludes_other_packages() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
    let check = |path: &std::path::Path| -> anyhow::Result<()> {
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(path, crate::FAMILIES)?;
        let tensors = catalog.fp8().unwrap();
        for tp2 in [false, true] {
            let costs = cuteafd_loader_placement::placement::rtx_onboard::expert_costs(&catalog, tp2)?;
            for layer in 3..91 {
                let view = tensors.for_coordinator().for_layer(layer)?;
                let expected = |tp, rank| -> anyhow::Result<u64> {
                    Fp8Projection::ALL.iter().try_fold(0u64, |sum, &p| {
                        let (w, _) = view.slice_bytes_with(p, tp, rank, Slicing::Blocks(128))?;
                        Ok(sum + (w * view.shape().experts).max(256) as u64
                            + view.scale_region_bytes_with(p, tp, rank, Slicing::Blocks(128))?.max(256) as u64)
                    })
                };
                let cost = costs[layer - 3];
                assert_eq!(cost.whole.resident, expected(1, 0)?, "layer {layer}");
                assert_eq!(cost.whole_supported, layer < 88, "layer {layer}");
                assert_eq!(cost.tp2, tp2 && layer < 88, "layer {layer}");
                if tp2 { for rank in 0..2 { assert_eq!(cost.half[rank].resident, expected(2, rank)?); } }
                if layer >= 88 { assert_eq!(view.format(), ExpertFormat::Bf16); }
            }
            assert!(costs[85].whole.resident > costs[0].whole.resident);
        }
        Ok(())
    };
    check(snapshot("fp8").path())?;
    if let Some(path) = std::env::var_os("CUTEAFD_STEP5_HEADER_SNAPSHOT") { check(std::path::Path::new(&path))?; }
    Ok(())
}

#[test]
fn official_nvfp4_layer30_headers_keep_router_and_stacked_parameters_distinct() {
    use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8ExpertTensors};
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::RoutedExpertShape;
    use cuteafd_loader_placement::plan::checkpoint::ModuleNumerics;
    let source: Value = serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/plan/families/step5/fixtures/official-nvfp4-layer30.json")).unwrap();
    let config: Value = serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/plan/families/step5/fixtures/official-nvfp4-config.json")).unwrap();
    let tensors: Vec<_> = source["tensors"].as_object().unwrap().iter().map(|(name, meta)| {
        let dtype = match meta["dtype"].as_str().unwrap() {
            "U8" => "U8", "BF16" => "BF16", "F8_E4M3" => "F8_E4M3", "F32" => "F32", other => panic!("{other}")
        };
        testing::t(name, dtype, &meta["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>())
    }).collect();
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let shape = RoutedExpertShape { layers:91, first_layer:30, experts:352, topk:8,
        hidden:4096, intermediate:1536, draft_stages:0, draft_experts:0,
        activation: cuteafd_core::ExpertActivation::SiluPostClamp7 };
    let selected = [30].into_iter().collect();
    let catalog = Fp8ExpertTensors::read_layers(dir.path(), shape, &selected).unwrap();
    assert_eq!(catalog.format(), ExpertFormat::Nvfp4);
    let cp = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(cp.module_numerics("model.layers.30.moe.gate").unwrap(), ModuleNumerics::CheckpointPrecision);
    assert_eq!(cp.module_numerics("model.layers.30.moe.gate_proj").unwrap(), ModuleNumerics::W4A4);
    // Genuine owner exclusions still reject contradictory packed headers.
    let mut excluded = config.clone();
    excluded["quantization_config"]["ignore"] = serde_json::json!(["*layers.30.moe"]);
    std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&excluded).unwrap()).unwrap();
    assert!(Fp8ExpertTensors::read_layers(dir.path(), shape, &selected).unwrap_err().to_string().contains("declared CheckpointPrecision"));
    // A missing companion must not be reinterpreted as checkpoint precision.
    let partial: Vec<_> = tensors.into_iter().filter(|(name, ..)| name != "model.layers.30.moe.gate_proj.input_scale").collect();
    testing::write_snapshot(dir.path(), &config, &partial, None);
    assert!(Fp8ExpertTensors::read_layers(dir.path(), shape, &selected).unwrap_err().to_string().contains("input_scale"));
}

#[test]
fn native_rope_plan_honors_checkpoint_layer_policy_and_factor_one() -> Result<()> {
    for quant in ["fp8", "nvfp4"] {
        let dir = snapshot(quant);
        let cp = Checkpoint::open(dir.path())?;
        let cfg = Config::parse(&cp)?;
        let tables = cfg.rope_tables()?;
        assert_eq!(tables.recipes.len(), 3);
        assert_eq!(tables.extent, 1048576);
        assert_eq!(tables.allocation_bytes, 576 << 20);
        let contract = coordinator::CoordinatorContract::from_checkpoint(&cp)?;
        assert_eq!(contract.rope_tables, tables);
        for layer in 0..cfg.layers + cfg.mtp {
            let recipe = cfg.rope_recipe(layer, false)?;
            assert!(tables.recipes.contains(&recipe));
            assert_eq!(recipe.span, if cfg.full[layer] { 64 } else { 192 });
            assert_eq!(recipe.theta, if cfg.full[layer] { 10000000.0 } else { 10000.0 });
            assert_eq!(recipe.scaling.is_some(), cfg.full[layer]);
            if let Some(scaling) = recipe.scaling { assert_eq!(scaling.factor, 1.0); }
            if cfg.full[layer] {
                let indexer = cfg.rope_recipe(layer, true)?;
                assert_eq!(indexer.span, 32);
                assert_eq!(indexer.scaling, recipe.scaling);
                assert!(tables.recipes.contains(&indexer));
            } else { assert!(cfg.rope_recipe(layer, true).is_err()); }
        }
        for policy in [serde_json::json!([]), serde_json::json!(["sliding_attention"]),
                       serde_json::json!(["full_attention", "sliding_attention"])] {
            let mut changed = Checkpoint::open(dir.path())?;
            changed.config["text_config"]["yarn_only_types"] = policy.clone();
            let cfg = Config::parse(&changed)?;
            assert!(cfg.rope_recipe(0, false)?.scaling.is_some());
            assert_eq!(cfg.rope_recipe(3, false)?.scaling.is_some(), policy.as_array().unwrap().len() != 1);
        }
        for invalid in [serde_json::json!({"rope_type":"unknown"}),
                        serde_json::json!({"rope_type":"llama3", "factor":0})] {
            let mut changed = Checkpoint::open(dir.path())?;
            changed.config["text_config"]["rope_scaling"] = invalid;
            assert!(Config::parse(&changed).is_err());
        }
    }
    Ok(())
}

#[test]
fn spark_admission_is_scoped_to_validated_native_layers() {
    assert_spark_layer_scope(false)
}

#[test]
fn spark_full_layer_scope_integrates_all_routed_formats() {
    assert_spark_layer_scope(true)
}

fn assert_spark_layer_scope(full: bool) {
    use cuteafd_loader_placement::plan::experts_core::spark_recipe;
    for kind in ["fp8", "nvfp4", "bf16"] {
        let dir = snapshot(kind);
        let manifest = native_manifest(dir.path());
        let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let cp = input.checkpoint();
        if kind != "bf16" {
            for world in [4, 6] {
                assert_eq!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &[3]).unwrap(), spark_recipe(&format!("step5:{kind}"), 1536, world).unwrap());
                let layers = if full { (3..88).collect::<Vec<_>>() } else { vec![3, 87] };
                assert!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &layers).is_ok());
            }
            for world in [1, 2, 3, 7, 8] {
                assert!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &[3]).is_err(), "TP{world}");
            }
            if kind == "nvfp4" {
                let error = cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], 5, &[3]).unwrap_err();
                assert!(format!("{error:#}").contains("missing Spark package recipe"));
            } else {
                assert!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], 5, &[3]).is_ok());
            }
        } else {
            for world in [4, 6] {
                assert!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &[3]).is_err(), "{kind}");
            }
        }
        for world in [4, 6] {
            for layers in [vec![88], vec![89], vec![90], (88..91).collect()] {
                assert_eq!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &layers).unwrap(),
                    spark_recipe("step5:bf16", 1536, world).unwrap());
            }
            let layers = if full { (3..91).collect::<Vec<_>>() } else { vec![3, 88] };
            assert_eq!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, &layers).is_ok(), kind != "bf16");
            for layers in [vec![], vec![3, 3], vec![4, 3], vec![0], vec![91], vec![95]] {
                assert!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(&cp, crate::FAMILIES[0], world, &layers).is_err());
            }
        }
        if !full && kind != "bf16" { continue; }
        let r = input.plan(&report_options(&manifest, 2, 96, 6, None, 0)).unwrap();
        assert_eq!(r.executable(), r.wip_launchable());
        assert_eq!(r.wip_launchable(), kind != "bf16", "{:?}", r.hints);
        assert_eq!(r.native_serving_admitted, kind != "bf16");
        if kind == "bf16" {
            assert!(r.hints.iter().any(|hint| hint.what.contains("BF16 routed experts: no native BF16 expert execution kernel")), "{:?}", r.hints);
        }
    }
}

#[test]
fn routed_admission_rechecks_operand_shape_scale_and_role() {
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&cp).unwrap();
    let groups = format::group_by_stem(&cp.tensors);
    let stem = "model.layers.3.moe.gate_proj";
    let operand = format::detect(&groups[stem]).unwrap();
    let role = TensorRole::layer(Component::RoutedExpert, 3);
    assert!(model.accepts(&role, stem, &mut operand.clone()).is_ok());
    for mutation in 0..5 {
        let mut wrong = operand.clone();
        match mutation {
            0 => wrong.logical[0] -= 1,
            1 => wrong.stored[0] -= 1,
            2 => wrong.scale = None,
            3 => wrong.scale.as_mut().unwrap().encoding = format::ScaleEncoding::Bf16,
            _ => wrong.scale.as_mut().unwrap().cols = 64,
        }
        assert!(model.accepts(&role, stem, &mut wrong).is_err());
    }
    assert!(model.accepts(&TensorRole::layer(Component::RoutedExpert, 4), stem, &mut operand.clone()).is_err());
    assert!(model.accepts(&TensorRole::layer(Component::DenseFfn, 3), stem, &mut operand.clone()).is_err());
    for layer in 88..91 {
        let stem = format!("model.layers.{layer}.moe.gate_proj");
        let operand = format::detect(&groups[&stem]).unwrap();
        let role = TensorRole::layer(Component::RoutedExpert, layer);
        assert!(model.accepts(&role, &stem, &mut operand.clone()).is_ok());
        for mutation in 0..5 {
            let mut wrong = operand.clone();
            match mutation {
                0 => wrong.logical[0] -= 1,
                1 => wrong.stored[0] -= 1,
                2 => wrong.encoding = format::Encoding::F16,
                3 => wrong.companions.push("bias".into()),
                _ => wrong.scale = format::detect(&groups["model.layers.3.moe.gate_proj"]).unwrap().scale,
            }
            assert!(model.accepts(&role, &stem, &mut wrong).is_err());
        }
        assert!(model.accepts(&TensorRole::layer(Component::RoutedExpert, 3), &stem, &mut operand.clone()).is_err());
    }
}

#[test]
fn nvfp4_routed_admission_rechecks_packing_scales_and_role() {
    let dir = snapshot("nvfp4");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&cp).unwrap();
    let groups = format::group_by_stem(&cp.tensors);
    for projection in ["gate", "up", "down"] {
        let stem = format!("model.layers.3.moe.{projection}_proj");
        let operand = format::detect(&groups[&stem]).unwrap();
        let role = TensorRole::layer(Component::RoutedExpert, 3);
        assert!(model.accepts(&role, &stem, &mut operand.clone()).is_ok());
        assert_eq!(model.experts(&operand).unwrap().package, "step5:nvfp4");
        for mutation in 0..14 {
            let mut wrong = operand.clone();
            match mutation {
                0 => wrong.logical[0] -= 1,
                1 => wrong.logical[2] -= 1,
                2 => wrong.stored[0] -= 1,
                3 => wrong.encoding = format::Encoding::Int { bits: 8 },
                4 => wrong.scale = None,
                5 => wrong.scale.as_mut().unwrap().encoding = format::ScaleEncoding::Bf16,
                6 => wrong.scale.as_mut().unwrap().cols = 32,
                7 => wrong.scale.as_mut().unwrap().rows = format::RowTiling::Uniform { rows: 2 },
                8 => wrong.global_scale = None,
                9 => wrong.global_scale.as_mut().unwrap().encoding = format::ScaleEncoding::Bf16,
                10 => wrong.input_scale = None,
                11 => wrong.input_scale.as_mut().unwrap().encoding = format::ScaleEncoding::Bf16,
                12 => wrong.companions.push("bias".into()),
                _ => { wrong.logical.pop(); }
            }
            assert!(model.accepts(&role, &stem, &mut wrong).is_err(), "{projection}: mutation {mutation}");
        }
        for role in [TensorRole::layer(Component::RoutedExpert, 4),
            TensorRole::layer(Component::RoutedExpert, 88), TensorRole::layer(Component::DenseFfn, 3)] {
            assert!(model.accepts(&role, &stem, &mut operand.clone()).is_err());
        }
    }
}

/// Startup validates that the peer's replicated routed reply never lands in
/// storage a previous replication used without a head exchange in between.
/// The shared FFN region must keep that true for every owner pattern the
/// planner can produce (contiguous and alternating CSA owners).
#[test]
fn shared_ffn_region_keeps_replicated_replies_apart() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    use super::ownership::{self, ExecutionOwnership};
    let dir = snapshot("fp8");
    let cp = Checkpoint::open(dir.path()).unwrap();
    let cfg = Config::parse(&cp).unwrap();
    let csa: Vec<usize> = (0..cfg.layers).filter(|&l| cfg.full[l]).collect();
    for contiguous in [true, false] {
        let modes: Vec<_> = (0..cfg.layers).map(|layer| if !cfg.full[layer] { LayerMode::HeadSplit } else {
            let ordinal = csa.iter().position(|&l| l == layer).unwrap();
            let gpu = if contiguous { u8::from(ordinal >= csa.len() / 2) } else { (ordinal % 2) as u8 };
            LayerMode::Whole { gpu, ffn: FfnMode::Owner }
        }).collect();
        let owners = ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 0)).unwrap();
        for rows in [256, 2048] {
            let mut copies = owners.routed_replications().unwrap();
            for (layer, copy) in copies.iter_mut().enumerate() {
                if let Some(copy) = copy {
                    let destination = 1 - usize::from(copy.source);
                    let base = native::rank_attention_bytes(&cfg, &owners, destination, rows).unwrap() as usize;
                    // Live binding: the destination layer's ROUTED plane in its arena.
                    copy.storage = 1 + base + native::routed_layout(rows, rows, cfg.full[layer]).unwrap()[9].0;
                }
            }
            owners.execution().validate_routed_replications(&copies)
                .unwrap_or_else(|error| panic!("contiguous={contiguous} rows={rows}: {error}"));
            // A single reply plane would reuse storage across a CSA/SWA boundary.
            let mut collapsed = copies.clone();
            for copy in collapsed.iter_mut().flatten() { copy.storage = 1; }
            assert!(owners.execution().validate_routed_replications(&collapsed).is_err());
        }
    }
}


fn assert_native_prefill_refusal(kind: &str, gpus: usize, ranks: usize) {
    let dir = snapshot(kind);
    let result = report(dir.path(), gpus, 96, ranks, None);
    assert!(!result.fits && !result.placement_supported && !result.wip_launchable());
    if ranks == 0 {
        // #1383 admits local candidates; native checkpoints still need a BF16 tail export.
        assert!(result.hints.iter().any(|hint| hint.what.contains(
            "no local expert package for step5: missing RTX expert export step5:bf16")),
            "{kind} ranks={ranks}: {:?}", result.hints);
    } else {
        assert!(result.hints.iter().any(|hint| hint.what.contains("Spark") || hint.what.contains("1..8")),
            "{kind} ranks={ranks}: {:?}", result.hints);
    }
    assert!(result.memory_layout.unwrap().devices.is_empty());
}

#[test]
fn native_prefill_refuses_missing_spark_packages() {
    for (kind, gpus) in [("nvfp4", 1), ("fp8", 2)] {
        for ranks in [0, 1, 3, 8] {
            assert_native_prefill_refusal(kind, gpus, ranks);
        }
    }
}

#[test]
fn native_prefill_refuses_fp8_spark_count_one() {
    assert_native_prefill_refusal("fp8", 2, 1);
}

#[test]
fn step_runs_the_fixed_three_units_and_preserves_explicit_shapes() {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillPlan};
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::STEP5);
    assert_eq!((limits.max_unit_rows, limits.max_waves, limits.max_span_rows), (4096, 4, 8256));
    for ranks in [4, 6] {
        assert_eq!(prefill_shape(ranks, limits, Default::default()).unwrap(),
            PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 });
        for (unit, waves) in [(256, 3), (2752, 3), (4096, 2)] {
            assert_eq!(prefill_shape(ranks, limits, PrefillOverrides {
                unit_rows: Some(unit), waves: Some(waves), span_rows: None, reserve_rows: None,
            }).unwrap(), PrefillPlan { unit_rows: unit, waves, span_rows: unit * waves });
        }
    }
}

/// The published K4 + Core-K6 recipe as a header-only snapshot
/// (`quantization/step5/core_k6/recipe.py` at f7d709ce88): target attention/FFN/lm_head K6,
/// routed experts per expert K4 (3-87) and K6 (88-90), MTP dense and stage
/// heads K4, native tensors otherwise. One shard per layer, sparse payloads.
pub fn exl3_snapshot() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_step5_exl3_snapshot(dir.path());
    dir
}

fn exl3_core_snapshot() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_step5_exl3_snapshot_layers(dir.path(), &[3]);
    dir
}

// Consolidated read-only EXL3 Step-5 contracts sharing one immutable 372k-tensor exl3_snapshot().
#[test]
fn exl3_shared_inventory_planner_contracts() -> anyhow::Result<()> {
    let fixture = exl3_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(fixture.path(), crate::FAMILIES)?;
    let manifest = native_manifest(fixture.path());
    install_exl3_rtx_package(&manifest);
    check_exl3_recipe_headers_classify(fixture.path(), input.checkpoint())?;
    check_exl3_spark_world_admission(&input, fixture.path(), &manifest);
    check_exl3_plan_reports_ready_and_k46_spark_recipe(&input);
    check_exl3_two_rtx_onboards_tp2_halves(&input, &manifest);
    check_exl3_zero_spark_refuses_partial_ownership(&input, &manifest);
    Ok(())
}

fn check_exl3_recipe_headers_classify(_path: &std::path::Path, cp: &Checkpoint) -> anyhow::Result<()> {
    let check_cp = |cp: &Checkpoint| -> anyhow::Result<()> {
        let started = std::time::Instant::now();
        let model = Model::open(cp)?;
        assert!(model.is_exl3());
        // 92 target layers x 7 + lm_head = 645 K6; 3 stages x (7 + eh + head) = 27 K4.
        let (k6, k4): (Vec<_>, Vec<_>) = model.core.projections.values().partition(|p| p.bits == 6);
        assert_eq!((k6.len(), k4.len()), (645, 27));
        assert!(k4.iter().all(|p| p.stem.starts_with("model.layers.9") && ["92", "93", "94"]
            .contains(&p.stem.split('.').nth(2).unwrap())));
        assert_eq!(model.core.get("model.layers.92.transformer.shared_head.output").unwrap().bits, 4);
        assert_eq!(model.core.get("lm_head").unwrap().bits, 6);
        assert_eq!(model.core.get("model.layers.91.mlp.down_proj").unwrap().bits, 6);
        assert!(model.core.get("model.layers.7.self_attn.g_proj").is_none());
        assert_eq!(model.expert_bits.len(), 88);
        assert!(model.expert_bits.iter().all(|(&l, &b)| b == if l >= 88 { 6 } else { 4 }));
        assert_eq!(model.exl3_tiers(), Some(vec![4, 6]));
        assert_eq!(model.exl3_package().as_deref(), Some("exl3-k46"));
        assert!(model.formats.iter().any(|f| f == "exl3-k4") && model.formats.iter().any(|f| f == "exl3-k6"));
        // Native: indexer F32 W, head-wise gate BF16, router + bias, vision.
        for (name, dtype) in [("model.layers.3.self_attn.sparse_indexer_w.weight", DType::F32),
            ("model.layers.3.self_attn.g_proj.weight", DType::Bf16), ("model.layers.3.moe.gate.weight", DType::Bf16),
            ("model.layers.3.moe.router_bias", DType::F32), ("vision_model.conv1.weight", DType::Bf16)] {
            assert_eq!(model.tensors[name].dtype, dtype, "{name}");
        }
        eprintln!("Step-5 EXL3 inventory: {} ms", started.elapsed().as_millis());
        Ok(())
    };
    check_cp(cp)?;
    if let Some(snapshot) = std::env::var_os("CUTEAFD_STEP5_EXL3_SNAPSHOT") {
        let live = Checkpoint::inventory(std::path::Path::new(&snapshot))?;
        check_cp(&live)?;
    }
    Ok(())
}

fn check_exl3_spark_world_admission(
    input: &testing::BudgetedPlanInput,
    snapshot: &std::path::Path,
    manifest: &std::path::Path,
) {
    let refused = super::spark_world_admitted_input(input.raw(), manifest, 2).unwrap_err().to_string();
    assert!(refused.contains("does not admit 2 Spark ranks"), "{refused}");
    // 4 and 6 are the card columns (exl3_card_columns_fit_from_headers).
    super::spark_world_admitted_input(input.raw(), manifest, 3).unwrap();
    assert!(super::spark_world_admitted(snapshot, manifest, 0).is_err());
}

fn check_exl3_plan_reports_ready_and_k46_spark_recipe(input: &testing::BudgetedPlanInput) {
    let report = input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(4), ..Default::default() }).unwrap();
    for component in &report.components {
        assert!(matches!(component.status, Status::Ready | Status::Disabled | Status::Unused),
            "{:?}: {:?} {:?}", component.component, component.status, component.rejections);
    }
    let routed = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
    assert_eq!(routed.formats.keys().cloned().collect::<Vec<_>>(), ["exl3-k4", "exl3-k6"]);
    assert_eq!(routed.tensors, 88 * 352 * 3 * 4);
    let cp = input.checkpoint();
    assert_exl3_width_recipes(cp, &[3, 88]);
}

#[test]
fn exl3_full_routed_layer_width_recipes_integrate_complete_inventory() {
    let fixture = exl3_snapshot();
    let cp = Checkpoint::open(fixture.path()).unwrap();
    assert_exl3_width_recipes(&cp, &(3..91).collect::<Vec<_>>());
}

fn assert_exl3_width_recipes(cp: &Checkpoint, layers: &[usize]) {
    // Both evenly divided and compact width classes retain the same validated native recipe.
    for world in [4, 5] {
        let recipe = cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(cp, crate::FAMILIES[0], world, layers).unwrap();
        let compact = if 12 % world == 0 {
            assert_eq!(recipe.widths, vec![1536 / world; world]);
            ""
        } else { "-compact" };
        assert_eq!(recipe.required_layouts, (0..world).map(|r| format!("tp{world}{compact}-rank{r}")).collect::<Vec<_>>());
    }
}

#[test]
fn exl3_contract_refuses_nonshipping_core_widths() {
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
    let fixture = exl3_snapshot();
    let mut cp = Checkpoint::inventory(fixture.path()).unwrap();
    // A header-native K5 core is not in the shipping K6 target inventory.
    let stem = "model.layers.5.self_attn.q_proj";
    let shard = cp.weight_map[&format!("{stem}.trellis")].clone();
    let mut headers = cuteafd_loader_io::read_safetensors_metadata(&fixture.path().join(&shard)).unwrap();
    let trellis = headers.iter_mut().find(|m| m.name == format!("{stem}.trellis")).unwrap();
    trellis.shape[2] = 80;
    trellis.byte_length = trellis.byte_length / 6 * 5;
    cp.tensors.extend(headers.into_iter().filter(|m| m.name.starts_with(stem))
        .map(|meta| CheckpointTensor { shard: shard.clone(), meta }));
    cp.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    let error = format!("{:#}", Model::open(&cp).err().unwrap());
    assert!(error.contains("unsupported dense core width K5"), "{error}");
    // A routed layer declared K6 but stored K4 fails against the declaration.
    let mut config: Value = serde_json::from_slice(&std::fs::read(fixture.path().join("config.json")).unwrap()).unwrap();
    config["quantization_config"]["expert_bits_by_layer"]["87"] = serde_json::json!(6.0);
    std::fs::write(fixture.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let error = format!("{:#}", Model::open(&Checkpoint::inventory(fixture.path()).unwrap()).err().unwrap());
    assert!(error.contains("model.layers.87") && error.contains("K4"), "{error}");
}

#[test]
fn exl3_rank_layouts_own_native_core_with_head_split_sides() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let fixture = exl3_snapshot();
    let cp = Checkpoint::open(fixture.path())?;
    let contract = coordinator::CoordinatorContract::from_checkpoint(&cp)?;
    let cfg = Config::parse(&cp)?;
    assert_eq!(contract.retained_sync_h2d_bytes()?, 128896 * 4096 * 6 / 8);
    let whole = coordinator::RankWeightLayout::from_checkpoint(&cp, 0, 1)?;
    // 92 target layers x 7 + lm_head; no BF16 operand duplicates a native one.
    assert_eq!(whole.core.len(), 645);
    for name in whole.core.keys() {
        assert!(!whole.operands.iter().any(|o| &o.name == name), "{name} resident twice");
    }
    assert!(!whole.operands.iter().any(|o| o.name.ends_with(".gate_up_proj.weight")));
    // Head-wise gates, indexer, routers and norms stay native BF16/F32 operands.
    assert!(whole.operands.iter().any(|o| o.name == "model.layers.3.self_attn.g_proj.weight"));
    assert!(whole.operands.iter().any(|o| o.name == "model.layers.3.self_attn.sparse_indexer_q.weight"));
    let core_bytes: u64 = whole.core.values().map(|c| c.bytes as u64).sum();
    let bf16: u64 = whole.operands.iter().map(|o| o.allocation_bytes).sum();
    assert_eq!(whole.resident_bytes, core_bytes + bf16);
    // K6 core is ~8.9 GiB in the recipe table (scales included).
    assert!((8 << 30..10 << 30).contains(&core_bytes), "{core_bytes}");
    let split = coordinator::RankWeightLayout::from_contract(&contract, &cfg, 1, 2, None)?;
    let q = &split.core["model.layers.4.self_attn.q_proj.weight"];
    let o = &split.core["model.layers.4.self_attn.o_proj.weight"];
    assert_eq!((q.side, q.shape, q.rank, q.ranks), (TrellisSide::Output, [6144, 4096], 1, 2));
    assert_eq!((o.side, o.shape, o.rank, o.ranks), (TrellisSide::Input, [4096, 6144], 1, 2));
    assert_eq!(split.core["model.layers.4.share_expert.gate_proj.weight"].shape, [1536, 4096]);
    assert_eq!(split.core["model.layers.0.mlp.down_proj.weight"].shape, [4096, 13824]);
    // Each MTP stage owns only its K4 operands and its own vocabulary head.
    for stage in 0..3 {
        let layout = coordinator::RankWeightLayout::mtp_stage_from_contract(&cp, &contract, stage)?;
        assert_eq!(layout.core.len(), 9);
        assert!(layout.core.values().all(|c| c.bits == 4 && c.ranks == 1));
        assert!(layout.core.contains_key(&format!("model.layers.{}.transformer.shared_head.output.weight", 92 + stage)));
        assert!(!layout.core.contains_key("lm_head.weight"));
    }
    Ok(())
}

/// The installed `exl3-step5-k46/rtx-tp1` package metadata beside PROGRAMS.json.
fn install_exl3_rtx_package(manifest: &std::path::Path) { testing::install_step5_exl3_rtx_package(manifest); }

fn check_exl3_two_rtx_onboards_tp2_halves(input: &testing::BudgetedPlanInput, manifest: &std::path::Path) {
    use cuteafd_loader_placement::{placement::ExpertHome, placement::OnboardSetting};
    let plan_with = |onboard: Option<OnboardSetting>| input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            workspace_manifest: Some(manifest.to_path_buf()), onboard, ..Default::default() }),
        ..Default::default() }).unwrap();
    let auto = plan_with(None);
    assert!(auto.solver_placement.is_some(), "{:#?}", auto.hints);
    let solved = auto.solver_placement.as_ref().unwrap();
    let onboarded = solved.layers.iter().filter(|l| l.experts == ExpertHome::RtxTp2).count();
    assert!(onboarded > 0, "auto should onboard on two 96 GiB RTX: {:?}", auto.hints);
    assert!(solved.layers.iter().all(|l| !matches!(l.experts, ExpertHome::RtxWhole { .. })),
        "two RTX split every onboarded layer TP2");
    // A contiguous routed prefix from layer 3, both GPUs charged their halves
    // and the exchange planes.
    let tp2 = solved.tp2.as_ref().expect("TP2 range");
    assert_eq!((tp2.first, tp2.layers), (3, onboarded));
    let exchange = super::admission::tp2_exchange_bytes(auto.prefill_unit_rows.unwrap() as usize,
        auto.prefill_waves.unwrap() as usize, super::admission::Tp2Exchange::Exl3).unwrap();
    assert!(tp2.peak_bytes.iter().all(|&peak| peak > exchange));
    assert_eq!(auto.onboard_layers, Some(onboarded));
    assert!(auto.memory_layout.as_ref().unwrap().notes.iter().any(|n| n.contains("split TP2 over both RTX")));
    assert!(solved.pool_tokens >= 2 << 20, "pool target first: {}", solved.pool_tokens);
    eprintln!("Step-5 EXL3 2 RTX + 6 Sparks: onboard {onboarded} layers TP2, pool {}", solved.pool_tokens);
}

#[test]
fn exl3_fixed_onboard_counts_match_real_tp2_and_spark_homes() {
    use cuteafd_loader_placement::{placement::ExpertHome, placement::OnboardSetting};
    let fixture = exl3_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(fixture.path(), crate::FAMILIES).unwrap();
    let manifest = native_manifest(fixture.path());
    let plan_with = |onboard: Option<OnboardSetting>| input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            workspace_manifest: Some(manifest.clone()), onboard, ..Default::default() }),
        ..Default::default() }).unwrap();
    let none = plan_with(Some(OnboardSetting::Layers(0)));
    assert_eq!(none.onboard_layers, Some(0));
    assert!(none.solver_placement.unwrap().layers.iter().all(|l| l.experts == ExpertHome::Spark
        || l.experts == ExpertHome::Dense));
    let explicit = plan_with(Some(OnboardSetting::Layers(2)));
    assert!(explicit.placement_supported, "{:#?}", explicit.hints);
    assert_eq!(explicit.onboard_layers, Some(2));
    let fixed = explicit.solver_placement.as_ref().unwrap();
    assert_eq!(fixed.layers.iter().filter(|l| l.experts == ExpertHome::RtxTp2).count(), 2);
    assert!(fixed.layers.iter().all(|l| !matches!(l.experts, ExpertHome::RtxWhole { .. })));
    assert_eq!((fixed.tp2.as_ref().unwrap().first, fixed.tp2.as_ref().unwrap().layers), (3, 2));
}

fn check_exl3_zero_spark_refuses_partial_ownership(input: &testing::BudgetedPlanInput, manifest: &std::path::Path) {
    let report = input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(0), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], workspace_manifest: Some(manifest.to_path_buf()),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), ..Default::default() }),
        ..Default::default()
    }).unwrap();
    assert!(!report.executable() && !report.wip_launchable());
    assert!(report.solver_placement.is_none());
    assert!(report.hints.iter().any(|hint| hint.what.contains("native placement refused")), "{:?}", report.hints);
}

/// Single-GPU native expert execution is unimplemented: auto onboards nothing,
/// an explicit layer count is refused, TP2 onboards cleanly, and prefill overrides
/// stay visible without retrying on capacity failure (all sharing one NVFP4 snapshot).
#[test]
fn nvfp4_whole_onboarding_is_refused_with_its_missing_executor() {
    let dir = snapshot("nvfp4");
    let manifest = native_manifest(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let plan_with = |onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>| input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(4), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            workspace_manifest: Some(manifest.clone()), onboard, ..Default::default() }),
        ..Default::default() }).unwrap();
    let auto = plan_with(None);
    assert!(auto.native_serving_admitted && auto.wip_launchable(), "{:?}", auto.hints);
    assert_eq!(auto.onboard_layers, Some(0), "{:#?}", auto.hints);
    assert!(auto.memory_layout.as_ref().unwrap().notes.iter()
        .any(|n| n == super::admission::NATIVE_ONBOARDING_TWO_RTX));
    let explicit = plan_with(Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(2)));
    assert!(explicit.hints.iter().any(|h| h.what.contains(super::admission::NATIVE_ONBOARDING_TWO_RTX)), "{:#?}", explicit.hints);
    let two = input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            workspace_manifest: Some(manifest.clone()), onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(2)), ..Default::default() }),
        ..Default::default()
    }).unwrap();
    assert!(two.executable(), "{:?}", two.hints);
    assert_eq!(two.onboard_layers, Some(2));
    assert_eq!(two.solver_placement.as_ref().unwrap().layers.iter()
        .filter(|layer| layer.experts == cuteafd_loader_placement::placement::ExpertHome::RtxTp2).count(), 2);
    assert!(!two.hints.iter().any(|hint| hint.what.contains("deprecated")));
    for (unit, waves) in [(0, 0), (1024, 2)] {
        let shape = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(4,
            cuteafd_loader_plan::plan::Family::prefill_limits(&super::STEP5),
            cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
                unit_rows: (unit != 0).then_some(unit), waves: (waves != 0).then_some(waves), span_rows: None,
                reserve_rows: None,
            }).unwrap();
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(4),
            draft_ownership: Some(spec::DraftOwnership::None),
            layout: Some(layout::LayoutOptions {
                // The fixed shape must remain visible even when memory cannot admit it.
                rtx_bytes: vec![33 << 30], pool_tokens: Some(64 << 20),
                prefill_rows: unit, prefill_lanes: waves,
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                workspace_manifest: Some(manifest.clone()),
                ..Default::default()
            }), ..Default::default()
        }).unwrap();
        assert!(!report.wip_launchable(), "a 33 GiB coordinator cannot hold an explicit 64M-token pool");
        assert!(!report.hints.iter().any(|hint| hint.what.contains("5090")
            || hint.what.contains("unqualified") || hint.what.contains("coordinator/Spark count")), "{:?}", report.hints);
        assert_eq!(report.prefill_unit_rows, Some(shape.unit_rows));
        assert_eq!(report.prefill_waves, Some(shape.waves));
        assert_eq!(report.prefill_span_rows, Some(shape.span_rows));
    }
}

#[test]
fn nvfp4_two_rtx_onboards_exported_native_tp2_without_a_retirement_gate() {
    use cuteafd_loader_placement::{placement::ExpertHome, placement::OnboardSetting};
    let dir = snapshot("nvfp4");
    let manifest = native_manifest(dir.path());
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], workspace_manifest: Some(manifest),
            onboard: Some(OnboardSetting::Layers(2)), ..Default::default() }), ..Default::default()
    }, crate::FAMILIES).unwrap();
    assert!(report.executable(), "{:?}", report.hints);
    assert_eq!(report.onboard_layers, Some(2));
    assert_eq!(report.solver_placement.as_ref().unwrap().layers.iter()
        .filter(|layer| layer.experts == ExpertHome::RtxTp2).count(), 2);
    assert!(!report.hints.iter().any(|hint| hint.what.contains("deprecated")));
}

#[test]
fn exl3_card_columns_fit_from_headers() {
    let fixture = exl3_snapshot();
    let manifest = native_manifest(fixture.path());
    install_exl3_rtx_package(&manifest);
    let input = testing::BudgetedPlanInput::open_with_families(fixture.path(), crate::FAMILIES).unwrap();
    let fit = |gpus: usize, sparks: usize| input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(sparks), draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
            workspace_manifest: Some(manifest.clone()), ..Default::default() }),
        ..Default::default() }).unwrap();
    for (gpus, sparks) in [(1, 3), (2, 6)] {
        let report = fit(gpus, sparks);
        assert!(report.wip_launchable(), "{gpus}+{sparks}: {:?}", report.hints);
        let summary = report.memory_layout.as_ref().map(|m| {
            let spark = m.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
                .map(|d| d.used_bytes() >> 30).max().unwrap_or(0);
            format!("pool {} onboard {:?} spark_max {spark} GiB", m.pool_tokens, report.onboard_layers)
        });
        eprintln!("Step-5 EXL3 {gpus} RTX + {sparks} Sparks: launchable={} {summary:?} {:?}",
            report.wip_launchable(), report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    }
}
/// Host model of Step's target SWA order on one lane: each unit's K/V are
/// staged into the ring (`AppendRing::proposal`), then every row at position p
/// reads tokens p-511..=p through the ring page table (slot = token % rows),
/// then the next unit stages. A ring of window + one unit returns exactly the
/// staged keys for every read, at every unit size and split, across wraps, and
/// a restore of the visible window into a fresh ring reads identically.
#[test]
#[ignore = "requires CUTEAFD_STEP5_EXL3_SNAPSHOT"]
fn installed_exl3_card_columns_match_complete_fixture_headers() {
    let installed = std::env::var_os("CUTEAFD_STEP5_EXL3_SNAPSHOT")
        .expect("CUTEAFD_STEP5_EXL3_SNAPSHOT is required");
    let fixture = exl3_snapshot();
    let manifest = native_manifest(fixture.path());
    install_exl3_rtx_package(&manifest);
    let synthetic = testing::BudgetedPlanInput::open_with_families(fixture.path(), crate::FAMILIES).unwrap();
    let installed = testing::BudgetedPlanInput::open_with_families(std::path::Path::new(&installed), crate::FAMILIES).unwrap();
    for (gpus, sparks) in [(1, 3), (2, 6)] {
        let options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(sparks),
            draft_ownership: Some(spec::DraftOwnership::None),
            layout: Some(layout::LayoutOptions { host_memory: Some((128 << 30, 128 << 30)),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], workspace_manifest: Some(manifest.clone()),
                ..Default::default() }), ..Default::default() };
        let expected = synthetic.plan(&options).unwrap();
        let actual = installed.plan(&options).unwrap();
        assert!(actual.wip_launchable(), "{:?}", actual.hints);
        assert_eq!(actual.onboard_layers, expected.onboard_layers);
        assert_eq!(actual.memory_layout.unwrap(), expected.memory_layout.unwrap());
    }
}

#[test]
fn swa_ring_of_one_unit_reads_every_window_exactly_and_restores_byte_identically() {
    use crate::serving_capacity::step5::swa_ring;
    let key = |token: u64| token.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for unit in [1u64, 63, 64, 65, 511, 512, 513, 2048, 2752, 4096] {
        let ring = swa_ring(512, unit).unwrap();
        assert_eq!(ring.rows, (512 + unit).next_multiple_of(64));
        for total in [unit, 2 * unit + 17, 3 * unit, 5 * unit + 1] {
            let mut slots = vec![0u64; ring.rows as usize];
            let mut restored: Option<(u64, Vec<u64>)> = None;
            let mut base = 0;
            while base < total {
                let rows = unit.min(total - base);
                for run in ring.proposal(base, rows).unwrap() {
                    for i in 0..run.rows { slots[(run.slot + i) as usize] = key(base + run.offset + i); }
                }
                for p in base..base + rows {
                    for token in p.saturating_sub(511)..=p {
                        assert_eq!(slots[(token % ring.rows) as usize], key(token),
                            "unit {unit} total {total} row {p} token {token}");
                    }
                }
                base += rows;
                // A mark at this unit boundary: copy the visible window only.
                if restored.is_none() && base < total {
                    let mut fresh = vec![0u64; ring.rows as usize];
                    for run in ring.visible(base) {
                        for i in 0..run.rows { fresh[(run.slot + i) as usize] = slots[(run.slot + i) as usize]; }
                    }
                    restored = Some((base, fresh));
                }
            }
            // Replay the rest from the restored mark: every read is identical.
            if let Some((mark, mut fresh)) = restored {
                let mut base = mark;
                while base < total {
                    let rows = unit.min(total - base);
                    for run in ring.proposal(base, rows).unwrap() {
                        for i in 0..run.rows { fresh[(run.slot + i) as usize] = key(base + run.offset + i); }
                    }
                    for p in base..base + rows {
                        for token in p.saturating_sub(511)..=p {
                            assert_eq!(fresh[(token % ring.rows) as usize], key(token));
                        }
                    }
                    base += rows;
                }
                // Everything a later read can reach (the visible window) is
                // identical; slots outside it are never read and may differ.
                for run in ring.visible(total) {
                    let range = run.slot as usize..(run.slot + run.rows) as usize;
                    assert_eq!(fresh[range.clone()], slots[range], "restored replay differs at unit {unit} total {total}");
                }
            }
        }
        // One row more than a unit has no proposal: the ring fails closed.
        assert!(ring.proposal(0, unit + 1).is_none());
    }
}

/// Every SWA ring is one unit, whatever the prefill reserve; only staging and
/// the target hidden history (published for a whole step) follow the step rows.
#[test]
fn target_ring_is_one_unit_and_the_reserve_only_sizes_step_storage() {
    use crate::{serving_capacity::step5::swa_ring, serving_capacity::step5::Step5CacheLayout};
    let fixture = exl3_snapshot();
    let cfg = Config::parse(&Checkpoint::open(fixture.path()).unwrap()).unwrap();
    let fp8 = cuteafd_core::GqaPlaneKvLayout::Fp8;
    let one = Step5CacheLayout::new(&cfg, 1, 1 << 20, 3, 2752, 2752, fp8).unwrap();
    let reserve = Step5CacheLayout::new(&cfg, 1, 1 << 20, 3, 2752, 3 * 2752, fp8).unwrap();
    assert_eq!(one.ring, swa_ring(512, 2752).unwrap());
    assert_eq!(reserve.ring, one.ring);
    assert_eq!(reserve.step_rows, 3 * 2752);
    // A predictor catch-up chunks at one unit, so its K/V ring reads one unit
    // per call like the target: the wider reserve sizes it not at all.
    assert_eq!(reserve.mtp_ring, one.mtp_ring);
    assert_eq!(reserve.mtp_ring, swa_ring(512, 2752).unwrap());
    assert!(reserve.mtp_ring.proposal(0, 2752).is_some());
    assert!(reserve.mtp_ring.proposal(0, 2753).is_none());
    // The hidden history is published for a whole step and read back by later
    // steps, so it keeps the step (span) rows.
    assert_eq!(one.mtp_history, Some(swa_ring(516, 2752).unwrap()));
    assert_eq!(reserve.mtp_history, Some(swa_ring(516, 3 * 2752).unwrap()));
    assert!(reserve.mtp_history.unwrap().proposal(0, 3 * 2752).is_some());
    assert!(reserve.mtp_hidden_rows > one.mtp_hidden_rows);
    let target = |layout: &Step5CacheLayout| layout.ranks[0].sliding.iter().filter(|r| !r.mtp)
        .map(|r| r.key.bytes + r.value.bytes).sum::<u64>();
    assert_eq!(target(&reserve), target(&one));
    assert!(Step5CacheLayout::new(&cfg, 1, 1 << 20, 0, 4096, 2048, fp8).is_err());
}

/// Two RTX: an onboarded layer's result is summed on its FFN ranks by the TP2
/// pair, so it never replicates; a whole layer's owner is its routed source.
#[test]
fn tp2_onboarded_layers_skip_replication_and_validate_their_exchange() {
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    use super::ownership::{self, ExecutionOwnership};
    let fixture = exl3_snapshot();
    let cfg = Config::parse(&Checkpoint::open(fixture.path()).unwrap()).unwrap();
    // CSA layers whole on GPU0 up to 47, then GPU1; SWA head split.
    let modes = (0..92).map(|layer| if layer % 4 == 3 {
        LayerMode::Whole { gpu: u8::from(layer > 47), ffn: FfnMode::Owner } } else { LayerMode::HeadSplit })
        .collect::<Vec<_>>();
    let owners = ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 0)).unwrap();
    let before = owners.routed_replications().unwrap();
    assert!(before[3].is_none() && before[4].is_some() && before[51].is_some(), "{before:?}");
    let owners = owners.with_onboarded((3..60).collect()).unwrap();
    let after = owners.routed_replications().unwrap();
    assert!((3..60).all(|layer| after[layer].is_none()));
    assert_eq!(after[60], before[60]);
    assert_eq!(owners.routed_source(3).unwrap(), Some(0));
    assert_eq!(owners.routed_source(51).unwrap(), Some(1));
    assert_eq!(owners.routed_source(4).unwrap(), None);
    use super::admission::{tp2_exchange_bytes, tp2_exchange_requests, Tp2Exchange};
    for (exchange, partial_bytes, input_bytes, total) in [
        (Tp2Exchange::Exl3, 4, 4096 + 128, 512_004_608),
        (Tp2Exchange::Fp8, 2, 4096 * 2, 407_384_576),
    ] {
        let (rows, lanes) = (2752usize, 3);
        let routes = 2 * (rows * 8 * 4).next_multiple_of(16);
        let scratch = routes + rows * input_bytes;
        // Three lane-wide partials, producer scratch, two retained peer slots
        // per lane, and separate 256-byte control and abort requests.
        let mut requests = vec![(lanes * rows * 4096 * partial_bytes) as u64; 3];
        requests.push((lanes * scratch) as u64);
        requests.extend(vec![scratch as u64; 2 * lanes]);
        requests.extend([256, 256]);
        assert_eq!(tp2_exchange_requests(rows, lanes, exchange).unwrap(), requests);
        assert_eq!(requests.iter().sum::<u64>(), total);
        assert_eq!(tp2_exchange_bytes(rows, lanes, exchange).unwrap(), total);
    }
    assert!(tp2_exchange_bytes(0, 1, Tp2Exchange::Exl3).is_err() && tp2_exchange_bytes(64, 5, Tp2Exchange::Exl3).is_err());
}

/// FP8 Step shared-snapshot contracts: TP2 onboarding with BF16 exchange, TP5 width recipe
/// memory admission, and single-GPU joint admission with default bundled vision.
#[test]
fn fp8_shared_snapshot_onboarding_tp5_and_vision_contracts() -> anyhow::Result<()> {
    use cuteafd_loader_placement::placement::ExpertHome;
    use super::admission::{tp2_exchange_bytes, Tp2Exchange, NATIVE_ONBOARDING_TWO_RTX};
    let dir = snapshot("fp8");
    let manifest = native_manifest(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;

    // 1. Two-RTX TP2 onboarding with BF16 exchange; one RTX keeps experts on Sparks.
    let tp2_report = input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6),
        draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            workspace_manifest: Some(manifest.clone()), ..Default::default()
        }), ..Default::default()
    })?;
    assert!(tp2_report.wip_launchable(), "{:#?}", tp2_report.hints);
    let solved = tp2_report.solver_placement.as_ref().unwrap();
    let onboarded = solved.layers.iter().filter(|l| l.experts == ExpertHome::RtxTp2).count();
    assert!(onboarded > 0 && solved.layers.iter().all(|l| !matches!(l.experts, ExpertHome::RtxWhole { .. })));
    let exchange = tp2_exchange_bytes(tp2_report.prefill_unit_rows.unwrap() as usize,
        tp2_report.prefill_waves.unwrap() as usize, Tp2Exchange::Fp8).unwrap();
    assert!(solved.tp2.as_ref().unwrap().peak_bytes.iter().all(|&peak| peak > exchange));
    eprintln!("Step-5 FP8 2 RTX + 6 Sparks: onboard {onboarded} layers TP2, pool {}", solved.pool_tokens);
    let catalog = input.expert_catalog()?;
    assert_eq!(super::admission::onboarding_unavailable(catalog, 1), Some(NATIVE_ONBOARDING_TWO_RTX));
    assert_eq!(super::admission::onboarding_unavailable(catalog, 2), None);

    // 2. TP5 uses width recipe but still requires memory.
    let tp5_options = |budget| PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(5),
        spark_budget_bytes: Some(budget),
        draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            pool_tokens: Some(262144), context_tokens: 262144, host_cache_bytes: Some(0),
            spark_bytes: budget, spark_allocation_budget_bytes: Some(budget),
            workspace_manifest: Some(manifest.clone()), ..Default::default()
        }), ..Default::default()
    };
    let fit = input.plan(&tp5_options(192 << 30))?;
    assert!(fit.fits && fit.placement_supported, "{:?}", fit.hints);
    let small = input.plan(&tp5_options(64 << 30))?;
    assert!(!small.fits, "{:?}", small.hints);
    assert!(small.hints.iter().any(|hint| hint.what.contains("budget") || hint.what.contains("memory")), "{:?}", small.hints);
    assert!(matches!(cuteafd_loader_placement::plan::experts_core::spark_recipe("step5:nvfp4", 1536, 5),
        Err(cuteafd_loader_placement::plan::experts_core::SparkRecipeRefusal::MissingPackage { .. })));

    // 3. Default bundled vision and native FP8 single-GPU joint admission.
    let single_vision = input.plan(&PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(6),
        draft_ownership: Some(spec::DraftOwnership::NativeMtp),
        vision: MediaMode::Auto,
        layout: Some(layout::LayoutOptions {
            host_memory: Some(testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            workspace_manifest: Some(manifest),
            native_mtp_layers: 3,
            step5_kv: cuteafd_core::GqaPlaneKvLayout::Fp8.into(),
            ..Default::default()
        }), ..Default::default()
    })?;
    assert!(single_vision.wip_launchable(), "fp8 1+6: {:?}", single_vision.hints);
    let encoder = single_vision.encoder.as_ref().expect("default bundled PE encoder");
    assert!(!matches!(encoder.kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Off));
    assert!(encoder.weights > 0 && encoder.scratch > 0);
    assert!(single_vision.memory_layout.as_ref().unwrap().devices.iter()
        .all(|device| device.used_bytes() <= device.capacity_bytes));
    assert_eq!(single_vision.onboard_layers, Some(0));
    assert!(single_vision.memory_layout.as_ref().unwrap().notes.iter()
        .any(|note| note.contains("unimplemented (#2429)")));
    Ok(())
}

fn native_outputs_snapshot() -> tempfile::TempDir {
    let dir = exl3_snapshot();
    let root = dir.path();
    let mut index: Value = serde_json::from_slice(&std::fs::read(root.join("model.safetensors.index.json")).unwrap()).unwrap();
    let mut quant: Value = serde_json::from_slice(&std::fs::read(root.join("quantize_config.json")).unwrap()).unwrap();
    let mut native = Vec::new();
    for layer in 0..95 {
        let stem = format!("model.layers.{layer}.self_attn.o_proj");
        for suffix in ["trellis", "suh", "svh", "mcg"] {
            index["weight_map"].as_object_mut().unwrap().remove(&format!("{stem}.{suffix}"));
        }
        quant["tensor_storage"].as_object_mut().unwrap().remove(&stem);
        let name = format!("{stem}.weight");
        index["weight_map"][&name] = Value::from("native-outputs.safetensors");
        native.push(testing::t(&name, "BF16", &[4096, 12288]));
    }
    testing::write_safetensors(&root.join("native-outputs.safetensors"), &native);
    std::fs::write(root.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
    std::fs::write(root.join("quantize_config.json"), serde_json::to_vec(&quant).unwrap()).unwrap();
    dir
}

#[test]
fn fp8_compact_step_outputs_and_mtp_have_exact_final_storage() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView};
    for rows in [1, 64, 4096] {
        for heads in [32, 64] {
            assert_eq!(native::swa_planes(rows, heads)?[native::SWA_OUTPUT_SCRATCH], native::OUTPUT_SCRATCH_BYTES);
        }
        assert_eq!(native::csa_planes(rows)?[native::CSA_OUTPUT_SCRATCH], native::OUTPUT_SCRATCH_BYTES);
    }
    let fixture = native_outputs_snapshot();
    let original = Checkpoint::open(fixture.path())?;
    let expected = exl3::expected(&Config::parse(&original)?);
    let stems = expected.keys().map(|name| name.strip_suffix(".weight").unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    let mut tensors = original.tensors.iter().filter(|tensor|
        !tensor.meta.name.match_indices('.').any(|(i, _)| stems.contains(&tensor.meta.name[..i])))
        .map(|tensor| (tensor.meta.name.clone(),
            match tensor.meta.dtype { DType::Bf16 => "BF16", DType::F16 => "F16", DType::F32 => "F32",
                DType::I16 => "I16", DType::I32 => "I32", DType::U8 => "U8", DType::F8E4M3 => "F8_E4M3",
                _ => panic!("fixture dtype") }, tensor.meta.shape.clone())).collect::<Vec<_>>();
    tensors.extend(expected.iter().map(|(name, shape)| (name.clone(), "BF16", shape.clone())));
    // #2207 target-only selection remains independently supported: native MTP
    // is unchanged when the manifest does not select it, even after qualification.
    let shapes = original.tensors.iter().filter(|tensor| tensor.meta.name.ends_with(".self_attn.o_proj.weight")
        && tensor.meta.name.strip_prefix("model.layers.").and_then(|rest|rest.split('.').next())
            .and_then(|layer|layer.parse::<usize>().ok()).is_some_and(|layer|layer < 92))
        .map(|tensor| (tensor.meta.name.clone(), tensor.meta.shape.clone())).collect();
    testing::write_mc_snapshot(fixture.path(), &original.config, &tensors, &shapes);
    let fp8 = Checkpoint::open_view(&CheckpointView::select(fixture.path(), CoreView::Fp8Compact)?)?;
    let bf16 = Checkpoint::open_view(&CheckpointView::select(fixture.path(), CoreView::Original)?)?;
    let cfg = Config::parse(&fp8)?;
    let contract = coordinator::CoordinatorContract::from_checkpoint(&fp8)?;
    let original_contract = coordinator::CoordinatorContract::from_checkpoint(&bf16)?;
    let original_cfg = Config::parse(&bf16)?;
    let selection = native::NativeSelection::resolve(&contract, &cfg, 2, 3, 2048, None)?;
    assert_eq!(selection.requirements.len(), cfg.layers);
    assert!(selection.requirements.iter().all(|requirement| requirement.layout.stem
        .strip_prefix("model.layers.").and_then(|rest| rest.split('.').next())
        .and_then(|layer| layer.parse::<usize>().ok()).is_some_and(|layer| layer < cfg.layers)));
    assert_eq!(selection.resolved.programs, ["native_attention_n4096_k12288_m4096", "native_attention_n4096_k6144_m4096_f32"]);
    assert_eq!(selection.resolved.fp8_scratch_bytes, 256);
    for ranks in [1,2] {
        for rank in 0..ranks {
            let a = coordinator::RankWeightLayout::from_contract(&contract, &cfg, rank, ranks, None)?;
            let b = coordinator::RankWeightLayout::from_contract(&original_contract, &original_cfg, rank, ranks, None)?;
            assert_eq!(a.core, b.core);
            assert_eq!(a.operands.len(), b.operands.len());
            for (a,b) in a.operands.iter().zip(&b.operands) {
                assert_eq!(a.name, b.name);
                if a.name.ends_with(".self_attn.o_proj.weight") {
                    assert_eq!(a.dtype, DType::F8E4M3);
                    let layout = a.native_layout(rank,ranks)?;
                    assert_eq!(a.allocation_bytes, layout.bytes()?);
                    assert_eq!(a.allocation_bytes, b.allocation_bytes / 2 + (a.shape[0]/128*a.shape[1]/128*4) as u64);
                } else {
                    assert_eq!(a.dtype, b.dtype);
                    assert_eq!(a.allocation_bytes, b.allocation_bytes);
                }
            }
        }
    }
    let mtp = coordinator::RankWeightLayout::mtp_from_contract(&fp8, &contract, 3)?;
    selection.validate_layout(&mtp, 2048)?;
    assert_eq!(mtp.operands.iter().filter(|w| w.dtype == DType::F8E4M3).count(), 0);
    let original_mtp = coordinator::RankWeightLayout::mtp_from_contract(&bf16, &original_contract, 3)?;
    assert_eq!(mtp.operands.len(), original_mtp.operands.len());
    for (actual, original) in mtp.operands.iter().zip(&original_mtp.operands) {
        assert_eq!(actual.name, original.name);
        assert_eq!(actual.dtype, original.dtype);
        assert_eq!(actual.allocation_bytes, original.allocation_bytes);
    }
    // Match executable ownership: SWA is head-split, CSA stays whole.
    // The diagnostic from_checkpoint TP layout also splits CSA and cannot be
    // validated against the executor's preweight native selection.
    let modes = (0..cfg.layers).map(|layer| if cfg.full[layer] {
        cuteafd_loader_placement::placement::LayerMode::Whole { gpu: ((layer / 4) % 2) as u8,
            ffn: cuteafd_loader_placement::placement::FfnMode::Owner }
    } else { cuteafd_loader_placement::placement::LayerMode::HeadSplit }).collect::<Vec<_>>();
    let owners = ownership::ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 1))?;
    let targets = (0..2).map(|rank| coordinator::RankWeightLayout::from_contract(&contract, &cfg, rank, 2, Some(&owners)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    // Final storage admission validates the dedicated output scratch ABI.
    for rows in [64, 65] {
        use cuteafd_loader_placement::placement::inventory::ProgramsManifest;
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        let stage = if rows <= 64 { 64 } else { 4096 };
        let entry = |k: usize, output: ProjectionOutput, scratch: u64| {
            let suffix = if output == ProjectionOutput::F32 { "_f32" } else { "" };
            serde_json::json!({"name":format!("native_attention_n4096_k{k}_m{stage}{suffix}"),
                "capacity_rows":stage,"pointers":[{"name":"x"},{"name":"weight"},{"name":"scales"},{"name":"out"},{"name":"scratch"}],
                "scalars":[{"type":"int32"}],"scratch_bytes_at_capacity":{"scratch":scratch},
                "geometry":{"input_features":k,"output_features":4096,"output_dtype":output.torch_dtype(),
                    "max_rows":stage,"decode_rows":64,"scale_block":128,"storage":"row_major_e4m3",
                    "reduction":"canonical_fp8_gemv64_w8a16"}})
        };
        let manifest = |scratch| ProgramsManifest::from_manifest(&serde_json::json!({"programs":[
            entry(12288, ProjectionOutput::Bf16, scratch), entry(6144, ProjectionOutput::F32, scratch)]}));
        let exact = native::NativeSelection::resolve(&contract, &cfg, 2, 3, rows, Some(&manifest(256)?))?;
        exact.validate_layout(&mtp, rows)?;
        for target in &targets { exact.validate_layout(target, rows)?; }
        let oversized = native::NativeSelection::resolve(&contract, &cfg, 2, 3, rows, Some(&manifest(1 << 30)?))?;
        // The target still uses FP8 scratch; the native MTP no longer does.
        oversized.validate_layout(&mtp, rows)?;
        for target in &targets {
            assert!(oversized.validate_layout(target, rows).unwrap_err().is::<native::NativeOwnerMismatch>());
        }
        let mut stale = entry(6144, ProjectionOutput::F32, 256);
        stale["geometry"]["output_dtype"] = serde_json::json!("torch.bfloat16");
        let bad = ProgramsManifest::from_manifest(&serde_json::json!({"programs":[
            entry(12288, ProjectionOutput::Bf16, 256), stale]}))?;
        assert!(native::NativeSelection::resolve(&contract, &cfg, 2, 3, rows, Some(&bad)).is_err());
    }
    Ok(())
}

#[test]
fn mc_target_views_preserve_fixed_k4_mtp_contract() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    let original = exl3_core_snapshot();
    let cp = Checkpoint::open(original.path())?;
    let cfg = Config::parse(&cp)?;
    let tensors = cp.tensors.iter().map(|t| (t.meta.name.clone(),
        match t.meta.dtype { DType::Bf16 => "BF16", DType::F16 => "F16", DType::F32 => "F32",
            DType::I16 => "I16", DType::I32 => "I32", DType::U8 => "U8", DType::F8E4M3 => "F8_E4M3",
            _ => panic!("fixture dtype") }, t.meta.shape.clone())).collect::<Vec<_>>();
    let target = exl3::expected(&cfg).into_iter().filter(|(name, _)|
        exl3::split(&cfg, name.strip_suffix(".weight").unwrap()).is_some()
        && !name.strip_prefix("model.layers.").and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok()).is_some_and(|layer| layer >= cfg.layers))
        .collect();
    for mtp_bits in [4, 6, 8] {
        let mut tensors = tensors.clone();
        for (name, _, shape) in &mut tensors {
            if name.starts_with("model.layers.92.") && name.ends_with(".trellis") {
                shape[2] = 16 * mtp_bits;
            }
        }
        let fixture = tempfile::tempdir()?;
        testing::write_mc_snapshot(fixture.path(), &cp.config, &tensors, &target);
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let checkpoint = Checkpoint::open_view(&CheckpointView::select(fixture.path(), view)?)?;
            let inventory = exl3::CoreInventory::from_checkpoint(&cfg, &checkpoint);
            if mtp_bits != 4 {
                let error = format!("{:#}", inventory.unwrap_err());
                assert!(error.contains("shipping widths [4]"), "{view:?}: {error}");
                continue;
            }
            let inventory = inventory?;
            assert_eq!(inventory.get("model.layers.92.eh_proj").unwrap().bits, 4);
            assert_eq!(inventory.get("model.layers.94.transformer.shared_head.output").unwrap().bits, 4);
            if view == CoreView::Original {
                assert_eq!(inventory.projections.len(), 27);
                assert!(inventory.get("lm_head").is_none());
            } else {
                assert_eq!(inventory.projections.len(), 672);
                assert_eq!(inventory.get("lm_head").unwrap().bits,
                    if view == CoreView::K8Compact { 8 } else { 6 });
            }
        }
    }
    Ok(())
}

// Consolidated MC-with-MTP views test: reuses one generated MC snapshot for both
// original-BF16/K8-compact MTP arena accounting and whole-FP8 core selection.
#[test]
fn mc_with_mtp_views_charge_original_bf16_and_whole_fp8_core() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    let source = exl3_snapshot();
    let cp = Checkpoint::open(source.path())?;
    let cfg = Config::parse(&cp)?;
    let tensors = cp.tensors.iter().map(|t| (t.meta.name.clone(),
        match t.meta.dtype { DType::Bf16 => "BF16", DType::F16 => "F16", DType::F32 => "F32",
            DType::I16 => "I16", DType::I32 => "I32", DType::U8 => "U8", DType::F8E4M3 => "F8_E4M3",
            _ => panic!("fixture dtype") }, t.meta.shape.clone())).collect::<Vec<_>>();
    let (mtp, target) = exl3::expected(&cfg).into_iter().partition(|(name, _)|
        name.strip_prefix("model.layers.").and_then(|rest| rest.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).is_some_and(|layer| layer >= cfg.layers));
    let dir = tempfile::tempdir()?;
    testing::write_mc_snapshot_with_mtp(dir.path(), &cp.config, &tensors, &target, &mtp);

    // 1. Repaired MC original MTP has one native BF16 arena charge; expert headers stay identical across views.
    let mut original_charge = 0;
    let mut compact_charge = 0;
    let mut experts = None;
    for view in [CoreView::Original, CoreView::K8Compact] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), view)?)?;
        let contract = coordinator::CoordinatorContract::from_checkpoint(&checkpoint)?;
        let layout = coordinator::RankWeightLayout::mtp_from_contract(&checkpoint, &contract, 3)?;
        let arena = layout.mtp_arena(0)?;
        assert_eq!(arena.id(), "step5/mtp/gpu0");
        assert_eq!(arena.padding_bytes() as u64 + layout.resident_bytes, arena.bytes() as u64);
        let charged = coordinator::RankWeightLayout::mtp_weight_charge(&checkpoint, &contract, 3)?;
        assert_eq!(charged, arena.bytes() as u64 + cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[arena.bytes() as u64])?);
        let target = coordinator::RankWeightLayout::from_contract(&contract, &Config::parse(&checkpoint)?, 0, 1, None)?;
        assert!(!target.operands.iter().any(|operand| operand.name.starts_with("model.layers.92.")));
        for stage in 0..3 {
            let stage = coordinator::RankWeightLayout::mtp_stage_from_contract(&checkpoint, &contract, stage)?;
            if view == CoreView::Original {
                assert!(stage.core.is_empty());
                assert_eq!(stage.operands.len(), 16);
                assert!(stage.operands.iter().all(|operand| matches!(operand.dtype, DType::Bf16 | DType::F32)));
                for operand in stage.operands.iter().filter(|operand| operand.dtype == DType::Bf16) {
                    assert_eq!(operand.allocation_bytes, (operand.shape.iter().product::<usize>() * 2).max(256) as u64);
                    assert!(operand.sources.iter().all(|source| source.meta.dtype == DType::Bf16));
                }
            } else {
                assert_eq!(stage.core.len(), 9);
                assert!(stage.core.values().all(|projection| projection.bits == 4));
            }
        }
        let headers = checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.contains(".moe.experts."))
            .map(|tensor| (tensor.meta.name.clone(), tensor.shard.clone(), tensor.meta.dtype.clone(),
                tensor.meta.shape.clone(), tensor.meta.byte_length)).collect::<Vec<_>>();
        if let Some(expected) = &experts { assert_eq!(expected, &headers); } else { experts = Some(headers); }
        if view == CoreView::Original { original_charge = charged; }
        else { compact_charge = charged; }
    }
    assert!(original_charge > compact_charge);
    eprintln!("Step-5 MTP physical charge: K4={compact_charge}, original BF16={original_charge}, delta={}", original_charge - compact_charge);

    // 2. Whole FP8 core selects target and MTP without expert conversion.
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
    let contract = coordinator::CoordinatorContract::from_checkpoint(&checkpoint)?;
    let selected = native::NativeSelection::resolve(&contract, &cfg, 2, 3, 2048, None)?;
    let stock_json: Value = serde_json::from_reader(std::fs::File::open(native_manifest(dir.path()))?)?;
    let stock = cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(&stock_json)?;
    assert!(native::WideNativeSelection::resolve(&contract, &cfg, 2, 2048, &stock).is_err());

    assert!(selected.resolved.programs.iter().any(|name| name == "native_attention_n128896_k4096_m64_f32"));
    assert!(!selected.resolved.programs.iter().any(|name| name == "native_attention_n128896_k4096_m4096_f32"));
    let modes = (0..cfg.layers).map(|layer| if cfg.full[layer] {
        cuteafd_loader_placement::placement::LayerMode::Whole { gpu: 0, ffn: cuteafd_loader_placement::placement::FfnMode::Owner }
    } else { cuteafd_loader_placement::placement::LayerMode::HeadSplit }).collect::<Vec<_>>();
    let ownership = ownership::ExecutionOwnership::new(&cfg, 2, ownership::plan(&modes, 0, 0))?;
    for rank in 0..2 {
        let layout = coordinator::RankWeightLayout::from_contract(&contract, &cfg, rank, 2, Some(&ownership))?;
        selected.validate_layout(&layout, 2048)?;
        assert!(layout.core.is_empty());
        assert!(!layout.operands.iter().any(|owner| owner.name.ends_with(".gate_up_proj.weight")));
        for owner in &layout.operands {
            let converted = contract.fp8_tensors.contains(&owner.name);
            assert_eq!(owner.fp8(), converted, "{}", owner.name);
            if converted { assert_eq!(owner.allocation_bytes, owner.native_layout(rank, 2)?.bytes()?); }
        }
        let scratch = native::projection_scratch_layout(&layout, 2048, |name| !coordinator::is_vocabulary_head(name))?.unwrap();
        assert_eq!(scratch.extents, std::collections::BTreeMap::from([("fp8", 256)]));
        assert_eq!(scratch.packed_bytes()?, 256);
    }
    let predictor = coordinator::RankWeightLayout::mtp_from_contract(&checkpoint, &contract, 3)?;
    selected.validate_layout(&predictor, 2048)?;
    assert_eq!(predictor.operands.iter().filter(|owner| owner.fp8()).count(), 27);
    let requests = native::mtp_native_scratch_requests(&checkpoint, &contract, 3, 2048)?;
    assert_eq!(requests, vec![256; 12]);
    assert!(checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.contains(".moe.experts.")).all(|tensor|
        !checkpoint.converts_to_fp8(&tensor.meta.name)));
    Ok(())
}

#[test]
fn partial_step5_exl3_snapshot_with_extra_conflicting_mul1_fails_closed() -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
    let fixture = exl3_snapshot();
    // Standard exllamav3 snapshots without quantize_config.json rely on index + headers.
    let _ = std::fs::remove_file(fixture.path().join("quantize_config.json"));

    // Split layer 4's expert 1 onto an absent shard so the snapshot is genuinely partial
    // while layer 4's expert 0 remains on its present shard (`model-00005-of-00096.safetensors`).
    let present_shard = "model-00005-of-00096.safetensors";
    let missing_shard = "model-00097-of-00097.safetensors";
    let present_path = fixture.path().join(present_shard);
    let kept_tensors = cuteafd_loader_io::read_safetensors_metadata(&present_path)?
        .into_iter()
        .filter(|meta| !meta.name.starts_with("model.layers.4.moe.experts.1."))
        .map(|meta| {
            let dtype = match meta.dtype {
                DType::Bf16 => "BF16",
                DType::F16 => "F16",
                DType::F32 => "F32",
                DType::I16 => "I16",
                DType::I32 => "I32",
                DType::U8 => "U8",
                other => panic!("{other:?}"),
            };
            testing::t(&meta.name, dtype, &meta.shape)
        })
        .collect::<Vec<_>>();
    testing::write_safetensors(&present_path, &kept_tensors);

    let index_path = fixture.path().join("model.safetensors.index.json");
    let base_index: Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
    let mut base_map = base_index["weight_map"].as_object().unwrap().clone();
    for (name, shard) in &mut base_map {
        if name.starts_with("model.layers.4.moe.experts.1.") {
            *shard = Value::String(missing_shard.into());
        }
    }
    std::fs::write(&index_path, serde_json::to_vec(&serde_json::json!({"weight_map": base_map}))?)?;

    // Baseline: the valid partial MCG snapshot opens cleanly with missing_shards recorded.
    let valid_partial = Checkpoint::open(fixture.path())?;
    assert_eq!(valid_partial.missing_shards, vec![missing_shard.to_string()]);
    let valid_model = Model::open(&valid_partial)?;
    assert!(!valid_model.complete);
    assert_eq!(valid_model.exl3_package().as_deref(), Some("exl3-k46"));

    // Case 1: extra conflicting `.mul1` alongside `.mcg` on the missing shard in weight_map.
    let mut extra_mul1_map = base_map.clone();
    extra_mul1_map.insert(
        "model.layers.4.moe.experts.1.gate_proj.mul1".into(),
        Value::String(missing_shard.into()),
    );
    std::fs::write(&index_path, serde_json::to_vec(&serde_json::json!({"weight_map": extra_mul1_map}))?)?;
    let cp_extra = Checkpoint::open(fixture.path())?;
    let err_extra = format!("{:#}", Model::open(&cp_extra).err().expect("extra .mul1 must fail closed"));
    assert!(err_extra.contains("both .mcg and .mul1"), "{err_extra}");
    let report_extra = cuteafd_loader_plan::plan::testing::plan_with_families(fixture.path(), &PlanOptions::default(), crate::FAMILIES)?;
    assert!(
        report_extra.config_error.as_deref().is_some_and(|e| e.contains("both .mcg and .mul1")),
        "{:?}", report_extra.config_error
    );
    assert!(!report_extra.wip_launchable());

    // Case 2: conflicting `.mul1` replacing `.mcg` on the missing shard in weight_map.
    let mut mixed_map = base_map.clone();
    mixed_map.remove("model.layers.4.moe.experts.1.gate_proj.mcg");
    mixed_map.insert(
        "model.layers.4.moe.experts.1.gate_proj.mul1".into(),
        Value::String(missing_shard.into()),
    );
    std::fs::write(&index_path, serde_json::to_vec(&serde_json::json!({"weight_map": mixed_map}))?)?;
    let cp_mixed = Checkpoint::open(fixture.path())?;
    let err_mixed = format!("{:#}", Model::open(&cp_mixed).err().expect("mixed partial snapshot must fail closed"));
    assert!(err_mixed.contains("mix MCG and MUL1"), "{err_mixed}");

    // Case 3: extra unindexed `.mul1` in a visible shard header of the partial snapshot.
    std::fs::write(&index_path, serde_json::to_vec(&serde_json::json!({"weight_map": base_map}))?)?;
    let mut cp_unindexed = Checkpoint::open(fixture.path())?;
    cp_unindexed.tensors.push(CheckpointTensor {
        shard: present_shard.into(),
        meta: cuteafd_loader_io::SafetensorsTensorMetadata {
            name: "model.layers.4.moe.experts.0.gate_proj.mul1".into(),
            dtype: DType::I32,
            shape: vec![],
            byte_offset: 0,
            byte_length: 4,
        },
    });
    cp_unindexed.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    let err_unindexed = format!("{:#}", Model::open(&cp_unindexed).err().expect("unindexed header .mul1 must fail closed"));
    assert!(err_unindexed.contains("absent from checkpoint index"), "{err_unindexed}");
    Ok(())
}

#[test]
fn mtp_host_staging_sizes_cover_full_unit_and_decode_waves() -> Result<()> {
    for (rows, sequences) in [(1, 1), (64, 16), (256, 16), (2752, 16), (4096, 64)] {
        let half = native::mtp_stage_upload_half_bytes(rows, sequences)?;
        assert_eq!(half % 8, 0);
        assert!(half >= sequences * 256);
        let planes = native::mtp_metadata_planes(rows)?;
        let unit = planes[..4].iter().chain([&planes[2], &8usize])
            .map(|&b| (b + 7) & !7).sum::<usize>();
        assert!(half >= unit);
        assert_eq!(native::mtp_stage_upload_bytes(rows, sequences)?, half * 2);
        assert_eq!(native::mtp_selected_bytes(0, sequences)?, 0);
        assert_eq!(native::mtp_host_staging_bytes(rows, 0, sequences)?, 0);
        for depth in 1..=3 {
            let selected = native::mtp_selected_bytes(depth, sequences)?;
            assert_eq!(selected, depth * sequences * 8);
            assert_eq!(
                native::mtp_host_staging_bytes(rows, depth, sequences)?,
                (half * 2 * depth + selected) as u64,
            );
        }
    }
    assert!(native::mtp_stage_upload_half_bytes(0, 16).is_err());
    assert!(native::mtp_stage_upload_half_bytes(4097, 16).is_err());
    assert!(native::mtp_stage_upload_half_bytes(256, 0).is_err());
    assert!(native::mtp_selected_bytes(4, 16).is_err());
    assert!(native::mtp_selected_bytes(3, 0).is_err());
    assert!(native::mtp_host_staging_bytes(256, 4, 16).is_err());
    assert!(native::mtp_host_staging_bytes(256, 3, 0).is_err());
    Ok(())
}

#[test]
fn bms_csa_pages_add_headers_staging_and_mark_segments_and_keep_k1_layouts_byte_identical() {
    use cuteafd_core::{BmsPageLayout, GqaPlaneKvLayout, GqaPlaneServingLayout as F, KvRecords, KV_BMS_SEAL_ROWS};
    use crate::{serving_capacity::step5::Step5CacheLayout, serving_capacity::step5::Step5KvFormats, serving_capacity::step5::PAGE_ROWS, serving_capacity::step5::SUMMARY_PAGE_BYTES};
    let dir = snapshot("fp8");
    let cfg = Model::open(&Checkpoint::open(dir.path()).unwrap()).unwrap().cfg;
    let layout = |ranks, full| Step5CacheLayout::with_full_format(&cfg, ranks, 16384, 3, 64, 64, full, GqaPlaneKvLayout::Fp8).unwrap();
    for ranks in [1, 2] {
        let groups = cfg.groups / ranks;
        // Existing formats: 64-record pages, record-only tails, no open-page segment or owner.
        for full in [F::Bf16, F::Fp8, F::I8, F::I8I4, F::I4] {
            let k1 = layout(ranks, full);
            let [k, v] = full.plane_record_bytes(groups, cfg.dim).map(|bytes| bytes as u64);
            for (rank, state) in k1.ranks.iter().enumerate() {
                assert!(state.open_page.is_none());
                assert!(k1.bms_rank(rank, 16, 64, 64, 64).unwrap().is_none());
                for region in &state.regions {
                    assert_eq!([region.key_page_bytes, region.value_page_bytes], [PAGE_ROWS * k, PAGE_ROWS * v]);
                    assert_eq!([region.key_record_bytes, region.value_record_bytes], [k, v]);
                }
                for rows in [0, 1, 37, 63, 64] {
                    assert_eq!(k1.csa_tail_bytes(rank, rows).unwrap(), state.regions.iter().map(|r|
                        (k + v) * rows + if r.summaries.is_some() { rows / 8 * 256 } else { 0 }).sum::<u64>());
                }
            }
        }
        for (full, k1_format) in [(F::I4m, F::I4), (F::I8I4m, F::I8I4)] {
            let bms = full.bms_layout().unwrap();
            let (k1, paged) = (layout(ranks, k1_format), layout(ranks, full));
            let [key_page, value_page] = BmsPageLayout::gqa_planes(bms, groups, cfg.dim, KV_BMS_SEAL_ROWS);
            let channels = bms.channels(groups, cfg.dim, cfg.dim);
            for (rank, (state, old)) in paged.ranks.iter().zip(&k1.ranks).enumerate() {
                // The rings, MTP state and positional mark components are those of the K1 format.
                assert_eq!((&state.sliding, state.bytes), (&old.sliding, old.bytes));
                for (region, before) in state.regions.iter().zip(&old.regions) {
                    assert_eq!([region.key_record_bytes, region.value_record_bytes],
                        [before.key_record_bytes, before.value_record_bytes], "token records are K1's");
                    assert_eq!([region.key_page_bytes, region.value_page_bytes],
                        [key_page.stride() as u64, value_page.stride() as u64]);
                    assert_eq!(region.persistent_page_bytes(), (key_page.stride() + value_page.stride()) as u64
                        + if region.summaries.is_some() { SUMMARY_PAGE_BYTES } else { 0 });
                    // A tail copy carries the header region of both BMS planes.
                    let headers = (key_page.headers() * key_page.header + value_page.headers() * value_page.header) as u64;
                    assert_eq!(region.kv_tail_bytes(10), before.kv_tail_bytes(10) + headers);
                }
                if state.regions.is_empty() {
                    assert!(state.open_page.is_none() && paged.bms_rank(rank, 16, 64, 64, 64).unwrap().is_none());
                    continue;
                }
                // The mark gains one fixed-width open-page segment after the K1 components.
                let (offset, segment) = state.open_page.unwrap();
                assert_eq!((segment.layers, segment.channels), (state.regions.len(), channels));
                assert!(offset >= old.mark_bytes && offset % 16 == 0);
                assert_eq!(state.mark_bytes, (offset + segment.bytes() as u64).next_multiple_of(256));
                let storage = paged.bms_rank(rank, 16, 64, 2048, 2048).unwrap().unwrap();
                assert_eq!(storage.staging.mark_segment(), segment);
                assert_eq!(storage.staging.bytes().unwrap(), 16 * segment.bytes() as u64);
                assert_eq!(storage.seal_list.prefill_bytes, 8 * (16 + 2048 / 64));
                assert_eq!(storage.seal_list.commit_bytes, 8 * 16);
                assert_eq!(storage.launch_rows.bytes().unwrap(), (2048 * channels * 2) as u64);
                assert!(paged.bms_rank(rank, 16, 65, 2048, 2048).is_err(), "verify rows past a page");
            }
            // BMS and K1 snapshots never cross-restore.
            assert_ne!(paged.prefix_identity(), k1.prefix_identity());
            assert_eq!(paged.prefix_identity().kv, KvRecords::gqa_serving_planes(full, cfg.groups, cfg.dim));
        }
    }
    // Launch values: CSA takes i4m and i8:i4m; RHT-128 values and windowed BMS are refused.
    let defaults = Step5KvFormats::from(GqaPlaneKvLayout::Fp8);
    for (value, full) in [("i4m", F::I4m), ("i8:i4m", F::I8I4m)] {
        assert_eq!(Step5KvFormats::resolve(defaults, Some(value.parse().unwrap()), None).unwrap().full, full);
    }
    for rotated in ["i4mr", "i8:i4mr"] {
        let error = Step5KvFormats::resolve(defaults, Some(rotated.parse().unwrap()), None).unwrap_err();
        assert!(error.to_string().contains("RHT-128"), "{error}");
    }
    assert!(Step5KvFormats::resolve(defaults, None, Some(cuteafd_core::KvPrecision::I4m)).is_err());
}

#[test]
#[ignore = "requires actual checkpoint metadata and private unlinked SM120 export inventory"]
fn step5_cpu_decode_real_wide_inventory_contract() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_placement::{placement::inventory::ProgramSet, placement::inventory::ProgramsManifest};
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_STEP5_WIDE_SNAPSHOT")
        .expect("real Step-5 MC snapshot required"));
    let read_manifest = |key| -> anyhow::Result<ProgramsManifest> {
        let path = std::env::var_os(key).expect("manifest path required");
        let value = serde_json::from_slice(&std::fs::read(path)?)?;
        ProgramsManifest::from_manifest(&value)
    };
    let stock = read_manifest("CUTEAFD_STEP5_WIDE_STOCK_MANIFEST")?;
    let private = read_manifest("CUTEAFD_STEP5_WIDE_PRIVATE_INVENTORY")?;
    let private_json: Value = serde_json::from_slice(&std::fs::read(std::env::var_os(
        "CUTEAFD_STEP5_WIDE_PRIVATE_INVENTORY").expect("private inventory path required"))?)?;

    let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot, CoreView::Fp8Compact)?)?;
    let cfg = Config::parse(&checkpoint)?;
    let contract = coordinator::CoordinatorContract::from_checkpoint(&checkpoint)?;
    for ranks in [1, 2] {
        for prefill in [64, 2048] {
            let stock_error = native::WideNativeSelection::resolve(&contract, &cfg, ranks, prefill, &stock)
                .unwrap_err();
            assert!(stock_error.to_string().contains("m128"), "{stock_error:#}");
            let wide = native::WideNativeSelection::resolve(&contract, &cfg, ranks, prefill, &private)?;
            assert_eq!(wide.decode.resolution, cuteafd_loader_placement::placement::planner::native_attention::NativeResolution::Exact);
            // Change one capacity field in an in-memory copy of an actual
            // compiled record; no kernel/reference is generated or run.
            let selected = wide.decode.programs.iter().find(|name| name.contains("_m128")).unwrap();
            let mut invalid = private_json.clone();
            let entry = invalid["programs"].as_array_mut().unwrap().iter_mut()
                .find(|entry| entry["name"].as_str() == Some(selected.as_str())).unwrap();
            entry["capacity_rows"] = serde_json::json!(64);
            let invalid = ProgramsManifest::from_manifest(&invalid)?;
            let error = native::WideNativeSelection::resolve(&contract, &cfg, ranks, prefill, &invalid)
                .unwrap_err().to_string();
            assert!(error.contains(selected.as_str()), "{error}");

            let mut names = ProgramSet::from_names(&["step5"], std::iter::empty::<&str>());
            wide.augment_programs(&mut names);
            assert!(names.names.iter().any(|name| name == "native_attention_n128896_k4096_m128_f32"));
            assert!(names.names.iter().any(|name| name == "native_attention_n128896_k4096_m64_f32"));
            // Use the serving ownership model, not the diagnostic all-layer
            // head split (which deliberately splits CSA's q/k/v too).
            let modes = (0..cfg.layers).map(|layer| if ranks == 2 && !cfg.full[layer] {
                cuteafd_loader_placement::placement::LayerMode::HeadSplit
            } else {
                cuteafd_loader_placement::placement::LayerMode::Whole {
                    gpu: 0, ffn: cuteafd_loader_placement::placement::FfnMode::Owner }
            }).collect::<Vec<_>>();
            let ownership = ownership::ExecutionOwnership::new(&cfg, ranks, ownership::plan(&modes, 0, 0))?;
            for rank in 0..ranks {
                let layout = coordinator::RankWeightLayout::from_contract(&contract, &cfg, rank, ranks, Some(&ownership))?;
                wide.validate_layout(&layout)?;
                println!("TP{ranks} rank {rank} prefill {prefill}: shared resident bytes {}, decode programs {:?}",
                    layout.resident_bytes, wide.decode.programs);
            }
        }
    }
    Ok(())
}

#[test]
fn step5_cpu_decode_owner_head_extents_match_wide_envelope() -> anyhow::Result<()> {
    use super::decode::DecodeCapacity;
    for (full, heads) in [(false, 32), (false, 64), (true, 64)] {
        assert_eq!(native::layer_workspace_for_capacity(64, 64, full, heads, DecodeCapacity::M64)?,
            native::layer_workspace(64, 64, full, heads)?);
        assert_eq!(native::layer_workspace_for_capacity(64, 64, full, heads, DecodeCapacity::M128)?,
            native::layer_workspace(128, 128, full, heads)?);
        assert_eq!(native::layer_workspace_for_capacity(64, 2048, full, heads, DecodeCapacity::M128)?,
            native::layer_workspace(128, 2048, full, heads)?);
    }
    for span in [1, 64, 128, 2048] {
        let stock = native::head_planes(span)?;
        let wide = native::head_planes_for_capacity(span, DecodeCapacity::M128)?;
        assert_eq!(stock[0], span * 4096 * 2);
        assert_eq!(stock[2], span.min(64) * 128896 * 4);
        assert_eq!(wide[0], span.max(128) * 4096 * 2);
        assert_eq!(wide[2], 128 * 128896 * 4);
        assert_eq!(wide[3], stock[3], "no duplicate private scratch floor");
    }
    Ok(())
}
