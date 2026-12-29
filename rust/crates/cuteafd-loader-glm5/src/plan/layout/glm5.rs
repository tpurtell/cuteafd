//! GLM coordinator operands after GlmLoader's packing and rank ownership.
use crate::{families::glm5::GlmDsaConfig, families::glm5::GlmIndexer};
use cuteafd_loader_placement::plan::Checkpoint;
use crate::placement::families::glm5::local_physical::LocalStorage;
use cuteafd_core::DType;
use anyhow::Context;
use std::collections::BTreeMap;

use cuteafd_loader_plan::plan::layout::*;
use cuteafd_loader_plan::plan::{Component, ExpertPlacement, PlanReport, Status};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};

/// Spark worker allowances at 4096 capacity rows: the non-I/O wave residual
/// (exact rank I/O and rings are charged from the selected working set).
const SPARK: SparkCharges = SparkCharges { wave_bytes: gib(190), basis: Basis::Calibrated };

/// The same selection as the daemon's: this launch's record, then (for FP8) its precision.
fn select_launch(manifest: std::sync::Arc<serde_json::Value>, cfg: &GlmDsaConfig, report: &PlanReport)
    -> Result<cuteafd_core::coordinator_programs::launch::SelectedManifest,
        cuteafd_core::coordinator_programs::launch::LaunchProgramsError> {
    use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
    launch_manifest(&RawManifest::from_planner_manifest(manifest)?, LaunchPrograms {
        family: cfg.family_id(), record: cfg.kv_cache,
        precision: report.attention_precision.as_ref().map(|precision| precision.mode).unwrap_or_default() })
}

/// Checks that non-FP8 records have a manifest with their programs. Without one, the planner
/// falls back to estimates of the FP8 programs.
fn check_record_manifest(cfg: &GlmDsaConfig, manifest: bool) -> anyhow::Result<()> {
    anyhow::ensure!(manifest || cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8,
        "{} {} records need --workspace-manifest with their programs", cfg.family_id(), cfg.kv_cache);
    Ok(())
}

pub fn layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions) -> MemoryLayout {
    report.tp2_dflash = Some(options.tp2_dflash);
    let checkpoint = input.checkpoint();
    let decode_rows = crate::placement::families::glm5::decode_program_rows(u64::from(options.decode_rows));
    let mut fallback_note = None;
    let mut context_programs = None;
    if let Ok(cfg) = GlmDsaConfig::from_hf(&checkpoint.config).map(|cfg| cfg.with_kv_cache(options.mla_kv)) {
        let gpus = if options.head_split { options.rtx_bytes.len().clamp(1, 2) } else { 1 };
        let manifest = options.workspace_manifest.as_deref().or_else(|| {
            let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
            path.is_file().then_some(path)
        }).and_then(|path| input.manifest(path).ok());
        if gpus == 2 && !matches!(report.requested_attention,
            Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads | cuteafd_loader_placement::placement::AttentionPlacement::Layers)) {
            let selected = (|| -> anyhow::Result<_> {
                let (drafts, _) = drafter_admission(options, checkpoint)?;
                let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
                    crate::placement::families::glm5::DECODE_ROWS as usize, drafts, options.glm5_attention_plan_rows)?;
                let sms = options.physical_sms.unwrap_or_else(|| cuteafd_loader_placement::placement::ArchContext::for_device(
                    "sm_120", options.rtx_bytes[0]).sms) as usize;
                manifest.as_ref().map(|manifest| {
                    validate_unique_program_names(manifest)?;
                    let launch = select_launch(manifest.clone(), &cfg, report)?;
                    crate::placement::families::glm5::manifest_context_for_cards_rows(
                        &cfg, launch.manifest(), &[sms], plan, decode_rows)
                }).transpose().map(Option::flatten)
            })();
            match selected {
                Ok(context) => context_programs = context,
                Err(error) => return unsupported_prefill(report, error),
            }
        }
        let resolved = crate::placement::families::glm5::resolve_context_attention(&cfg,
            report.requested_attention, gpus, context_programs.is_some(), true)
            .expect("standard GLM supports whole-layer attention");
        if report.requested_attention.is_none() && resolved == Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers) {
            fallback_note = Some(format!("auto attention fallback: layers; missing context programs: {}",
                crate::placement::families::glm5::context_program_list_rows(&cfg, decode_rows)));
        }
        if resolved != report.requested_attention {
            report.requested_attention = resolved;
            report.attention_placement = resolved.unwrap_or(report.attention_placement);
        }
    }
    let spark_ranks = match report.placement { ExpertPlacement::Sparks { ranks } => ranks, ExpertPlacement::Local => 0 };
    let layers = report.requested_attention == Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    let limits = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        max_waves: if spark_ranks == 0 { 1 }
            else if layers { cuteafd_loader_placement::placement::LAYER_PIPELINE_MAX_LANES } else { 4 },
        ..cuteafd_loader_plan::plan::Family::prefill_limits(&crate::plan::families::glm::GLM5)
    };
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, options, spark_ranks, limits) {
        Ok(shape) => shape,
        Err(error) => return unsupported_prefill(report, error),
    };
    let mut shape = Shape::resolve(input, report, model, options, ShapePolicy::manifest_bounded());
    if let Err(error) = shape.validate_unique_program_names() {
        return unsupported_prefill(report, error);
    }
    report.prefill_span_rows = Some(prefill.span_rows);
    let gpus = if options.head_split { options.rtx_bytes.len().clamp(1, 2) } else { 1 };
    let split = gpus == 2 && options.head_split;
    let ranks = if split { 2 } else { 1 };
    let mut devices: Vec<DeviceLayout> = options.rtx_bytes.iter().take(gpus).enumerate()
        .map(|(index, &bytes)| DeviceLayout { kind: DeviceKind::Rtx, index: index as u32,
            capacity_bytes: bytes.saturating_sub(cuteafd_loader_placement::placement::reserve::gpu("glm5")), worker_budget_bytes: 0, items: Vec::new(), kv_tokens: 0 }).collect();
    let mut waste = Vec::new();
    let mut notes = vec![format!("resolved context {} tokens (checkpoint {})", shape.context_tokens, shape.checkpoint_context),
        format!("attention placement {}", report.attention_placement)];
    notes.extend(fallback_note);
    // Once, from the raw manifest: this launch's record and precision, then the card's plans. A
    // config error is reported below, with the rest of the plan's.
    let selected = GlmDsaConfig::from_hf(&checkpoint.config).map(|cfg| cfg.with_kv_cache(options.mla_kv))
        .map_or(Ok(None), |cfg| -> anyhow::Result<_> {
            check_record_manifest(&cfg, shape.manifest.is_some())?;
            crate::families::glm5::core::check_record_writer(&cfg, checkpoint)?;
            Ok(shape.manifest.clone().map(|manifest| select_launch(manifest, &cfg, report)).transpose()?)
        });
    let selected = selected.map(|launch| if let Some(launch) = launch {
        shape.manifest = Some(std::sync::Arc::new(match launch.for_card(options.coordinator_sms(0)) {
            Ok(card) => card.manifest().clone(),
            Err(error) => {
                report.placement_supported = false;
                notes.push(error.to_string());
                launch.manifest().clone()
            }
        }));
    });
    mapped_table_note(report, &mut notes);
    let core = selected.and_then(|()| -> anyhow::Result<_> {
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config)?;
        let core = crate::families::glm5::core::CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        if core.projections.is_empty() && core.native.is_empty() { return Ok(None); }
        let owners = layers.then(|| crate::placement::families::glm5::attention_owners(&cfg, cfg.layers)).transpose()?;
        let (_, draft_rows) = drafter_admission(options, checkpoint)?;
        Ok(Some(crate::families::glm5::core::CoreCharges::from_package_rows(&cfg, &core, cfg.layers,
            ranks, owners.as_deref(), decode_rows as usize, shape.prefill_rows as usize, prefill.waves as usize, draft_rows,
            shape.manifest.as_deref().context("GLM K6 requires PROGRAMS.json with native exports")?)?))
    });
    let lanes = prefill.waves;
    let mut working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: Vec::new(),
        spark_layers: if spark_ranks > 0 { (0..model.spec().layers.len()).collect() } else { Vec::new() },
        spark_ranks, prefill_lanes: lanes };
    let prefill = match u32::try_from(options.spark_capacity_rows) {
        Ok(rows) => rows,
        Err(error) => return unsupported_prefill(report, error.into()),
    };
    let decode = input.expert_catalog().ok()
        .and_then(|catalog| cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog).ok())
        .map_or(decode_rows as u32, |backend| backend.decode_handoff_rows(decode_rows as u32));
    let ingress = if checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 }
        else { cuteafd_core::SparkIngress::Fp8K32 };
    let links = SparkLinks::Split([decode, prefill].map(|capacity| cuteafd_core::SparkEndpoint {
        capacity, ingress, ring_depth: None, partial_reply_bytes: None }));
    let mut sparks = spark_devices(report, model, input, options, SPARK, &working, links, &mut waste, &mut notes);
    let mut pool_tokens = 0;
    let mut local_layers = 0;
    match core.and_then(|core| placement(report, input, options, &devices[..ranks], &sparks, shape.manifest.as_deref(),
        shape.prefill_rows, shape.context_tokens, core.as_ref(), context_programs)) {
        Ok((admitted, prefix_quota, encoder)) => {
            match figure_recommendation(&admitted, options, checkpoint, shape.manifest.as_deref()) {
                Ok(Some(note)) => notes.push(note),
                Ok(None) => {},
                Err(error) => notes.push(format!("GLM census identity unavailable: {error:#}; admission unchanged")),
            }
            if encoder.kind == cuteafd_loader_plan::plan::encoder::EncoderKind::Off {
                if let Some(component) = report.components.iter_mut().find(|c| c.component == Component::Vision)
                    .filter(|c| c.status != Status::Unused) {
                    report.disabled_media_bytes += component.bytes;
                    component.bytes = 0;
                    component.status = Status::Disabled;
                }
            }
            notes.push(format!("vision {:?}: {}; {} bytes admitted", encoder.kind, encoder.reason, encoder.admitted_bytes()));
            report.encoder = Some(encoder);
            if options.host_embedding {
                let cfg = GlmDsaConfig::from_hf(&checkpoint.config).expect("admitted GLM config");
                match checkpoint.require_untied_embedding(cfg.embedding()) {
                    Ok(()) => notes.push("embedding placement: host (single admitted pinned mapped copy)".into()),
                    Err(error) => notes.push(format!("host embedding ineligible: {error:#}; GPU residency retained")),
                }
            } else if let Some(cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(gpu)) = admitted.solved.decisions.embedding {
                if ranks == 2 {
                    notes.push(format!("embedding placement: gpu {gpu}"));
                }
            }
            report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
            report.host_budget_bytes = prefix_quota;
            let placement = admitted.placement;
            report.solver_placement = Some(placement.clone());
            // The solver resolved auto against this build's programs.
            report.attention_placement = placement.attention_placement;
            if let Some(note) = notes.iter_mut().find(|n| n.starts_with("attention placement ")) {
                *note = format!("attention placement {}", placement.attention_placement);
            }
            working = admitted.spark;
            if working.spark_layers.is_empty() { sparks.clear(); }
            if let Some(encoder) = &report.encoder {
                for rank in encoder.spark_ranks() {
                    ensure_tower_spark(&mut sparks, rank, options);
                    if let Some(device) = sparks.iter_mut().find(|device| device.index as usize == rank) {
                        device.items.push(Item::new(Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "", encoder.weights, Basis::Exact));
                        device.items.push(Item::new(Category::Workspace, "vision scratch", "", encoder.scratch, Basis::Exact));
                    }
                }
            }

            notes.push(format!("GLM selected working set: {} Spark layers, {} ranks, {} prefill lanes",
                working.spark_layers.len(), working.spark_ranks, working.prefill_lanes));
            for (device, items) in devices.iter_mut().zip(&placement.items) {
                device.items = items.clone();
                device.kv_tokens = placement.pool_tokens;
            }
            local_layers = placement.onboard_layers;
            pool_tokens = placement.pool_tokens;
            notes.push(format!("placement: {}", placement.summary()));
            if ranks == 2 && placement.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Heads {
                waste.push(Waste { device: "rtx1".into(), what: "KV records replicated on both GPUs (MLA latent)".into(),
                    bytes: placement.items[1].iter().filter(|i| i.group == "records").map(|i| i.bytes).sum() });
            }
            if pool_tokens < shape.context_tokens {
                notes.push(format!("full-context admission shortfall: context {} tokens, pool {pool_tokens} tokens",
                    shape.context_tokens));
            }
        }
        Err(error) => {
            // A failure can come from a different mode than the static
            // pre-solve default: auto resolves to the family default
            // (context on two peers) against the manifest, not the
            // plan-time constant. Report the placement actually attempted
            // instead of the stale pre-solve value (issue #202).
            report.attention_placement = attempted_attention(report.requested_attention, ranks);
            if let Some(note) = notes.iter_mut().find(|n| n.starts_with("attention placement ")) {
                *note = format!("attention placement {}", report.attention_placement);
            }
            let what = format!("GLM placement: {error:#}");
            report.refuse_placement(what.clone(), failure_hint(report.attention_placement));
            notes.push(what);
        }
    }
    if local_layers > 0 { notes.push(format!("{local_layers} routed backbone layers resident on RTX")); }
    report.prefill_transports = Some(u64::from(!working.spark_layers.is_empty()));
    // Reapply after admission has selected its executable suffix and lane count.
    charge_spark_devices(report, model, input, options, SPARK, &working, links,
        &mut sparks, &mut notes, |device| format!("{} I/O admission", device.name()));
    devices.extend(sparks);
    MemoryLayout { devices, pool_tokens, waste, notes }
}

/// The checkpoint's bundled tower: Mistral Large 4's Pixtral, else the generic checkpoint bytes.
fn towers(report: &PlanReport, checkpoint: &Checkpoint) -> Towers {
    if GlmDsaConfig::from_hf(&checkpoint.config).is_ok_and(|cfg| cfg.variant.ml4().is_some()) {
        mistral_large4_towers(report, checkpoint)
    } else {
        Towers::checkpoint(report)
    }
}

pub fn resident_owned(checkpoint: &Checkpoint, ranks: usize, layers: usize, owners: Option<&[u8]>)
    -> anyhow::Result<Vec<Vec<(String, String, u64)>>> {
    anyhow::ensure!((1..=2).contains(&ranks), "GLM coordinator ranks");
    let cfg = GlmDsaConfig::from_hf(&checkpoint.config)?;
    let core = crate::families::glm5::core::CoreInventory::from_checkpoint(&cfg, checkpoint)?;
    if !core.native.is_empty() {
        return crate::placement::families::glm5::weights::WeightInventory::from_checkpoint(
            checkpoint, ranks, layers, owners, true, false,
            cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0))?.resident_groups();
    }
    let trellis = !core.projections.is_empty();
    anyhow::ensure!(layers <= cfg.layers, "GLM resident layer extent exceeds checkpoint");
    anyhow::ensure!(owners.is_none_or(|owners| ranks == 2 && owners.len() == layers
        && owners.iter().all(|&owner| owner < 2)), "GLM attention owner inventory");
    let tensors: BTreeMap<_, _> = checkpoint.tensors.iter().map(|t| (t.meta.name.as_str(), &t.meta)).collect();
    let tensor = |name: &str| tensors.get(name).copied().ok_or_else(|| anyhow::anyhow!("missing GLM operand {name}"));
    let mut groups = vec![BTreeMap::<(String, String), u64>::new(); ranks];
    let mut put = |rank: usize, group: &str, format: &str, bytes: u64| {
        *groups[rank].entry((group.into(), format.into())).or_default() += bytes.max(256);
    };
    let native = true;
    use crate::families::glm5::names::Operand as Op;
    // Operand names come from the checkpoint's variant (GLM HF names, Mistral
    // consolidated names); a variant without an operand has no such tensor.
    let w = |layer: usize, op: Op| cfg.weight(layer, op);
    for layer in 0..layers {
        // Direct-query variants project the query straight from the hidden
        // state (no q-LoRA); latent-sharing layers carry no wkv_a / kv_a norm.
        let kv_a = w(layer, Op::KvA);
        let q_in = w(layer, Op::QA).unwrap_or_else(|| w(layer, Op::QB).expect("every variant has a query projection"));
        let qkv: Vec<String> = [Some(q_in.clone()), kv_a.clone()].into_iter().flatten().collect();
        let q_b = w(layer, Op::QA).and(w(layer, Op::QB));
        let mut attention = qkv.clone();
        attention.extend(q_b.iter().cloned());
        attention.extend([w(layer, Op::KvB).unwrap(), w(layer, Op::O).unwrap()]);
        let core_attention = core.get_weight(&q_in).is_some();
        let bf16 = native && attention.iter().all(|n| tensor(n).is_ok_and(|t| t.dtype == DType::Bf16))
            || core_attention && tensor(&w(layer, Op::KvB).unwrap())?.dtype == DType::Bf16;
        let qkv_rows: u64 = if core_attention { 0 } else {
            qkv.iter().map(|n| tensor(n).map(|t| t.shape[0] as u64)).sum::<anyhow::Result<_>>()?
        };
        let h = cfg.hidden as u64;
        let projection = |name: &str| -> anyhow::Result<(u64, u64)> {
            let t = tensor(name)?;
            anyhow::ensure!(t.shape.len() == 2, "GLM matrix {name}");
            Ok((t.shape[0] as u64 * t.shape[1] as u64, (t.shape[0] as u64).div_ceil(128) * (t.shape[1] as u64).div_ceil(128) * 4))
        };
        for rank in 0..ranks {
            for name in [w(layer, Op::InputNorm).unwrap(), w(layer, Op::PostAttentionNorm).unwrap()] {
                put(rank, "norm", "bf16", tensor(&name)?.byte_length);
            }
            if owners.is_none_or(|owners| owners[layer] as usize == rank) {
                let attention_ranks = if owners.is_some() { 1 } else { ranks };
                for name in [w(layer, Op::QANorm), w(layer, Op::KvANorm), w(layer, Op::QueryScaleS), w(layer, Op::QueryScaleB)]
                    .into_iter().flatten() {
                    put(rank, "norm", "bf16", tensor(&name)?.byte_length);
                }
                if core_attention {
                    for name in qkv.iter().chain(q_b.iter()).chain([w(layer, Op::O).unwrap()].iter()) {
                        let projection = core.get_weight(name).context("complete GLM native attention group")?;
                        put(rank, "attention", "exl3-k6", projection.resident_bytes(attention_ranks)?);
                    }
                } else {
                    // The q-LoRA / latent down projections stay whole; the query up
                    // (or direct query) and output split by heads.
                    let whole = if q_b.is_some() { qkv.clone() } else { kv_a.iter().cloned().collect() };
                    let whole_rows: u64 = whole.iter().map(|n| tensor(n).map(|t| t.shape[0] as u64)).sum::<anyhow::Result<_>>()?;
                    put(rank, "attention", if bf16 { "bf16" } else { "fp8" }, whole_rows * h * if bf16 { 2 } else { 1 });
                    if !bf16 {
                        let grid = whole.iter().map(|n| projection(n).map(|(_, s)| s)).sum::<anyhow::Result<u64>>()?;
                        put(rank, "attention", "fp8-scale", grid);
                        put(rank, "attention", "fp8-scale", whole_rows * h.div_ceil(128) * 4);
                    }
                    let split = [q_b.clone().unwrap_or(q_in.clone()), w(layer, Op::O).unwrap()];
                    for name in split {
                        let (values, scales) = projection(&name)?;
                        put(rank, "attention", if bf16 { "bf16" } else { "fp8" }, values / attention_ranks as u64 * if bf16 { 2 } else { 1 });
                        if !bf16 { put(rank, "attention", "fp8-scale", scales / attention_ranks as u64); }
                    }
                    let _ = qkv_rows;
                }
                for width in [cfg.nope_dim(layer), cfg.v_head_dim] {
                    let values = cfg.heads as u64 / attention_ranks as u64 * cfg.kv_lora_rank as u64 * width as u64;
                    put(rank, "attention", if bf16 { "bf16" } else { "fp8" }, values * if bf16 { 2 } else { 1 });
                    if !bf16 { put(rank, "attention", "fp8-scale", values / 64 * 4); }
                }
                if cfg.indexers[layer] == GlmIndexer::Full {
                    let name = w(layer, Op::IndexQ).unwrap();
                    // A direct-query variant may carry wq_b in the K6 core (whole, per attention rank).
                    if let Some(core_q) = cfg.stem(layer, Op::IndexQ).and_then(|stem| core.get_weight(&stem)) {
                        put(rank, "indexer", "exl3-k6", core_q.resident_bytes(1)?);
                    } else {
                    let index_bf16 = (native || trellis) && tensor(&name)?.dtype == DType::Bf16;
                    let (values, scales) = projection(&name)?;
                    put(rank, "indexer", if index_bf16 { "bf16" } else { "fp8" }, values * if index_bf16 { 2 } else { 1 });
                    if !index_bf16 { put(rank, "indexer", "fp8-scale", scales); }
                    }
                    let ik = [Op::IndexK, Op::IndexWeights].into_iter().map(|op| tensor(&w(layer, op).unwrap())
                        .map(|t| t.shape.iter().product::<usize>() as u64 * 2)).sum::<anyhow::Result<u64>>()?;
                    put(rank, "indexer", "bf16", ik);
                    let k_norm = cfg.stem(layer, Op::IndexKNorm).unwrap();
                    let mut vectors = vec![format!("{k_norm}.weight"), format!("{k_norm}.bias")];
                    if let Some(q_norm) = cfg.stem(layer, Op::IndexQNorm) {
                        vectors.extend([format!("{q_norm}.weight"), format!("{q_norm}.bias")]);
                    }
                    vectors.extend([w(layer, Op::IndexQueryScaleS), w(layer, Op::IndexQueryScaleB)].into_iter().flatten());
                    for name in vectors {
                        put(rank, "indexer", "bf16", tensor(&name)?.byte_length);
                    }
                }
            }
            let dense = layer < cfg.first_moe_layer;
            let names = [w(layer, Op::Gate).unwrap(), w(layer, Op::Up).unwrap(), w(layer, Op::Down).unwrap()];
            let shared_bf16 = !dense && native && names.iter().all(|n| tensor(n).is_ok_and(|t| t.dtype == DType::Bf16));
            let group = if dense { "dense" } else { "shared_expert" };
            if core.get_weight(&names[0]).is_some() {
                for name in &names {
                    put(rank, group, "exl3-k6", core.get_weight(name)
                        .context("complete GLM native FFN group")?.resident_bytes(ranks)?);
                }
            } else {
                let gu = names[..2].iter().map(|n| projection(n)).collect::<anyhow::Result<Vec<_>>>()?;
                let down = projection(&names[2])?;
                for (values, scales) in [(gu[0].0 + gu[1].0, gu[0].1 + gu[1].1), down] {
                    put(rank, group, if shared_bf16 { "bf16" } else { "fp8" }, values / ranks as u64 * if shared_bf16 { 2 } else { 1 });
                    if !shared_bf16 { put(rank, group, "fp8-scale", scales / ranks as u64); }
                }
            }
            if dense && names.iter().all(|n| tensor(n).is_ok_and(|t| t.dtype == DType::F8E4M3)
                && tensors.contains_key(format!("{n}_scale").as_str())) {
                put(rank, group, "fp8-tensor-scale", 48);
                put(rank, group, "fp8-tensor-scale", 48);
            }
            if !dense && rank == 0 {
                for name in [w(layer, Op::Router), w(layer, Op::RouterBias)].into_iter().flatten() {
                    put(rank, "router", "bf16", tensor(&name)?.byte_length);
                }
            }
        }
    }
    let head = format!("{}.weight", cfg.head());
    for (name, group) in [(cfg.embedding(), "embedding"), (cfg.final_norm(), "norm"), (head.as_str(), "lm_head")] {
        if let Some(projection) = core.get_weight(name) {
            put(0, group, "exl3-k6", projection.resident_bytes(1)?);
            continue;
        }
        let t = tensor(name)?;
        let bytes = if t.dtype == DType::F8E4M3 && t.shape.len() == 2 { t.shape.iter().product::<usize>() as u64 * 2 } else { t.byte_length };
        put(0, group, "bf16", bytes);
    }
    // LeRoPE alpha stays on the host; only its generated RoPE table owns device storage.
    Ok(groups.into_iter().map(|g| g.into_iter().map(|((group, format), bytes)| (group, format, bytes)).collect()).collect())
}

/// GLM's shared admission over header-derived coordinator storage.
/// The attention placement GLM 5.3's solve attempts: the requested mode, or
/// the family default for auto (context on a two-GPU peer pair, heads
/// otherwise).
pub fn attempted_attention(requested: Option<cuteafd_loader_placement::placement::AttentionPlacement>, gpus: usize)
    -> cuteafd_loader_placement::placement::AttentionPlacement {
    requested.unwrap_or(if gpus == 2 { cuteafd_loader_placement::placement::AttentionPlacement::Context }
        else { cuteafd_loader_placement::placement::AttentionPlacement::Heads })
}

/// Why GLM 5.3's solve failed and what to change, naming the attempted mode,
/// so a failure never points at a placement that was not tried (issue #202).
fn failure_hint(mode: cuteafd_loader_placement::placement::AttentionPlacement) -> String {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let rebuild = "supply a PROGRAMS.json carrying the glm_* context-split kernels \
        (rebuild the GLM 5.3 coordinator programs) so placement context can run";
    match mode {
        AttentionPlacement::Heads => format!("GLM 5.3 cannot admit this request with attention \
            placement heads: heads replicates the MLA latent and DSA index on both GPUs, so a pool \
            past the device budget does not fit. Use an admissible --pool-tokens, drop local RTX \
            experts, or {rebuild}."),
        AttentionPlacement::Context => format!("GLM 5.3 cannot admit this request with attention \
            placement context: {rebuild}, or request `heads` explicitly."),
        AttentionPlacement::Layers => "GLM 5.3 layers attention needs two coordinator GPUs and whole-attention programs; use an admissible pool or context.".into(),
    }
}

/// GLM 5.3's DFlash2 drafter snapshot: the explicit one, else the installed default.
/// Admission reads its physical checkpoint headers, so a failed lookup is an error
/// that says why (a timeout is not a missing checkpoint, #35).
fn glm5_drafter_snapshot(options: &LayoutOptions) -> anyhow::Result<std::path::PathBuf> {
    match &options.glm5_drafter_snapshot {
        Some(snapshot) => Ok(snapshot.clone()),
        None => cuteafd_loader_io::installed_drafter_snapshot("incoai/GLM-5.3-DFlash2",
            "GLM 5.3 admission reads its physical checkpoint headers: supply its snapshot or disable speculation"),
    }
}

fn drafter_admission(options: &LayoutOptions, checkpoint: &Checkpoint)
    -> anyhow::Result<(Option<usize>, Option<usize>)> {
    if options.glm5_drafter_disabled { return Ok((None, None)); }
    let sequences = usize::try_from(options.glm_draft_sequences())?;
    if checkpoint.model_type() == Some("mistral_large4") {
        let slots = cuteafd_loader_plan::draft_representation::serving_draft_context_slots(
            sequences, usize::try_from(options.resolved_concurrency("mistral_large4"))?,
            options.draft_context_slots.map(usize::try_from).transpose()?);
        let context = if options.context_tokens == 0 { 1 << 20 } else { usize::try_from(options.context_tokens)? };
        let layout = crate::placement::families::glm5::ml4_draft_layout(
            &checkpoint.snapshot, slots, sequences, context, 1, options.ml4_draft_kv)?;
        return Ok((Some(layout.capacity().block_rows / sequences), Some(layout.capacity().block_rows)));
    }
    let snapshot = glm5_drafter_snapshot(options)?;
    let config = cuteafd_loader_placement::plan::checkpoint::read_json(&snapshot.join("config.json"))?;
    let (_, block) = cuteafd_loader_plan::draft_representation::draft_geometry(&config)?;
    let block = usize::try_from(block)?;
    Ok((Some(block.checked_sub(1).context("GLM draft block must include an anchor")?),
        Some(sequences.checked_mul(block).context("GLM draft head row extent")?)))
}

fn figure_recommendation(admitted: &crate::placement::families::glm5::admission::AdmittedGlm,
    options: &LayoutOptions, checkpoint: &Checkpoint, manifest: Option<&serde_json::Value>) -> anyhow::Result<Option<String>> {
    use sha2::{Digest, Sha256};
    let hash = match options.workspace_manifest.as_deref() {
        Some(path) => format!("{:x}", Sha256::digest(std::fs::read(path)?)),
        None => manifest.map(|value| serde_json::to_vec(value).map(|bytes| format!("{:x}", Sha256::digest(bytes))))
            .transpose()?.unwrap_or_else(|| "unavailable".into()),
    };
    let ml4_draft = (checkpoint.model_type() == Some("mistral_large4") && !options.glm5_drafter_disabled)
        .then_some(options.ml4_draft_kv);
    let layout = format!("snapshot/{}; context/{}; concurrency/{:?}; draft/{:?}; replies/{:?}{}",
        checkpoint.snapshot.display(), options.context_tokens, options.concurrency,
        options.glm5_drafter_snapshot, options.spark_reply_formats,
        crate::placement::families::glm5::figure_records(options.mla_kv, ml4_draft));
    Ok(admitted.census_recommendation(cuteafd_loader_placement::placement::inventory::FigureIdentity {
        declared_graphs: "", programs_sha256: &hash, native_sha256: "unavailable in header-only plan",
        toolchain: "unavailable in header-only plan", gpu_class: "requested physical card capacities",
        driver: "unavailable in header-only plan", layout: &layout,
    })?)
}

fn production_serving(options: &LayoutOptions, checkpoint: &Checkpoint, cfg: &GlmDsaConfig,
    context: u64, attention: cuteafd_loader_placement::placement::AttentionPlacement, gpus: usize, maximum_pages: u64,
    decode_rows: u64, storage: LocalStorage, manifest: Option<&serde_json::Value>)
    -> anyhow::Result<(crate::placement::families::glm5::admission::DraftFacts,
        Vec<cuteafd_loader_placement::placement::planner::Component>, u64)> {
    use cuteafd_loader_placement::placement::planner::*;
    use crate::{placement::families::glm5 as glm, placement::families::glm5::admission::DraftFacts};
    use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation, draft_representation::serving_draft_context_slots};
    use cuteafd_loader_placement::{placement::planner::serving::HostPrefixOwners, placement::planner::serving::SelectorOwners, placement::planner::serving::ServingOwners};
    let sms = options.physical_sms.unwrap_or_else(|| cuteafd_loader_placement::placement::ArchContext::for_device(
        "sm_120", options.rtx_bytes[0]).sms) as usize;
    let concurrency = options.resolved_concurrency(cfg.family_id()) as usize;
    let sequences = options.glm_draft_sequences() as usize;
    let slots = serving_draft_context_slots(sequences, concurrency, options.draft_context_slots.map(|n| n as usize));
    let host_enabled = crate::families::glm5::host_prefix_enabled(gpus, attention,
        options.host_cache_bytes != Some(0), options.mimo_prefix_entries);
    // The coordinator records both target and drafter in the target snapshot's push group.
    let mut draft_mark_bytes = 0;
    if options.tp2_dflash {
        anyhow::ensure!(!options.glm5_drafter_disabled, "TP2 DFlash requires an active DFlash2 drafter");
        anyhow::ensure!(gpus == 2 && options.drafter_bytes == 0,
            "TP2 DFlash requires two coordinator GPUs and checkpoint-derived physical owners");
    }
    let draft = if options.glm5_drafter_disabled {
        DraftFacts::default()
    } else if checkpoint.model_type() == Some("mistral_large4") {
        let (facts, mark_layout) = if options.tp2_dflash {
            let layouts = glm::ml4_tp2_draft_layouts(&checkpoint.snapshot, slots, sequences, context as usize, sms,
                options.ml4_draft_kv)?;
            let facts = DraftFacts::ml4_tp2(&layouts, (storage == LocalStorage::Push).then_some(checkpoint))?;
            (facts, layouts[0].clone())
        } else {
            let layout = glm::ml4_draft_layout(&checkpoint.snapshot, slots, sequences, context as usize, sms,
                options.ml4_draft_kv)?;
            let facts = DraftFacts::ml4(&layout, (storage == LocalStorage::Push).then_some(checkpoint))?;
            (facts, layout)
        };
        draft_mark_bytes = mark_layout.prefix_mark_bytes()? as u64;
        facts
    } else {
        let snapshot = glm5_drafter_snapshot(options)?;
        let draft = cuteafd_loader_plan::draft_physical::GlmDflashConfig::read(&snapshot)?;
        let representation = if options.glm5_draft_bf16 { GlmDraftRepresentation::Bf16Only }
            else { GlmDraftRepresentation::Fp8Only };
        let capacity = GlmDraftCapacity::new(slots, sequences, draft.block)?;
        if let Some(manifest) = manifest {
            let local = draft.for_tp(if options.tp2_dflash { 2 } else { 1 })?;
            cuteafd_loader_plan::draft_physical::validate_projection_programs(manifest,
                &local.bf16_projection_shapes(representation), capacity, usize::try_from(decode_rows)?)?;
        }
        if options.tp2_dflash {
            DraftFacts::gqa_tp2(&snapshot, representation, capacity, sms, 0, options.draft_kv_cache, storage)?
        } else {
            DraftFacts::gqa(&snapshot, representation, capacity, sms, 0, options.draft_kv_cache, storage)?
        }
    };
    // One mark: a window-ring drafter's windows and, on BMS pages, the open page's staging (#419).
    let bms = glm::bms_mark_segment(cfg, cfg.layers);
    let mark_bytes = draft_mark_bytes + bms.map_or(0, |segment| segment.bytes() as u64);
    let host = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
    let cache = if let Some(ml4) = cfg.variant.ml4() {
        crate::serving_capacity::mistral_large4_cache_geometry(ml4, cfg.kv_cache, 1)?
    } else { crate::serving_capacity::glm_cache_geometry(cfg, cfg.layers, 1)? };
    let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: cache.logical_unit_rows,
        page_bytes: cache.ranks[0].persistent_unit_bytes, mark_bytes, draft_bytes: 0, draft_page_bytes: 0 };
    let quota = if !host_enabled { 0 }
        else { geometry.resolve(options.host_cache_bytes, context, concurrency as u64, host.0, geometry.chunk_bytes())
            .context("invalid GLM host prefix geometry or quota")? };
    let mark_slots = if options.mimo_prefix_entries == 0 || mark_bytes == 0 { 0 } else {
        options.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
            concurrency as u64, options.mimo_prefix_entries, mark_bytes, options.mimo_prefix_mark_bytes, quota > 0))
    };
    let serving = ServingOwners { selector: SelectorOwners { location: Location::coordinator(0),
        capacity: decode_rows as usize, vocab: cfg.vocab_size, device_sampling: true },
        prefix: HostPrefixOwners { quota_bytes: quota, chunk_bytes: geometry.chunk_bytes().min(quota) } };
    let mut owners = serving.components(maximum_pages)?;
    if let Some(owner) = glm::bms_mark_owner(bms, usize::try_from(mark_slots)?, Lifetime::TARGET)? {
        let bytes = owner.bytes;
        owners.push(Component::allocation(owner, ByteCurve::fixed(bytes, maximum_pages), false, maximum_pages));
    }
    // Window marks snapshot the drafter's rings and live beside them.
    let draft = draft.with_window_marks(mark_slots.checked_mul(draft_mark_bytes).context("GLM draft mark extent overflow")?);
    Ok((draft, owners, quota))
}

fn placement(report: &PlanReport, input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions,
    devices: &[DeviceLayout], sparks: &[DeviceLayout], manifest: Option<&serde_json::Value>, rows: u64, context: u64,
    core: Option<&crate::families::glm5::core::CoreCharges>,
    context_programs: Option<crate::placement::families::glm5::GlmContext>)
    -> anyhow::Result<(crate::placement::families::glm5::admission::AdmittedGlm, u64, cuteafd_loader_plan::plan::encoder::EncoderPlacement)> {
    use cuteafd_loader_placement::placement::planner::*;
    use crate::placement::families::glm5 as glm;
    use glm::{admission::*, local_physical::*};
    let checkpoint = input.checkpoint();
    let decode_rows = glm::decode_program_rows(u64::from(options.decode_rows));
    // The launch's latent records (`MLA_KV_CACHE`) size the pool; the checkpoint config reads FP8.
    let cfg = crate::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config)?.with_kv_cache(options.mla_kv);
    let spark_ranks = match report.placement { ExpertPlacement::Sparks { ranks } => ranks, ExpertPlacement::Local => 0 };
    let lanes = options.prefill_waves;
    anyhow::ensure!(report.requested_attention != Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers)
        || lanes <= cuteafd_loader_placement::placement::LAYER_PIPELINE_MAX_LANES,
        "layer-owned prefill lacks capacity for {lanes} waves");
    let (active_drafts, _) = drafter_admission(options, checkpoint)?;
    let attention_plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
        glm::DECODE_ROWS as usize, active_drafts, options.glm5_attention_plan_rows)?;
    let selected_manifest = manifest.map(|m| -> anyhow::Result<_> {
        let mut selected = m.clone();
        let family = cuteafd_core::coordinator_programs::CoordinatorPrograms { family: cfg.program_family(),
            split_family: if devices.len() == 2 { cfg.split_program_family() } else { None } };
        cuteafd_core::coordinator_programs::select_core_view_plans(&mut selected, attention_plan,
            |name| family.contains(name))?;
        Ok(selected)
    }).transpose()?;
    let scratch = selected_manifest.as_ref().map(|m| -> anyhow::Result<_> {
        let mut scratch = glm::manifest_scratch_rows(&cfg, devices.len() == 2, decode_rows, m)?;
        if report.requested_attention == Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers) {
            let whole = glm::manifest_scratch_rows(&cfg, false, decode_rows, m)?;
            for i in 0..2 { scratch[i].programs = scratch[i].programs.max(whole[i].programs); }
        }
        Ok(scratch)
    }).transpose()?;
    let gpus = devices.len();
    let attention = glm::resolve_context_attention(&cfg, report.requested_attention, gpus,
        context_programs.is_some(), true)?.unwrap_or(if gpus == 2 {
            cuteafd_loader_placement::placement::AttentionPlacement::Context
        } else { cuteafd_loader_placement::placement::AttentionPlacement::Heads });
    if attention == cuteafd_loader_placement::placement::AttentionPlacement::Context && context_programs.is_none() {
        return Err(cuteafd_loader_placement::placement::PlacementError::MissingContextPrograms {
            family: cfg.family_id(), programs: glm::context_program_list_rows(&cfg, decode_rows),
        }.into());
    }
    let page_tokens = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Context { 128 } else { 64 };
    let card_bytes = &options.rtx_bytes[..gpus];
    let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)),
        options.pool_tokens, page_tokens);
    let cache = match cfg.variant.ml4() {
        Some(ml4) => crate::serving_capacity::mistral_large4_cache_geometry(ml4, cfg.kv_cache, gpus)?,
        None => crate::serving_capacity::glm_cache_geometry(&cfg, cfg.layers, gpus)?,
    };
    // Whole-layer attention splits the replicated record slope between the
    // cards; heads and context keep the whole latent pool on each.
    pool_facts.memory = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers {
        vec![cuteafd_loader_placement::placement::PoolMemory { available_bytes: card_bytes.iter().sum(),
            bytes_per_unit: cache.ranks[0].persistent_unit_bytes }]
    } else {
        cache.ranks.iter().zip(card_bytes).map(|(rank, &available_bytes)|
            cuteafd_loader_placement::placement::PoolMemory { available_bytes, bytes_per_unit: rank.persistent_unit_bytes }).collect()
    };
    pool_facts.target = options.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts)?;
    let maximum_pages = pool.maximum_tokens().div_ceil(page_tokens);
    let prefill = PrefillShape { rows, waves: lanes };
    let operation = Operation::Serving;
    let onboard = options.resolve_onboard(cfg.layers.saturating_sub(cfg.first_moe_layer)).unwrap_or_else(glm::default_onboard);
    let exchange_f32 = glm::local_exchange_f32()?;
    let manifest_path = options.workspace_manifest.as_deref().unwrap_or_else(||
        std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let catalog = input.expert_catalog()?;
    let local = glm::select_local_inventory(&cfg, &catalog, manifest_path, cfg.layers, devices.len(),
        rows, lanes, exchange_f32, onboard, false)?;
    let owners = (attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers)
        .then(|| glm::attention_owners(&cfg, cfg.layers)).transpose()?;
    let embeddings = if options.host_embedding && checkpoint.require_untied_embedding(cfg.embedding()).is_ok() {
        vec![EmbeddingHome::HostPinned]
    } else if gpus == 2 {
        vec![EmbeddingHome::Device(0), EmbeddingHome::Device(1)]
    } else {
        vec![EmbeddingHome::Device(0)]
    };
    let physical = LocalPhysicalInput { layers: (cfg.first_moe_layer..cfg.layers).collect(),
        max_rows: rows.max(decode_rows) as usize, lanes: lanes as usize,
        storage: LocalStorage::for_snapshot(&checkpoint.snapshot)?,
        route_checks: true, peer_diagnostics: false };
    let target = TargetFacts::checkpoint(checkpoint, cfg.layers, gpus, owners.as_deref(), true, &embeddings, core, physical.storage)?;
    let source = local.as_ref().map(|local| LocalPhysicalSource::read(&cfg, &catalog, local, &physical)).transpose()?;
    let (draft, additional, prefix_quota) = production_serving(options, checkpoint, &cfg,
        context, attention, gpus, maximum_pages, decode_rows, physical.storage, manifest)?;
    use cuteafd_loader_plan::{plan::encoder::EncoderRequest, plan::encoder::EncoderHardware, plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget, plan::encoder::EncoderKind};
    let towers = towers(report, checkpoint);
    let (weights, encoder_scratch) = match towers.vision {
        Ok(bytes) => bytes,
        Err(_) if report.vision == cuteafd_loader_plan::plan::MediaMode::Off => (0, 0),
        Err(error) => anyhow::bail!("bundled vision tower unavailable: {error}"),
    };
    anyhow::ensure!(weights > 0 || matches!(report.vision, cuteafd_loader_plan::plan::MediaMode::Auto | cuteafd_loader_plan::plan::MediaMode::Off),
        "explicit vision request requires a bundled checkpoint tower");
    let hardware = EncoderHardware { v41: false,
        gpus: devices.iter().map(|device| EncoderGpuBudget { free_bytes: device.capacity_bytes,
            kv_target_bytes: 0 }).collect(),
        sparks: sparks.iter().map(|device| EncoderSparkBudget { rank: device.index as usize,
            host: format!("spark{}", device.index), idle: false,
            expert_bytes: device.items.iter().filter(|item| item.category == Category::Experts).map(|item| item.bytes).sum(),
            free_bytes: spark_encoder_headroom(device, options.spark_allocation_budget_bytes) }).collect() };
    let mut encoders = cuteafd_loader_plan::plan::encoder::candidates(&EncoderRequest { mode: report.vision,
        weights, scratch: encoder_scratch, copies: options.vision_replicas }, &hardware);
    if report.vision == cuteafd_loader_plan::plan::MediaMode::Auto && weights > 0 {
        // Keep the RTX alternative even when the tower alone exceeds capacity:
        // the shared contract supplies the phase-specific refusal diagnostic.
        if !encoders.iter().any(|encoder| matches!(encoder.kind, EncoderKind::Rtx { .. })) {
            encoders.extend(cuteafd_loader_plan::plan::encoder::candidates(&EncoderRequest {
                mode: cuteafd_loader_plan::plan::MediaMode::Rtx(None), weights, scratch: encoder_scratch,
                copies: options.vision_replicas }, &hardware));
        }
        encoders.push(cuteafd_loader_plan::plan::encoder::encoder_placement(cuteafd_loader_plan::plan::MediaMode::Off, &hardware, 0, 0, 1));
    }
    anyhow::ensure!(!encoders.is_empty(), "requested bundled encoder has no executable device");
    let spark_decode_rows = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&catalog)
        .map_or(decode_rows, |backend| u64::from(backend.decode_handoff_rows(decode_rows as u32)));
    let (decode_link, prefill_link) = production_links_rows(&cfg, spark_ranks, prefill, spark_decode_rows,
        if checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 } else { cuteafd_core::SparkIngress::Fp8K32 },
        spark_rings_for_ranks(spark_ranks)?,
        options.spark_reply_formats)?;
    let host = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
    let budgets = production_budgets(&options.rtx_bytes[..gpus].iter().map(|&n| (n, n)).collect::<Vec<_>>(),
        cuteafd_loader_placement::placement::reserve::gpu("glm5"), host, cuteafd_loader_placement::placement::reserve::host(host.0, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR), &options.spark_capacities(spark_ranks))?;
    let request = production_request(cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)), options.pool_tokens, onboard, prefill, operation,
        cuteafd_loader_placement::placement::ResidentWeights(options.weight_budget_bytes), options.spark_reply_formats);
    let mut prepared = ProductionInput { storage: physical.storage, decode_graphs: options.decode_graphs,
        decode_graph_buckets: options.decode_graph_buckets,
        expert_usage: options.expert_usage, cfg: &cfg, layers: cfg.layers, context, pool,
        attention, gpus, decode_rows, prefill,
        blas_head: if core.is_some_and(|core| core.ranks[0].target_head.is_some() || core.ranks[0].fp8_head_scratch.is_some()) { serving::BlasHead::Native }
            else { options.bf16_target_head }, blas: vec![], target, draft, scratch: scratch.unwrap_or_default(), context_scratch: context_programs,
        exchange_element_bytes: if exchange_f32 { 4 } else { 2 }, peer_diagnostics: false,
        prefix_host: prefix_quota > 0,
        local: source.as_ref().map(|source| (source, physical)), spark_ranks, decode_link, prefill_link,
        skip_routed_experts: false, operation, sync_upload_bytes: 0, owners: additional, budgets,
    }.prepare()?;
    prepared.recipe.encoders = encoders.clone();
    prepared.recipe.media_cache_bytes = options.media_cache_bytes.unwrap_or((8u64 << 30).min(host.0 / 20));
    let admitted = prepared.admit(request)?;
    let mut encoder = encoders[admitted.solved.decisions.encoder.context("missing admitted encoder")?].clone();
    if report.vision == cuteafd_loader_plan::plan::MediaMode::Auto && weights > 0 && encoder.kind == EncoderKind::Off {
        encoder.reason = format!("Auto disabled image input to preserve the KV pool floor: {}; free memory or choose a smaller layout",
            admitted.solved.encoder_diagnostics.iter().map(|(reason, _)| reason.as_str()).collect::<Vec<_>>().join("; "));
        encoder.shortfall = admitted.solved.encoder_diagnostics.iter().map(|(_, bytes)| *bytes).filter(|bytes| *bytes > 0).min().unwrap_or(0);
        tracing::warn!(reason = %encoder.reason, shortfall_bytes = encoder.shortfall, "bundled vision disabled by shared admission");
    }
    Ok((admitted, prefix_quota, encoder))
}

/// The planner's packed owners, excluding a host-mapped embedding when selected.
pub fn device_bytes(checkpoint: &Checkpoint, ranks: usize, layers: usize, host_embedding: bool, owners: Option<&[u8]>)
    -> anyhow::Result<Vec<u64>> {
    resident_owned(checkpoint, ranks, layers, owners)?.into_iter().map(|groups| groups.into_iter()
        .filter(|(group, _, _)| !host_embedding || group != "embedding")
        .try_fold(0u64, |sum, (_, _, bytes)| sum.checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("GLM retained weight bytes overflow")))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{plan::testing::fp8, plan::testing::glm5_config, plan::testing::glm5_tensors, plan::testing::write_snapshot};

    fn native_manifest() -> serde_json::Value { crate::plan::testing::glm5_native_programs() }

    fn native_fixture_options(gpus: usize) -> LayoutOptions {
        LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], context_tokens: 65536,
            pool_tokens: Some(131072), prefill_rows: 1024, prefill_waves: 3,
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            glm5_drafter_disabled: true, host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
            host_cache_bytes: Some(0), ..Default::default() }
    }

    #[test]
    fn glm_drafter_package_geometry() -> anyhow::Result<()> {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        let root = tempfile::tempdir()?;
        write_snapshot(root.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(root.path(), crate::FAMILIES)?;
        let cfg = GlmDsaConfig::from_hf(&input.checkpoint().config)?;
        let draft = tempfile::tempdir()?;
        std::fs::write(draft.path().join("config.json"),
            include_str!("../../../../cuteafd-loader-glm54/tests/425aa615-glm53-dflash2-config.json"))?;
        let manifest = native_manifest();
        for (gpus, reason) in [(1, "TP2 DFlash requires two coordinator GPUs"), (2, "drafter requires draft_bf16_")] {
            let options = LayoutOptions { glm5_drafter_disabled: false, glm5_draft_bf16: true, tp2_dflash: true,
                glm5_drafter_snapshot: Some(draft.path().into()), ..native_fixture_options(gpus) };
            let error = production_serving(&options, input.checkpoint(), &cfg, 65536, AttentionPlacement::Heads,
                gpus, 32768, 64, LocalStorage::Mount, Some(&manifest)).err().expect("invalid drafter must be refused");
            assert!(error.to_string().contains(reason), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn legacy_program_names_are_checked_before_context_or_precision_selection() {
        use cuteafd_loader_plan::{plan::PlanInput, plan::PlanOptions, plan::ExpertPlacement};
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_core::attention::AttentionPrecision;
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let manifest = native_manifest();
        let options = LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], physical_sms: Some(188),
            context_tokens: 65536, pool_tokens: Some(131072), onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            glm5_drafter_disabled: true, host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
            host_cache_bytes: Some(0), ..Default::default() };
        // An unused BF16 export would disappear entirely on the FP8 selection.
        let duplicate = "glm_sparse_mla_partial_h0_s2_m64_bf16";
        let mut valid = manifest.clone();
        let export = serde_json::json!({"name": duplicate, "scratch_bytes_at_capacity": {"scratch": 256}});
        valid["programs"].as_array_mut().unwrap().push(export.clone());
        let mut invalid = valid.clone();
        invalid["programs"].as_array_mut().unwrap().push(export);
        for (label, manifest) in [("valid", valid), ("duplicate", invalid)] {
            let path = dir.path().join(format!("{label}.json"));
            std::fs::write(&path, manifest.to_string()).unwrap();
            for attention in [None, Some(AttentionPlacement::Heads), Some(AttentionPlacement::Layers)] {
                let report = input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
                    attention_precision: AttentionPrecision::Fp8, attention_placement: attention,
                    layout: Some(LayoutOptions { workspace_manifest: Some(path.clone()), ..options.clone() }),
                    ..Default::default() }).unwrap();
                assert_eq!(report.placement_supported, label == "valid", "{label} {attention:?}: {:?}", report.hints);
                if label == "duplicate" {
                    assert!(report.hints.iter().any(|hint| hint.what.contains(&format!("manifest lists repeated program {duplicate}"))),
                        "{:?}", report.hints);
                    assert!(report.solver_placement.is_none());
                }
            }
        }
    }

    #[test]
    fn auto_recipe_mismatch_charges_the_same_owned_operands_as_explicit_layers() {
        use cuteafd_loader_plan::{plan::PlanInput, plan::PlanOptions, plan::ExpertPlacement};
        use cuteafd_loader_placement::placement::AttentionPlacement;
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let mut manifest = native_manifest();
        let programs = manifest["programs"].as_array_mut().unwrap();
        let partials: Vec<_> = programs.iter().filter(|p| p["name"].as_str().unwrap()
            .starts_with("glm_sparse_mla_partial_")).cloned().collect();
        programs.retain(|p| !p["name"].as_str().unwrap().starts_with("glm_sparse_mla_partial_"));
        assert!(!partials.is_empty());
        for partial in partials {
            for splits in [111, 222] {
                let mut partial = partial.clone();
                let begin = if partial["name"].as_str().unwrap().contains("_h0_") { 0 } else { 32 };
                partial["name"] = serde_json::json!(format!("glm_sparse_mla_partial_h{begin}_s{splits}_m64"));
                partial["params"] = serde_json::json!({"device_sm_counts": [170], "row_caps": {"170": [64]}});
                programs.push(partial);
            }
        }
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, manifest.to_string()).unwrap();
        let options = LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], physical_sms: Some(188),
            workspace_manifest: Some(path), context_tokens: 65536, pool_tokens: Some(131072),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), glm5_drafter_disabled: true,
            host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0), ..Default::default() };
        let plan = |attention| input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
            attention_placement: attention, layout: Some(options.clone()), ..Default::default() }).unwrap();
        let auto = plan(None);
        let explicit = plan(Some(AttentionPlacement::Layers));
        assert!(auto.placement_supported, "{:?}", auto.hints);
        assert_eq!(auto.attention_placement, AttentionPlacement::Layers);
        assert_eq!(auto.solver_placement, explicit.solver_placement);
        let auto_memory = auto.memory_layout.unwrap();
        let explicit_memory = explicit.memory_layout.unwrap();
        assert_eq!(auto_memory.devices, explicit_memory.devices);
        assert!(auto_memory.notes.iter().any(|note| note.starts_with("auto attention fallback: layers")));
    }

    /// The published exports every real layer uses, for each record and card. The record's tags
    /// and sizes are written by hand: an ML4 layer without a RoPE key uses the `i8` programs of
    /// an `i8:i8` launch and the `i4` ones of an `i4:i8` launch. The workspace charges cover the
    /// selected exports' own scratch, whole and split, decode, prefill and split context.
    #[test]
    fn every_layer_plans_its_own_records_published_programs_and_scratch() {
        use crate::placement::families::glm5 as glm;
        use cuteafd_core::coordinator_programs::{attention_partial_program_of, AttentionReductionPlan, CoordinatorPrograms};
        use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
        let path = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
        let raw = RawManifest::from_manifest_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let plan = AttentionReductionPlan::new(glm::DECODE_ROWS as usize, Some(7), None).unwrap();
        for config in [crate::plan::testing::glm5_full_config(), crate::plan::testing::mistral_large4_config()] {
            for (record, rope, nope) in [(Fp8, ("", 656), ("", 528)), (Bf16, ("_kvbf16", 1152), ("_kvbf16", 1024)),
                (I8, ("_kvi8", 672), ("_kvi8", 544)), (I8RopeI8, ("_kvi8_i8", 608), ("_kvi8", 544)),
                (I4, ("_kvi4", 416), ("_kvi4", 288)), (I4RopeI8, ("_kvi4_i8", 352), ("_kvi4", 288))] {
                let cfg = GlmDsaConfig::from_hf(&config).unwrap().with_kv_cache(record);
                let launch = launch_manifest(&raw, LaunchPrograms { family: cfg.family_id(), record,
                    precision: cuteafd_core::attention::AttentionPrecision::Fp8 }).unwrap();
                for sms in [170u32, 188] {
                    let own = CoordinatorPrograms { family: cfg.program_family(), split_family: cfg.split_program_family() };
                    let card = launch.for_card(sms).unwrap().with_attention_plan(plan, |name| own.contains(name)).unwrap();
                    let entry = |name: &str| card.manifest()["programs"].as_array().unwrap().iter()
                        .find(|program| program["name"] == name).unwrap_or_else(|| panic!("{record}: no {name}"));
                    let scratch = |name: &str| entry(name)["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0);
                    let family = cfg.program_family();
                    let split = cfg.split_program_family().unwrap();
                    let mut partial_scratch = 0;
                    let mut kinds = std::collections::BTreeSet::new();
                    for layer in 0..cfg.layers {
                        let (tag, bytes) = if cfg.rope(layer) { rope } else { nope };
                        assert_eq!(cfg.record_bytes(layer), bytes);
                        assert_eq!(cfg.rope(cfg.kv_source(layer)), cfg.rope(layer));
                        let kind = cfg.attention_kind(layer);
                        if !kinds.insert(kind) { continue; }
                        let nope_tag = if cfg.rope(layer) { "" } else { "_nope" };
                        let mut names: Vec<String> = [family, split].into_iter().flat_map(|prefix|
                            [format!("{prefix}_{kind}_decode_m64"), format!("{prefix}_{kind}_prefill_m4096")]).collect();
                        names.push(glm::context_gather(&cfg, kind));
                        for begin in [0, cfg.heads / 2] {
                            let name = attention_partial_program_of(card.manifest(), family, kind, "", begin,
                                glm::DECODE_ROWS as usize, sms as usize, &plan).unwrap();
                            partial_scratch = partial_scratch.max(scratch(&name));
                            names.push(name);
                        }
                        for cap in ["m64", "m4096"] {
                            if cfg.variant.is_glm() {
                                for prefix in [family, split] {
                                    for stage in ["producer", "producer_bf16", "stage_rank_pack"] {
                                        names.push(format!("{prefix}_{stage}_{cap}"));
                                    }
                                }
                            } else { names.push(format!("ml4_rank_pack{nope_tag}_{cap}")); }
                        }
                        for name in names {
                            let program = entry(&name);
                            let export = match name.rsplit_once("_m") {
                                Some((stem, rows)) if rows.parse::<u32>().is_ok() => format!("{stem}{tag}_m{rows}"),
                                _ => format!("{name}{tag}"),
                            };
                            if record == Fp8 { assert!(program.get("export_name").is_none(), "{name}"); }
                            else { assert_eq!(program["export_name"], export.as_str(), "{name}"); }
                            let field = if name.contains("_gather_") { "row_bytes" } else { "record_bytes" };
                            // FP8 readers don't state their record's size.
                            if record != Fp8 || field == "row_bytes" { assert_eq!(program["geometry"][field], bytes, "{name}"); }
                        }
                    }
                    assert_eq!(kinds.len(), cfg.attention_kinds().len());
                    for (is_split, prefix) in [(false, family), (true, split)] {
                        let charged = glm::manifest_scratch(&cfg, is_split, card.manifest()).unwrap();
                        for kind in cfg.attention_kinds() {
                            assert!(charged[0].programs >= scratch(&format!("{prefix}_{kind}_decode_m64")), "{record} {prefix}");
                            assert!(charged[1].programs >= scratch(&format!("{prefix}_{kind}_prefill_m4096")), "{record} {prefix}");
                        }
                    }
                    assert!(partial_scratch > 0);
                    assert_eq!(glm::manifest_context_for_cards(&cfg, launch.manifest(), &[sms as usize], plan).unwrap()
                        .expect("context programs").partial_scratch, partial_scratch, "{record} {sms}");
                }
            }
        }
    }

    /// Two RTX PRO 6000 cards in one host reported totals 3 MiB apart (#68). GLM 5.3's one layers
    /// order, with one page limit from both totals, plans each record either way around. This also
    /// covers the other placements. A pinned pool charges each record's own KV bytes. This plans the
    /// two-layer test checkpoint, not GLM 5.3's 78 layers.
    #[test]
    fn unequal_gpus_plan_every_record_and_placement() {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &crate::plan::testing::glm5_bf16_attention_tensors(), None);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let cfg = GlmDsaConfig::from_hf(&glm5_config()).unwrap();
        let manifest = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
        let (first, second) = (101_396_774_912, 101_393_629_184);
        for (placement, totals, pool, record, bytes) in [
            (AttentionPlacement::Layers, [first, second], Some(131_072), Fp8, 656),
            (AttentionPlacement::Context, [second, first], Some(131_072), Bf16, 1152),
            (AttentionPlacement::Heads, [first, second], Some(131_072), I8, 672),
            (AttentionPlacement::Layers, [second, first], Some(131_072), I8RopeI8, 608),
            (AttentionPlacement::Context, [first, second], Some(131_072), I4, 416),
            (AttentionPlacement::Heads, [second, first], Some(131_072), I4RopeI8, 352),
            (AttentionPlacement::Context, [first, second], None, Fp8, 656),
        ] {
            let label = format!("{placement:?} {totals:?} {pool:?} {record}");
            let report = input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
                attention_placement: Some(placement), layout: Some(LayoutOptions {
                    rtx_bytes: totals.to_vec(), physical_sms: Some(188), workspace_manifest: Some(manifest.clone()),
                    mla_kv: record, context_tokens: 65536, pool_tokens: pool,
                    onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), glm5_drafter_disabled: true,
                    host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
                    host_cache_bytes: Some(0), ..Default::default() }), ..Default::default() }).unwrap();
            assert!(report.placement_supported, "{label}: {:?}", report.hints);
            assert_eq!(report.attention_placement, placement, "{label}");
            let memory = report.memory_layout.unwrap();
            assert!(memory.devices.iter().all(|device| device.used_bytes() <= device.capacity_bytes), "{label}");
            let Some(pool) = pool else { assert!(memory.pool_tokens > 0, "{label}"); continue };
            assert_eq!(memory.pool_tokens, pool, "{label}");
            // Every layer's records are on one GPU (layers), both (heads), or half on
            // each (context). The KV charges also hold the index keys and spare pages.
            let records = pool * cfg.layers as u64 * bytes * if placement == AttentionPlacement::Heads { 2 } else { 1 };
            let charged: u64 = memory.devices.iter().flat_map(|device| &device.items)
                .filter(|item| item.category == Category::Kv).map(|item| item.bytes).sum();
            assert!(charged > records && charged < records + records / 4, "{label}: {charged} for {records}");
        }
    }

    /// FP8 attention weights use the fused FP8-weight producer. The plan refuses every other
    /// record with them, and names the model and format. FP8 plans the same as before, and
    /// BF16 attention weights, which use another producer, plan every record.
    #[test]
    fn fp8_attention_weights_plan_only_fp8_records() {
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout as _};
        let manifest = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
        for (fp8_weights, tensors) in [(true, glm5_tensors(|n, r, k| fp8(n, r, k, None))),
            (false, crate::plan::testing::glm5_bf16_attention_tensors())] {
            let hub = tempfile::tempdir().unwrap();
            let snapshot = hub.path().join("models--zai-org--GLM-5.3/snapshots/test");
            std::fs::create_dir_all(&snapshot).unwrap();
            write_snapshot(&snapshot, &glm5_config(), &tensors, None);
            let input = PlanInput::open_with_families(&snapshot, crate::FAMILIES).unwrap();
            for &record in MlaKvLayout::ALL {
                let report = input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
                    layout: Some(LayoutOptions { workspace_manifest: Some(manifest.clone()), mla_kv: record,
                        physical_sms: Some(188), ..native_fixture_options(1) }), ..Default::default() }).unwrap();
                let refused = fp8_weights && record != MlaKvLayout::Fp8;
                assert_eq!(report.placement_supported, !refused, "{fp8_weights} {record}: {:?}", report.hints);
                if refused {
                    let notes = report.memory_layout.unwrap().notes.join("\n");
                    assert!(notes.contains(&format!("GLM 5.3 checkpoint zai-org/GLM-5.3 has FP8 attention weights, \
                        and {record} KV isn't available with them yet")), "{notes}");
                }
            }
        }
    }

    /// Another record is never planned without its programs. The refusal says why.
    #[test]
    fn other_records_are_refused_without_their_programs() {
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
        use cuteafd_core::MlaKvLayout::{Fp8, I8};
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &crate::plan::testing::glm5_bf16_attention_tensors(), None);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, native_manifest().to_string()).unwrap();
        let plan = |record| input.plan(&PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
            layout: Some(LayoutOptions { workspace_manifest: Some(path.clone()), mla_kv: record,
                ..native_fixture_options(1) }), ..Default::default() }).unwrap();
        assert!(plan(Fp8).placement_supported, "{:?}", plan(Fp8).hints);
        let refused = plan(I8);
        assert!(!refused.placement_supported);
        let notes = refused.memory_layout.unwrap().notes.join("\n");
        assert!(notes.contains("i8 records need the missing coordinator export"), "{notes}");
        let cfg = |record| GlmDsaConfig::from_hf(&glm5_config()).unwrap().with_kv_cache(record);
        assert!(check_record_manifest(&cfg(Fp8), false).is_ok() && check_record_manifest(&cfg(I8), true).is_ok());
        assert_eq!(check_record_manifest(&cfg(I8), false).unwrap_err().to_string(),
            "glm5 i8 records need --workspace-manifest with their programs");
    }

    /// FP8 figures keep their identities. Any other record, the target's or the drafter's, has its own.
    #[test]
    fn saved_figures_name_every_record_except_fp8() {
        use crate::placement::families::glm5::figure_records;
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8RopeI8, I8};
        for draft in [None, Some(Fp8)] { assert_eq!(figure_records(Fp8, draft), ""); }
        assert_eq!(figure_records(I8RopeI8, None), "; mla-kv/i8:i8");
        assert_eq!(figure_records(Fp8, Some(I8)), "; draft-mla-kv/i8");
        assert_eq!(figure_records(Bf16, Some(I8)), "; mla-kv/bf16; draft-mla-kv/i8");
    }

    /// GLM 5.3's DFlash2 drafter (an unpaged ring) carries no prefix marks or draft pages: its
    /// charge is today's for any prefix retention, so the window-mark wiring is a no-op for it.
    /// Mistral Large 4's window-ring drafter adds exactly its marks.
    #[test]
    fn prefix_draft_marks_charge_only_window_ring_drafters() {
        let glm = tempfile::tempdir().unwrap();
        write_snapshot(glm.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let drafter = tempfile::tempdir().unwrap();
        std::fs::write(drafter.path().join("config.json"), serde_json::json!({"hidden_size":6144,
            "intermediate_size":12288,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,
            "head_dim":128,"vocab_size":154880,"dflash_config":{"target_layer_ids":[0,8,16,24,32],
            "conv_group_size":16,"selector_rank":256,"block_size":16}}).to_string()).unwrap();
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, glm.path(), false, false).unwrap();
        let options = |entries: u64, budget: u64| LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            glm5_drafter_snapshot: Some(drafter.path().to_path_buf()), mimo_prefix_entries: entries,
            mimo_prefix_mark_bytes: budget, ..Default::default() };
        let base = drafter_admission(&options(0, 0), &checkpoint).unwrap();
        for (entries, budget) in [(20, 2 << 30), (64, 8 << 30)] {
            assert_eq!(drafter_admission(&options(entries, budget), &checkpoint).unwrap(), base);
        }
        let ml4 = tempfile::tempdir().unwrap();
        crate::plan::testing::write_mistral_large4_snapshot(ml4.path(), Some(&[1]), true);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, ml4.path(), false, false).unwrap();
        let mut off = options(0, 2 << 30);
        off.glm5_drafter_snapshot = None;
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
        off.host_memory = Some(crate::plan::testing::SimulatedHost::raptor().host_ram);
        let mark_owner = |options: &LayoutOptions, attention, gpus| {
            let (draft, _, _) = production_serving(options, &checkpoint, &cfg, 1 << 20, attention, gpus, 32768, 64, LocalStorage::Mount, None).unwrap();
            draft.owners().iter().filter(|owner| owner.id == "glm.draft.window_marks")
                .map(|owner| owner.bytes).sum::<u64>()
        };
        let cold = mark_owner(&off, cuteafd_loader_placement::placement::AttentionPlacement::Heads, 1);
        let mut on = off.clone();
        on.mimo_prefix_entries = 20;
        on.prefix_slots = Some(7);
        let warm = mark_owner(&on, cuteafd_loader_placement::placement::AttentionPlacement::Heads, 1);
        let layout = crate::placement::families::glm5::ml4_draft_layout(ml4.path(),
            cuteafd_loader_plan::draft_representation::serving_draft_context_slots(
                on.glm_draft_sequences() as usize, on.resolved_concurrency("mistral_large4") as usize, None),
            on.glm_draft_sequences() as usize, 1 << 20, 188, cuteafd_core::MlaKvLayout::Fp8).unwrap();
        let mark = layout.prefix_mark_bytes().unwrap() as u64;
        assert_eq!(mark, 16 + layout.window_mark_bytes().unwrap() as u64);
        assert_eq!(warm - cold, 7 * mark);
        on.prefix_slots = None;
        let device = mark_owner(&on, cuteafd_loader_placement::placement::AttentionPlacement::Heads, 2);
        let host = mark_owner(&on, cuteafd_loader_placement::placement::AttentionPlacement::Layers, 2);
        let slots = cuteafd_core::prefix::mark_slots_with_host(on.resolved_concurrency("mistral_large4"),
            on.mimo_prefix_entries, mark, on.mimo_prefix_mark_bytes, false);
        assert_eq!(device, slots * mark);
        assert!(device > host);

    }

    /// #419: on BMS pages every prefix mark carries one request slot's open-page staging (64
    /// rows x 512 BF16 channels per latent owner: 5.0 MiB per snapshot on GLM 5.3's 78 layers),
    /// so admission charges the mark arena the server allocates; FP8 records keep no mark.
    #[test]
    fn bms_prefix_marks_charge_each_slot_one_staging_segment() {
        use crate::{placement::families::glm5::bms_mark_owner, placement::families::glm5::bms_mark_segment};
        let glm = tempfile::tempdir().unwrap();
        write_snapshot(glm.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, glm.path(), false, false).unwrap();
        let options = LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            glm5_drafter_disabled: true, mimo_prefix_entries: 20, prefix_slots: Some(3),
            host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() };
        let marks = |record| {
            let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap().with_kv_cache(record);
            let (_, owners, _) = production_serving(&options, &checkpoint, &cfg, 1 << 20,
                cuteafd_loader_placement::placement::AttentionPlacement::Heads, 1, 32768, 64, LocalStorage::Mount, None).unwrap();
            owners.iter().filter_map(|owner| match &owner.kind {
                cuteafd_loader_placement::placement::planner::ComponentKind::Allocation { template, .. }
                    if template.id == "glm.prefix.bms_marks" => Some(template.bytes),
                _ => None,
            }).sum::<u64>()
        };
        assert_eq!(marks(cuteafd_core::MlaKvLayout::Fp8), 0);
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap().with_kv_cache(cuteafd_core::MlaKvLayout::I4m);
        let segment = bms_mark_segment(&cfg, cfg.layers).unwrap();
        assert_eq!(segment.bytes(), 2 * 64 * 512 * 2, "every latent owner's open page");
        let owner = bms_mark_owner(Some(segment), 3, cuteafd_loader_placement::placement::planner::Lifetime::TARGET).unwrap().unwrap();
        assert!(owner.bytes >= 3 * segment.bytes() as u64);
        assert_eq!(marks(cuteafd_core::MlaKvLayout::I4m), owner.bytes);
        assert!(bms_mark_owner(Some(segment), 0, cuteafd_loader_placement::placement::planner::Lifetime::TARGET).unwrap().is_none());
        // GLM 5.3: 78 latent owners, 5.0 MiB a mark.
        assert_eq!(cuteafd_core::BmsMarkSegment { layers: 78, channels: cuteafd_core::KV_BMS_MLA_CHANNELS }.bytes(), 5_111_808);
    }

    #[test]
    fn resident_headers_follow_rank_ownership_and_absorbed_kv_packing() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let layers = GlmDsaConfig::from_hf(&checkpoint.config).unwrap().layers;
        let one = resident_owned(&checkpoint, 1, layers, None).unwrap();
        let two = resident_owned(&checkpoint, 2, layers, None).unwrap();
        let bytes = |rank: &Vec<(String, String, u64)>, group: &str| rank.iter()
            .filter(|(g, _, _)| g == group).map(|(_, _, b)| *b).sum::<u64>();
        assert_eq!(bytes(&one[0], "router"), bytes(&two[0], "router"));
        assert_eq!(bytes(&two[1], "router"), 0);
        for group in ["embedding", "lm_head"] {
            assert_eq!(bytes(&one[0], group), bytes(&two[0], group));
            assert_eq!(bytes(&two[1], group), 0);
        }
        assert_eq!(bytes(&two[0], "indexer"), bytes(&one[0], "indexer"));
        assert_eq!(bytes(&two[1], "indexer"), bytes(&one[0], "indexer"));
        for group in ["dense", "shared_expert"] {
            assert_eq!(bytes(&two[0], group) + bytes(&two[1], group), bytes(&one[0], group));
        }
        // uk/uv keep per-64K scales; qkv keeps both block and per-row K-major grids.
        let scales = |rank: &Vec<(String, String, u64)>| rank.iter()
            .filter(|(g, f, _)| g == "attention" && f == "fp8-scale").map(|(_, _, b)| *b).sum::<u64>();
        assert!(scales(&two[0]) > 2 * 64 * 512 * (192 + 256) / 2 / 64 * 4);
        assert_eq!(scales(&two[0]), scales(&two[1]));
    }

    #[test]
    fn retained_headers_respect_selected_extent_and_host_embedding() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let layers = GlmDsaConfig::from_hf(&checkpoint.config).unwrap().layers;
        for ranks in [1, 2] {
            let globals = device_bytes(&checkpoint, ranks, 0, true, None).unwrap();
            assert!(globals[0] > 0);
            assert!(globals[1..].iter().all(|&bytes| bytes == 0));
            let mut previous = globals;
            for extent in 1..=layers {
                let gpu = device_bytes(&checkpoint, ranks, extent, false, None).unwrap();
                let host = device_bytes(&checkpoint, ranks, extent, true, None).unwrap();
                let embedding = checkpoint.tensors.iter().find(|t| t.meta.name == "model.embed_tokens.weight").unwrap();
                assert_eq!(gpu[0] - host[0], embedding.meta.byte_length);
                assert_eq!(gpu[1..], host[1..]);
                assert!(host.iter().zip(&previous).all(|(next, before)| next > before));
                previous = host;
            }
            assert!(resident_owned(&checkpoint, ranks, layers + 1, None).is_err());
        }
    }
    #[test]
    fn owned_attention_residency_is_not_replicated_and_ffns_remain_split() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let layers = GlmDsaConfig::from_hf(&checkpoint.config).unwrap().layers;
        let one = resident_owned(&checkpoint, 1, layers, None).unwrap();
        let heads = resident_owned(&checkpoint, 2, layers, None).unwrap();
        let owners = crate::placement::families::glm5::attention_owners(
            &GlmDsaConfig::from_hf(&checkpoint.config).unwrap(), 2).unwrap();
        let owned = resident_owned(&checkpoint, 2, layers, Some(&owners)).unwrap();
        let bytes = |rank: &Vec<(String, String, u64)>, group: &str| rank.iter()
            .filter(|(g, _, _)| g == group).map(|(_, _, b)| *b).sum::<u64>();
        for group in ["attention", "indexer"] {
            assert_eq!(owned.iter().map(|rank| bytes(rank, group)).sum::<u64>(), bytes(&one[0], group));
        }
        for rank in 0..2 {
            for group in ["dense", "shared_expert", "router", "lm_head", "embedding"] {
                assert_eq!(bytes(&owned[rank], group), bytes(&heads[rank], group));
            }
        }
        assert!(resident_owned(&checkpoint, 2, layers, Some(&[])).is_err());
    }

    #[test]
    fn layout_charges_bucket_mode_reserves_reclaims_kv_and_keeps_layers_exact() {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        use cuteafd_core::memory_policy::MemoryPolicy;

        let glm_dir = tempfile::tempdir().unwrap();
        write_snapshot(glm_dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let glm_manifest = glm_dir.path().join("programs.json");
        std::fs::write(&glm_manifest, native_manifest().to_string()).unwrap();
        let glm_input = PlanInput::open_with_families(glm_dir.path(), crate::FAMILIES).unwrap();

        let ml4_dir = tempfile::tempdir().unwrap();
        crate::plan::testing::write_mistral_large4_snapshot(ml4_dir.path(), None, true);
        let ml4_manifest = {
            let ckpt = Checkpoint::open(ml4_dir.path()).unwrap();
            let cfg = GlmDsaConfig::from_hf(&ckpt.config).unwrap();
            let core = crate::families::glm5::core::CoreInventory::from_checkpoint(&cfg, &ckpt).unwrap();
            let mut progs = crate::plan::testing::glm_k6_programs(&cfg, &core).unwrap();
            let entries = progs["programs"].as_array_mut().unwrap();
            let mut context: Vec<String> = crate::placement::families::glm5::context_program_list(&cfg)
                .split(", ").map(|name| name.replace("_s*_", "_s2_")).collect();
            context.extend(crate::families::glm5::core::ml4_split_programs(&cfg, true).unwrap());
            for name in context {
                if !entries.iter().any(|e| e["name"] == name) {
                    entries.push(serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}}));
                }
            }
            let path = ml4_dir.path().join("PROGRAMS.json");
            std::fs::write(&path, progs.to_string()).unwrap();
            path
        };
        let ml4_input = PlanInput::open_with_families(ml4_dir.path(), crate::FAMILIES).unwrap();

        let graph_reserve = |layout: &MemoryLayout, rank: usize| -> u64 {
            let group = cuteafd_loader_placement::placement::graph_reserve::source(&format!("glm.graphs.{rank}"));
            layout.devices[rank].items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
        };

        MemoryPolicy::default().scoped(|| {
            for (label, input, manifest_path, gpus, spark_ranks, attention, exact_mib, bucket_mib) in [
                ("glm53-min", &glm_input, &glm_manifest, 1usize, 4usize, AttentionPlacement::Heads, vec![278u64], vec![180u64]),
                ("glm53-max", &glm_input, &glm_manifest, 2, 6, AttentionPlacement::Context, vec![454, 458], vec![250, 246]),
                ("ml4-min", &ml4_input, &ml4_manifest, 1, 5, AttentionPlacement::Heads, vec![300], vec![178]),
                ("ml4-max", &ml4_input, &ml4_manifest, 2, 6, AttentionPlacement::Context, vec![396, 394], vec![320, 316]),
            ] {
                let run = |mode: BucketsMode, decode_graphs: bool, attn: AttentionPlacement| {
                    let opts = LayoutOptions {
                        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                        physical_sms: Some(188),
                        context_tokens: 65536,
                        pool_tokens: None,
                        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                        glm5_drafter_disabled: true,
                        host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
                        host_cache_bytes: Some(0),
                        workspace_manifest: Some(manifest_path.clone()),
                        decode_graphs,
                        decode_graph_buckets: mode,
                        ..Default::default()
                    };
                    input.plan(&PlanOptions {
                        placement: ExpertPlacement::Sparks { ranks: spark_ranks },
                        attention_placement: Some(attn),
                        vision: cuteafd_loader_plan::plan::MediaMode::Off,
                        layout: Some(opts),
                        ..Default::default()
                    }).unwrap()
                };

                let r_off = run(BucketsMode::Off, true, attention);
                let r_auto = run(BucketsMode::Auto, true, attention);
                let r_on = run(BucketsMode::On, true, attention);
                assert!(r_off.placement_supported, "{label} off: {:?}", r_off.hints);
                assert!(r_auto.placement_supported, "{label} auto: {:?}", r_auto.hints);
                assert!(r_on.placement_supported, "{label} on: {:?}", r_on.hints);
                let m_off = r_off.memory_layout.as_ref().unwrap();
                let m_auto = r_auto.memory_layout.as_ref().unwrap();
                let m_on = r_on.memory_layout.as_ref().unwrap();
                for rank in 0..gpus {
                    assert_eq!(graph_reserve(m_off, rank), exact_mib[rank] << 20, "{label} r{rank} off");
                    assert_eq!(graph_reserve(m_auto, rank), bucket_mib[rank] << 20, "{label} r{rank} auto");
                    assert_eq!(graph_reserve(m_on, rank), bucket_mib[rank] << 20, "{label} r{rank} on");
                }
                assert_eq!(m_auto.pool_tokens, m_on.pool_tokens, "{label}");
                assert!(m_auto.pool_tokens > m_off.pool_tokens,
                    "{label}: reclaimed graph reserve must expand automatic KV pool: auto={} off={}",
                    m_auto.pool_tokens, m_off.pool_tokens);

                // `on` with decode graphs off refuses placement cleanly.
                let r_refused = run(BucketsMode::On, false, attention);
                assert!(!r_refused.placement_supported, "{label}");
                assert!(r_refused.hints.iter().any(|h| h.what.contains("requires DECODE_GRAPHS=on")),
                    "{label}: {:?}", r_refused.hints);

                // Valid `options.decode_rows <= 64` keep the admitted m64 bucketed reserves,
                // while `decode_rows = 256` is rejected up front by `PlanInput::plan`.
                if label.starts_with("glm53") {
                    for mode in [BucketsMode::Auto, BucketsMode::On] {
                        let custom_rows = LayoutOptions {
                            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                            physical_sms: Some(188),
                            context_tokens: 65536,
                            pool_tokens: None,
                            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                            glm5_drafter_disabled: true,
                            host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
                            host_cache_bytes: Some(0),
                            workspace_manifest: Some(manifest_path.clone()),
                            decode_graphs: true,
                            decode_graph_buckets: mode,
                            decode_rows: 32,
                            ..Default::default()
                        };
                        let r_custom = input.plan(&PlanOptions {
                            placement: ExpertPlacement::Sparks { ranks: spark_ranks },
                            attention_placement: Some(attention),
                            vision: cuteafd_loader_plan::plan::MediaMode::Off,
                            layout: Some(custom_rows),
                            ..Default::default()
                        }).unwrap();
                        assert!(r_custom.placement_supported, "{label} rows=32 {mode:?}: {:?}", r_custom.hints);
                        let m_custom = r_custom.memory_layout.as_ref().unwrap();
                        for rank in 0..gpus {
                            assert_eq!(graph_reserve(m_custom, rank), bucket_mib[rank] << 20, "{label} rows=32 r{rank} {mode:?}");
                        }
                    }
                }
                let wide = LayoutOptions {
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    physical_sms: Some(188),
                    context_tokens: 65536,
                    pool_tokens: None,
                    onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                    glm5_drafter_disabled: true,
                    host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
                    host_cache_bytes: Some(0),
                    workspace_manifest: Some(manifest_path.clone()),
                    decode_graphs: true,
                    decode_graph_buckets: BucketsMode::Auto,
                    decode_rows: 256,
                    ..Default::default()
                };
                assert!(input.plan(&PlanOptions {
                    placement: ExpertPlacement::Sparks { ranks: spark_ranks },
                    attention_placement: Some(attention),
                    vision: cuteafd_loader_plan::plan::MediaMode::Off,
                    layout: Some(wide),
                    ..Default::default()
                }).is_err(), "{label}: decode_rows=256 must be rejected up front");

                if gpus == 2 {
                    let r_layers_auto = run(BucketsMode::Auto, true, AttentionPlacement::Layers);
                    let r_layers_off = run(BucketsMode::Off, true, AttentionPlacement::Layers);
                    assert!(r_layers_auto.placement_supported && r_layers_off.placement_supported, "{label}");
                    for rank in 0..2 {
                        assert_eq!(graph_reserve(r_layers_auto.memory_layout.as_ref().unwrap(), rank), exact_mib[rank] << 20);
                        assert_eq!(graph_reserve(r_layers_off.memory_layout.as_ref().unwrap(), rank), exact_mib[rank] << 20);
                    }
                    let r_layers_on = run(BucketsMode::On, true, AttentionPlacement::Layers);
                    assert!(!r_layers_on.placement_supported, "{label}");
                    assert!(r_layers_on.hints.iter().any(|h| h.what.contains("ATTENTION_PLACEMENT=layers")),
                        "{label}: {:?}", r_layers_on.hints);
                }
            }
        });
    }

}

#[cfg(test)]
mod resident_golden {
    use super::*;
    use crate::{plan::testing::fp8, plan::testing::glm5_config, plan::testing::glm5_tensors, plan::testing::write_snapshot};

    /// Every (rank, group, format, bytes) of the GLM fixture at one and two
    /// ranks and owned attention, pinned so a refactor of the accounting is
    /// byte-for-byte neutral for GLM 5.x.
    pub(super) fn glm_resident_fingerprint() -> Vec<String> {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
        let owners = crate::placement::families::glm5::attention_owners(&cfg, 2).unwrap();
        let mut out = Vec::new();
        for (label, ranks, owned) in [("tp1", 1, false), ("tp2", 2, false), ("owned", 2, true)] {
            let resident = resident_owned(&checkpoint, ranks, cfg.layers, owned.then_some(owners.as_slice())).unwrap();
            for (rank, groups) in resident.iter().enumerate() {
                for (group, format, bytes) in groups {
                    out.push(format!("{label} {rank} {group} {format} {bytes}"));
                }
            }
        }
        out
    }

    #[test]
    #[ignore = "prints the fingerprint; run on a base commit to regenerate"]
    fn print_glm_resident_fingerprint() {
        for line in glm_resident_fingerprint() { println!("FP {line}"); }
    }
}

/// Mistral Large 4's bundled Pixtral tower at its 55 x 55 merged capacity.
pub fn mistral_large4_towers(report: &PlanReport, checkpoint: &cuteafd_loader_placement::plan::Checkpoint) -> Towers {
    let vision = if vision_source_bytes(report) > 0 {
        crate::plan::families::mistral_large4::vision_resident_weights(checkpoint)
            .map(|weights| (weights, mistral_scratch_bytes(55 * 55)))
    } else { Ok((0, 512 * MIB)) };
    Towers { name: "Mistral Large 4", vision, v41: false, audio: no_audio() }
}
