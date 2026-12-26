//! MiMo's planner consumes the same allocation descriptions as runtime admission.
use cuteafd_loader_plan::plan::layout::*;
use cuteafd_loader_plan::plan::{Component, ExpertPlacement, Owner, PlanReport, Status};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
use crate::{families::mimo_v2::admission::*, families::mimo_v2::capacity::*, families::mimo_v2::resident::MimoResidentOptions, families::mimo_v2::projection::MimoProjectionRepresentation as R, families::mimo_v2::weight_policy::*, families::mimo_v2::*};
use anyhow::{Context, Result};

fn resolved_prefill_span(options: &LayoutOptions, unit_rows: u64) -> Result<usize> {
    bms::prefill_span_rows(usize::try_from(options.prefill_span_rows.unwrap_or(16384))?,
        usize::try_from(unit_rows)?)
}

pub fn runtime_charge(manifest: Option<&serde_json::Value>, base: &str, ranks: usize, rank: usize, total: u64,
    formats: MimoKvFormats) -> Item {
    let families = program_families(base, ranks == 2);
    let charge = |formats: MimoKvFormats| runtime_item_filtered(manifest, &families, "*", ranks == 2, rank, total,
        // Exact-row module set: `*_live` twins load only under requested buckets.
        |name| formats.preloads(name, false));
    let mut item = charge(formats);
    if ranks == 1 && base == "mimof" {
        // The measured Flash baseline predates the staged modules. Add only the
        // extra allocation steps selected by this request's physical records.
        let extra = if formats.requires_p3c() {
            item.bytes.saturating_sub(charge(MimoKvFormats::default()).bytes)
        } else { 0 };
        item.bytes = crate::placement::families::mimo_v2::admission::FLASH_MIN_BASELINE_BYTES + extra;
        item.basis = if formats.requires_p3c() { Basis::Estimated } else { Basis::Calibrated };
    }
    item
}

pub fn layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions) -> MemoryLayout {
    let spark_ranks = match report.placement { ExpertPlacement::Sparks { ranks } => ranks, _ => 0 };
    let routed = model.spec().moe_layers();
    let all_onboarded = routed > 0
        && options.resolve_onboard(routed) == Some(cuteafd_loader_placement::placement::Onboard::Layers(routed));
    let expert_world = if all_onboarded { 0 } else { spark_ranks };
    // MiMo's external chunk is independent of the shared live-slot arena.
    let external_span = options.prefill_span_rows.take().unwrap_or(16384);
    let selected = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, options, expert_world,
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits::default());
    options.prefill_span_rows = Some(external_span);
    if let Err(error) = selected { return unsupported_prefill(report, error); }
    if let Err(error) = resolved_prefill_span(options, options.prefill_rows) {
        return unsupported_prefill(report, error);
    }
    report.prefill_span_rows = Some(external_span);
    let shape = Shape::resolve(input, report, model, options,
        ShapePolicy { context: ContextPolicy::Checkpoint, ..ShapePolicy::manifest_bounded() });
    let (concurrency, context, manifest) = (shape.concurrency, shape.context_tokens,
        shape.manifest.as_deref());
    options.native_mtp_layers = shape.native_layers;
    let checkpoint = input.checkpoint();
    let ranks = if options.head_split { options.rtx_bytes.len().clamp(1, 2) } else { 1 };
    let mut notes = vec![format!("resolved context {context} tokens"), "MiMo attention placement heads".into()];
    if options.tp2_dflash && (ranks != 2 || mimo_dflash_dir(checkpoint, options).is_none()) {
        report.refuse_placement("TP2 DFlash requires two target GPUs and DFlash".into(),
            "Select --rtx 2 with DFlash or disable --tp2-dflash.");
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes };
    }
    if options.host_embedding || (!options.force_gpu_embedding && options.rtx_bytes[0] <= 32 * GIB) {
        match checkpoint.require_untied_embedding("model.embed_tokens.weight") {
            Ok(()) => if let Some(tensor) = checkpoint.tensors.iter().find(|t| t.meta.name == "model.embed_tokens.weight") {
                let bytes = tensor.meta.byte_length;
                notes.push(format!("embedding placement: host (single pinned mapped copy, {bytes} bytes backing, {bytes} device bytes freed)"));
            },
            Err(error) => notes.push(format!("host embedding ineligible: {error:#}; GPU residency retained")),
        }
    }
    let cfg = MimoV2Config::from_hf(&checkpoint.config).ok();
    let base = cfg.as_ref().and_then(|cfg| cfg.program_family().ok()).unwrap_or("mimo");
    let formats = MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv };
    let measured = match options.measured_cards("mimo_v2") {
        Ok(measured) => measured,
        Err(error) => {
            report.refuse_placement(error.to_string(), "Pass a valid PreWeight MiMo card memory sample matching --rtx.");
            return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes };
        }
    };
    let mut pending_codes = Vec::with_capacity(ranks);
    let mut planned_cards = Vec::with_capacity(ranks);
    let mut devices = options.rtx_bytes.iter().take(ranks).enumerate().map(|(rank, &total)| {
        if let Some(cards) = &measured {
            let sample = &cards[rank];
            let arch = sample.arch_context();
            let families = program_families(base, ranks == 2);
            let allowance = cuteafd_loader_plan::plan::layout::runtime_code_allowance(
                manifest,
                &families,
                "*",
                ranks == 2,
                rank,
                arch,
                |name| formats.preloads(name, false),
            );
            let pending = sample.resolve_pending_code(allowance, arch.context_bytes);
            pending_codes.push(pending);
            let mut items = vec![Item::new(Category::Runtime, "sampled baseline", "earlier start", sample.occupied_bytes, Basis::Exact)];
            if pending > 0 {
                items.push(Item::new(Category::Runtime, "pending code", base, pending, Basis::Calibrated));
            }
            DeviceLayout { kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: sample.limit_bytes, worker_budget_bytes: 0,
                items, kv_tokens: 0 }
        } else {
            let runtime = runtime_charge(manifest, base, ranks, rank, total, formats);
            let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(total, None);
            let context = arch.context_bytes.min(runtime.bytes);
            planned_cards.push((context, runtime.bytes.saturating_sub(context)));
            DeviceLayout { kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: total, worker_budget_bytes: 0,
                items: vec![runtime], kv_tokens: 0 }
        }
    }).collect::<Vec<_>>();
    match &measured {
        Some(cards) => options.record_measured_card_memory(report, cards, &pending_codes),
        None => options.record_planned_card_memory(report, planned_cards),
    }
    let mut sparks = (0..expert_world).map(|rank| DeviceLayout { kind: DeviceKind::Spark,
        index: rank as u32, capacity_bytes: options.spark_capacity(rank), worker_budget_bytes: options.spark_capacity(rank), kv_tokens: 0,
        // Expert workers use the shared process census, including the
        // context phase. charge_spark_runtime applies the selected override.
        items: vec![cuteafd_core::memory_layout::spark_worker_process_resident_item()] }).collect::<Vec<_>>();
    if all_onboarded {
        for rank in 0..spark_ranks {
            ensure_tower_spark(&mut sparks, rank, options);
        }
    }
    // Media sees fixed target/pool demands and mandatory experts, not the
    // optional Auto prefix. Spark-free admission must reserve every expert.
    if report.encoder.is_none() {
        let towers = mimo_towers(report, checkpoint, model.spec().hidden as u64);
        let mut media_options = options.clone();
        if expert_world > 0 && options.onboard.unwrap_or_default()
            == cuteafd_loader_placement::placement::OnboardSetting::Auto {
            media_options.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        }
        let mut admission = devices.clone();
        let no_media = vec![cuteafd_loader_placement::placement::ResidentWeights::default(); ranks];
        match apply_resolved(input, &mut media_options, &mut admission, &no_media, 0, expert_world, concurrency, context, manifest) {
            Ok((placement, working, ..)) => {
                if !working.spark_layers.is_empty() {
                    if let Err(error) = spark_experts(input, options, &mut sparks, placement.onboard_layers) {
                        report.placement_supported = false; notes.push(format!("MiMo Spark slices: {error:#}"));
                    }
                    // The tower's Spark headroom is what the worker has left after its
                    // rank I/O; the final solve re-charges it for its own working set.
                    spark_io(report, model, input, options, &working, &mut sparks, &mut notes);
                }
                for device in &mut sparks {
                    if cuteafd_core::memory_layout::charge_spark_runtime(device).is_none() {
                        return unsupported_prefill(report, anyhow::anyhow!("Spark arena reserve overflow"));
                    }
                }
                resolve_encoder(report, &towers, &mut admission, &mut sparks,
                    &vec![0; ranks], options, &mut notes);
                for (device, admitted) in devices.iter_mut().zip(admission) {
                    device.items.extend(admitted.items.into_iter().filter(|item|
                        item.group.starts_with("vision") || item.group.starts_with("audio")));
                }
                for spark in &mut sparks { spark.items.retain(|item| item.group != "routed_expert"); }
            }
            Err(error) => {
                notes.push(format!("MiMo media admission: {error:#}"));
                report.refuse_placement(format!("MiMo media admission: {error:#}"),
                    "Select a fitting Spark layout or a smaller explicit pool.");
                // A mandatory target failure must not leave media unresolved or
                // advertise its unallocated RTX headroom as available.
                for device in &mut admission {
                    device.items.push(Item::new(Category::Reserved, "unavailable target admission", "",
                        device.capacity_bytes, Basis::Formula));
                }
                if expert_world > 0 {
                    let _ = spark_experts(input, options, &mut sparks, 0);
                }
                for device in &mut sparks {
                    if cuteafd_core::memory_layout::charge_spark_runtime(device).is_none() {
                        return unsupported_prefill(report, anyhow::anyhow!("Spark arena reserve overflow"));
                    }
                }
                resolve_encoder(report, &towers, &mut admission, &mut sparks,
                    &vec![0; ranks], options, &mut notes);
                for spark in &mut sparks { spark.items.retain(|item| item.group != "routed_expert"); }
            }
        }
    }
    let mut pool_tokens = 0;
    let mut waste = Vec::new();
    let media_weights = [report.encoder.as_ref(), report.audio_encoder.as_ref()].into_iter()
        .flatten().filter_map(|encoder| match encoder.kind {
            cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu } => Some((gpu as i32,
                cuteafd_loader_placement::placement::ResidentWeights(encoder.weights))),
            _ => None,
        }).collect::<Vec<_>>();
    let mut loaded_media = vec![cuteafd_loader_placement::placement::ResidentWeights::default(); ranks];
    let media_devices = (0..ranks as i32).collect::<Vec<_>>();
    let media_admission = media_weights.into_iter().try_for_each(|owner|
        crate::placement::families::mimo_v2::add_local_media_weights(&mut loaded_media,
            &media_devices, Some(owner), cuteafd_loader_placement::placement::ResidentWeights(options.weight_budget_bytes)));
    // The embedding cache serve carves beside an admitted encoder (`with_media_headroom`).
    let media_cache = if [report.encoder.as_ref(), report.audio_encoder.as_ref()].into_iter().flatten()
        .any(|encoder| encoder.kind != cuteafd_loader_plan::plan::encoder::EncoderKind::Off) {
        let total = cuteafd_loader_plan::plan::layout::recipe_host_memory(options).map_or(0, |host| host.0);
        options.media_cache_bytes.unwrap_or((8u64 << 30).min(total / 20))
    } else { 0 };
    let selected = media_admission.map_err(anyhow::Error::from).and_then(|()|
        apply_resolved(input, options, &mut devices, &loaded_media, media_cache, expert_world, concurrency, context, manifest));
    match selected {
        Ok((placement, working, ledger, host)) => {
            report.phase_ledger = Some(ledger);
            report.host_budget_bytes = host.host_budget_bytes;
            report.host_ledger = Some(host);
            report.prefill_span_rows = Some(external_span);
            report.prefill_transports = Some(u64::from(!working.spark_layers.is_empty()));
            report.prefill_unit_rows = options.prefill_unit_rows;
            report.prefill_waves = Some(options.prefill_waves);
            if !working.spark_layers.is_empty() {
                spark_io(report, model, input, options, &working, &mut sparks, &mut notes);
            }
            waste = replicated_weights(checkpoint, &placement);
            report.solver_placement = Some(placement.clone());
            pool_tokens = placement.pool_tokens;
            notes.push(format!("placement: {}", placement.summary()));
            if let Some(tp2) = placement.tp2 {
                notes.push(format!("rtx0/rtx1: {} TP2 expert layer halves ({}..{})", tp2.layers, tp2.first, tp2.first + tp2.layers));
            }
            if !working.spark_layers.is_empty() {
                let expert_bytes = spark_experts(input, options, &mut sparks, placement.onboard_layers);
                if let Err(error) = expert_bytes { report.placement_supported = false; notes.push(format!("MiMo Spark slices: {error:#}")); }
            }
        }
        Err(error) => {
            notes.push(format!("MiMo placement: {error:#}"));
            report.refuse_placement(format!("MiMo placement: {error:#}"),
                "Supply matching generated BF16-input expert and workspace manifests, or select a fitting Spark layout/pool.");
        }
    }
    if options.mimo_prefix_draft && mimo_dflash_dir(checkpoint, options).is_some_and(|dir| dir.join("config.json").is_file()) {
        let slots = draft_representation::mimo_draft_context_slots(options.mimo_draft_sequences().max(concurrency),
            options.mimo_rings(), options.draft_context_slots);
        notes.push(format!("MiMo DFlash context slots {slots}"));
    }
    if manifest.is_none() { notes.push("MiMo native scratch needs --workspace-manifest; native scratch is not qualified without it".into()); }
    if all_onboarded {
        let media_ranks: std::collections::BTreeSet<usize> = [report.encoder.as_ref(), report.audio_encoder.as_ref()]
            .into_iter().flatten().flat_map(|encoder| encoder.spark_ranks()).collect();
        sparks.retain(|device| media_ranks.contains(&(device.index as usize)));
    }
    devices.extend(sparks);
    MemoryLayout { devices, pool_tokens, waste, notes }
}

/// Legacy allowance for ingress without a matching native execution census.
const SPARK_WAVE_BYTES: u64 = gib(51);

/// Each selected Spark rank's exact intake, host exchange, row indices and
/// rings for the working set the solve selected, in MiMo's prefill wire
/// format (`--expert-input`). Load buffers retire before serving begins.
fn spark_io(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions,
    working: &cuteafd_loader_placement::placement::SparkWorkingSet, sparks: &mut [DeviceLayout], notes: &mut Vec<String>) {
    for device in sparks {
        let io = (|| -> anyhow::Result<()> {
            let rings = configured_spark_rings()?;
            let geometry = spark_geometry(model).ok_or(cuteafd_loader_placement::placement::PlacementError::Inventory("Spark experts need routed geometry"))?;
            let capacity = u32::try_from(options.spark_capacity_rows)
                .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Overflow("Spark capacity"))?;
            let decode = MimoDecodeCapacity::for_rows(options.decode_rows as usize)
                .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Inventory("MiMo decode capacity"))?;
            let endpoints = crate::families::mimo_v2::admission::spark_endpoints(capacity as usize, options.mimo_expert_input, decode)
                .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Inventory("MiMo Spark endpoint geometry"))?;
            let catalog = input.expert_catalog()?;
            if catalog.fp8().is_some() && endpoints.iter().all(|e| e.ingress == cuteafd_core::SparkIngress::Fp8K32) {
                // Match the serve path's two endpoints on a single execution set.
                // The native export census includes the input, route and reply planes.
                use cuteafd_loader_plan::plan::spark_executions::{admit_family, SparkBackend};
                let rank = device.index as usize;
                let executions = admit_family("mimo_v2", &SparkBackend::for_catalog(catalog)?.exports(),
                    None, u64::from(endpoints[1].capacity), working.prefill_lanes)?;
                let io = working.rank_endpoints_io(rank, geometry, &endpoints, rings)?;
                // Preserve diagnostics even when the selected package cannot be admitted.
                charge_spark_transport(device, io);
                let groups = spark_slots::native_catalog_suffix_groups(catalog, "mimo_v2", working, rank)?;
                let workspace = executions.workspace_bytes(|extent| groups.owner_bytes("mimo_v2", 0, extent))?
                    .context("MiMo execution workspace overflow")?;
                let serve = io.serve_owners(workspace)?;
                spark_slots::charge_owners(device, &executions, |extent| groups.owner_bytes("mimo_v2", 0, extent))?;

                // load_fp8 checks mount fallback even on a push launch. Pinned
                // upload and read scratch coexist, each reused across layers.
                let tensors = catalog.fp8().context("MiMo native expert headers")?;
                let recipe = spark_recipe(input, working.spark_ranks)?;
                let (mut pinned, mut read) = (0, 0);
                for &layer in &working.spark_layers {
                    let load = tensors.for_layer_metadata(layer)?.layer_load(layer, working.spark_ranks, rank, recipe.slicing)?;
                    pinned = pinned.max(load.pinned);
                    read = read.max(load.host);
                }
                let load = u64::try_from(pinned.checked_add(read).context("MiMo mount staging overflow")?)?;
                device.items.retain(|item| item.group != "MiMo mount staging above serve");
                if load > serve {
                    device.items.push(Item::new(Category::Reserved, "MiMo mount staging above serve",
                        format!("load only: {pinned} pinned + {read} read scratch; {serve} reused at serve"),
                        load - serve, Basis::Formula).with_lifetime(cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve));
                }
            } else {
                charge_spark_links(device, working, geometry, capacity, &endpoints, rings,
                    SPARK_WAVE_BYTES * options.spark_capacity_rows / 4096)?;
            }
            Ok(())
        })();
        if let Err(error) = io {
            report.placement_supported = false;
            notes.push(format!("{} I/O admission: {error}", device.name()));
        }
    }
}

/// GQA/SWA cache records and projection shards are partitioned, but the
/// head-split executor still keeps a whole router and layer norms per rank.
fn replicated_weights(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, placement: &cuteafd_loader_placement::placement::Placement) -> Vec<Waste> {
    if placement.items.len() < 2 { return Vec::new(); }
    // These are aliases inside the two target arenas, not extra payload owners.
    let bytes = checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.starts_with("model.layers.")
        && (tensor.meta.name.contains("layernorm") || tensor.meta.name.contains(".mlp.gate.")))
        .map(|tensor| tensor.meta.byte_length.max(256)).sum();
    if bytes == 0 { Vec::new() } else {
        vec![Waste { device: "rtx1".into(), what: "router and layer norms replicated under the head split".into(), bytes }]
    }
}

fn spark_recipe(input: &cuteafd_loader_plan::plan::PlanInput, ranks: usize)
    -> Result<cuteafd_loader_placement::plan::experts_core::SparkRecipe> {
    let tensors = input.expert_catalog()?.fp8().context("MiMo Spark expert headers")?;
    let cfg = MimoV2Config::from_hf(&input.checkpoint().config)?;
    use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
    let family = match (cfg.program_family()?, tensors.format()) {
        ("mimo", ExpertFormat::Mxfp4) => "mimof",
        (family, _) => family,
    };
    let format = match tensors.format() { ExpertFormat::Nvfp4 => "nvfp4", _ => "fp8" };
    // Coordinator images do not carry Spark packages; support comes from the
    // shared qualified recipe, never absence in the coordinator's local tree.
    Ok(cuteafd_loader_placement::plan::experts_core::spark_recipe(&format!("{family}:{format}"),
        tensors.shape().intermediate, ranks)?)
}

fn spark_experts(input: &cuteafd_loader_plan::plan::PlanInput, _options: &LayoutOptions,
    sparks: &mut [DeviceLayout], onboard: usize) -> Result<()> {
    if sparks.is_empty() { return Ok(()); }
    let checkpoint = input.checkpoint();
    let catalog = input.expert_catalog()?;
    let tensors = catalog.fp8().context("MiMo Spark expert headers")?;
    let cfg = MimoV2Config::from_hf(&checkpoint.config)?;
    let routed = cfg.dense.iter().enumerate().filter_map(|(layer, &dense)| (!dense).then_some(layer))
        .collect::<Vec<_>>();
    anyhow::ensure!(onboard <= routed.len(), "MiMo onboard exceeds routed layers");
    let remote = &routed[onboard..];
    let ranks = sparks.len();
    let recipe = spark_recipe(input, ranks)?;
    for spark in sparks {
        let slicing = recipe.slicing;
        let bytes = remote.iter().try_fold(0u64, |total, &layer| {
            let view = tensors.for_layer_metadata(layer)?;
            let bytes = crate::placement::families::mimo_v2::expert_layer_bytes(&view,
                ranks, spark.index as usize, slicing)?;
            total.checked_add(bytes).context("MiMo Spark expert bytes overflow")
        })?;
        let format = match slicing { cuteafd_loader_placement::formats::fp8_experts::Slicing::Padded => "native padded blocks",
            cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(_) => "native exact blocks" };
        spark.items.push(Item::new(Category::Experts, "routed_expert", format, bytes, Basis::Exact));
    }
    Ok(())
}

/// The bundled DFlash drafter directory, only when this launch serves it.
pub fn mimo_dflash_dir(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions)
    -> Option<std::path::PathBuf> {
    let dir = checkpoint.snapshot.join("dflash");
    (!options.mimo_drafter_disabled && dir.is_dir()).then_some(dir)
}

fn use_host_embedding(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions) -> bool {
    (options.host_embedding || (!options.force_gpu_embedding && options.rtx_bytes[0] <= 32 * GIB))
        && checkpoint.require_untied_embedding("model.embed_tokens.weight").is_ok()
}

pub(super) fn profile(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions,
    ranks: usize, spark_ranks: usize, rows: u64, concurrency: u64, context: u64,
    manifest: Option<&serde_json::Value>) -> Result<MimoCapacityProfiles> {
    let cfg = MimoV2Config::from_hf(&checkpoint.config)?;
    let mtp = selected_mtp(checkpoint, options);
    let qualified = default_policy(checkpoint, &cfg) == MimoDefaultPolicy::Fp8;
    let source = |name: &str| checkpoint.tensors.iter().find(|t| t.meta.name == name)
        .map(|t| if t.meta.dtype == cuteafd_core::DType::Bf16 && !qualified { R::Bf16 } else { R::Fp8 });
    let output_formats: std::collections::BTreeMap<_, _> = checkpoint.tensors.iter()
        .filter(|tensor| tensor.meta.name.ends_with(".self_attn.o_proj.weight"))
        .filter_map(|tensor| source(&tensor.meta.name).map(|format| (tensor.meta.name.clone(), format)))
        .collect();
    let fp8_output = output_formats.values().any(|&r| r == R::Fp8);
    let lanes = if options.prefill_lanes > 0 { options.prefill_lanes } else { prefill_shape(spark_ranks, None)?.waves } as usize;
    let rings = options.mimo_rings();
    let cache = crate::serving_capacity::mimo_cache_geometry(&cfg, cfg.layers, ranks, MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv }, selected_mtp(checkpoint, options))?;
    let dir = mimo_dflash_dir(checkpoint, options).unwrap_or_default();
    let draft = if mimo_dflash_dir(checkpoint, options).is_some() && dir.join("dflash_draft_model.safetensors").is_file() {
        Some(draft_config::DflashConfig::read(&dir)?)
    } else { None };
    let draft_mark = if options.mimo_prefix_draft && mimo_dflash_dir(checkpoint, options).is_some() {
        if let Some(draft) = &draft { draft.mark_bytes(if options.tp2_dflash { 2 } else { 1 }, options.mimo_draft_format())? }
        else if dir.join("config.json").is_file() {
            let config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
            cuteafd_loader_plan::plan::layout::mimo_draft_prefix_bytes_tp(&config, 1, rings, options.mimo_draft_format(), if options.tp2_dflash { 2 } else { 1 }).map_err(anyhow::Error::msg)?.0
        } else { 0 }
    } else { 0 };
    let mark = cache.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>() + draft_mark;
    let host_geom = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: cache.logical_unit_rows,
        page_bytes: cache.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: mark,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let host_total = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?.0;
    let host_active = options.prefix_entries("mimo_v2") > 0
        && host_geom.host_tier_active(options.host_cache_bytes, host_total, host_geom.chunk_bytes());
    let marks = options.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
        concurrency, options.prefix_entries("mimo_v2"), mark, options.mimo_prefix_mark_bytes, host_active));
    let decode = MimoDecodeCapacity::for_rows(options.decode_rows as usize)?;
    let graphs = decode_graph::graph_layout_for(&cfg, ranks, spark_ranks > 0, options.decode_graphs, decode)?;
    let mut runtime = Vec::new();
    for rank in 0..ranks {
        let mut additional = Vec::new();
        let mut resident_weights = cuteafd_loader_placement::placement::ResidentWeights::default();
        let mut weight_arenas = Vec::new();
        additional.extend(transport_reservations(&cfg, ranks, rank, rows as usize, lanes, spark_ranks,
            options.resolved_spark_reply_format(false), decode)?);
        if rank == 0 { additional.extend(sampling_reservations(cfg.vocab_size, decode)?); }
        if rank == 0 || options.tp2_dflash {
            if let Some(draft) = &draft {
                let sequences = options.mimo_draft_sequences().max(concurrency);
                let slots = draft_representation::mimo_draft_context_slots(sequences, rings, options.draft_context_slots);
                let mut capacity = draft_representation::MimoDraftCapacity::new(slots as usize, sequences as usize, draft.block)?;
                capacity.kv_cache = options.mimo_draft_format();
                let headers = cuteafd_loader_io::read_safetensors_metadata(&dir.join("dflash_draft_model.safetensors"))?;
                let costs = draft_rank_reservations_with(draft, &headers,
                    if options.mimo_draft_bf16 { draft_representation::MimoDraftRepresentation::Bf16Only }
                        else { draft_representation::MimoDraftRepresentation::Fp8Only }, capacity, rank,
                    if options.tp2_dflash { 2 } else { 1 }, |shape| draft_scratch_bytes(shape, options.physical_sms.unwrap_or_else(||
                        cuteafd_loader_placement::placement::inventory::ArchContext::for_device("sm_120", options.rtx_bytes[0]).sms) as usize))?;
                resident_weights = resident_weights.checked_add(costs.resident_weights)?;
                additional.extend(costs.steady);
                weight_arenas.push(costs.arena);

            }
            let local_mark = if options.tp2_dflash && draft_mark > 0 {
                (draft_mark - 8) / 2 + if rank == 0 { 8 } else { 0 }
            } else { draft_mark };
            additional.extend(draft_prefix_reservations(
                options.mimo_prefix_draft,
                cache.ranks[rank].retained_mark_bytes,
                local_mark,
                marks,
                if rank == 0 { rings } else { 0 },
            )?);
        }
        let workspaces = workspace_options(&cfg, ranks, rank, rows as usize, context as usize,
            lanes, spark_ranks > 0, options.mimo_expert_input, MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv }, mtp,
            MimoPrefillOutput::LastRow,
            fp8_output, decode, |name| {
                let Some(manifest) = manifest else { return Ok(0); };
                let program = manifest["programs"].as_array().context("PROGRAMS.json lacks programs")?
                    .iter().find(|p| p["name"].as_str() == Some(name))
                    .with_context(|| format!("MiMo requires program {name}"))?;
                Ok(program["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0))
            })?;
        additional.extend(graphs.reservations(rank)?);
        runtime.push(MimoRankRuntime { weight_arenas, resident_weights, device: rank as u32, workspaces,
            loading_additional: Vec::new(), additional });
    }
    let host_embedding = use_host_embedding(checkpoint, options);
    Ok(mimo_capacity_profiles(checkpoint, &cfg, MimoResidentOptions {
        layers: cfg.layers, coordinator_ranks: ranks, checkpoint_tp: checkpoint_tp(&checkpoint.snapshot)?,
        native_mtp_layers: mtp, gpu_embedding: !host_embedding, head_format: source("lm_head.weight").unwrap_or(R::Bf16), output_formats,
    }, &MimoCapacityOptions { checkpoint_max_context_tokens:
        cuteafd_loader_placement::serving_capacity::checkpoint_context_limit(&checkpoint.config)?
            .context("MiMo checkpoint lacks max_position_embeddings")?,
        max_context_tokens: context, rings, prefill_span_rows: resolved_prefill_span(options, rows)?, mark_slots: marks, kv_cache: MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv },
        ranks: runtime, host_prefix_bytes: 0 })?)
}

fn selected_mtp(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions) -> usize {
    let available = checkpoint.tensors.iter().filter_map(|tensor|
        tensor.meta.name.strip_prefix("model.mtp.layers.")?.split('.').next()?.parse::<usize>().ok())
        .max().map_or(0, |stage| stage + 1);
    options.native_mtp_layers.min(available)
}

fn offline_draft_packing(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions)
    -> Result<Vec<Vec<cuteafd_core::serving_capacity::MemoryReservation>>> {
    let ranks = if options.head_split { options.rtx_bytes.len().clamp(1, 2) } else { 1 };
    let Some(dir) = mimo_dflash_dir(checkpoint, options)
        .filter(|dir| dir.join("dflash_draft_model.safetensors").is_file()) else { return Ok(vec![vec![]; ranks]); };
    let draft = draft_config::DflashConfig::read(&dir)?;
    let sequences = options.mimo_draft_sequences().max(options.resolved_concurrency("mimo_v2"));
    let slots = draft_representation::mimo_draft_context_slots(sequences, options.mimo_rings(), options.draft_context_slots);
    let mut capacity = draft_representation::MimoDraftCapacity::new(slots as usize, sequences as usize, draft.block)?;
    capacity.kv_cache = options.mimo_draft_format();
    let packing = draft_rank_reservations_with(&draft, &cuteafd_loader_io::read_safetensors_metadata(&dir.join("dflash_draft_model.safetensors"))?,
        if options.mimo_draft_bf16 { draft_representation::MimoDraftRepresentation::Bf16Only }
            else { draft_representation::MimoDraftRepresentation::Fp8Only }, capacity, 0,
        if options.tp2_dflash { 2 } else { 1 }, |shape| draft_scratch_bytes(shape, options.physical_sms.unwrap_or_else(||
            cuteafd_loader_placement::placement::inventory::ArchContext::for_device("sm_120", options.rtx_bytes[0]).sms) as usize))?.packing;
    Ok((0..ranks).map(|rank| if rank == 0 || options.tp2_dflash { packing.clone() } else { vec![] }).collect())
}

#[allow(clippy::too_many_arguments)]
fn offline_host(checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &LayoutOptions, cfg: &MimoV2Config,
    ranks: usize, rows: u64, concurrency: u64, context: u64, media_cache: u64)
    -> Result<crate::placement::families::mimo_v2::admission::HostOwners> {
    let cache = crate::serving_capacity::mimo_cache_geometry(cfg, cfg.layers, ranks,
        MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv }, selected_mtp(checkpoint, options))?;
    let mut mark_bytes = cache.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>();
    if let Some(dir) = mimo_dflash_dir(checkpoint, options).filter(|_| options.mimo_prefix_draft) {
        if dir.join("config.json").is_file() {
            let config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
            mark_bytes += cuteafd_loader_plan::plan::layout::mimo_draft_prefix_bytes_tp(&config, 1, options.mimo_rings(), options.mimo_draft_format(), if options.tp2_dflash { 2 } else { 1 })
                .map_err(anyhow::Error::msg)?.0;
        }
    }
    let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: cache.logical_unit_rows,
        page_bytes: cache.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum(), mark_bytes, draft_bytes: 0, draft_page_bytes: 0 };
    let host = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
    let prefix_bytes = if options.prefix_entries("mimo_v2") == 0 || options.host_cache_bytes == Some(0) { 0 }
        else { geometry.resolve(options.host_cache_bytes, context, concurrency, host.0, geometry.chunk_bytes())
            .context("invalid MiMo host prefix geometry or quota")? };
    Ok(crate::placement::families::mimo_v2::admission::HostOwners {
        expert_input: options.mimo_expert_input,
        output: MimoPrefillOutput::LastRow,
        serving: true, scoring_rows: 64,
        decode: MimoDecodeCapacity::for_rows(options.decode_rows as usize)?,
        diagnostic_rows: rows.min(256) as usize, prefix_bytes, media_bytes: 0,
        // Serve adds the media quota to the base headroom (`with_media_headroom`).
        headroom: cuteafd_loader_placement::placement::reserve::host(host.0, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR).checked_add(media_cache).context("MiMo media headroom overflow")?,
    })
}

fn expert_costs(input: &cuteafd_loader_plan::plan::PlanInput, cfg: &MimoV2Config,
    options: &LayoutOptions, ranks: usize, spark_ranks: usize, rows: u64)
    -> Result<(Vec<Option<cuteafd_loader_placement::placement::ExpertCost>>, u64, [u64; 2], cuteafd_loader_placement::placement::Onboard)> {
    use cuteafd_loader_placement::{placement::Bytes2, placement::ExpertCost, placement::Onboard};
    use crate::{placement::families::mimo_v2::expert_layer_bytes, placement::families::mimo_v2::exact_package, placement::families::mimo_v2::package_directory, placement::families::mimo_v2::package_manifest};
    use cuteafd_loader_placement::formats::fp8_experts::Slicing;
    let catalog = input.expert_catalog()?;
    // The routed-expert scratch serves prefill and decode steps: the runtime's shared extent.
    let rows = crate::families::mimo_v2::decode_graph::MimoDecodeCapacity::for_rows(options.decode_rows as usize)?
        .prefill_extent(rows as usize) as u64;
    let routed = cfg.dense.iter().filter(|&&dense| !dense).count();
    let onboard = options.resolve_onboard(routed).unwrap_or(Onboard::Auto);
    let tensors = catalog.fp8().context("MiMo needs native FP8/MXFP4/NVFP4 expert headers")?;
    let lib = cuteafd_loader_placement::placement::inventory::image_lib(options.workspace_manifest.as_deref());
    let directory = package_directory(&lib, cfg, tensors.format(), ranks)?;
    let explicit = options.mimo_expert_manifest.as_deref();
    let path = explicit.map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| directory.parent().expect("package parent").join("manifest.json"));
    let metadata = if onboard.layers(routed) == Some(0) { None }
        else { package_manifest(&directory, explicit)? };
    let mut workspace = 0;
    let mut tp2_workspace = [0; 2];
    if let Some(metadata) = metadata.as_ref() {
        for rank in 0..ranks {
            let (path, slicing) = exact_package(&directory, tensors, ranks, rank);
            let layout = path.file_name().and_then(|name| name.to_str()).context("MiMo package layout")?;
            let info = &metadata["layouts"][layout];
            let expected_weights = match tensors.format() {
                cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Fp8Block128 => "fp8",
                cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp4 => "mxfp4",
                cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp8 => "mxfp8",
                cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Bf16 => "bf16",
                cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Nvfp4 => "nvfp4",
            };
            anyhow::ensure!(info["input"] == "bf16" && info["tp"].as_u64() == Some(ranks as u64)
                && info["hidden"].as_u64() == Some(cfg.hidden as u64)
                && info["experts"].as_u64() == Some(cfg.experts as u64)
                && info["top_k"].as_u64() == Some(cfg.topk as u64)
                && info["intermediate"].as_u64() == Some(cfg.moe_intermediate as u64)
                && info["slice"].as_u64() == Some(tensors.rank_width(ranks, rank, slicing)? as u64)
                && info["weights"].as_str().is_some_and(|weights| weights.starts_with(expected_weights)),
                "MiMo expert manifest does not serve the checkpoint BF16-input geometry: {layout}");
            let scratch = cuteafd_loader_placement::placement::inventory::fp8moe_scratch_bytes(metadata, layout, rows)?
                .context("MiMo expert manifest lacks selected capacity")?;
            if ranks == 2 {
                let output = rows.checked_mul(cfg.hidden as u64).and_then(|bytes| bytes.checked_mul(2))
                    .context("MiMo TP2 output overflow")?;
                tp2_workspace[rank] = scratch.checked_add(output).context("MiMo TP2 workspace overflow")?;
            } else { workspace = scratch; }
        }
    } else {
        anyhow::ensure!(spark_ranks > 0 && (onboard.layers(routed) == Some(0)
            || (onboard == Onboard::Auto && explicit.is_none())),
            "MiMo local experts need matching BF16 package manifest {}", path.display());
    }
    let costs = cfg.dense.iter().enumerate().map(|(layer, &dense)| -> anyhow::Result<_> {
        if dense { return Ok(None); }
        let view = tensors.for_coordinator().for_layer_metadata(layer)?;
        let supported = view.format() == tensors.format();
        let whole = Bytes2 { resident: expert_layer_bytes(&view, 1, 0, Slicing::Padded)?, staging: 0 };
        let half = if ranks == 2 {
            let bytes = |rank| -> anyhow::Result<_> {
                let (_, slicing) = exact_package(&directory, &view, 2, rank);
                Ok(Bytes2 { resident: expert_layer_bytes(&view, 2, rank, slicing)?, staging: 0 })
            };
            [bytes(0)?, bytes(1)?]
        } else { [Bytes2::default(); 2] };
        Ok(Some(ExpertCost { whole, half, tp2: ranks == 2 && supported,
            whole_supported: supported, spark_ok: spark_ranks > 0 }))
    }).collect::<anyhow::Result<Vec<_>>>()?;
    Ok((costs, workspace, tp2_workspace, onboard))
}

/// Admit the planner-selected rows exactly; only the shared reserve search retries.
#[allow(clippy::too_many_arguments)]
fn apply_resolved(input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions,
    devices: &mut Vec<DeviceLayout>, media_weights: &[cuteafd_loader_placement::placement::ResidentWeights],
    media_cache: u64, spark_ranks: usize, concurrency: u64,
    context: u64, manifest: Option<&serde_json::Value>)
    -> Result<(cuteafd_loader_placement::placement::Placement, cuteafd_loader_placement::placement::SparkWorkingSet,
        cuteafd_loader_plan::plan::SolvedPhaseLedger, cuteafd_core::memory_layout::HostLayout)> {
    let rows = options.prefill_unit_rows.context("MiMo prefill shape must be resolved before admission")?;
    apply_selected(input, options, devices, media_weights, media_cache, spark_ranks, rows, concurrency, context, manifest)
}

#[cfg(test)]
fn apply(input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions,
    devices: &mut [DeviceLayout], spark_ranks: usize, rows: u64, concurrency: u64,
    context: u64, manifest: Option<&serde_json::Value>) -> Result<cuteafd_loader_placement::placement::Placement> {
    let media = vec![cuteafd_loader_placement::placement::ResidentWeights::default(); devices.len()];
    apply_selected(input, options, devices, &media, 0, spark_ranks, rows, concurrency, context, manifest).map(|(placement, ..)| placement)
}

/// [`apply`], also returning the working set the solve selected (the Spark
/// layers, ranks and prefill lanes whose I/O the workers allocate).
#[allow(clippy::too_many_arguments)]
fn apply_selected(input: &cuteafd_loader_plan::plan::PlanInput, options: &LayoutOptions,
    devices: &mut [DeviceLayout], media_weights: &[cuteafd_loader_placement::placement::ResidentWeights], media_cache: u64,
    spark_ranks: usize, rows: u64, concurrency: u64,
    context: u64, manifest: Option<&serde_json::Value>)
    -> Result<(cuteafd_loader_placement::placement::Placement, cuteafd_loader_placement::placement::SparkWorkingSet,
        cuteafd_loader_plan::plan::SolvedPhaseLedger, cuteafd_core::memory_layout::HostLayout)> {
    use crate::{placement::families::mimo_v2::admission, placement::families::mimo_v2::admission::ProductionInput};
    use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::EmbeddingHome, placement::planner::Operation, placement::planner::PrefillShape};
    use cuteafd_loader_placement::placement::ResidentWeights;
    let checkpoint = input.checkpoint();
    let profiles = profile(checkpoint, options, devices.len(), spark_ranks, rows, concurrency, context, manifest)?;
    let no_spark = if spark_ranks == 0 { profiles.clone() }
        else { profile(checkpoint, options, devices.len(), 0, rows, concurrency, context, manifest)? };
    let probe = spark_intake_probe_bytes(spark_ranks > 0, std::env::var("CUTEAFD_SPARK_INTAKE").ok().as_deref())?;
    for device in devices.iter_mut() {
        device.items.retain(|i| matches!(i.category, Category::Tables | Category::Reserved | Category::Runtime)
            || i.group.starts_with("vision") || i.group.starts_with("audio"));
    }
    let cfg = MimoV2Config::from_hf(&checkpoint.config)?;
    let ranks = devices.len();
    anyhow::ensure!(media_weights.len() == ranks, "MiMo media owner/rank geometry");
    let resident_weights = profiles.resident_weights.iter().zip(media_weights)
        .map(|(&target, &media)| target.checked_add(media)).collect::<Result<Vec<_>, _>>()?;
    let (experts, expert_workspace, tp2_workspace, onboard) = expert_costs(input, &cfg, options, ranks, spark_ranks, rows)?;
    let lanes = if options.prefill_lanes > 0 { options.prefill_lanes } else { prefill_shape(spark_ranks, None)?.waves } as usize;
    let kv = MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv };
    let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(cuteafd_loader_placement::placement::planner::Context::resolve(context,
            (options.context_tokens > 0).then_some(options.context_tokens)),
        options.pool_tokens, profiles.steady.pool_unit_rows);
    facts.memory = profiles.steady.devices.iter().enumerate().map(|(rank, profile)| {
        let available_bytes = options.resolved_card_sample(rank).map_or(options.rtx_bytes[rank], |s| s.limit_bytes);
        cuteafd_loader_placement::placement::PoolMemory { available_bytes, bytes_per_unit: profile.pool_unit_bytes }
    }).collect();
    facts.target = options.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
    let prefill = PrefillShape { rows, waves: lanes as u64 };
    let operation = Operation::Serving;
    let embedding = if use_host_embedding(checkpoint, options) { EmbeddingHome::HostPinned }
        else { EmbeddingHome::Device(0) };
    let gpu_capacities = (0..ranks).map(|rank| {
        if let Some(sample) = options.resolved_card_sample(rank) {
            (sample.physical_bytes, sample.limit_bytes)
        } else {
            let bytes = options.rtx_bytes[rank];
            (bytes, bytes)
        }
    }).collect::<Vec<_>>();
    let gpu_baselines = devices.iter().enumerate().map(|(rank, device)| {
        if let Some(sample) = options.resolved_card_sample(rank) {
            let non_baseline: u64 = device.items.iter()
                .filter(|item| item.group != "sampled baseline")
                .map(|item| item.bytes)
                .sum();
            Baseline::Sampled {
                free: sample.free_bytes.saturating_sub(non_baseline),
                phase: cuteafd_loader_placement::placement::planner::Phase::Load,
                source: format!("earlier start ({})", sample.origin),
            }
        } else {
            Baseline::Forecast { occupied: device.used_bytes(),
                source: "retained checkpoint and media owners before the shared MiMo contract".into(),
                assumed: false }
        }
    }).collect();
    let mut budgets = admission::production_budgets(
        &gpu_capacities,
        &(0..ranks).map(|_| admission::device_headroom()).collect::<Vec<_>>(),
        gpu_baselines,
        cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?,
        options.spark_capacities(spark_ranks).into_iter().max().unwrap_or(0), spark_ranks)?;
    options.apply_spark_capacities(&mut budgets);
    let request = admission::production_request(cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)), options.pool_tokens, onboard, prefill,
        operation, ResidentWeights(options.weight_budget_bytes), options.spark_reply_formats);
    let input = ProductionInput {
        startup_probe_bytes: probe,
        expert_usage: options.expert_usage,
        blas_head: if checkpoint.tensors.iter().find(|t| t.meta.name == "lm_head.weight")
            .is_some_and(|t| t.meta.dtype == cuteafd_core::DType::Bf16)
            && default_policy(checkpoint, &cfg) != MimoDefaultPolicy::Fp8 { options.bf16_target_head }
            else { cuteafd_loader_placement::placement::planner::serving::BlasHead::Native },
        draft_head: mimo_dflash_dir(checkpoint, options).is_some(),
        cfg: &cfg, layers: cfg.layers, kv, mtp_stages: selected_mtp(checkpoint, options), context, pool,
        prefill, prefill_span_rows: resolved_prefill_span(options, rows)?, rings: options.mimo_rings(),
        lanes: lanes as u64, embedding, gpus: ranks, spark_ranks,
        experts, expert_workspace, tp2_workspace,
        spark: profiles.clone(), no_spark: no_spark.clone(),
        post_kv_additional: vec![vec![]; ranks], draft_packing: offline_draft_packing(checkpoint, options)?,
        host: offline_host(checkpoint, options, &cfg, ranks, rows, concurrency, context, media_cache)?,
        spark_reply_formats: options.spark_reply_formats,
        resident_weights, operation, budgets,
    };
    let mut prepared = input.prepare()?;
    match cuteafd_loader_placement::push_load::namespace(&checkpoint.snapshot) {
        Ok(_) => prepared.use_push(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
            && error.raw_os_error().is_none() && checkpoint.snapshot.exists() => {},
        Err(error) => return Err(error).context("MiMo SparkNest namespace discovery"),
    }
    let admitted = match prepared.admit(request) {
        Ok(admitted) => admitted,
        Err(error) => {
            // Failed plans still name the full fixed contract, not fictitious
            // free space left by returning before its storage was described.
            for (rank, device) in devices.iter_mut().enumerate() {
                let limit = options.resolved_card_sample(rank).map_or(options.rtx_bytes[rank], |s| s.limit_bytes);
                device.capacity_bytes = limit.saturating_sub(admission::device_headroom());
                for cost in &profiles.steady.devices[rank].reservations {
                    device.items.push(Item::new(reservation_category(&cost.name),
                        crate::placement::families::mimo_v2::reservation_group(&cost.name), "", cost.bytes, Basis::Formula));
                }
            }
            return Err(error.into());
        }
    };

    let ledger = cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved);
    let host = host_view(&admitted.solved, options, media_cache)?;
    let placement = admitted.placement;
    let working = admitted.spark;
    for (rank, device) in devices.iter_mut().enumerate() {
        let limit = options.resolved_card_sample(rank).map_or(options.rtx_bytes[rank], |s| s.limit_bytes);
        device.capacity_bytes = limit.saturating_sub(admission::device_headroom());
        device.items.extend(placement.items[rank].iter().cloned());
        device.kv_tokens = placement.pool_tokens;
    }
    Ok((placement, working, ledger, host))
}

/// The admitted host owners as the report's host ledger: a view of the one
/// solve, never a second admission. Serve carves the media cache from headroom.
fn host_view(solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan, options: &LayoutOptions, media_cache: u64)
    -> Result<cuteafd_core::memory_layout::HostLayout> {
    use cuteafd_loader_placement::placement::planner::Location;
    use cuteafd_core::memory_layout::ItemLifetime;
    let mut items = solved.items(Location::PINNED).map_err(anyhow::Error::from)?.into_iter()
        .filter(|item| item.category != Category::Prefix)
        .map(|item| item.with_lifetime(ItemLifetime::PostReadyReserve)).collect::<Vec<_>>();
    if media_cache > 0 {
        items.push(Item::new(Category::Embedding, "media/embedding-cache", "host quota", media_cache, Basis::Formula)
            .with_lifetime(ItemLifetime::PostReadyReserve));
    }
    let prefix = solved.items(Location::PINNED).map_err(anyhow::Error::from)?.iter()
        .filter(|item| item.category == Category::Prefix).map(|item| item.bytes).sum::<u64>();
    let (total, available) = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
    let budget = solved.budgets.iter().find(|budget| budget.locations.contains(&Location::PINNED))
        .context("MiMo host budget")?;
    let reserve = budget.headroom.saturating_sub(media_cache);
    cuteafd_core::memory_layout::HostLayout::new(total, available, reserve, prefix, items)
        .context("MiMo host ledger overflow")
}

use crate::placement::families::mimo_v2::reservation_category;


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_module_charge_excludes_dormant_mimo_records() {
        // Sixteen existing MiMo exports exactly fill one module allocation step.
        let installed = ["full_qkv_post", "full_qkv_post_kvint8", "swa_qkv_post", "swa_qkv_post_kvint8", "swa_qkv_post_kvfp8",
            "o_m64", "o_w8_m64", "ffn_m64", "full_qkv_projection_m64", "full_attention_decode_m64",
            "full_attention_kvint8_decode_m64", "swa_qkv_projection_m64", "swa_attention_decode_m64",
            "swa_attention_kvint8_decode_m64", "swa_attention_kvfp8_decode_m64", "o_m4096"];
        let legacy = MimoKvFormats::default();
        let mixed = MimoKvFormats { full: cuteafd_core::MimoServingKvLayout::Integer(cuteafd_core::GqaRowIntKvLayout::I8I4), ..legacy };
        for (base, ranks, family) in [("mimof", 1, "mimof"), ("mimop", 1, "mimop"), ("mimop", 2, "mimop2")] {
            let mut entries = installed.map(|suffix| serde_json::json!({"name": format!("{family}_{suffix}")})).to_vec();
            let charge = |entries: &[serde_json::Value], formats| runtime_charge(
                Some(&serde_json::json!({"programs": entries})), base, ranks, ranks - 1, 96 << 30, formats).bytes;
            let baseline = charge(&entries, legacy);
            if base == "mimof" {
                assert_eq!(baseline, crate::placement::families::mimo_v2::admission::FLASH_MIN_BASELINE_BYTES);
            }
            entries.push(serde_json::json!({"name": format!("{family}_full_qkv_post_kv_i4")}));
            assert_eq!(charge(&entries, mixed), baseline);
            entries.push(serde_json::json!({"name": format!("{family}_full_qkv_post_kv_i8_i4")}));
            assert_eq!(charge(&entries, legacy), baseline);
            assert_eq!(charge(&entries, mixed), baseline + 2 * MIB);
        }
    }

    use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
    use cuteafd_loader_plan::{plan::testing::*, plan::PlanInput};

    #[test]
    fn namespace_plan_admits_the_same_push_load_owners() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
        let dir = tempfile::tempdir()?;
        write_snapshot(dir.path(), &mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
        let input = PlanInput::from_checkpoint_with_families(Checkpoint::open(dir.path())?, crate::FAMILIES);
        let options = LayoutOptions { native_mtp_layers: 0, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![95 * GIB; 2], concurrency: 4, pool_tokens: Some(32768), ..Default::default() };
        let solve = || {
            let mut devices = (0..2).map(|index| DeviceLayout { kind: DeviceKind::Rtx, index,
                capacity_bytes: 95 * GIB, worker_budget_bytes: 0, items: vec![], kv_tokens: 0 }).collect::<Vec<_>>();
            apply_selected(&input, &options, &mut devices, &vec![Default::default(); 2], 0,
                4, 4096, 4, 32768, None).map(|(_, _, ledger, _)| ledger)
        };
        let mounted = solve()?;
        let path = std::ffi::CString::new(dir.path().as_os_str().as_encoded_bytes())?;
        let value = br#"{"me":"raptor"}"#;
        // SAFETY: the directory path, attribute name and value outlive setxattr.
        let status = unsafe { libc::setxattr(path.as_ptr(), c"user.sparknest.cluster".as_ptr(),
            value.as_ptr().cast(), value.len(), 0) };
        anyhow::ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
        let pushed = solve()?;
        let host_budget = pushed.budgets.iter().find(|budget| budget.locations.contains(&Location::PINNED))
            .context("host budget")?;
        let owned = |ledger: &cuteafd_loader_plan::plan::SolvedPhaseLedger, phase| ledger.phases.iter()
            .find(|row| row.budget == host_budget.id && row.phase == phase).unwrap().owned;
        assert_eq!(owned(&pushed, Phase::Load), owned(&mounted, Phase::Load));
        assert_eq!(owned(&pushed, Phase::Ready), owned(&mounted, Phase::Ready));
        Ok(())
    }

    #[test]
    fn planner_equals_runtime_admission_flash_pro_one_two_rtx() {
        for pro in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut config = if pro { mimo_pro_config() } else { mimo_flash_mopd_config() };
            config["max_position_embeddings"] = serde_json::json!(1 << 20);
            write_snapshot(dir.path(), &config, &if pro { mimo_pro_tensors() } else { mimo_flash_mopd_tensors() }, Some(if pro { 8 } else { 4 }));
            let checkpoint = Checkpoint::open(dir.path()).unwrap();
            let input = PlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
            let checkpoint = input.checkpoint();
            let cfg = MimoV2Config::from_hf(&config).unwrap();
            for swa in [cuteafd_core::MimoKvLayout::Bf16, cuteafd_core::MimoKvLayout::I8, cuteafd_core::MimoKvLayout::Fp8] {
                let kv = MimoKvFormats::legacy(cuteafd_core::MimoKvLayout::I8, swa);
                for ranks in [1, 2] {
                    for (graphs, expert_input) in [false, true].into_iter().flat_map(|graphs|
                        [MimoExpertInput::Fp8, MimoExpertInput::Bf16, MimoExpertInput::Bf16Decode]
                            .map(|input| (graphs, input))) {
                        let opts = LayoutOptions { native_mtp_layers: 0, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![95 * GIB; ranks], concurrency: 4,
                            pool_tokens: Some(32768), decode_graphs: graphs, mimo_swa_kv: swa.into(),
                            mimo_expert_input: expert_input, ..Default::default() };
                        let planned = profile(&checkpoint, &opts, ranks, 4, 4096, 4, 32768, None).unwrap();
                        let lanes = prefill_shape(6, None).unwrap().waves as usize;
                        let cache = crate::serving_capacity::mimo_cache_geometry(&cfg, cfg.layers, ranks, kv, 0).unwrap();
                        let mark_bytes = cache.ranks.iter().map(|r| r.retained_mark_bytes).sum();
                        let slots = cuteafd_core::prefix::mark_slots_with_host(4, opts.prefix_entries("mimo_v2"), mark_bytes, opts.mimo_prefix_mark_bytes, opts.host_cache_bytes != Some(0));
                        let graph = decode_graph::graph_layout(&cfg, ranks, true, graphs).unwrap();
                        let runtime = (0..ranks).map(|rank| {
                            let mut additional = transport_reservations(&cfg, ranks, rank, 4096, lanes, 4,
                                cuteafd_core::SparkReplyFormat::Bf16, MimoDecodeCapacity::M64).unwrap();
                            if rank == 0 { additional.extend(sampling_reservations(cfg.vocab_size, MimoDecodeCapacity::M64).unwrap()); }
                            additional.extend(graph.reservations(rank).unwrap());
                            MimoRankRuntime { weight_arenas: vec![], resident_weights: Default::default(), device: rank as u32, loading_additional: vec![], additional,
                                workspaces: workspace_options(&cfg, ranks, rank, 4096, 32768, lanes, true,
                                    opts.mimo_expert_input, kv, 0, MimoPrefillOutput::LastRow, false,
                                    MimoDecodeCapacity::M64, |_| Ok(0)).unwrap() }
                        }).collect();
                        let admitted = mimo_capacity_profiles(&checkpoint, &cfg, MimoResidentOptions {
                            layers: cfg.layers, coordinator_ranks: ranks, checkpoint_tp: if pro { 8 } else { 4 },
                            native_mtp_layers: 0, gpu_embedding: true, head_format: R::Bf16,
                            output_formats: (0..cfg.layers).map(|l| (format!("model.layers.{l}.self_attn.o_proj.weight"),
                                R::Bf16)).collect(),
                        }, &MimoCapacityOptions { checkpoint_max_context_tokens: 1 << 20, max_context_tokens: 32768,
                            rings: opts.mimo_rings(), prefill_span_rows: resolved_prefill_span(&opts, 4096).unwrap(), mark_slots: slots, kv_cache: kv, ranks: runtime, host_prefix_bytes: 0 }).unwrap();
                        let mut devices: Vec<_> = (0..ranks).map(|rank| DeviceLayout {
                            kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: 95 * GIB, worker_budget_bytes: 0,
                            items: vec![], kv_tokens: 0,
                        }).collect();
                        let placement = apply(&input, &opts, &mut devices, 4, 4096, 4, 32768, None).unwrap();
                        assert_eq!(placement.pool_tokens, 32768);
                        let waste = replicated_weights(checkpoint, &placement);
                        if ranks == 1 {
                            assert!(waste.is_empty());
                        } else {
                            let replica: u64 = checkpoint.tensors.iter().filter(|tensor|
                                tensor.meta.name.starts_with("model.layers.") &&
                                (tensor.meta.name.contains("layernorm") || tensor.meta.name.contains(".mlp.gate.")))
                                .map(|tensor| tensor.meta.byte_length.max(256)).sum();
                            assert!(replica > 0);
                            assert_eq!(waste.len(), 1);
                            assert_eq!(waste[0].bytes, replica);
                            assert_eq!(waste[0].device, "rtx1");
                        }
                        use crate::placement::families::mimo_v2::admission as production;
                        use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::EmbeddingHome, placement::planner::Operation, placement::planner::PrefillShape};
                        let prefill = PrefillShape { rows: 4096, waves: lanes as u64 };
                        let (experts, expert_workspace, tp2_workspace, onboard) =
                            expert_costs(&input, &cfg, &opts, ranks, 4, 4096).unwrap();
                        let probe = spark_intake_probe_bytes(true,
                            std::env::var("CUTEAFD_SPARK_INTAKE").ok().as_deref()).unwrap();
                        let mut budgets = production::production_budgets(&vec![(95 * GIB, 95 * GIB); ranks],
                            &(0..ranks).map(|_| production::device_headroom()).collect::<Vec<_>>(),
                            vec![Baseline::Forecast { occupied: 0, source: "empty fixture devices".into(), assumed: false }; ranks],
                            opts.host_memory.unwrap(), opts.spark_capacity(0), 4).unwrap();
                        opts.apply_spark_capacities(&mut budgets);
                        let runtime = production::ProductionInput {
                            startup_probe_bytes: probe,
                            blas_head: opts.bf16_target_head, draft_head: false,
                            expert_usage: opts.expert_usage, cfg: &cfg, layers: cfg.layers, kv,
                            mtp_stages: 0, context: 32768, pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(cuteafd_loader_placement::placement::planner::Context::automatic(32768), opts.pool_tokens,
                                admitted.steady.pool_unit_rows)).unwrap(), prefill,
                            prefill_span_rows: resolved_prefill_span(&opts, 4096).unwrap(), rings: opts.mimo_rings(),
                            lanes: lanes as u64, embedding: EmbeddingHome::Device(0), gpus: ranks, spark_ranks: 4,
                            experts, expert_workspace, tp2_workspace, spark: admitted.clone(),
                            no_spark: profile(checkpoint, &opts, ranks, 0, 4096, 4, 32768, None).unwrap(),
                            post_kv_additional: vec![vec![]; ranks],
                            draft_packing: offline_draft_packing(checkpoint, &opts).unwrap(),
                            host: offline_host(checkpoint, &opts, &cfg, ranks, 4096, 4, 32768, 0).unwrap(),
                            spark_reply_formats: opts.spark_reply_formats,
                            resident_weights: admitted.resident_weights.clone(), operation: Operation::Serving, budgets,
                        }.prepare().unwrap().admit(production::production_request(
                            cuteafd_loader_placement::placement::planner::Context::resolve(32768, None), opts.pool_tokens, onboard,
                            prefill, Operation::Serving, cuteafd_loader_placement::placement::ResidentWeights(opts.weight_budget_bytes),
                            opts.spark_reply_formats)).unwrap();
                        let (_, _, planned_ledger, _) = apply_selected(&input, &opts, &mut devices.clone(),
                            &vec![cuteafd_loader_placement::placement::ResidentWeights(0); ranks], 0, 4, 4096, 4, 32768, None).unwrap();
                        assert_eq!(planned_ledger.pool_policy, runtime.solved.pool_policy,
                            "MiMo public plan facts and runtime facts must resolve the same policy");
                        assert_eq!(runtime.placement.pool_tokens, placement.pool_tokens);
                        for rank in 0..ranks {
                            let blas = devices[rank].items.iter().filter(|item|
                                item.group.starts_with("cuBLAS handles:") || item.group.starts_with("BLAS device initialization"))
                                .map(|item| item.bytes).sum::<u64>();
                            assert_eq!(blas, u64::from(rank == 0) * (2 << 20));
                            assert_eq!(devices[rank].items, runtime.placement.items[rank],
                                "all physical owners, pro={pro}, ranks={ranks}, graphs={graphs}, rank={rank}");
                            let total = runtime.placement.items[rank].iter().map(|item| item.bytes).sum::<u64>();
                            assert_eq!(devices[rank].used_bytes(), total, "mapped planner items equal admission total");
                            assert_eq!(planned.steady.devices[rank].reservations, admitted.steady.devices[rank].reservations,
                                "pro={pro}, ranks={ranks}, graphs={graphs}, rank={rank}");
                            assert_eq!(planned.steady.devices[rank].pool_unit_bytes, admitted.steady.devices[rank].pool_unit_bytes);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires MiMo-V2.6-Flash-MOPD@2479e2d0 installed in the checkpoint test hub"]
    fn installed_flash_max_arena_charges_equal_runtime_recipe() -> Result<()> {
        use crate::{families::mimo_v2::resident::MimoResidentLayout, families::mimo_v2::weight_arena::MimoArenaLayouts, families::mimo_v2::weight_arena::dflash_arena_requests};
        use cuteafd_loader_placement::{placement::planner::allocation_granularity_forecast, placement::planner::Lifetime, placement::planner::Phase};
        let hub = std::env::var_os("CUTEAFD_CHECKPOINT_TEST_HUB").map(std::path::PathBuf::from)
            .unwrap_or_else(|| cuteafd_loader_io::default_hf_home().join("hub"));
        let snapshot = hub.join("models--XiaomiMiMo--MiMo-V2.6-Flash-MOPD/snapshots/2479e2d0029eca9a34cc7e7f55a121925f81908e");
        let input = PlanInput::from_checkpoint_with_families(Checkpoint::open(&snapshot)?, crate::FAMILIES);
        let checkpoint = input.checkpoint();
        let cfg = MimoV2Config::from_hf(&checkpoint.config)?;
        let qualified = default_policy(checkpoint, &cfg) == MimoDefaultPolicy::Fp8;
        let source = |name: &str| checkpoint.tensors.iter().find(|tensor| tensor.meta.name == name)
            .map(|tensor| if tensor.meta.dtype == cuteafd_core::DType::Bf16 && !qualified { R::Bf16 } else { R::Fp8 });
        for native in [0, 1] {
            let options = LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![95 * GIB; 2], head_split: true, tp2_dflash: true,
                native_mtp_layers: native, concurrency: 4, pool_tokens: Some(32768),
                onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), ..Default::default() };
            let profiles = profile(checkpoint, &options, 2, 4, 2752, 4, 32768, None)?;
            let resident = MimoResidentLayout::new(checkpoint, &cfg, &MimoResidentOptions {
                layers: cfg.layers, coordinator_ranks: 2, checkpoint_tp: checkpoint_tp(&snapshot)?,
                native_mtp_layers: native, gpu_embedding: true,
                head_format: source("lm_head.weight").unwrap_or(R::Bf16),
                output_formats: checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.ends_with(".self_attn.o_proj.weight"))
                    .filter_map(|tensor| source(&tensor.meta.name).map(|format| (tensor.meta.name.clone(), format))).collect(),
            })?;
            let layouts = MimoArenaLayouts::new(checkpoint, &resident)?;
            let draft = draft_config::DflashConfig::read(&snapshot.join("dflash"))?;
            // This is the live loader's selected mode, not the BF16 source dtype.
            let mode = if options.mimo_draft_bf16 { draft_representation::MimoDraftRepresentation::Bf16Only }
                else { draft_representation::MimoDraftRepresentation::Fp8Only };
            for rank in 0..2 {
                let mut runtime = vec![MimoWeightArena { kind: cuteafd_core::memory_layout::MemoryKind::Weights, layout: layouts.target[rank].clone().unwrap(), lifetime: Lifetime::RESIDENT }];
                if rank == 0 {
                    runtime.extend(layouts.mtp.iter().cloned().map(|layout| MimoWeightArena { kind: cuteafd_core::memory_layout::MemoryKind::DrafterWeights, layout, lifetime: Lifetime::RESIDENT }));
                }
                runtime.push(MimoWeightArena { kind: cuteafd_core::memory_layout::MemoryKind::DrafterWeights, layout: dflash_arena_requests(&draft, mode, rank, 2)?,
                    lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth } });
                assert_eq!(profiles.weight_arenas[rank], runtime);
                assert!(profiles.steady.devices[rank].reservations.iter().all(|owner|
                    !owner.name.starts_with("draft.weights.") && !owner.name.starts_with("model.") && !owner.name.starts_with("lm_head.")));
                let expected = runtime.iter().map(|arena| arena.layout.bytes() as u64).sum::<u64>();
                assert_eq!(profiles.resident_weights[rank].0, expected);
                for arena in &runtime {
                    let rows = arena.reservations()?;
                    assert_eq!(rows[0].bytes, arena.layout.bytes() as u64);
                    assert_eq!(rows[1].bytes, allocation_granularity_forecast(&[rows[0].bytes])?);
                    let before_draft = profiles.post_target_kv[rank].reservations.iter().any(|row| row.name == arena.layout.id());
                    assert_eq!(before_draft, arena.lifetime == Lifetime::RESIDENT);
                }
            }
            let mut devices = (0..2).map(|rank| DeviceLayout { kind: DeviceKind::Rtx, index: rank,
                capacity_bytes: 95 * GIB, worker_budget_bytes: 0, items: vec![], kv_tokens: 0 }).collect::<Vec<_>>();
            apply(&input, &options, &mut devices, 4, 2752, 4, 32768, None)?;
            for rank in 0..2 {
                let bytes = |group: &str| devices[rank].items.iter().filter(|item| item.group == group).map(|item| item.bytes).sum::<u64>();
                assert_eq!(bytes("weight arena"), profiles.resident_weights[rank].0);
                let tail = profiles.weight_arenas[rank].iter().map(|arena| allocation_granularity_forecast(&[arena.layout.bytes() as u64]).unwrap()).sum::<u64>();
                assert_eq!(bytes(cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP), tail);
                let total = profiles.steady.devices[rank].reservations.iter().map(|row| row.bytes).sum::<u64>()
                    + (32768 / profiles.steady.pool_unit_rows) * profiles.steady.devices[rank].pool_unit_bytes
                    + cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes(
                        crate::placement::families::mimo_v2::admission::startup_peak_live_streams()).unwrap();
                assert_eq!(devices[rank].used_bytes(), total, "one physical charge per arena");
                eprintln!("native={native} rank={rank} arena B={} tail={tail}", profiles.resident_weights[rank].0);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires installed MiMo-V2.6 Flash/Pro MOPD checkpoint headers"]
    fn installed_mimo_arena_charge_table() -> Result<()> {
        use crate::{families::mimo_v2::resident::MimoResidentLayout, families::mimo_v2::weight_arena::MimoArenaLayouts, families::mimo_v2::weight_arena::dflash_arena_requests};
        use cuteafd_loader_placement::placement::planner::allocation_granularity_forecast;
        use draft_representation::{MimoDraftCapacity, MimoDraftRepresentation};
        let hub = std::env::var_os("CUTEAFD_CHECKPOINT_TEST_HUB").map(std::path::PathBuf::from)
            .unwrap_or_else(|| cuteafd_loader_io::default_hf_home().join("hub"));
        for (family, revision) in [("Flash", "2479e2d0029eca9a34cc7e7f55a121925f81908e"),
            ("Pro", "adea8e2c5373181e5a973fa1ecb343cb31af214b")] {
            let snapshot = hub.join(format!("models--XiaomiMiMo--MiMo-V2.6-{family}-MOPD/snapshots/{revision}"));
            let checkpoint = Checkpoint::open(&snapshot)?;
            let cfg = MimoV2Config::from_hf(&checkpoint.config)?;
            let qualified = default_policy(&checkpoint, &cfg) == MimoDefaultPolicy::Fp8;
            let source = |name: &str| checkpoint.tensors.iter().find(|tensor| tensor.meta.name == name)
                .map(|tensor| if tensor.meta.dtype == cuteafd_core::DType::Bf16 && !qualified { R::Bf16 } else { R::Fp8 });
            let stages = checkpoint.tensors.iter().filter_map(|tensor|
                tensor.meta.name.strip_prefix("model.mtp.layers.")?.split('.').next()?.parse::<usize>().ok())
                .max().map_or(0, |stage| stage + 1);
            let draft = draft_config::DflashConfig::read(&snapshot.join("dflash"))?;
            for (ranks, native) in [1, 2].into_iter().flat_map(|ranks|
                (0..=stages).map(move |native| (ranks, native))) {
                let resident = MimoResidentLayout::new(&checkpoint, &cfg, &MimoResidentOptions {
                    layers: cfg.layers, coordinator_ranks: ranks, checkpoint_tp: checkpoint_tp(&snapshot)?,
                    native_mtp_layers: native, gpu_embedding: true,
                    head_format: source("lm_head.weight").unwrap_or(R::Bf16),
                    output_formats: checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.ends_with(".self_attn.o_proj.weight"))
                        .filter_map(|tensor| source(&tensor.meta.name).map(|format| (tensor.meta.name.clone(), format))).collect(),
                })?;
                let layouts = MimoArenaLayouts::new(&checkpoint, &resident)?;
                let print = |rank, scope: &str, old, layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout| -> Result<()> {
                    let bytes = layout.bytes() as u64;
                    let tail = allocation_granularity_forecast(&[bytes])?;
                    assert_eq!(layout.payload_bytes() as u64, old, "old payload recipe: {scope}");
                    eprintln!("charge|{family}|tp{ranks}|rank{rank}|{scope}|{old}|{bytes}|{tail}|{}|{}|no",
                        bytes + tail, (bytes + tail) as i64 - old as i64);
                    Ok(())
                };
                for rank in 0..ranks {
                    let old = |mtp| resident.ranks[rank].iter().filter(|owner| owner.name.starts_with("model.mtp.") == mtp)
                        .map(|owner| owner.bytes).sum::<u64>();
                    if native == 0 { print(rank, "target", old(false), layouts.target[rank].as_ref().unwrap())?; }
                    if rank == 0 {
                        if let Some(layout) = &layouts.mtp { print(rank, &format!("native-mtp{native}"), old(true), layout)?; }
                    }
                    if native != 0 { continue; }
                    for (label, mode) in [("dflash-fp8", MimoDraftRepresentation::Fp8Only),
                        ("dflash-bf16", MimoDraftRepresentation::Bf16Only)] {
                        // The old admission added these six aggregate payload fields, with no SM120 tail.
                        let weights = draft.for_tp(ranks)?.runtime_layout(mode, MimoDraftCapacity::new(4, 4, draft.block)?)?.weights;
                        let old = weights.bf16_values + weights.fp8_values + weights.fp8_scales
                            + weights.small_bf16 + weights.head_fp8_values + weights.head_fp8_scales;
                        print(rank, label, old, &dflash_arena_requests(&draft, mode, rank, ranks)?)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn selected_shape_preserves_explicit_pool_and_publishes_exact_units() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
        let input = PlanInput::from_checkpoint_with_families(Checkpoint::open(dir.path()).unwrap(), crate::FAMILIES);
        for rows in [1024, 2048, 2752] {
            let mut options = LayoutOptions { native_mtp_layers: 0, rtx_bytes: vec![95 * GIB], pool_tokens: Some(32768),
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), prefill_rows: rows, prefill_unit_rows: Some(rows), prefill_waves: 3, prefill_lanes: 3,
                concurrency: 4, ..Default::default() };
            let initial = vec![DeviceLayout { kind: DeviceKind::Rtx, index: 0,
                capacity_bytes: 95 * GIB, worker_budget_bytes: 0, items: vec![], kv_tokens: 0 }];
            let mut expected = initial.clone();
            let media = vec![cuteafd_loader_placement::placement::ResidentWeights::default()];
            let (placement, working, ..) = apply_selected(&input, &options, &mut expected,
                &media, 0, 4, rows, 4, 32768, None).unwrap();
            let mut actual = initial;
            let selected = apply_resolved(&input, &mut options, &mut actual,
                &media, 0, 4, 4, 32768, None).unwrap();
            assert_eq!(selected.0, placement);
            assert_eq!(selected.1, working);
            assert_eq!((options.prefill_unit_rows, options.prefill_waves), (Some(rows), 3));
            assert_eq!(actual[0].used_bytes(), expected[0].used_bytes());
            assert_eq!(actual[0].kv_tokens, 32768);
        }
    }

    #[test]
    fn recorded_inventory_pool_matches_runtime_admission() {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            use cuteafd_core::serving_capacity::{CapacityPolicy, DeviceMemory, resolve_capacity_with_startup_peaks};
            let dir = tempfile::tempdir().unwrap();
            write_snapshot(dir.path(), &mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
            let checkpoint = Checkpoint::open(dir.path()).unwrap();
            let input = PlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
            let checkpoint = input.checkpoint();
            for (total, baseline) in [(101_973_491_712u64, 586_416_128u64),
                (101_970_345_984, 586_416_128), (34_144_990_003, 596_901_888)] {
                let baseline = baseline + 35_651_584;
                let opts = LayoutOptions { native_mtp_layers: 0, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![total], concurrency: 4, ..Default::default() };
                let mut profile = profile(&checkpoint, &opts, 1, 2, 4096, 4, 1 << 20, None).unwrap();
                let cublas = cuteafd_loader_placement::placement::inventory::ArchContext::for_device("sm_120", total).cublas_bytes;
                profile.steady.devices[0].reservations.push(cuteafd_core::serving_capacity::MemoryReservation {
                    name: "runtime.cublas_first_gemm".into(), bytes: cublas,
                });
                // A drained startup probe does not remain in the serving headroom.
                let reserve = crate::placement::families::mimo_v2::admission::device_headroom();
                assert_eq!(reserve, cuteafd_core::memory_policy::MemoryPolicy::current().release_padding());
                profile.steady.devices[0].reserve_bytes = reserve;
                let pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_plan::plan::testing::pool_facts(
                    &[total], 1 << 20, None, profile.steady.pool_unit_rows, &[profile.steady.devices[0].pool_unit_bytes])).unwrap();
                let mut policy = pool.capacity_policy(4);
                policy.pool_tokens = None;
                let admitted = resolve_capacity_with_startup_peaks(policy, &profile.steady,
                    &[DeviceMemory { device: 0, total_bytes: total, baseline_free_bytes: total - baseline }],
                    &[]).unwrap();
                let mut devices = vec![DeviceLayout { kind: DeviceKind::Rtx, index: 0, capacity_bytes: total, worker_budget_bytes: 0,
                    items: vec![Item::new(Category::Runtime, "context+modules", "", baseline + cublas, Basis::Exact)], kv_tokens: 0 }];
                let pool = apply(&input, &opts, &mut devices, 2, 4096, 4, 1 << 20, None).unwrap().pool_tokens;
                assert_eq!(pool, admitted.allocated_gpu_kv_tokens, "recorded total {total}");
                assert_eq!(devices[0].capacity_bytes, total - reserve);
            }
                });
    }

    #[test]
    fn spark_residency_uses_the_worker_package_slice_policy() {
        use crate::placement::families::mimo_v2::expert_layer_bytes;
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_pro_config(), &mimo_pro_tensors(), Some(8));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let input = PlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
        let checkpoint = input.checkpoint();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&checkpoint.snapshot, crate::FAMILIES).unwrap();
        let tensors = catalog.fp8().unwrap();
        let options = LayoutOptions { native_mtp_layers: 0, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), workspace_manifest: Some(dir.path().join("share/PROGRAMS.json")),
            ..Default::default() };
        assert!(!cuteafd_loader_placement::placement::inventory::image_lib(options.workspace_manifest.as_deref()).exists());
        let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("mimop:fp8", 2048, 6).unwrap();
        assert_eq!(recipe.widths, [352, 352, 352, 352, 320, 320]);
        assert_eq!(recipe.required_layouts, ["tp6-w352", "tp6-w320"]);
        let mut sparks = (0..6).map(|rank| DeviceLayout {
            kind: DeviceKind::Spark, index: rank, capacity_bytes: 108 * GIB, worker_budget_bytes: 108 * GIB,
            items: vec![], kv_tokens: 0,
        }).collect::<Vec<_>>();
        spark_experts(&input, &options, &mut sparks, 0).unwrap();
        let (hidden, experts, intermediate) = (tensors.shape().hidden as u64,
            tensors.shape().experts as u64, tensors.shape().intermediate as u64);
        let mut padding = 0;
        for spark in &sparks {
            let rank = spark.index as usize;
            let logical = recipe.width_for_layer(rank, 1).unwrap() as u64;
            let stored = recipe.stored_width_for_layer(rank, 1).unwrap() as u64;
            let expected = experts * (3 * hidden * stored / 2 + 2 * stored * hidden / 32
                + hidden * stored.div_ceil(128) * 4);
            assert_eq!(spark.used_bytes(), expected, "rank {rank}");
            assert_eq!(spark.used_bytes(), expert_layer_bytes(&tensors.for_layer_metadata(1).unwrap(),
                6, rank, recipe.slicing).unwrap());
            // Gate/up padding and each down-scale row's independent u32 pitch.
            padding += experts * (3 * hidden * (stored - logical) / 2
                + 2 * (stored - logical) * hidden / 32
                + hidden * (stored.div_ceil(128) * 4 - logical / 32));
        }
        assert!(sparks[0].used_bytes() < sparks[4].used_bytes());
        let full = experts * (3 * hidden * intermediate / 2 + 3 * hidden * intermediate / 32);
        assert_eq!(sparks.iter().map(DeviceLayout::used_bytes).sum::<u64>(), full + padding);
    }

    #[test]
    fn spark_free_native_package_admits_all_experts_and_agentic_pool() {
        use cuteafd_loader_placement::placement::ExpertHome;
        for pro in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let config = if pro { mimo_pro_config() } else { mimo_flash_mopd_config() };
            let tensors = if pro { mimo_pro_tensors() } else { mimo_flash_mopd_tensors() };
            write_snapshot(dir.path(), &config, &tensors, Some(if pro { 8 } else { 4 }));
            let checkpoint = Checkpoint::open(dir.path()).unwrap();
            let input = PlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
            let checkpoint = input.checkpoint();
            let cfg = MimoV2Config::from_hf(&config).unwrap();
            for ranks in [1, 2] {
                let manifest = dir.path().join(format!("spark-free-tp{ranks}.json"));
                let mut options = LayoutOptions { native_mtp_layers: 0, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![32 * GIB; ranks],
                    head_split: ranks == 2, concurrency: 4,
                    mimo_expert_manifest: Some(manifest.clone()), ..Default::default() };
                let devices = || (0..ranks).map(|rank| DeviceLayout {
                    kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: 32 * GIB, worker_budget_bytes: 0,
                    items: vec![], kv_tokens: 0,
                }).collect::<Vec<_>>();
                assert!(apply(&input, &options, &mut devices(), 0, 4096, 4, 256 << 10, None).is_err(),
                    "Spark-free cannot fall back without its mandatory expert package");
                let scratch = match (pro, ranks) {
                    (true, 1) => 805_573_632, (true, _) => 604_247_040,
                    (false, 1) => 671_354_880, (false, _) => 470_028_288,
                };
                let layout = format!("tp{ranks}");
                std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"layouts": {layout: {
                    "input": "bf16", "tp": ranks, "hidden": cfg.hidden, "experts": cfg.experts,
                    "top_k": cfg.topk, "intermediate": cfg.moe_intermediate,
                    "slice": cfg.moe_intermediate / ranks, "weights": "mxfp4",
                    "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"capacities": [{"capacity": 4096, "scratch_bytes": scratch}]
                }}})).unwrap()).unwrap();
                let mut admitted = devices();
                let placement = apply(&input, &options, &mut admitted, 0, 4096, 4, 256 << 10, None).unwrap();
                assert_eq!(placement.onboard_layers, cfg.dense.iter().filter(|&&dense| !dense).count());
                assert!(placement.pool_tokens >= 256 << 10);
                for (layer, assignment) in placement.layers.iter().enumerate().filter(|(layer, _)| !cfg.dense[*layer]) {
                    assert_eq!(assignment.experts, if ranks == 2 { ExpertHome::RtxTp2 }
                        else { ExpertHome::RtxWhole { gpu: 0 } }, "layer {layer}");
                }
                assert!(admitted.iter().all(|gpu| gpu.used_bytes() <= gpu.capacity_bytes));
                options.rtx_bytes = vec![1 * GIB; ranks];
                assert!(apply(&input, &options, &mut devices(), 0, 4096, 4, 256 << 10, None).is_err(),
                    "Mandatory experts or the agentic pool floor must not silently shrink away");
            }
        }
    }

    #[test]
    fn native_mtp_charges_weights_rings_and_load_owners() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = mimo_flash_config();
        let mut tensors = mimo_flash_tensors();
        let mut mtp = tensors.iter().filter(|(name, ..)| name.starts_with("model.layers.0."))
            .cloned().map(|(name, dtype, shape)| (name.replace("model.layers.0.", "model.mtp.layers.0.")
                .replace("post_attention_layernorm", "pre_mlp_layernorm"), dtype, shape)).collect::<Vec<_>>();
        // MTP uses sliding attention's KV head count and sink, with a dense FFN.
        mtp.retain(|(name, ..)| !name.contains(".self_attn.k_proj.") && !name.contains(".self_attn.v_proj."));
        mtp.extend(tensors.iter().filter(|(name, ..)| name.starts_with("model.layers.1.self_attn.k_proj.")
            || name.starts_with("model.layers.1.self_attn.v_proj.") || name.ends_with("attention_sink_bias"))
            .cloned().map(|(name, dtype, shape)| (name.replace("model.layers.1.", "model.mtp.layers.0."), dtype, shape)));
        mtp.push(t("model.mtp.layers.0.eh_proj.weight", "BF16", &[4096, 8192]));
        for norm in ["enorm", "hnorm", "final_layernorm"] {
            mtp.push(t(format!("model.mtp.layers.0.{norm}.weight"), "BF16", &[4096]));
        }
        tensors.extend(mtp);
        write_snapshot(dir.path(), &cfg, &tensors, Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let mut options = LayoutOptions { native_mtp_layers: 0, mimo_drafter_disabled: true,
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() };
        let target = profile(&checkpoint, &options, 1, 4, 2752, 4, 32768, None).unwrap();
        options.native_mtp_layers = 1;
        let native = profile(&checkpoint, &options, 1, 4, 2752, 4, 32768, None).unwrap();
        assert!(native.resident_weights[0].0 > target.resident_weights[0].0);
        assert!(native.loading[0].reservations.iter().any(|owner| owner.name == "loading.mtp_state_before_target_kv"));
        let state = |profile: &MimoCapacityProfiles| profile.steady.devices[0].reservations.iter()
            .filter(|owner| owner.name == "state.active_rings").map(|owner| owner.bytes).sum::<u64>();
        assert!(state(&native) > state(&target));
    }

    #[test]
    fn flash_min_baseline_and_runtime_exclude_observer() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &cuteafd_loader_plan::plan::PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 2 },
            layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
            ..Default::default() }, crate::FAMILIES).unwrap();
        let tails = report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group == cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP)
            .map(|item| item.bytes).sum::<u64>();
        let blas = report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group.starts_with("BLAS device initialization"))
            .map(|item| item.bytes).sum::<u64>();
        assert_eq!(blas, 2 << 20);
        let ledger = report.phase_ledger.unwrap();
        let baseline = &ledger.budgets.iter().find(|b| b.id == "rtx0").unwrap().baseline;
        let cuteafd_loader_placement::placement::planner::Baseline::Forecast { occupied, .. } = baseline else { panic!("forecast") };
        assert_eq!(*occupied, 575 << 20);
        let ready = ledger.phases.iter().find(|row| row.budget == "rtx0"
            && row.phase == cuteafd_loader_placement::placement::planner::Phase::Ready).unwrap();
        let mappings = report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
            .map(|item| item.bytes).sum::<u64>();
        assert!(mappings > 0);
        let runtime = ready.opaque - tails - blas - mappings;
        assert_eq!(runtime, cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes(
            crate::placement::families::mimo_v2::admission::startup_peak_live_streams()).unwrap(),
            "the only unnamed runtime bytes are the measured driver stream slabs");
        let measured_baseline = 1_179_189_248u64 - 576_716_800;
        assert_eq!(measured_baseline, 602_472_448);
        assert_eq!(*occupied, measured_baseline.div_ceil(1 << 20) * (1 << 20));
    }

    #[test]
    fn driver_stream_slabs_are_named_once_per_rank() {
        use cuteafd_core::memory_layout::{Basis, DeviceKind};
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
        let slabs = cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes(
            crate::placement::families::mimo_v2::admission::startup_peak_live_streams()).unwrap();
        for (gpus, sparks) in [(1, 2), (1, 4), (2, 2), (2, 4)] {
            let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &cuteafd_loader_plan::plan::PlanOptions {
                placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: sparks },
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![95 * GIB; gpus], head_split: gpus == 2,
                    host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default()
                }),
                ..Default::default()
            }, crate::FAMILIES).unwrap();
            let layout = report.memory_layout.unwrap();
            let devices = layout.devices.iter().filter(|device| device.kind == DeviceKind::Rtx)
                .collect::<Vec<_>>();
            assert_eq!(devices.len(), gpus);
            for (rank, device) in devices.into_iter().enumerate() {
                let item = device.items.iter().find(|item|
                    item.group.starts_with("mimo/driver-stream-slabs")).unwrap();
                assert_eq!(item.bytes, slabs, "rank {rank}");
                assert_eq!(item.basis, Basis::Calibrated);
                assert!(item.group.starts_with(&format!("mimo/driver-stream-slabs/gpu{rank}")));
                assert!(!device.items.iter().any(|item|
                    item.group.contains("post-ready runtime growth")),
                    "the opaque post-ready allowance is gone");
            }
        }
    }

    #[test]
    fn backend_slots_and_scope_categories_match_allocators() {
        assert_eq!(peer_slots(prefill_shape(6, None).unwrap().waves as usize), 16);
        assert_eq!(peer_slots(prefill_shape(6, None).unwrap().waves as usize), 16);
        assert_eq!(reservation_category("prefill.step_inputs"), Category::Workspace);
        assert_eq!(reservation_category("state.prefill_kv_wide"), Category::Workspace);
        assert_eq!(reservation_category("prefill.scratch"), Category::Workspace);
        assert_eq!(reservation_category("decode.page_table"), Category::Workspace);
        assert_eq!(reservation_category("draft.fp8_scratch"), Category::Workspace);
    }
}

/// MiMo's bundled towers: FP32 vectors in the measured 4096-token native
/// ledger (fixed 4096-row GEMM staging and the 4 MiB BLAS workspace), and its
/// FP32 audio tower.
pub fn mimo_towers(report: &PlanReport, checkpoint: &cuteafd_loader_placement::plan::Checkpoint, hidden: u64) -> Towers {
    let source = vision_source_bytes(report);
    Towers { name: "MiMo", vision: Ok(if source > 0 {
        (1_458_170_944 + hidden.saturating_sub(4096) * 5120 * 2, mimo_scratch_bytes(hidden))
    } else { (0, 512 * MIB) }), v41: false, audio: fp32_audio_tower(checkpoint) }
}
