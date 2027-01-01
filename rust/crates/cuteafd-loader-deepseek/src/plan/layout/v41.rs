//! Native V4.1 allocation owners, shared with serving admission. CED layer
//! ownership is fixed; the shared planner chooses only the KV pool and the
//! local expert prefix from these facts.
pub use crate::placement::families::deepseek_v41::resident::*;
use cuteafd_loader_plan::plan::layout::*;
use cuteafd_loader_plan::plan::{Component, PlanReport, Status};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};
use anyhow::{ensure, Context, Result};
use crate::{placement::families::deepseek_v41::admission, placement::families::deepseek_v41::admission::Opaque, placement::families::deepseek_v41::admission::Owner, placement::families::deepseek_v41::admission::ProductionInput};
use cuteafd_loader_placement::{placement, placement::ArchContext, placement::Demand, placement::Onboard, placement::ResidentWeights, placement::SparkWorkingSet};
use crate::placement::families::deepseek_v41 as v41;
use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape};
use v41::DraftInventory;

const SPARK: SparkCharges = SparkCharges {
    wave_bytes: 21 * GIB / 10, basis: Basis::Estimated,
};

fn record_native_decode(report: &mut PlanReport, notes: &mut Vec<String>,
    decode: cuteafd_loader_placement::plan::fitq_decode::Decode) {
    if decode.int8() {
        report.exl3_decode = Some(cuteafd_loader_placement::plan::fitq_decode::Decision { decode, why_exact: None });
        let warning = v41::mul1_decode_warning();
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning);
    }
}

/// The drafter of a FITQ 2.0 target that drafts; `None` where the target supplies its own or nothing drafts.
fn open_drafter(target: &cuteafd_loader_placement::OfficialV41Catalog, dspark: bool, snapshot: Option<&std::path::Path>)
    -> Result<Option<cuteafd_loader_placement::OfficialV41Catalog>> {
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter;
    drafter::choose(target.snapshot(), target.fitq2().is_some(), dspark, drafter::Named { snapshot, ..Default::default() })?
        .map(|snapshot| drafter::open_for(target.config().text(), &snapshot)).transpose()
}

pub fn layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions) -> Result<MemoryLayout> {
    let checkpoint = input.checkpoint();
    // Units, waves and span come from the shared prefill policy and the
    // descriptor (two units in flight, one target pass per slot).
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&crate::plan::families::deepseek::DEEPSEEK_V41);
    // The reserve the units are cut from: explicit, else the standard one.
    // The launcher's serve argv carries it, so a pinned shape reports the
    // standard reserve it replaced. Reported before the shared prefill solve
    // so a refusal keeps it and the count selector never re-solves the shape.
    report.prefill_reserve_rows = Some(options.prefill_reserve_rows
        .unwrap_or(cuteafd_loader_placement::serving_capacity::prefill_waves::RESERVE_ROWS));
    let prefill = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, options, report.placement.spark_ranks(), limits)?;
    let mut shape = Shape::resolve(input, report, model, options, ShapePolicy {
        context: ContextPolicy::Checkpoint, prefill_rows: Some(prefill.unit_rows), all_native_stages: false,
    });
    shape.prefill_rows = prefill.unit_rows;
    report.prefill_span_rows = Some(prefill.span_rows);
    let ranks = options.rtx_bytes.len();
    ensure!((1..=2).contains(&ranks), "V4.1 requires one or two coordinator GPUs");
    // The 20/20 source and FFN owners remain whole. Only an explicit request
    // splits sparse attention and replicates its KV pages on the peer.
    let dual_attention = ranks == 2 && report.requested_attention == Some(placement::AttentionPlacement::Heads);
    ensure!(!dual_attention || options.head_split, "V4.1 heads requires peer access between the two coordinator GPUs");
    cuteafd_core::concurrency::validate("deepseek_v41", shape.concurrency)?;
    let rows = u64::from(cuteafd_core::coordinator_programs::v41_live_rows(
        u32::try_from(shape.prefill_rows)?).context("invalid V4.1 prefill rows")?);
    let dspark = shape.native_layers > 0;
    let host = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
    // The serving `MarkRule`: concurrency lanes, retained entries, `--prefix-cache-mark-mib`.
    let prefix_entries = options.prefix_entries("deepseek_v41");
    let v41_cache = crate::serving_capacity::deepseek_v41_cache_geometry(&checkpoint.config, ranks)?;
    let v41_host_geom = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: v41_cache.logical_unit_rows,
        page_bytes: v41_cache.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: v41_cache.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>()
            + if dspark { 3 * 128 * 528 } else { 0 },
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let host_cache_enabled = prefix_entries > 0
        && v41_host_geom.host_tier_active(options.host_cache_bytes, host.0, 256 << 20);
    let prefix_mark_bytes =
        crate::placement::families::deepseek_v41::resident::prefix_mark_bytes(dspark);
    let marks = options.prefix_slots.unwrap_or_else(|| {
        cuteafd_core::prefix::mark_slots_with_host(
            shape.concurrency,
            prefix_entries,
            prefix_mark_bytes,
            options.mimo_prefix_mark_bytes,
            host_cache_enabled,
        )
    });
    let host_off_marks = options.prefix_slots.unwrap_or_else(|| {
        cuteafd_core::prefix::mark_slots_with_host(
            shape.concurrency,
            prefix_entries,
            prefix_mark_bytes,
            options.mimo_prefix_mark_bytes,
            false,
        )
        .max(marks)
    });
    ensure!(marks <= 258 && host_off_marks <= 258, "V4.1 prefix slots exceed 2 * 128 retained turns + 2");
    // Immutable COW tails retain the configured conversations, independently of staging marks.
    let turns = if host_cache_enabled && marks > 0 { prefix_entries }
        else { marks.saturating_sub(2) / 2 };
    ensure!(!options.tp2_dspark_experts || (ranks == 2 && dspark),
        "--tp2-dspark-experts requires two RTX GPUs and dSpark");
    ensure!(!dspark || shape.native_layers == 3, "V4.1 dSpark retains all three stages");
    // The TP2 draft pair forks its peer rank's expert kernels onto GPU0's
    // stream inside the chain's GPU1 capture (shared/experts/rtx/draft/pair.rs).
    report.cross_device_graph_kernels = options.tp2_dspark_experts;
    let manifest = options.workspace_manifest.as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let directory = manifest.parent().context("V4.1 manifest has no parent")?;
    let fp8: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.join("V41_FP8_AOT.json"))
        .context("missing V4.1 native FP8 allocation manifest")?)?;
    let sms = options.coordinator_sms(0);
    let catalog = input.expert_catalog()?;
    // The catalog that supplies the draft tensors: the target's own, or a FITQ 2.0 target's drafter checkpoint.
    let external = open_drafter(catalog, dspark, options.v41_drafter_snapshot.as_deref())?;
    let draft_catalog = external.as_ref().unwrap_or(catalog);
    let exl3 = catalog.exl3().is_some();
    let fitq2_core = catalog.fitq2().is_some();
    if let Some(slots) = catalog.fitq2() {
        use cuteafd_loader_placement::plan::fitq_decode::Decision;
        options.fitq_decode.check_checkpoint(catalog.snapshot(), "deepseek_v41", catalog.trellis_codebook())?;
        let decode = options.fitq_decode.v41_fitq2();
        report.exl3_decode = Some(Decision { decode, why_exact: None });
        let programs = slots.routed_programs()?;
        let package = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", programs.class.menu())
            .replacen("exl3-v41-", "v41:exl3-", 1);
        let intermediate = catalog.routed_experts().intermediate;
        report.experts = Some(cuteafd_loader_plan::plan::family::ExpertContract {
            spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&package, intermediate),
            package, block: 128,
            local: Ok("V4.1 FITQ whole RTX or contiguous TP2 expert slots".into()),
        });
        if let Some(inventory) = &mut report.fitq2 {
            inventory.expert_tile_order = Some(cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor);
        }
    }
    let spark_ranks = report.placement.spark_ranks();
    let launch = v41::launch_prefill(catalog, options.fitq_prefill, options.decode_rows, spark_ranks)?;
    let programs = v41::owners::NativePrograms::new(&fp8, sms)?.with_core(catalog.exl3_core(), dspark, options.decode_rows.into())?
        .with_dual_attention(dual_attention)
        .with_prefill_precision(v41::dense_precision(launch));
    let mode = Fp8Head::for_catalog(catalog);
    let window_batch = ranks == 1 && std::env::var("CUTEAFD_WINDOW_BATCH").map_or(true, |v| v != "0");
    // The prefill slots, one storage set over their units; the resolved
    // decode lanes (one or two) at decode width.
    let lanes = options.decode_lanes;
    ensure!(matches!(lanes, 1 | 2), "V4.1 runs one or two decode lanes");
    let decode_rows = u64::from(options.decode_rows);
    let slots = usize::try_from(prefill.waves)?;
    let span = slots as u64 * rows;
    let weights = catalog_weights(catalog, &checkpoint.config, ranks, false)?;
    let mut devices = options.rtx_bytes.iter().enumerate().map(|(rank, &bytes)| DeviceLayout {
        kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: bytes, worker_budget_bytes: 0,
        items: weights[rank].clone(), kv_tokens: 0,
    }).collect::<Vec<_>>();
    let mut waste = Vec::new();
    let mut notes = vec![format!("resolved context {} tokens (checkpoint {})", shape.context_tokens, shape.checkpoint_context),
        "Native module residency: one measured allowance for every V4.1 start, separate from physical BLAS pools. The existing lazy graph reserve remains; diagnostic startup capture is uncharged and outside this inventory.".into(),
        "Spark host, wave residual and native runtime: Estimated pending qualified worker inventory; explicit rank I/O remains formula-derived.".into(),
        "Lazy graph/runtime growth is a typed post-ready reserve, not part of the ready residency claim.".into()];
    if let Some(drafter) = &external {
        notes.push(format!("dSpark drafter: {} (a checkpoint of its own; the package's BF16 copy is not read)",
            cuteafd_loader_placement::plan::checkpoint::companion::source_label(drafter.snapshot())));
    }
    if fitq2_core {
        notes.push(format!("V4.1 FITQ dense prefill uses {:?}. Routed prefill uses {} and decode uses {}.",
            v41::dense_precision(launch), launch.v41_fitq2_routed(), options.fitq_decode.v41_fitq2()));
    }
    if options.host_embedding || (options.rtx_bytes[0] <= 32 * GIB && !options.force_gpu_embedding) {
        place_host_embedding(report, checkpoint, &mut devices, &mut waste, &mut notes);
    }
    // Retained device weights are one preplanned arena per GPU, from the same
    // header recipe the loader allocates; the embedding joins GPU0's arena
    // only while it stays on the GPU. Planned layouts use the default (unsplit)
    // query/output projections, the only configuration the planner models.
    let gpu_embedding = devices[0].items.iter().any(|item| item.category == Category::Embedding);
    let target_layout = v41::weight_layout::TargetLayout::from_headers(
        catalog.tensors().iter().map(|tensor| &tensor.metadata), catalog.exl3_core(),
        (ranks == 2).then(|| std::array::from_fn(|layer| usize::from(layer >= 20))),
        gpu_embedding, mode, false, false)?;
    let read_package = || -> Result<serde_json::Value> {
        let bytes = std::fs::read(manifest).with_context(|| format!("reading the program manifest {}", manifest.display()))?;
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", manifest.display()))
    };
    let decode = if fitq2_core {
        let package = read_package()?;
        let decode = v41::owners::FitqDecode::resolve(catalog, options.fitq_decode, &package, &target_layout, decode_rows as usize)?
            .with_prefill(v41::dense_precision(launch), &package, &target_layout, catalog, rows as usize)?;
        programs.require_fitq2_target(&package, &target_layout, catalog.exl3_core(), rows as usize, decode_rows as usize)?;
        if catalog.fitq2().is_some_and(|f| !f.vision_fq6.is_empty())
            && report.vision != cuteafd_loader_plan::plan::MediaMode::Off
        {
            v41::owners::require_fitq2_vision_programs(&package, 9216)?;
        }
        decode
    } else {
        let modes = v41::launch_decode(catalog, options.fitq_decode, options.decode_rows, spark_ranks)?;
        record_native_decode(report, &mut notes, modes);
        v41::owners::FitqDecode::routed_only(modes)
    };
    let programs = programs.with_fitq_decode(decode.clone());
    let target = programs.target(decode_rows, lanes, span, rows, ranks, slots,
        shape.concurrency, mode, window_batch)?;
    for device in &mut devices { device.items.retain(|item| !v41::owners::is_arena_weight(item)); }
    let mut fixed = v41::owners::target_arena_demands(&target_layout);
    fixed.extend(devices.iter().flat_map(|d| d.items.iter().map(|i|
        Demand::new(d.index as u8, i.category, i.group.clone(), i.bytes, i.basis)
            .with_resident_weights(ResidentWeights(i.bytes)))));
    let mut startup: Vec<Owner> = Vec::new();
    if ranks == 1 {
        startup.push(Owner::from_demand(&v41::owners::vocabulary_load_phase(&target_layout.ranks[0], mode)?));
    }
    // The decode lanes' links, further slots' reduce outputs and the one prefill link.
    let transport = v41::owners::transports(decode_rows, u64::from(lanes),
        rows, spark_ranks, slots, options.resolved_spark_reply_format(false))?;
    let mut fixed = fixed;
    if options.drafter_bytes > 0 {
        fixed.push(Demand::new(0, Category::Drafter, "external drafter weights",
            options.drafter_bytes, Basis::Exact).with_resident_weights(ResidentWeights(options.drafter_bytes)));
    }
    let owners = v41::owners::TargetOwners::new(fixed, target, ranks, transport, marks)?;
    let routed = catalog.routed_experts().layers;
    let onboard = if spark_ranks == 0 { Onboard::Layers(routed) }
        else { options.resolve_onboard(routed).unwrap_or(Onboard::Auto) };
    // TP2 FFN storage binds an OwnerPair with a nonempty local prefix unless partial expert
    // caching populates paired TP2 halves across remote layers (`#1750`).
    if fitq2_core
        && ranks == 2
        && matches!(onboard, Onboard::Layers(0))
        && !options.expert_swap_boundary.is_enabled()
    {
        anyhow::bail!(cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::TP2_REQUIRES_LOCAL);
    }
    let swap_options = cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions {
        boundary: options.expert_swap_boundary,
        saved_use: options.saved_use.clone(),
        budget_bytes: None,
        ranking: None,
        prefill_on_card: options.expert_prefill_on_card,
    };
    v41::expert_cache::validate_v41_expert_swap(
        catalog,
        ranks,
        lanes,
        spark_ranks,
        onboard,
        &swap_options,
    )?;
    // With an explicitly empty local prefix, there is no RTX execution
    // bank. The solver still needs each layer's immutable placement facts.
    let (experts, workspace) = if fitq2_core && ranks == 1 && matches!(onboard, Onboard::Layers(0)) {
        (v41::expert_costs(catalog, ranks, 0)?, Vec::new())
    } else {
        v41::expert_inventory(catalog, manifest, rows, ranks, sms, slots, span, decode_rows, lanes, launch, decode.clone())?
    };
    let draft = dspark.then(|| -> Result<DraftInventory> {
        let resident = catalog_drafter_weights(draft_catalog, &checkpoint.config, ranks)?;
        let bytes = resident.iter().flatten().try_fold(0u64, |sum, owner|
            sum.checked_add(owner.bytes).context("V4.1 draft weight budget overflow"))?;
        let dense = v41::weight_layout::draft_layout(draft_catalog)?;
        let draft_marks = v41::resident::draft_prefix_arena_bytes(marks)?;
        // DRAFT_LENGTH only caps what is verified; the drafter loads its full native block.
        let runtime = v41::draft_runtime(draft_catalog, &programs, manifest, rows, decode_rows, shape.concurrency,
            u64::from(lanes), ranks, mode, options.tp2_dspark_experts)?;
        if exl3 {
            // The experts load through registered host pages, with no device staging.
            let whole = exl3_draft_expert_bytes(catalog, 1, 0)?;
            let mut draft = DraftInventory { resident: bytes, runtime, marks: draft_marks, dense: Some(dense),
                loading_experts: [whole, 0], loader_peak: [bytes, 0], expert_arenas: 1, ..Default::default() };
            if options.tp2_dspark_experts {
                let [peer, home] = [exl3_draft_expert_bytes(catalog, 2, 0)?, exl3_draft_expert_bytes(catalog, 2, 1)?];
                draft.resident = bytes.checked_sub(whole).context("V4.1 draft resident underflow")? + home;
                draft.peer_half = peer;
                draft.loading_experts = [home, peer];
                draft.loader_peak = [draft.resident, peer];
            }
            return Ok(draft);
        }
        let staging = draft_catalog.expert_staging(cuteafd_loader_placement::V41ExpertSelection::Dspark { stage: 0, expert: 0 })?.staging_bytes() as u64;
        let mut draft = DraftInventory { resident: bytes, runtime, marks: draft_marks,
            staging: [staging, 0], loading_experts: [3 * native_expert_bytes(128, 5120, 2304), 0],
            loader_peak: [bytes, 0], dense: Some(dense), expert_arenas: 3, ..Default::default() };
        if options.tp2_dspark_experts {
            let resident = if draft_catalog.mxfp4_scale_codes() {
                native_expert_bytes(128, 5120, 1152)
            } else { v41::resident_bytes(5120, 1152, 128, false)? } * 3;
            let full = if draft_catalog.mxfp4_scale_codes() {
                native_expert_bytes(128, 5120, 2304)
            } else { v41::resident_bytes(5120, 2304, 128, false)? } * 3;
            draft.resident = bytes.checked_sub(full).context("V4.1 draft resident underflow")? + resident;
            draft.peer_half = resident;
            let peer_staging = draft_catalog.expert_staging(cuteafd_loader_placement::V41ExpertSelection::DsparkTp2 {
                stage: 0, expert: 0, rank: 0 })?.staging_bytes() as u64;
            draft.staging = [staging, peer_staging];
            draft.loading_experts = [resident; 2];
            draft.loader_peak = [draft.resident.max(resident + staging), resident + peer_staging];
        }
        Ok(draft)
    }).transpose()?;
    let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(cuteafd_loader_placement::placement::planner::Context::resolve(shape.context_tokens,
            (options.context_tokens > 0).then_some(options.context_tokens)), options.pool_tokens, 512);
    let geometry = crate::serving_capacity::deepseek_v41_cache_geometry(&checkpoint.config, ranks)?;
    facts.memory = geometry.ranks.iter().zip(&options.rtx_bytes).map(|(rank, &available_bytes)|
        cuteafd_loader_placement::placement::PoolMemory { available_bytes, bytes_per_unit: rank.persistent_unit_bytes }).collect();
    facts.target = options.target_pool_tokens;
    facts.encoding_limit = Some((131_072u64.saturating_sub(shape.concurrency + 2 * turns)) * 512);
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
    pool.validate_explicit()?;
    let context = shape.context_tokens;
    // Probe Auto with every expert remote, then price the solved suffix below.
    let probe_layers = onboard.layers(routed).unwrap_or(0);
    let mut working = SparkWorkingSet { rtx_layers: Vec::new(),
        spark_layers: admission::spark_expert_layers(catalog, probe_layers).collect(),
        spark_ranks, prefill_lanes: slots as u64 };
    let links = admission::V41SparkLinks::for_placement(catalog, probe_layers, lanes, options.decode_rows);
    let endpoints = match links.endpoints(u32::try_from(rows)?).as_slice() {
        [d, p] => SparkLinks::Split([*d, *p]),
        [d, e, p] => SparkLinks::DualDecode([*d, *e, *p]),
        _ => anyhow::bail!("invalid V4.1 decode lane count {lanes}"),
    };
    let mut spark_waste = Vec::new();
    // Preserve the provisional encoder headroom, but only let the solved
    // expert suffix below commit native rank manifest and geometry failures.
    let mut sparks = if model.admits_expert_packages() && matches!(onboard, Onboard::Auto) {
        spark_devices(&mut report.clone(), model, input, options, SPARK, &working,
            endpoints, &mut Vec::new(), &mut Vec::new())
    } else {
        spark_devices(report, model, input, options, SPARK, &working,
            endpoints, &mut spark_waste, &mut notes)
    };
    // Ready-resident owners and the two typed per-GPU reserves. The pool bytes
    // and the routed-expert arenas are separate contract components.
    let mut physical = owners.fixed.iter().map(Owner::from_demand).collect::<Vec<_>>();
    let mut reserves = Vec::new();
    // Report missing routed and draft packages before dense trellises on legacy EXL3.
    if exl3 && !fitq2_core {
        programs.require_trellis_programs(&read_package()?)?;
    }
    let mut cards = Vec::with_capacity(ranks);
    for (gpu, &total) in options.rtx_bytes.iter().enumerate() {
        let arch = ArchContext::coordinator(total, None);
        let ceiling = total;
        devices[gpu].capacity_bytes = ceiling;
        devices[gpu].items.clear();
        cards.push((total, ceiling));
        for (bytes, source) in [(arch.context_bytes, "CUDA context"), (admission::MODULE_BYTES, "V4.1 native modules")] {
            reserves.push(Opaque { location: Location::coordinator(gpu as u8), bytes, basis: Basis::Calibrated,
                lifetime: Lifetime::RESIDENT, source: source.into(), physical: true });
        }
        reserves.push(admission::graph_allowance(ranks, gpu, lanes, options.decode_rows, options.decode_graphs,
            options.decode_graph_buckets)?);
    }
    if let Some(draft) = &draft {
        startup.extend(owners.draft_load_phases(draft)?.iter().map(Owner::from_demand));
    }
    let swap_view = if swap_options.boundary.is_enabled() {
        Some(
            checkpoint
                .view
                .as_ref()
                .or_else(|| catalog.selected_view())
                .context("V4.1 EXPERT_SWAP_BOUNDARY requires a FITQ 2.0 CheckpointView")?,
        )
    } else {
        None
    };
    let swap_workspaces = if swap_options.boundary.is_enabled() {
        let zero_ws = v41::expert_cache::v41_fitq2_partial_workspace_requests_for_gpus(
            catalog,
            manifest,
            rows,
            span,
            slots,
            decode_rows,
            lanes,
            0,
            ranks,
            sms,
            launch,
            &decode,
        )?;
        let pos_ws = v41::expert_cache::v41_fitq2_partial_workspace_requests_for_gpus(
            catalog,
            manifest,
            rows,
            span,
            slots,
            decode_rows,
            lanes,
            1,
            ranks,
            sms,
            launch,
            &decode,
        )?;
        Some((zero_ws, pos_ws))
    } else {
        None
    };
    let zero_partial_floor = if fitq2_core && ranks == 2 && swap_options.boundary.is_enabled() {
        let view = swap_view.context("missing V4.1 FITQ 2.0 CheckpointView for partial floor")?;
        let (zero_ws, _) = swap_workspaces.as_ref().expect("swap workspaces");
        v41::expert_cache::v41_tp2_zero_partial_floor_contract(
            view,
            usize::try_from(decode_rows)?,
            spark_ranks,
            &zero_ws.1,
            zero_ws.2,
            &swap_options,
        )?
        .map(|(contract, _)| contract)
    } else {
        None
    };
    if fitq2_core
        && ranks == 2
        && swap_options.boundary.is_enabled()
        && matches!(onboard, Onboard::Layers(0))
        && zero_partial_floor.is_none()
    {
        anyhow::bail!(
            "V4.1 FITQ TP2 FFN execution with RTX_EXPERT_LAYERS=0 and EXPERT_SWAP_BOUNDARY={} \
             cannot fit even a single partial expert within the configured partial cache budget",
            swap_options.boundary
        );
    }
    let onboard_minimum = usize::from(
        ranks == 2
            && !matches!(onboard, Onboard::Layers(0))
            && !(fitq2_core && swap_options.boundary.is_enabled() && zero_partial_floor.is_some()),
    );
    // Encoders are enumerated against the pre-solve hardware; the shared solve
    // keeps the first candidate whose whole placement fits every phase.
    let towers = v41_towers(report);
    let vision_arena = if report.vision == cuteafd_loader_plan::plan::MediaMode::Off {
        None
    } else if catalog.fitq2().is_some_and(|f| !f.vision_fq6.is_empty()) {
        Some(v41::weight_layout::vision_layout_from_catalog(catalog)?)
    } else {
        match towers.vision {
            Ok((weights, _)) if weights > 0 => Some(v41::weight_layout::vision_layout_from_catalog(catalog)?),
            Ok(_) => None,
            Err(reason) => anyhow::bail!("bundled vision tower unavailable: {reason}"),
        }
    };
    let (vision_weights, vision_scratch) = if let Some(arena) = &vision_arena {
        (u64::try_from(arena.payload_bytes())?, v41::resident::vision_scratch_bytes_for_catalog(catalog)?)
    } else {
        (0, 0)
    };
    let encoders = encoder_candidates(report, options, &devices[..ranks], &sparks,
        vision_weights, vision_scratch);
    if encoders.is_empty() { anyhow::bail!("requested bundled encoder has no executable device"); }
    let header_refs = checkpoint.tensors.iter().map(|tensor| &tensor.meta).collect::<Vec<_>>();
    let prefill_shape = PrefillShape { rows, waves: slots as u64 };
    let prefix_enabled = options.host_cache_bytes != Some(0) && turns > 0;
    let host_cache_mode = options.host_cache_placement;
    let engram_placement = options.engram_placement;
    let engram_warm = options.engram_warm;
    let preload_policy = options.mapped_scale_preload;
    let preload_budget = options.mapped_scale_host_budget_bytes;
    if engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Spark && exl3 {
        anyhow::bail!(cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::SPARK_ENGRAM_UNSUPPORTED);
    }
    if engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Spark && engram_warm {
        anyhow::bail!("ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on");
    }
    if engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Spark {
        if let Some(preload_cap_bytes) = preload_policy.explicit_nonzero_cap_bytes() {
            return Err(admission::SparkEngramPreloadConflict { preload_cap_bytes }.into());
        }
    }
    let spark_host_cache_explicit =
        host_cache_mode == cuteafd_core::remote_arena::HostCachePlacementMode::Spark;
    if spark_host_cache_explicit {
        ensure!(
            spark_ranks > 0,
            "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
        );
        ensure!(
            prefix_enabled,
            "HOST_CACHE_PLACEMENT=spark requires an enabled prefix host cache quota and nonzero prefix_cache_entries"
        );
    }
    let host_embedding_bytes: u64 = if notes.iter().any(|note| note.starts_with("embedding placement: host")) {
        let bytes = checkpoint.tensors.iter().filter(|tensor| tensor.meta.name == "embed.weight")
            .map(|tensor| tensor.meta.byte_length).sum();
        physical.push(Owner::host(Category::Embedding, "embedding", bytes).at(Location::PINNED));
        bytes
    } else {
        0
    };
    let budgets = admission::production_budgets(&cards, cuteafd_loader_placement::placement::reserve::gpu("deepseek_v41"), Some(host), 0,
        &options.spark_capacities(spark_ranks))?;
    let expert_usage_host_bytes =
        admission::v41_expert_usage_host_bytes(&checkpoint.config, ranks, options.expert_usage)?;
    let request = admission::production_request(cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)), options.pool_tokens, onboard,
        prefill_shape,
        Operation::Serving,
        options.weight_budget_bytes, options.spark_reply_formats);
    let media_cache_bytes = options.media_cache_bytes.unwrap_or(0);
    let blas = v41::owners::blas_owners(ranks,
        if mode.target() { cuteafd_loader_placement::placement::planner::serving::BlasHead::Native }
        else { options.bf16_target_head }, dspark)?;
    let vision_extent = vision_arena.as_ref().map_or(0, |layout| layout.bytes() as u64);

    let solve_v41 = |host_facts: &admission::HostFacts,
                     candidate_encoders: Vec<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
                     pool_override: Option<cuteafd_loader_placement::placement::PoolPolicy>,
                     onboard_minimum_override: Option<usize>,
                     onboard_override: Option<Vec<usize>>,
                     request_override: Option<cuteafd_loader_placement::placement::planner::Request>,
                     partial_contract: Option<&v41::expert_cache::V41PartialCacheContract>,
                     use_zero_floor: bool|
     -> Result<admission::AdmittedV41> {
        let mut owners_vec = physical.clone();
        let mut startup_vec = startup.clone();
        let mut draft_opt = draft.clone();
        let target_marks = options.prefix_slots.unwrap_or_else(|| {
            admission::prefix_mark_slots_for_decision(
                shape.concurrency,
                prefix_entries,
                prefix_mark_bytes,
                options.mimo_prefix_mark_bytes,
                host_cache_enabled,
                &host_facts.host_cache_decision,
            )
        });
        admission::upgrade_prefix_mark_owners(
            &mut owners_vec,
            &mut startup_vec,
            draft_opt.as_mut(),
            ranks,
            marks,
            target_marks,
        )?;
        owners_vec.extend(host_facts.owners.clone());
        let mut allowances_vec = reserves.clone();
        allowances_vec.extend(host_facts.estimates.clone());
        let mut prepared = ProductionInput {
            blas: blas.clone(),
            expert_usage: options.expert_usage,
            config: &checkpoint.config,
            gpus: ranks,
            context,
            pool: pool_override.unwrap_or_else(|| pool.clone()),
            prefill: prefill_shape,
            concurrency: shape.concurrency,
            retained_turns: turns,
            replicated: dual_attention,
            spark_ranks,
            onboard_minimum: onboard_minimum_override.unwrap_or(onboard_minimum),
            onboard_counts: onboard_override.or_else(|| onboard.layers(routed).map(|layers| vec![layers])),
            experts: experts.clone(),
            workspace: workspace.clone(),
            owners: owners_vec,
            weight_arenas: target_layout.ranks.clone(),
            startup: startup_vec,
            allowances: allowances_vec,
            streams: Some(v41::streams::ServingStreams {
                gpus: ranks, decode_lanes: u64::from(lanes), prefill_slots: slots as u64, sparks: spark_ranks > 0,
                draft_lanes: if draft_opt.is_some() { u64::from(lanes).min(shape.concurrency) } else { 0 },
                draft_pair: options.tp2_dspark_experts, dual_attention, projections: Default::default(), vision: None,
                host_cache: host_facts.prefix_bytes > 0, expert_usage: options.expert_usage,
            }),
            draft: draft_opt,
            encoders: Vec::new(),
            media_cache_bytes: 0,
            resident_weight_limit: options.weight_budget_bytes,
            spark_reply_formats: options.spark_reply_formats,
            operation: Operation::Serving,
            budgets: budgets.clone(),
        }.prepare()?;
        prepared.recipe.encoders = candidate_encoders;
        prepared.recipe.vision_arena = vision_arena.clone();
        prepared.recipe.media_cache_bytes = media_cache_bytes;
        if let Some(contract) = partial_contract {
            prepared = prepared.with_partial_expert_cache(contract.clone());
        } else if use_zero_floor && zero_partial_floor.is_some() {
            prepared = prepared.with_zero_partial_floor(zero_partial_floor.clone());
        }
        Ok(prepared.admit(request_override.unwrap_or_else(|| request.clone()))?)
    };

    // Reuse the daemon's two-step probe-then-refine pattern without changing the shared solver
    // (Review #1714 condition #3):
    // 1. Solve with Local host facts to determine the admitted encoder placement and RTX
    //    onboarding count.
    // 2. Compute exact per-rank Spark leftovers via the ONE shared `v41_spark_leftover_bytes`
    //    (including exact Spark vision tower deduction on hosting ranks and capped carveout),
    //    evaluate RemoteArena HostFacts using the ONE shared `evaluate_spark_engram_candidate`
    //    policy, and re-solve once with the admitted encoder pinned.
    let fitq2_manifest = checkpoint
        .view
        .as_ref()
        .and_then(|view| view.fitq2())
        .or_else(|| catalog.selected_view().and_then(|view| view.fitq2()));
    let engram_row_bytes = admission::engram_row_bytes_for_checkpoint(&header_refs, fitq2_manifest)?;
    let (policy_commit, spark_engram_unavailable_reason) =
        admission::evaluate_spark_engram_candidate(
            engram_placement,
            engram_row_bytes,
            catalog.exl3().is_some(),
            spark_ranks,
        );
    let spark_engram_commit = policy_commit.as_ref();
    let min_rtx_bytes = options.rtx_bytes.iter().copied().min().unwrap_or(0);
    let base_extra_host_bytes = host_embedding_bytes.saturating_add(expert_usage_host_bytes);
    let probe_host = admission::HostFacts::prepare_onboarding_probe(
        &checkpoint.config,
        &header_refs,
        fitq2_manifest,
        prefill_shape,
        links,
        ranks,
        spark_ranks,
        context,
        shape.concurrency,
        dspark,
        options.host_cache_bytes,
        prefix_enabled,
        256 << 20,
        host,
        preload_policy,
        preload_budget,
        base_extra_host_bytes,
        host_cache_mode,
        engram_placement,
    )?;
    let probe_admitted = solve_v41(&probe_host, encoders.clone(), None, None, None, None, None, true)?;
    let encoder = cuteafd_loader_plan::plan::encoder::admitted(&encoders, &probe_admitted.solved).context("missing admitted encoder")?;
    let spark_capacity_parts = options.spark_capacity_parts(spark_ranks);
    let spark_vision_for_encoder =
        |enc: &cuteafd_loader_plan::plan::encoder::EncoderPlacement| -> Result<Vec<u64>> {
            let mut per_rank = vec![0u64; spark_ranks];
            let vision_spark_ranks = enc.spark_ranks();
            if !vision_spark_ranks.is_empty() {
                let vision_bytes = admission::v41_spark_vision_bytes_from_catalog(catalog)?;
                debug_assert_eq!(vision_bytes, vision_extent.saturating_add(enc.scratch));
                for rank in vision_spark_ranks {
                    if rank < spark_ranks {
                        per_rank[rank] = vision_bytes;
                    }
                }
            }
            Ok(per_rank)
        };
    let spark_vision_per_rank = spark_vision_for_encoder(&encoder)?;
    let spark_io_for_onboard = |onboard_layers: usize| -> Result<u64> {
        let spark_layers: Vec<usize> = admission::spark_expert_layers(catalog, onboard_layers).collect();
        if spark_layers.is_empty() {
            Ok(0)
        } else {
            let rings = cuteafd_loader_placement::serving_capacity::configured_spark_rings()?;
            admission::V41SparkLinks::for_placement(catalog, onboard_layers, lanes, options.decode_rows)
                .ring_bytes(u32::try_from(rows)?, rings)
        }
    };
    let compute_spark_leftovers_for =
        |onboard_layers: usize, vision_per_rank: &[u64]| -> Result<Vec<u64>> {
            if spark_ranks == 0 {
                return Ok(Vec::new());
            }
            let spark_layers: Vec<usize> =
                admission::spark_expert_layers(catalog, onboard_layers).collect();
            let spark_io_bytes = spark_io_for_onboard(onboard_layers)?;
            admission::v41_spark_leftover_bytes(
                catalog,
                &spark_capacity_parts,
                &spark_layers,
                slots as u64,
                spark_io_bytes,
                vision_per_rank,
            )
        };
    let compute_spark_leftovers =
        |onboard_layers: usize| compute_spark_leftovers_for(onboard_layers, &spark_vision_per_rank);
    let extra_host_for_encoder =
        |enc: &cuteafd_loader_plan::plan::encoder::EncoderPlacement| -> u64 {
            let active_media = if enc.kind == cuteafd_loader_plan::plan::encoder::EncoderKind::Off {
                0
            } else {
                media_cache_bytes
            };
            base_extra_host_bytes.saturating_add(active_media)
        };
    let final_extra_host_bytes = extra_host_for_encoder(&encoder);
    let prepare_final_host_for =
        |leftovers: &[u64], onboard_layers: usize, extra_host_bytes: u64| -> Result<admission::HostFacts> {
            admission::HostFacts::prepare_with_spark_plan_and_preflight(
                &checkpoint.config,
                &header_refs,
                fitq2_manifest,
                prefill_shape,
                admission::V41SparkLinks::for_placement(catalog, onboard_layers, lanes, options.decode_rows),
                ranks,
                min_rtx_bytes,
                spark_ranks,
                context,
                shape.concurrency,
                dspark,
                options.host_cache_bytes,
                prefix_enabled,
                256 << 20,
                host,
                preload_policy,
                preload_budget,
                extra_host_bytes,
                host_cache_mode,
                engram_placement,
                engram_warm,
                (!leftovers.is_empty()).then_some(leftovers),
                spark_engram_commit,
                spark_engram_unavailable_reason.as_deref(),
                || Ok(()),
            )
        };
    let prepare_final_host = |leftovers: &[u64], onboard_layers: usize, extra_delta: u64| {
        prepare_final_host_for(
            leftovers,
            onboard_layers,
            final_extra_host_bytes.saturating_add(extra_delta),
        )
    };
    let mut solved_onboard = probe_admitted.placement.onboard_layers;
    let mut spark_leftovers = compute_spark_leftovers(solved_onboard)?;
    let mut host_facts = prepare_final_host(&spark_leftovers, solved_onboard, 0)?;
    let pass1_admitted = if spark_ranks > 0 {
        let mut refined = solve_v41(&host_facts, vec![encoder.clone()], None, None, None, None, None, true)?;
        if refined.placement.onboard_layers != solved_onboard {
            solved_onboard = refined.placement.onboard_layers;
            spark_leftovers = compute_spark_leftovers(solved_onboard)?;
            host_facts = prepare_final_host(&spark_leftovers, solved_onboard, 0)?;
            refined = solve_v41(&host_facts, vec![encoder.clone()], None, None, None, None, None, true)?;
            ensure!(
                refined.placement.onboard_layers == solved_onboard,
                "V4.1 Spark leftover re-solve changed onboarding count ({solved_onboard} -> {})",
                refined.placement.onboard_layers
            );
        }
        refined
    } else if host_facts.mapped.preloaded_bytes != probe_host.mapped.preloaded_bytes {
        // Under `MAPPED_SCALE_PRELOAD_GIB=auto`, the onboarding probe defers optional scale
        // preload so tight host RAM or active media cache cannot reject the probe or drop an
        // encoder; re-solve once with the admitted `host_facts` whenever final auto preload
        // was admitted so `admitted.host_ledger` and `report.mapped_placement` agree byte-for-byte.
        solve_v41(&host_facts, vec![encoder.clone()], None, None, None, None, None, true)?
    } else {
        probe_admitted
    };
    let (encoder, admitted, host_facts, spark_leftovers, partial_expert_cache, partial_cache_fallback) =
        if swap_options.boundary.is_enabled() {
            let view = swap_view.context("V4.1 EXPERT_SWAP_BOUNDARY requires a FITQ 2.0 CheckpointView")?;
            let (zero_ws, pos_ws) = swap_workspaces.expect("swap workspaces");
            let swap_ctx = v41::expert_cache::V41ExpertSwapContext {
                catalog,
                view,
                gpus: ranks,
                spark_ranks,
                decode_rows: usize::try_from(decode_rows)?,
                prefill_rows: usize::try_from(rows)?,
                onboard,
                onboard_minimum,
                resident_weight_limit: options.weight_budget_bytes,
                swap: &swap_options,
                zero_pinned_workspace: zero_ws,
                positive_pinned_workspace: pos_ws,
                spark_capacity_parts: &spark_capacity_parts,
                prefill_waves: slots as u64,
                spark_io_for_onboard: &spark_io_for_onboard,
                spark_vision_per_rank: &spark_vision_per_rank,
            };
            let mut fallback_encoder = None;
            let outcome = v41::expert_cache::admit_v41_with_expert_swap_with_off_fallback(
                &swap_ctx,
                pass1_admitted,
                host_facts,
                spark_leftovers,
                |pinned_p, leftovers, extra_delta| {
                    prepare_final_host(leftovers, pinned_p, extra_delta)
                },
                |host, locked_pool_tokens, pinned_p, contract| {
                    let mut locked_facts = cuteafd_loader_placement::placement::PoolFacts::new(
                        cuteafd_loader_placement::placement::planner::Context::resolve(
                            shape.context_tokens,
                            (options.context_tokens > 0).then_some(options.context_tokens),
                        ),
                        Some(locked_pool_tokens),
                        512,
                    );
                    locked_facts.memory = geometry
                        .ranks
                        .iter()
                        .zip(&options.rtx_bytes)
                        .map(|(rank, &available_bytes)| {
                            cuteafd_loader_placement::placement::PoolMemory {
                                available_bytes,
                                bytes_per_unit: rank.persistent_unit_bytes,
                            }
                        })
                        .collect();
                    locked_facts.target = Some(locked_pool_tokens);
                    locked_facts.encoding_limit =
                        Some((131_072u64.saturating_sub(shape.concurrency + 2 * turns)) * 512);
                    let locked_pool = cuteafd_loader_placement::placement::prepare_pool(locked_facts)?;
                    let locked_req = admission::production_request(
                        cuteafd_loader_placement::placement::planner::Context::resolve(
                            context,
                            (options.context_tokens > 0).then_some(options.context_tokens),
                        ),
                        Some(locked_pool_tokens),
                        Onboard::Layers(pinned_p),
                        prefill_shape,
                        Operation::Serving,
                        options.weight_budget_bytes,
                        options.spark_reply_formats,
                    );
                    solve_v41(
                        host,
                        vec![encoder.clone()],
                        Some(locked_pool),
                        None,
                        Some(vec![pinned_p]),
                        Some(locked_req),
                        Some(contract),
                        false,
                    )
                },
                || {
                    let counts_min1: Vec<usize> = (1..=routed).collect();
                    // Re-offer every vision/encoder candidate so a tight `VISION=auto` pair
                    // falling back from 0 layers matches plain `EXPERT_SWAP_BOUNDARY=off`.
                    let off_probe = solve_v41(
                        &probe_host,
                        encoders.clone(),
                        None,
                        Some(1),
                        Some(counts_min1.clone()),
                        None,
                        None,
                        false,
                    )?;
                    let off_encoder = cuteafd_loader_plan::plan::encoder::admitted(
                        &encoders,
                        &off_probe.solved,
                    )
                    .context("missing admitted encoder in off fallback")?;
                    let off_spark_vision = spark_vision_for_encoder(&off_encoder)?;
                    let off_extra_host = extra_host_for_encoder(&off_encoder);
                    let mut off_onboard = off_probe.placement.onboard_layers;
                    let mut off_leftovers =
                        compute_spark_leftovers_for(off_onboard, &off_spark_vision)?;
                    let mut off_host =
                        prepare_final_host_for(&off_leftovers, off_onboard, off_extra_host)?;
                    let mut off_admitted = solve_v41(
                        &off_host,
                        vec![off_encoder.clone()],
                        None,
                        Some(1),
                        Some(counts_min1.clone()),
                        None,
                        None,
                        false,
                    )?;
                    if off_admitted.placement.onboard_layers != off_onboard {
                        off_onboard = off_admitted.placement.onboard_layers;
                        off_leftovers =
                            compute_spark_leftovers_for(off_onboard, &off_spark_vision)?;
                        off_host =
                            prepare_final_host_for(&off_leftovers, off_onboard, off_extra_host)?;
                        off_admitted = solve_v41(
                            &off_host,
                            vec![off_encoder.clone()],
                            None,
                            Some(1),
                            Some(counts_min1),
                            None,
                            None,
                            false,
                        )?;
                        ensure!(
                            off_admitted.placement.onboard_layers == off_onboard,
                            "V4.1 Spark leftover re-solve changed onboarding count ({off_onboard} -> {})",
                            off_admitted.placement.onboard_layers
                        );
                    }
                    fallback_encoder = Some(off_encoder);
                    Ok((off_admitted, off_host, off_leftovers))
                },
            )?;
            (
                fallback_encoder.unwrap_or(encoder),
                outcome.admitted,
                outcome.host,
                outcome.spark_leftovers,
                outcome.partial_expert_cache,
                outcome.partial_cache_fallback,
            )
        } else {
            (encoder, pass1_admitted, host_facts, spark_leftovers, None, None)
        };
    host_facts.log_host_cache_decision(spark_ranks);
    report.mapped_placement = host_facts.mapped.clone();
    report.bytes_by_owner.remove("host-preloaded");
    if host_facts.mapped.preloaded_bytes > 0 {
        report.bytes_by_owner.insert("host-preloaded".into(), host_facts.mapped.preloaded_bytes);
    }
    mapped_table_note(report, &mut notes);
    let planned_host_cache =
        cuteafd_loader_plan::plan::PlannedHostCachePlacement::from_decision(&host_facts.host_cache_decision);
    notes.push(format!(
        "host cache placement: {} (requested {}; {})",
        planned_host_cache.status, planned_host_cache.requested, planned_host_cache.reason
    ));
    if let Some(warning) = &host_facts.host_cache_unqualified_warning {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning.clone());
    }
    report.host_cache_placement = Some(planned_host_cache);
    let planned_engram = cuteafd_loader_plan::plan::PlannedEngramPlacement::from_decision(&host_facts.engram_decision);
    notes.push(format!(
        "engram placement: {} (requested {}; {})",
        planned_engram.status, planned_engram.requested, planned_engram.reason
    ));
    if let Some(warning) = &host_facts.engram_unqualified_warning {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning.clone());
    }
    report.engram_placement = Some(planned_engram);
    if dual_attention {
        let warning = v41::dual_attention_warning();
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning);
    }
    if let Some(warning) = admission::exl3_graphs_measured_serially(catalog, ranks, options.decode_graphs) {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning);
    }
    if let Some(note) = cuteafd_loader_placement::placement::expert_cache::partial_cache_note(
        partial_expert_cache.as_ref(),
        options.expert_swap_boundary,
        partial_cache_fallback.as_ref(),
        admitted.placement.pool_tokens,
        admitted.placement.onboard_layers,
    ) {
        notes.push(note);
    }
    if let Some(cache) = partial_expert_cache.as_ref() {
        if let Some(warning) = v41::expert_cache::v41_expert_swap_unqualified_warning_for_gpus(
            cache.plan.boundary,
            ranks,
            spark_ranks,
            dspark,
        ) {
            notes.push(warning.format());
            report.unqualified_work_warnings.push(warning);
        }
    }
    report.spark_remote_arena_plan = host_facts.spark_remote_arena_plan.clone();
    report.spark_leftover_bytes = (!spark_leftovers.is_empty()).then_some(spark_leftovers);
    report.host_ledger = Some(admitted.host_ledger(host_facts.prefix_bytes)?);
    if encoder.kind == cuteafd_loader_plan::plan::encoder::EncoderKind::Off {
        if let Some(component) = report.components.iter_mut().find(|c| c.component == Component::Vision)
            .filter(|c| c.status != Status::Unused) {
            report.disabled_media_bytes += component.bytes;
            component.bytes = 0;
            component.status = Status::Disabled;
        }
    }
    notes.push(format!("vision {:?}: {}; {} bytes admitted", encoder.kind, encoder.reason, encoder.admitted_bytes()));
    report.encoder = Some(encoder.clone());
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    let placement = admitted.placement;
    // Auto can also exhaust the local budget after the final Spark/Engram solve (partial
    // caching populates paired TP2 halves even when whole-pinned onboard_layers == 0).
    v41::expert_cache::require_v41_tp2_local_or_partial(
        fitq2_core,
        ranks,
        onboard,
        placement.onboard_layers,
        partial_expert_cache.is_some(),
        swap_options.boundary,
        partial_cache_fallback.as_ref(),
    )?;
    working = admitted.spark;
    report.solver_placement = Some(placement.clone());
    report.attention_placement = placement.attention_placement;
    notes.push(format!("attention placement {}", placement.attention_placement));
    notes.push(format!("placement: {}", placement.summary()));
    notes.push(format!("{} routed backbone layers resident on RTX", placement.onboard_layers));
    if working.spark_layers.is_empty() {
        sparks.clear();
    } else {
        waste.extend(spark_waste);
    }
    for rank in encoder.spark_ranks() {
        ensure_tower_spark(&mut sparks, rank, options);
        let Some(device) = sparks.iter_mut().find(|device| device.index as usize == rank) else { continue };
        let overhead = cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES;
        device.items.push(Item::new(Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "", vision_extent, Basis::Exact));
        device.items.push(Item::new(Category::Workspace, "vision scratch", "",
            encoder.scratch.saturating_sub(overhead), Basis::Exact));
        device.items.push(Item::new(Category::Runtime, "vision CUDA overhead", "", overhead, Basis::Exact));
    }
    if !fitq2_core && catalog.exl3().is_none() && catalog.nvfp4().is_none() {
        let e = catalog.routed_experts();
        let capacity = cuteafd_core::V41_TARGET_CAPACITIES.into_iter().find(|&c| c >= rows)
            .context("native expert prefill capacity exceeds 4096")?;
        if !working.rtx_layers.is_empty() {
            notes.push(cuteafd_core::mxfp4_layouts::native_prefill_note(e.hidden,
                [e.intermediate / ranks], 120, capacity as u32, e.experts, e.topk));
        }
        if spark_ranks > 0 && !working.spark_layers.is_empty() {
            let widths = cuteafd_core::tp_units::package_width_keys(e.intermediate, 32, spark_ranks, false, true, false);
            notes.push(cuteafd_core::mxfp4_layouts::native_prefill_note(e.hidden,
                widths.into_iter().map(|(_, width)| width), 121, capacity as u32, e.experts, e.topk));
        }
    }
    update_sparks(catalog, &working, &mut sparks)?;
    charge_spark_devices(report, model, input, options, SPARK, &working,
        endpoints, &mut sparks, &mut notes,
        |d| format!("Spark rank {} I/O admission", d.index));
    if let Some(online) = partial_expert_cache.as_ref().and_then(|c| c.online.as_ref()) {
        for spark in &mut sparks {
            if working.selected_ranks().contains(&(spark.index as usize)) {
                spark.items.push(Item::new(
                    Category::Experts,
                    cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                    "",
                    online.sizing.spark_export_arena_bytes,
                    Basis::Exact,
                ));
                spark.items.push(Item::new(
                    Category::Transport,
                    cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
                    "",
                    online.sizing.spark_export_reg_bytes,
                    Basis::Exact,
                ));
            }
        }
    }
    for spark in &mut sparks {
        for item in &mut spark.items {
            if item.group == "expert waves" || item.group == "vision CUDA overhead" { item.basis = Basis::Estimated; }
        }
    }
    let pool_tokens = placement.pool_tokens;
    for (device, items) in devices.iter_mut().zip(&placement.items) {
        device.items = items.clone();
        device.kv_tokens = pool_tokens;
    }
    devices.extend(sparks);
    Ok(MemoryLayout { devices, pool_tokens, waste, notes })
}

fn encoder_hardware(v41: bool, devices: &[DeviceLayout], sparks: &[DeviceLayout],
    options: &LayoutOptions) -> cuteafd_loader_plan::plan::encoder::EncoderHardware {
    use cuteafd_loader_plan::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderHardware, plan::encoder::EncoderSparkBudget};
    EncoderHardware { v41,
        gpus: devices.iter().map(|device| EncoderGpuBudget {
            free_bytes: device.capacity_bytes, kv_target_bytes: 0 }).collect(),
        sparks: sparks.iter().map(|device| EncoderSparkBudget { rank: device.index as usize,
            host: format!("spark{}", device.index), idle: false,
            expert_bytes: device.items.iter().filter(|item| item.category == Category::Experts)
                .map(|item| item.bytes).sum(),
            free_bytes: spark_encoder_headroom(device, options.spark_allocation_budget_bytes) }).collect() }
}

fn encoder_candidates(report: &PlanReport, options: &LayoutOptions, devices: &[DeviceLayout],
    sparks: &[DeviceLayout], weights: u64, scratch: u64) -> Vec<cuteafd_loader_plan::plan::encoder::EncoderPlacement> {
    cuteafd_loader_plan::plan::encoder::candidates_or_off(&cuteafd_loader_plan::plan::encoder::EncoderRequest { mode: report.vision,
        weights, scratch, copies: options.vision_replicas },
        &encoder_hardware(true, devices, sparks, options))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul1_plan_warns_only_for_opt_in_decode() -> Result<()> {
        use cuteafd_loader_placement::plan::testing::{V41_EXL3_MIN, write_v41_exl3_hub};
        use cuteafd_loader_plan::plan::{PlanInput, empty_report};
        let home = tempfile::tempdir()?;
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MIN);
        let input = PlanInput::open_with_families(&snapshot, crate::FAMILIES)?;
        for request in ["auto", "exact", "rtx:int8"] {
            let mut report = empty_report(&input, &Default::default())?;
            let mut notes = Vec::new();
            let decode = v41::launch_decode(input.expert_catalog()?, request.parse().unwrap(), 64, 2)?;
            record_native_decode(&mut report, &mut notes, decode);
            let expected = (request == "rtx:int8").then(v41::mul1_decode_warning);
            assert_eq!(report.exl3_decode.is_some(), expected.is_some());
            assert_eq!(report.unqualified_work_warnings, expected.as_slice());
            assert_eq!(notes, expected.iter().map(|warning| warning.format()).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn graph_reserve_stays_separate_from_native_code_and_blas() {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        for lanes in [1u8, 2] {
            for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
                let owner = admission::graph_allowance(1, 0, lanes, 128, true, mode).unwrap();
                assert_eq!(owner.bytes, cuteafd_loader_placement::placement::graph_reserve::v41_current(1, 0, lanes, 128, true,
                    mode != BucketsMode::Off).unwrap().bytes);
            }
            let owner = admission::graph_allowance(1, 0, lanes, 64, true, BucketsMode::Auto).unwrap();
            assert_eq!(owner.lifetime.first, cuteafd_loader_placement::placement::planner::Phase::Ready);
            assert_eq!(owner.source, "graph reserve: v41.graphs.0");
        }
    }

    /// The recipe's KV decomposition is the allocator's own total at every
    /// pool size, and the pool extent stays inside the indexable group domain.
    #[test]
    fn cache_owners_charge_the_backing_of_every_allocation_at_every_pool_page() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::sm120_request_backing;
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
        for ranks in [1usize, 2] {
            for tails in [0u64, 3, 20] {
                let maximum = 64;
                let owners = admission::cache_owners(&config, ranks, 1, tails, false, maximum)?;
                for pages in 1..=maximum {
                    let expected = crate::serving_capacity::deepseek_v41_cache_bytes(
                        &config, ranks, 1, pages + tails, false)?;
                    for (gpu, requests) in crate::serving_capacity::deepseek_v41_cache_requests(ranks, 1, false).iter().enumerate() {
                        let sum = |bytes: &dyn Fn(u64) -> u64| requests.iter()
                            .map(|request| request.count * bytes(request.at(pages + tails))).sum::<u64>();
                        assert_eq!(sum(&|bytes| bytes), expected[gpu]);
                        let charged = owners[gpu].iter().map(|component| component.bytes.at(pages).unwrap()).sum::<u64>();
                        assert_eq!(charged, sum(&|bytes| sm120_request_backing(bytes).unwrap()),
                            "ranks {ranks} gpu {gpu} tails {tails} pages {pages}");
                    }
                }
            }
        }
        assert!(admission::cache_owners(&config, 2, 1, 0, true, 64)?.len() == 2);
        Ok(())
    }

    /// The pool and the local prefix come from one solve: the resident-weight
    /// ceiling can only shrink the optional expert prefix, never the pool.
    #[test]
    fn resident_weight_ceiling_limits_the_optional_expert_prefix() -> Result<()> {
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
        let gib = 1u64 << 30;
        let expert = placement::ExpertCost { whole: placement::Bytes2 { resident: gib, staging: 8 * gib },
            half: [placement::Bytes2 { resident: gib / 2, staging: 4 * gib }; 2],
            tp2: true, whole_supported: true, spark_ok: true };
        let run = |limit: u64|
            -> std::result::Result<(usize, u64, [u64; 2]), cuteafd_loader_placement::placement::planner::Refusal> {
            let cards = vec![(96 * gib, 96 * gib); 2];
            let budgets = admission::production_budgets(&cards, 0, None, 0, &[4 * gib; 4])?;
            let input = ProductionInput {
            blas: Vec::new(),
            expert_usage: false,
                config: &config, gpus: 2, context: 512, pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(512, Some(512 * 64), 512)).unwrap(),
                prefill: PrefillShape { rows: 64, waves: 1 }, concurrency: 1, retained_turns: 0,
                replicated: false, spark_ranks: 4, onboard_minimum: 0, onboard_counts: None,
                experts: vec![expert; 40], workspace: Vec::new(),
                owners: vec![Owner::charged(0, Category::Weights, "backbone", 2 * gib),
                    Owner::charged(1, Category::Weights, "backbone", 2 * gib)],
                weight_arenas: Vec::new(), startup: Vec::new(), allowances: Vec::new(), streams: None, draft: None, encoders: Vec::new(),
                media_cache_bytes: 0, resident_weight_limit: limit,
                spark_reply_formats: Default::default(), operation: Operation::Serving, budgets,
            };
            let request = admission::production_request(512, Some(512 * 64),
                cuteafd_loader_placement::placement::Onboard::Auto, PrefillShape { rows: 64, waves: 1 },
                Operation::Serving, limit, Default::default());
            let admitted = input.prepare()?.admit(request)?;
            let count = admitted.placement.onboard_layers;
            let (peak, _) = admission::arena(count, 2, &vec![expert; 40], 0)?;
            // TP2 names both GPUs but counts each layer once, so the arena peak
            // lives in the plan's TP2 range; a whole-layer home uses the range.
            let admitted_peak = admitted.placement.tp2.map_or_else(|| {
                assert_eq!(admitted.placement.expert_ranges[0].layers, count);
                [admitted.placement.expert_ranges[0].peak_bytes, 0]
            }, |range| {
                assert_eq!(range.layers, count);
                range.peak_bytes
            });
            assert_eq!(admitted_peak, peak, "the ceiling trades layers, never per-layer workspace");
            Ok((count, admitted.placement.pool_tokens, peak))
        };
        let (loose, pool, _) = run(40 * gib)?;
        let (tight, tight_pool, _) = run(10 * gib)?;
        let (none, none_pool, zero) = run(0)?;
        assert!(tight < loose && none < tight, "the weight ceiling shrinks the optional prefix");
        assert_eq!(none, 0);
        assert_eq!(zero, [0, 0]);
        assert_eq!((pool, tight_pool, none_pool), (pool, pool, pool),
            "the pool target does not move with the ceiling");
        // Compulsory resident weights above the ceiling are a typed refusal.
        let cards = vec![(96 * gib, 96 * gib); 2];
        let budgets = admission::production_budgets(&cards, 0, None, 0, &[4 * gib; 4])?;
        let input = ProductionInput {
            blas: Vec::new(),
            expert_usage: false,
            config: &config, gpus: 2, context: 512, pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(512, Some(512 * 64), 512)).unwrap(),
            prefill: PrefillShape { rows: 64, waves: 1 }, concurrency: 1, retained_turns: 0,
            replicated: false, spark_ranks: 4, onboard_minimum: 0, onboard_counts: None,
            experts: vec![expert; 40], workspace: Vec::new(),
            owners: vec![Owner::weights(0, Category::Weights, "backbone", 2 * gib)],
            weight_arenas: Vec::new(), startup: Vec::new(), allowances: Vec::new(), streams: None, draft: None, encoders: Vec::new(),
            media_cache_bytes: 0, resident_weight_limit: 0, spark_reply_formats: Default::default(),
            operation: Operation::Serving, budgets,
        };
        let request = admission::production_request(512, Some(512 * 64),
            cuteafd_loader_placement::placement::Onboard::Auto, PrefillShape { rows: 64, waves: 1 },
            Operation::Serving, 0, Default::default());
        assert!(matches!(input.prepare()?.admit(request),
            Err(cuteafd_loader_placement::placement::planner::Refusal::ResidentWeightLimit { gpu: 0, .. })));
        Ok(())
    }

}

fn update_sparks(catalog: &cuteafd_loader_placement::OfficialV41Catalog, working: &SparkWorkingSet, devices: &mut [DeviceLayout]) -> Result<()> {
    // Native MXFP4 and FITQ slot arenas are charged centrally by charge_spark_devices at each placement.
    if catalog.exl3().is_none() && catalog.nvfp4().is_none() { return Ok(()); }
    let shape = catalog.routed_experts();
    for device in devices {
        if !working.selected_ranks().contains(&(device.index as usize)) { continue; }
        let bytes = if let Some(exl3) = catalog.exl3() {
            working.spark_layers.iter().try_fold(0u64, |sum, &layer| -> Result<u64> {
                sum.checked_add(exl3.balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), working.spark_ranks,
                    device.index as usize)?.device_arena_layout()?.1 as u64).context("V4.1 Spark EXL3 residency overflow")
            })?
        } else {
            let rank = device.index as usize;
            let layout = if catalog.nvfp4().is_some() {
                let width = shape.intermediate.div_ceil(working.spark_ranks).div_ceil(128) * 128;
                placement::SparkResidentLayout::Nvfp4 { world: working.spark_ranks, rank, stored_width: width }
            } else { placement::SparkResidentLayout::Native { world: working.spark_ranks, rank } };
            placement::SparkAssignment::resident_from_catalog(catalog, working, rank, layout)?.resident_bytes
        };
        if let Some(item) = device.items.iter_mut().find(|i| i.group == "routed_expert") { item.bytes = bytes; item.basis = Basis::Formula; }
    }
    Ok(())
}

/// V4.1's tower: checkpoint weights, its exact 9216-patch scratch and the
/// SM121 CUDA overhead when Spark-hosted.
pub fn v41_towers(report: &PlanReport) -> Towers {
    let source = vision_source_bytes(report);
    Towers { name: "V4.1", vision: Ok((source, if source > 0 { vision_scratch_bytes() } else { 512 * MIB })),
        v41: true, audio: no_audio() }
}
