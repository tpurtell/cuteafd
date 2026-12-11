//! Ergo `cuteafd plan --layout` admission over the shared contract planner:
//! header-exact coordinator weights (`BF16`/`FP8` native core or `K6`/`K8` EXL3
//! compact core), optional `HostPinned` vs `Device(0)` 4-byte F32 embedding
//! placement, paged full-layer KV (`2^21` target pool) + per-sequence SWA-512
//! rings, `TP2`/`Contiguous` RTX expert onboarding, and Spark TP intermediate
//! slices with phase-static partial replies.
use anyhow::Context as _;
use super::Model;
use crate::families::ergo::replies::ErgoPartialPolicy;
use crate::placement::families::ergo as shared;
use crate::placement::families::ergo::LANES;
use crate::placement::planner::{EmbeddingHome, Operation, PrefillShape};
use crate::placement::{
    ArchContext, AttentionPlacement, Demand, Onboard, ResidentWeights, SparkWorkingSet,
};
use crate::plan::{Component, ExpertPlacement, PlanReport};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};

const GIB: u64 = 1 << 30;

fn refused(report: &mut PlanReport, what: String, how: &str) -> MemoryLayout {
    report.refuse_placement(what.clone(), how);
    MemoryLayout {
        devices: Vec::new(),
        pool_tokens: 0,
        waste: Vec::new(),
        notes: vec![what],
    }
}

fn refusal_hint(drafted: bool) -> &'static str {
    if drafted {
        "Use more Spark ranks, automatic RTX expert selection, HostPinned F32 embedding, a larger --spark-memory-cap, or SPECULATOR=off (the ergo.draft.* owners live on the head rank)."
    } else {
        "Use more Spark ranks, automatic RTX expert selection, HostPinned F32 embedding, or a larger --spark-memory-cap."
    }
}

pub(super) fn layout(
    model: &Model,
    input: &crate::plan::PlanInput,
    report: &mut PlanReport,
    opts: &mut crate::plan::layout::LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    if opts.host_embedding && opts.force_gpu_embedding {
        return refused(
            report,
            "conflicting --embedding-placement host and gpu flags".into(),
            "Choose either host or gpu (default allows the solver to select HostPinned or Device(0)).",
        );
    }
    let requested_home = if opts.host_embedding {
        Some(EmbeddingHome::HostPinned)
    } else if opts.force_gpu_embedding {
        Some(EmbeddingHome::Device(0))
    } else {
        None
    };
    let sparknest = crate::push_load::namespace(&input.checkpoint().snapshot).is_ok();
    let embedding_homes = match shared::embedding_homes(requested_home, sparknest) {
        Ok(homes) => homes,
        Err(error) => {
            return refused(
                report,
                error.into(),
                "Use --embedding-placement gpu (or the automatic home) for a SparkNest snapshot.",
            );
        }
    };

    let cfg = model.cfg();
    let ranks = requested.spark_ranks();
    let routed_layers = cfg.routed_layers();
    let onboard = opts.resolve_onboard(routed_layers).unwrap_or(Onboard::Auto);
    let all_local = matches!(onboard, Onboard::Layers(n) if n == routed_layers);
    let effective_ranks = if all_local { 0 } else { ranks };
    let limits = crate::plan::Family::prefill_limits(&super::ERGO);
    let prefill = match crate::plan::layout::resolve_prefill(
        input,
        report,
        opts,
        effective_ranks,
        limits,
    ) {
        Ok(prefill) => prefill,
        Err(error) => return crate::plan::layout::unsupported_prefill(report, error),
    };
    let gpus = opts.rtx_bytes.len();
    let mut memory = MemoryLayout {
        devices: Vec::new(),
        pool_tokens: 0,
        waste: Vec::new(),
        notes: vec![
            "Ergo shared contract: exact physical owners and single-shot joint admission".into(),
        ],
    };
    report.bytes_by_owner.clear();
    report.attention_placement = AttentionPlacement::Heads;

    let context = match shared::requested_context(cfg.max_position as u64, Some(opts.context_tokens)) {
        Ok(context) => context,
        Err(error) => return refused(report, error, "Lower --max-context-tokens to at most 1M."),
    };
    if !model.complete {
        return refused(
            report,
            "Ergo placement cannot infer fit from missing safetensors headers".into(),
            "Place every shard's header locally or plan from a complete snapshot.",
        );
    }
    let has_rejected = report
        .components
        .iter()
        .any(|component| component.status != crate::plan::Status::Disabled && component.rejected > 0);
    let has_unclassified = !report.unclassified.is_empty();
    let has_missing_required = !report.missing_shards.is_empty()
        || report
            .role_readiness
            .iter()
            .any(|role| !role.unavailable.is_empty());
    if !opts.inventory && (has_rejected || has_unclassified || has_missing_required) {
        return refused(
            report,
            "Ergo placement refused: checkpoint has rejected, unclassified, or missing required tensors".into(),
            "Fix failing tensor contracts or provide the complete checkpoint before sizing.",
        );
    }
    if !(1..=2).contains(&gpus) || (gpus == 2 && !opts.head_split) {
        return refused(
            report,
            "Ergo runs on one RTX or a head-split RTX pair".into(),
            "Use --rtx 1 or 2 with head splitting.",
        );
    }

    let catalog = match input.expert_catalog() {
        Ok(catalog) => catalog,
        Err(error) => {
            return refused(
                report,
                format!("Ergo expert inventory refused: {error:#}"),
                "Provide complete MXFP4 or EXL3 MUL1 routed expert headers.",
            );
        }
    };
    let is_exl3 = catalog.exl3().is_some();
    let native = crate::families::ergo::NativeSparkFormat::from_exl3(is_exl3);
    if effective_ranks > 0 && !native.supports(effective_ranks)
        && matches!(onboard, Onboard::Layers(n) if n < routed_layers) {
        return refused(report, native.refusal(effective_ranks),
            "Choose a supported native Spark world or an all-local layout.");
    }
    if effective_ranks > 0 && native.supports(effective_ranks) {
        // The same header recipe serve-ergo's coordinator and its Spark workers
        // admit. Spark always hosts a suffix of the routed layers, and each
        // operand is checked alone, so passing every routed layer covers every
        // onboard count the solver can pick.
        let routed = (cfg.num_dense_blocks..cfg.layers).collect::<Vec<_>>();
        if let Err(error) = crate::plan::experts::checkpoint_ergo_native_recipe(
            input.checkpoint(),
            effective_ranks,
            &routed,
        ) {
            return refused(
                report,
                format!("Ergo Spark TP{effective_ranks} refused: {error:#}"),
                if is_exl3 {
                    "Use an exported Ergo EXL3 Spark world (1, 2, 4, 6, 7, or 8)."
                } else {
                    "Use native MXFP4 TP4 or TP6, or serve EXL3-MC."
                },
            );
        }
    }

    let slots = opts.resolved_state_slots("ergo");
    let prefix_entries = opts.prefix_entries("ergo");
    let mark_bytes = shared::total_mark_bytes(cfg, gpus, opts.ergo_kv.sliding);
    let mark_slots = opts.prefix_slots.unwrap_or_else(|| {
        cuteafd_core::prefix::mark_slots_with_host(
            slots,
            prefix_entries,
            mark_bytes,
            opts.mimo_prefix_mark_bytes,
            opts.host_cache_bytes != Some(0),
        )
    });
    if opts.host_cache_bytes == Some(0) {
        memory.notes.push(format!(
            "Ergo host prefix tier off: retains {mark_slots} exact prefix marks; \
             {mark_bytes} B/mark across {gpus} GPU(s), device mark budget {} B{}",
            opts.mimo_prefix_mark_bytes,
            if opts.prefix_slots.is_some() {
                " (explicit slot override)"
            } else {
                ""
            }
        ));
    }

    let manifest_path = opts.workspace_manifest.as_deref().or_else(|| {
        let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    });
    let cards = opts
        .rtx_bytes
        .iter()
        .map(|&bytes| crate::placement::CoordinatorCard::planned(bytes, opts.physical_sms))
        .collect::<Vec<_>>();
    if opts.physical_sms.is_none() {
        memory.notes.push(
            "Physical GPU class assumed SM120 PRO; logical caps do not identify a card".into(),
        );
    }
    let local = match shared::local_workspace(catalog, manifest_path, gpus, prefill.unit_rows) {
        Ok(workspace) => workspace,
        Err(error) => {
            return refused(
                report,
                format!("Ergo coordinator expert package refused: {error:#}"),
                "Install the matching MXFP4 or EXL3 onboarding package.",
            );
        }
    };
    let projections = match (|| -> anyhow::Result<_> {
        let manifest = manifest_path
            .map(|path| input.programs_manifest(path))
            .transpose()?;
        crate::families::ergo::weight_layout::projections_with_manifest_for_decode_rows(
            cfg,
            &model.core,
            gpus,
            prefill.unit_rows as usize,
            opts.decode_rows as usize,
            manifest.as_deref(),
        )
    })() {
        Ok(projections) => projections,
        Err(error) => {
            return refused(
                report,
                format!("Ergo native projection exports refused: {error:#}"),
                "Supply the matching native attention exports in PROGRAMS.json.",
            );
        }
    };
    let fixed = match planned_code(input, opts, &cards, &projections, is_exl3) {
        Ok(fixed) => fixed,
        Err(error) => {
            return refused(
                report,
                format!("Ergo program manifest refused: {error:#}"),
                "Supply the image's PROGRAMS.json.",
            );
        }
    };

    let mut budgets = cards
        .iter()
        .enumerate()
        .map(|(gpu, card)| {
            shared::planned_budget(
                gpu as u8,
                card.physical_bytes,
                card.logical_bytes,
                crate::placement::reserve::gpu("ergo"),
                ArchContext::for_device("sm_120", card.physical_bytes).context_bytes,
            )
        })
        .collect::<Vec<_>>();
    budgets.extend(
        (0..effective_ranks).map(|rank| shared::spark_budget(rank as u8, opts.spark_capacity(rank))),
    );

    let card_bytes = cards.iter().map(|card| card.logical_bytes).collect::<Vec<_>>();
    let cache = match crate::families::ergo::cache::ErgoCacheLayout::with_formats(
        cfg,
        card_bytes.len(),
        opts.ergo_kv.full,
        opts.ergo_kv.sliding,
    ) {
        Ok(cache) => cache,
        Err(error) => {
            return refused(
                report,
                format!("invalid Ergo KV cache geometry: {error}"),
                "Use one GPU or a head split over whole KV heads with bf16, fp8, or i8 KV.",
            );
        }
    };

    let ctx = shared::serving_context(
        cfg.max_position as u64,
        (opts.context_tokens > 0).then_some(opts.context_tokens),
    );
    let draft = match opts.ergo_drafter_snapshot.as_deref().map(|snapshot| {
        // Its linked projection programs, by role, before the pool or solver sees it.
        let manifest = input.programs_manifest(manifest_path
            .context("Ergo dSpark requires the installed projection inventory (PROGRAMS.json)")?)?;
        shared::draft::DraftPrograms::resolve(snapshot, slots as usize, opts.ergo_draft_fp8, &manifest)?;
        shared::draft::DraftOwners::from_snapshot(snapshot, cfg, shared::draft::DraftRequest {
            gpus,
            slots: slots as usize,
            sms: opts.physical_sms.unwrap_or(ArchContext::for_device("sm_120", cards[gpus - 1].physical_bytes).sms) as usize,
            context: usize::try_from(context)?,
            unit_rows: usize::try_from(prefill.unit_rows)?,
            waves: usize::try_from(prefill.waves)?,
            decode_rows: opts.decode_rows as usize,
            kv_cache: opts.ergo_draft_kv,
            fp8: opts.ergo_draft_fp8,
        })
    }).transpose() {
        Ok(draft) => draft,
        Err(error) => {
            return refused(
                report,
                format!("Ergo dSpark drafter refused: {error:#}"),
                "Use Amazon-FMR/Ergo-dspark or SPECULATOR=off.",
            );
        }
    };
    let mut pool_facts =
        crate::placement::PoolFacts::new(ctx, opts.pool_tokens, shared::PAGE_ROWS);
    let unit_bytes = match shared::draft::pool_unit_bytes(&cache, draft.as_ref()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return refused(report, format!("Ergo KV pool unit refused: {error:#}"),
                "The target and drafter page records overflow; check the checkpoint dimensions.");
        }
    };
    pool_facts.memory = unit_bytes
        .into_iter()
        .zip(&card_bytes)
        .map(|(bytes_per_unit, &available_bytes)| crate::placement::PoolMemory {
            available_bytes,
            bytes_per_unit,
        })
        .collect();
    pool_facts.target = opts.target_pool_tokens;
    let pool = match crate::placement::prepare_pool(pool_facts) {
        Ok(pool) => pool,
        Err(error) => {
            return refused(
                report,
                format!("invalid KV pool policy: {error}"),
                "Set KV min <= target <= max.",
            );
        }
    };

    let (total, available) = match crate::plan::layout::planner_host_memory(
        opts.host_memory,
        crate::plan::layout::HostMemorySample::Raw,
    ) {
        Ok(host) => host,
        Err(error) => {
            return refused(
                report,
                format!("Ergo host inventory refused: {error:#}"),
                "Provide a host memory sample.",
            );
        }
    };
    let host = shared::HostInput {
        total,
        available,
        reserve: crate::placement::reserve::DEFAULT_HOST_FLOOR,
        prefix_bytes: opts.host_cache_bytes,
        prefix_entries,
        device_sampling: true,
    };

    // Ergo's vocabulary head is always its native projection program; the
    // diagnostic FP32 GEMM route (`TARGET_HEAD=exact`) does not exist for it.
    if opts.bf16_target_head == crate::placement::planner::serving::BlasHead::Gemm {
        return refused(
            report,
            "Ergo refuses TARGET_HEAD=exact: its target logits run the native Ergo head program, not a BF16 cuBLAS head".into(),
            "Leave TARGET_HEAD unset (or tensor) for Ergo.",
        );
    }
    let graph_programs = manifest_path.and_then(crate::serving_capacity::ergo_graphs::qualified_manifest);
    let facts = shared::ProductionInput {
        full_format: opts.ergo_kv.full,
        sliding_format: opts.ergo_kv.sliding,
        cfg,
        core: &model.core,
        projections,
        catalog,
        budgets,
        host,
        prefill,
        embedding_homes,
        slots,
        decode_rows: opts.decode_rows,
        mark_slots,
        context,
        pool,
        partial_reply_formats: opts.spark_reply_formats,
        local,
        fixed,
        decode_graphs: opts.decode_graphs,
        graph_checkpoint: input.checkpoint().view.as_ref().map(|view| view.fingerprint()),
        graph_programs: graph_programs.as_deref(),
        graph_physical_sms: opts.physical_sms.map(|sms| [sms, if gpus == 2 { sms } else { 0 }]),
        target_mount: model.target_mount[gpus - 1],
        draft,
    };
    let drafted = facts.draft.is_some();
    let prepared = match facts.prepare() {
        Ok(prepared) => prepared,
        Err(error) => {
            return refused(
                report,
                format!("Ergo joint admission refused: {error}"),
                refusal_hint(drafted),
            );
        }
    };
    let request = shared::production_request(
        ctx,
        opts.pool_tokens,
        onboard,
        PrefillShape {
            rows: prefill.unit_rows,
            waves: prefill.waves,
        },
        Operation::Serving,
        Some(ResidentWeights(opts.weight_budget_bytes)),
        opts.spark_reply_formats,
    );
    let admitted = match prepared.admit(request) {
        Ok(admitted) => admitted,
        Err(error) => {
            return refused(
                report,
                format!("Ergo joint admission refused: {error}"),
                refusal_hint(drafted),
            );
        }
    };

    report.phase_ledger = Some(crate::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = admitted.host.prefix_bytes;
    let mut host_items = admitted
        .solved
        .items(crate::placement::planner::Location::HOST)
        .unwrap_or_default();
    host_items.extend(
        admitted
            .solved
            .items(crate::placement::planner::Location::PINNED)
            .unwrap_or_default(),
    );
    host_items.retain(|item| item.category != Category::Prefix);
    for item in &mut host_items {
        item.lifetime = cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve;
    }
    report.host_ledger = cuteafd_core::memory_layout::HostLayout::new(
        total,
        available,
        crate::placement::reserve::host(total, host.reserve),
        admitted.host.prefix_bytes / admitted.host.prefix_chunk.max(1)
            * admitted.host.prefix_chunk,
        host_items,
    );
    memory.notes.push(format!(
        "Ergo shared solve {} us; host ordinary residual {} B",
        admitted.solve_us,
        shared::HOST_RUNTIME.bytes
    ));

    if admitted.embedding == EmbeddingHome::HostPinned {
        memory.notes.push(format!(
            "embedding placement: host (single pinned F32 copy, {} bytes backing)",
            admitted.global.embedding
        ));
    } else {
        memory.notes.push("embedding placement: gpu (device 0 F32)".into());
    }

    let embedding = admitted.global.embedding as u64;
    let head = admitted.global.head_bytes() as u64;
    let experts = *model.bytes.get(&Component::RoutedExpert).unwrap_or(&0);
    let layer_bytes = (0..gpus)
        .map(|gpu| admitted.layer_bytes(gpu).unwrap_or(0))
        .sum::<u64>();
    report.bytes_by_owner.insert(
        "coordinator text weights".into(),
        embedding + head + admitted.global.final_norm as u64 * gpus as u64 + layer_bytes,
    );
    report
        .bytes_by_owner
        .insert("routed expert weights".into(), experts);

    let placed = admitted.placement;
    if placed.onboard_layers > 0 {
        if let shared::LocalPackage::Unknown(estimate) = admitted.local {
            memory.notes.push(format!(
                "Ergo coordinator expert workspace: {estimate} B conservative estimate (PROGRAMS.json absent; onboarded plan is qualified pending installed package manifest)"
            ));
        }
    } else if let Some(reason) = admitted.local.refusal_message() {
        memory.notes.push(format!(
            "Ergo coordinator expert package unavailable ({reason}); using all-Spark placement"
        ));
    }
    let record = opts.ergo_kv.full.record_bytes(cfg.kv_heads, cfg.head_dim);
    let ring_bytes = shared::ring_rows(cfg).unwrap_or(0)
        * opts
            .ergo_kv
            .sliding
            .record_bytes(cfg.kv_heads, cfg.head_dim) as u64
        * cfg.sliding_layers() as u64;
    memory.pool_tokens = placed.pool_tokens;
    memory.notes.push(format!(
        "Ergo selected RTX expert layers: {}; pool {} tokens; full-layer KV {} B/token over {} \
         layers; sliding rings {} B/sequence over {} layers",
        placed.onboard_layers,
        placed.pool_tokens,
        record * cfg.full_layers(),
        cfg.full_layers(),
        ring_bytes,
        cfg.sliding_layers()
    ));

    for gpu in 0..gpus {
        let mut device = DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: cards[gpu].physical_bytes.min(cards[gpu].logical_bytes),
            worker_budget_bytes: 0,
            items: placed.items[gpu].clone(),
            kv_tokens: placed.pool_tokens,
        };
        device.items.extend(crate::placement::reserve::gpu_item("ergo"));
        memory.devices.push(device);
    }

    let onboarded = placed.onboard_layers;
    let active_sparks = if effective_ranks == 0 || onboarded >= cfg.routed_layers() {
        0
    } else {
        effective_ranks
    };
    let spark_layers = if active_sparks == 0 {
        Vec::new()
    } else {
        admitted.spark_budget.layers[onboarded..].to_vec()
    };
    report.solved_spark_expert_layers = Some(
        spark_layers
            .iter()
            .map(|&l| u32::try_from(l).expect("Ergo layer index fits u32"))
            .collect(),
    );
    report.solver_placement = Some(placed);

    let working = SparkWorkingSet {
        rtx_layers: Vec::new(),
        spark_layers,
        spark_ranks: active_sparks,
        prefill_lanes: LANES,
    };
    let partial_policy = ErgoPartialPolicy::from_formats(opts.spark_reply_formats, native);
    let mut widest = 0u64;
    for rank in 0..active_sparks {
        let resident = admitted.spark_budget.resident[rank][onboarded..]
            .iter()
            .sum::<u64>();
        widest = widest.max(resident);
        let mut device = DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items: vec![Item::new(
                Category::Experts,
                "routed experts (intermediate slices)",
                model.expert_formats.join("+"),
                resident,
                Basis::Exact,
            )],
        };
        if let Err(error) = ergo_spark_io(
            cfg,
            &mut device,
            &working,
            prefill,
            partial_policy,
            usize::try_from(opts.decode_rows).unwrap_or(64),
        ) {
            report.refuse_placement(
                format!("Ergo Spark rank {rank} I/O: {error:#}"),
                "Fix the Spark ring geometry.",
            );
        }
        if let Err(error) = ergo_owners(
            &mut device,
            &working,
            is_exl3,
            prefill.unit_rows,
            prefill.waves,
            opts.decode_rows,
        ) {
            report.refuse_placement(
                format!("Ergo Spark execution owners: {error:#}"),
                "Use a supported wave count and Spark world.",
            );
        }
        memory.devices.push(device);
    }
    report.spark_rank_share = if experts == 0 || active_sparks == 0 {
        0.0
    } else {
        widest as f64 / experts as f64
    };
    if active_sparks > 0 {
        memory.notes.push(format!(
            "Spark: intermediate slices over {active_sparks} ranks, widest rank {:.1} GiB of {:.1} GiB routed",
            widest as f64 / GIB as f64,
            experts as f64 / GIB as f64
        ));
    }
    if !opts.inventory
        && report.fits
        && report.placement_supported
        && !has_rejected
        && !has_unclassified
        && !has_missing_required
    {
        report.sizing_admitted = true;
        if active_sparks > 0 {
            // serve-ergo's coordinator and `expertd-native` Spark workers run
            // this layout: the native world and header recipe were admitted
            // above (`NativeSparkFormat`, `checkpoint_ergo_native_recipe`), the
            // same checks both roles repeat at startup. WIP launch only: the
            // family stays Planned, so release readiness remains refused.
            report.native_serving_admitted = true;
        } else {
            let blocker = "sizing-only layout: Ergo serving without Spark expert ranks has no qualified launch path (not launchable in this build)";
            memory.notes.push(blocker.into());
            report.hints.push(crate::plan::Hint {
                what: blocker.into(),
                how: "Memory-fit placement and KV pool sizing are valid; launch Ergo with native Spark expert ranks (MXFP4 TP4/TP6, EXL3 TP1/2/4/6/7/8).".into(),
            });
        }
    }
    memory
}

fn planned_code(
    input: &crate::plan::PlanInput,
    opts: &crate::plan::layout::LayoutOptions,
    cards: &[crate::placement::CoordinatorCard],
    projections: &[crate::families::ergo::weight_layout::RankProjections],
    is_exl3: bool,
) -> anyhow::Result<Vec<Demand>> {
    let gpus = cards.len();
    let expert_tag = if is_exl3 { "exl3" } else { "mxfp4" };
    let path = opts.workspace_manifest.as_deref().or_else(|| {
        let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    });
    let Some(path) = path else {
        return (0..gpus)
            .map(|rank| {
                let arch = ArchContext::for_device("sm_120", cards[rank].physical_bytes);
                let code = crate::placement::inventory::loaded_code_allowance(
                    "ergo",
                    expert_tag,
                    gpus == 2,
                    rank as u8,
                    arch,
                    None,
                );
                shared::code_demand(rank, code.bytes)
            })
            .collect();
    };
    let manifest = input.manifest(path)?;
    let programs = shared::program_set_with_formats(
        &manifest,
        gpus,
        opts.ergo_kv.full,
        opts.ergo_kv.sliding,
    );
    (0..gpus)
        .map(|rank| {
            let mut programs = programs.clone();
            projections[rank].include_native_programs(&mut programs);
            let arch = ArchContext::for_device("sm_120", cards[rank].physical_bytes);
            let code = crate::placement::inventory::loaded_code_allowance(
                "ergo",
                expert_tag,
                gpus == 2,
                rank as u8,
                arch,
                Some(&programs),
            );
            shared::code_demand(rank, code.bytes)
        })
        .collect()
}

fn ergo_spark_io(
    cfg: &crate::families::ergo::ErgoConfig,
    device: &mut DeviceLayout,
    working: &SparkWorkingSet,
    prefill: crate::serving_capacity::prefill_waves::PrefillPlan,
    policy: ErgoPartialPolicy,
    decode_rows: usize,
) -> anyhow::Result<()> {
    if !working.selected_ranks().contains(&(device.index as usize)) {
        return Ok(());
    }
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let (endpoint, spark_rings) = shared::spark_endpoint(cfg, prefill, policy, decode_rows)?;
    let mut rings = crate::plan::layout::spark_ring_geometry(LANES as usize);
    rings.max_frame_bytes = spark_rings.max_frame_bytes;
    crate::plan::layout::charge_spark_io(
        device,
        working,
        geometry,
        prefill.unit_rows as u32,
        false,
        rings,
        0,
    )?;
    let exact = working.rank_endpoints_io(
        device.index as usize,
        geometry,
        &[endpoint],
        spark_rings,
    )?;
    for item in &mut device.items {
        match item.group.as_str() {
            "expert intake" => item.bytes = exact.intake,
            "host expert exchange" => item.bytes = exact.host_exchange,
            "expert row indices" => item.bytes = exact.row_indices,
            "rdma rings" => item.bytes = exact.mapped_rings,
            "endpoint response prefixes" => item.bytes = exact.endpoint_staging,
            _ => {}
        }
    }
    Ok(())
}

fn ergo_owners(
    device: &mut DeviceLayout,
    working: &SparkWorkingSet,
    exl3: bool,
    unit_rows: u64,
    waves: u64,
    decode_rows: u32,
) -> anyhow::Result<()> {
    if !working.selected_ranks().contains(&(device.index as usize)) {
        return Ok(());
    }
    crate::plan::layout::spark_slots::charge_owners(
        device,
        &shared::spark_executions_for_rows(exl3, waves, unit_rows, decode_rows)?,
        |extent| shared::owner_bytes(exl3, working.spark_ranks, extent),
    )
}
