//! Ergo `cuteafd plan --layout` admission over the shared contract planner:
//! header-exact coordinator weights (`BF16`/`FP8` native core or `K6`/`K8` EXL3
//! compact core), optional `HostPinned` vs `Device(0)` 4-byte F32 embedding
//! placement, paged full-layer KV (`2^21` target pool) + per-sequence SWA-512
//! rings, `TP2`/`Contiguous` RTX expert onboarding, and Spark TP intermediate
//! slices with phase-static partial replies.
use anyhow::Context as _;
use super::Model;
use crate::families::ergo::replies::{self, ErgoPartialPolicy, ErgoPhases, ReplyInputs};
use crate::placement::families::ergo as shared;
use crate::placement::families::ergo::LANES;
use cuteafd_loader_placement::{placement::planner::EmbeddingHome, placement::planner::Operation, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::ArchContext, placement::AttentionPlacement, placement::Demand, placement::Onboard, placement::ResidentWeights, placement::SparkWorkingSet};
use cuteafd_loader_plan::{plan::Component, plan::ExpertPlacement, plan::PlanReport};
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
    input: &cuteafd_loader_plan::plan::PlanInput,
    report: &mut PlanReport,
    opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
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
    let sparknest = cuteafd_loader_placement::push_load::namespace(&input.checkpoint().snapshot).is_ok();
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
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::ERGO);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(
        input,
        report,
        opts,
        effective_ranks,
        limits,
    ) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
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
        .any(|component| component.status != cuteafd_loader_plan::plan::Status::Disabled && component.rejected > 0);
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
        if let Err(error) = cuteafd_loader_plan::plan::expert_catalog::checkpoint_ergo_native_recipe_with_family(
            input.checkpoint(),
            &super::ERGO,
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

    // The one per-phase reply resolution serve-ergo and every Spark worker repeat.
    let replies = ReplyInputs {
        formats: opts.spark_reply_formats,
        transform: opts.spark_reply_transform,
        experts: native,
        sidecar: replies::sidecar(input.checkpoint()),
        spark_exl3: replies::spark_backend(cuteafd_core::ergo_spark_exl3_mode(), native, effective_ranks),
    };
    let partial_policy = match ErgoPartialPolicy::resolve(replies) {
        Ok(phases) => phases,
        Err(refusal) => return refused(report, format!("Ergo Spark replies refused: {refusal}"),
            "Choose a supported SPARK_*_REPLY_FORMAT / SPARK_REPLY_TRANSFORM combination for these experts."),
    };
    memory.notes.push(format!("Spark prefill replies: {} ({})", partial_policy.prefill,
        ErgoPartialPolicy::prefill_reason(replies)));
    let slots = opts.resolved_state_slots("ergo");
    let prefix_entries = opts.prefix_entries("ergo");
    let cache = match crate::families::ergo::cache::ErgoCacheLayout::with_formats(
        cfg,
        gpus,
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
    let mark_bytes = cache.total_mark_bytes;

    let manifest_path = opts.workspace_manifest.as_deref().or_else(|| {
        let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    });
    let cards = opts
        .rtx_bytes
        .iter()
        .map(|&bytes| cuteafd_loader_placement::placement::CoordinatorCard::planned(bytes, opts.physical_sms))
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
    let measured = match opts.measured_cards("ergo") {
        Ok(measured) => measured,
        Err(error) => {
            return refused(
                report,
                error.to_string(),
                "Pass a valid PreWeight Ergo card memory sample matching --rtx.",
            );
        }
    };
    let (fixed, code_bytes) = match &measured {
        Some(resolved) => {
            let codes: Vec<u64> = resolved.iter().map(|s| s.pending_or_zero()).collect();
            let demands = match codes.iter().enumerate()
                .filter(|&(_, &bytes)| bytes > 0)
                .map(|(rank, &bytes)| shared::code_demand(rank, bytes))
                .collect::<anyhow::Result<Vec<_>>>()
            {
                Ok(demands) => demands,
                Err(error) => return refused(report, format!("Ergo pending code refused: {error:#}"), "Check pending code bytes."),
            };
            (demands, codes)
        }
        None => match planned_code(input, opts, &cards, &projections, is_exl3) {
            Ok(fixed) => fixed,
            Err(error) => {
                return refused(
                    report,
                    format!("Ergo program manifest refused: {error:#}"),
                    "Supply the image's PROGRAMS.json.",
                );
            }
        },
    };

    let mut budgets = match &measured {
        Some(resolved) => {
            opts.record_measured_card_memory(report, resolved, &code_bytes);
            resolved
                .iter()
                .enumerate()
                .map(|(gpu, sample)| {
                    shared::measured_budget(
                        gpu as u8,
                        sample.physical_bytes,
                        sample.limit_bytes,
                        cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                        sample.free_bytes,
                    )
                })
                .collect::<Vec<_>>()
        }
        None => {
            opts.record_planned_card_memory(
                report,
                cards.iter().enumerate().map(|(gpu, card)| {
                    (
                        ArchContext::for_device("sm_120", card.physical_bytes).context_bytes,
                        code_bytes.get(gpu).copied().unwrap_or(0),
                    )
                }),
            );
            cards
                .iter()
                .enumerate()
                .map(|(gpu, card)| {
                    shared::planned_budget(
                        gpu as u8,
                        card.physical_bytes,
                        card.logical_bytes,
                        cuteafd_loader_placement::placement::reserve::gpu("ergo"),
                        ArchContext::for_device("sm_120", card.physical_bytes).context_bytes,
                    )
                })
                .collect::<Vec<_>>()
        }
    };
    budgets.extend(
        (0..effective_ranks).map(|rank| shared::spark_budget(rank as u8, opts.spark_capacity(rank))),
    );

    let card_bytes = cards.iter().map(|card| card.logical_bytes).collect::<Vec<_>>();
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
        cuteafd_loader_placement::placement::PoolFacts::new(ctx, opts.pool_tokens, shared::PAGE_ROWS);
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
        .map(|(bytes_per_unit, &available_bytes)| cuteafd_loader_placement::placement::PoolMemory {
            available_bytes,
            bytes_per_unit,
        })
        .collect();
    pool_facts.target = opts.target_pool_tokens;
    let pool = match cuteafd_loader_placement::placement::prepare_pool(pool_facts) {
        Ok(pool) => pool,
        Err(error) => {
            return refused(
                report,
                format!("invalid KV pool policy: {error}"),
                "Set KV min <= target <= max.",
            );
        }
    };

    let (total, available) = match cuteafd_loader_plan::plan::layout::planner_host_memory(
        opts.host_memory,
        cuteafd_loader_plan::plan::layout::HostMemorySample::Raw,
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
        reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
        prefix_bytes: opts.host_cache_bytes,
        prefix_entries,
        device_sampling: true,
    };
    let draft_page_bytes = match draft.as_ref().map(shared::draft::DraftOwners::page_bytes).transpose() {
        Ok(bytes) => bytes.unwrap_or(0),
        Err(error) => {
            return refused(
                report,
                format!("Ergo draft page geometry refused: {error:#}"),
                "Check draft KV cache format.",
            );
        }
    };
    let host_quota = match host.quotas_for_layout(cfg, context, slots, &cache, draft_page_bytes) {
        Ok(quota) => quota,
        Err(error) => {
            return refused(
                report,
                format!("Ergo joint admission refused: {error}"),
                "Set HOST_CACHE_BYTES to at least the required minimum, or to 0 to turn it off.",
            );
        }
    };
    let host_active = host_quota.prefix_bytes > 0;
    let mark_slots = opts.prefix_slots.unwrap_or_else(|| {
        cuteafd_core::prefix::mark_slots_with_host(
            slots,
            prefix_entries,
            mark_bytes,
            opts.mimo_prefix_mark_bytes,
            host_active,
        )
    });
    if !host_active {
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

    // Ergo's vocabulary head is always its native projection program; the
    // diagnostic FP32 GEMM route (`TARGET_HEAD=exact`) does not exist for it.
    if opts.bf16_target_head == cuteafd_loader_placement::placement::planner::serving::BlasHead::Gemm {
        return refused(
            report,
            "Ergo refuses TARGET_HEAD=exact: its target logits run the native Ergo head program, not a BF16 cuBLAS head".into(),
            "Leave TARGET_HEAD unset (or tensor) for Ergo.",
        );
    }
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
        partial_replies: partial_policy,
        local,
        fixed,
        decode_graphs: opts.decode_graphs,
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
        partial_policy.formats(),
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

    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    report.host_budget_bytes = admitted.host.prefix_bytes;
    let mut host_items = admitted
        .solved
        .items(cuteafd_loader_placement::placement::planner::Location::HOST)
        .unwrap_or_default();
    host_items.extend(
        admitted
            .solved
            .items(cuteafd_loader_placement::placement::planner::Location::PINNED)
            .unwrap_or_default(),
    );
    host_items.retain(|item| item.category != Category::Prefix);
    for item in &mut host_items {
        item.lifetime = cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve;
    }
    report.host_ledger = cuteafd_core::memory_layout::HostLayout::new(
        total,
        available,
        cuteafd_loader_placement::placement::reserve::host(total, host.reserve),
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
        device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("ergo"));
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
    // Each Spark's steady reply directions (RFC #573 §6); its load-only arena and mean
    // slice are the solver's Load-phase owners above.
    let reply_q = match shared::ReplyRefOwners::new(cfg, partial_policy, active_sparks, prefill.waves)
        .and_then(|owners| owners.map(|owners| owners.q(working.spark_layers.len() as u64)).transpose()) {
        Ok(bytes) => bytes,
        Err(error) => return refused(report, format!("Ergo reply reference owners: {error:#}"),
            "Use a supported Spark world."),
    };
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
        if let Some(bytes) = reply_q {
            device.items.push(Item::new(Category::Workspace, shared::ReplyRefOwners::Q, "", bytes, Basis::Exact));
        }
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
            // same checks both roles repeat at startup.
            report.native_serving_admitted = true;
            let checkpoint = input.checkpoint();
            let cell = super::measured::ServingCell {
                config: &checkpoint.config,
                core: checkpoint.core_view(),
                rtx: gpus,
                sparks: active_sparks,
                drafted,
                kv: opts.ergo_kv,
                replies: partial_policy,
                experts: super::measured::ExpertMath::selected(native, active_sparks),
            };
            for warning in cell.unmeasured() {
                // The note reaches a plan's output; `plan` logs the warning only with RUST_LOG set.
                memory.notes.push(warning.format());
                report.unqualified_work_warnings.push(warning);
            }
        } else {
            let blocker = "sizing-only layout: Ergo serving without Spark expert ranks has no launch path (not launchable in this build)";
            memory.notes.push(blocker.into());
            report.hints.push(cuteafd_loader_plan::plan::Hint {
                what: blocker.into(),
                how: "Memory-fit placement and KV pool sizing are valid; launch Ergo with native Spark expert ranks (MXFP4 TP4/TP6, EXL3 TP1/2/4/6/7/8).".into(),
            });
        }
    }
    memory
}

fn planned_code(
    input: &cuteafd_loader_plan::plan::PlanInput,
    opts: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    cards: &[cuteafd_loader_placement::placement::CoordinatorCard],
    projections: &[crate::families::ergo::weight_layout::RankProjections],
    is_exl3: bool,
) -> anyhow::Result<(Vec<Demand>, Vec<u64>)> {
    let gpus = cards.len();
    let expert_tag = if is_exl3 { "exl3" } else { "mxfp4" };
    let path = opts.workspace_manifest.as_deref().or_else(|| {
        let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    });
    let Some(path) = path else {
        let mut demands = Vec::with_capacity(gpus);
        let mut codes = Vec::with_capacity(gpus);
        for rank in 0..gpus {
            let arch = ArchContext::for_device("sm_120", cards[rank].physical_bytes);
            let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                "ergo",
                expert_tag,
                gpus == 2,
                rank as u8,
                arch,
                None,
            );
            codes.push(code.bytes);
            demands.push(shared::code_demand(rank, code.bytes)?);
        }
        return Ok((demands, codes));
    };
    let manifest = input.manifest(path)?;
    let programs = shared::program_set_with_formats(
        &manifest,
        gpus,
        opts.ergo_kv.full,
        opts.ergo_kv.sliding,
    );
    let mut demands = Vec::with_capacity(gpus);
    let mut codes = Vec::with_capacity(gpus);
    for rank in 0..gpus {
        let mut programs = programs.clone();
        projections[rank].include_native_programs(&mut programs);
        let arch = ArchContext::for_device("sm_120", cards[rank].physical_bytes);
        let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
            "ergo",
            expert_tag,
            gpus == 2,
            rank as u8,
            arch,
            Some(&programs),
        );
        codes.push(code.bytes);
        demands.push(shared::code_demand(rank, code.bytes)?);
    }
    Ok((demands, codes))
}

fn ergo_spark_io(
    cfg: &crate::families::ergo::ErgoConfig,
    device: &mut DeviceLayout,
    working: &SparkWorkingSet,
    prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan,
    policy: ErgoPhases,
    decode_rows: usize,
) -> anyhow::Result<()> {
    if !working.selected_ranks().contains(&(device.index as usize)) {
        return Ok(());
    }
    let geometry = cuteafd_core::ExpertGeometry::ERGO;
    let (endpoint, spark_rings) = shared::spark_endpoint(cfg, prefill, policy, decode_rows)?;
    let exact = working.rank_endpoints_io(
        device.index as usize,
        geometry,
        &[endpoint],
        spark_rings,
    )?;
    cuteafd_loader_plan::plan::layout::charge_spark_transport(device, exact);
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
    cuteafd_loader_plan::plan::layout::spark_slots::charge_owners(
        device,
        &shared::spark_executions_for_rows(exl3, waves, unit_rows, decode_rows)?,
        shared::selected_owner_bytes(exl3, working.spark_ranks)?,
    )
}
