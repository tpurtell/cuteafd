//! NemoChonk `cuteafd plan --layout` over the shared contract planner (`solve_prepared`).
//!
//! Header-exact inventories in, one joint solve out; every owner is named in
//! [`crate::placement::families::nemochonk`]. Zero hardcoded onboard counts, zero
//! topology allowlists, and `other_bytes == 0`.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{
    Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, ItemLifetime, MemoryLayout,
};
use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
use cuteafd_loader_placement::placement::{self, planner as p, AttentionPlacement};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_loader_plan::plan::{
    encoder::EncoderPlacement,
    layout::LayoutOptions,
    ExpertPlacement, MediaMode, PlanInput, PlanReport, SolvedPhaseLedger,
};

use super::{measured::ServingCell, Model};
use crate::families::nemochonk::{
    cache,
    config::{is_nemochonk_exl3_config, CoreNumericsMode, NemoChonkConfig},
    core, fitq2,
    weights::{self, MtpExpertBackend, RoutedBackend},
    workspace,
};
use crate::placement::families::nemochonk as recipe;
use std::collections::BTreeMap;

const GIB: f64 = (1u64 << 30) as f64;

/// The cache quota already includes prefix slabs. Report the other host owners separately.
fn host_ledger(
    plan: &p::ResolvedPlan,
    total: u64,
    free: u64,
    headroom: u64,
    host_prefix_bytes: u64,
) -> Result<HostLayout> {
    let mut host_items = Vec::new();
    for location in [p::Location::HOST, p::Location::PINNED] {
        host_items.extend(
            plan.items(location)?
                .into_iter()
                .filter(|i| i.category != Category::Prefix)
                .map(|item| item.with_lifetime(ItemLifetime::PostReadyReserve)),
        );
    }
    HostLayout::new(total, free, headroom, host_prefix_bytes, host_items)
        .context("NemoChonk host ledger overflow")
}

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout {
        devices: Vec::new(),
        pool_tokens: 0,
        waste: Vec::new(),
        notes,
    }
}

/// Build the header-exact inventories for `gpus` coordinator GPUs and `sparks` Spark ranks, with the drafter when `mtp` is on.
pub(super) fn inventory(
    model: &Model,
    input: &PlanInput,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    header_inventory(model.cfg(), input, mtp, gpus, sparks)
}

pub fn header_inventory(
    cfg: &NemoChonkConfig,
    input: &PlanInput,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    let checkpoint = input.checkpoint();
    let core_mode = match checkpoint.view.as_ref() {
        Some(view) => CoreNumericsMode::from_checkpoint_view(cfg, view, view.mode())?,
        None => CoreNumericsMode::from_checkpoint(cfg, false, checkpoint.core_view())?,
    };
    header_inventory_for(cfg, input, core_mode, mtp, gpus, sparks)
}

/// The trunk core arena of each card, and the same for every split with attention layers moved to card 0.
/// Layers move only on two cards without Sparks and beside an MTP drafter (#1634).
#[allow(clippy::too_many_arguments)]
fn trunk_arenas(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    core_mode: CoreNumericsMode,
    compact_core: &BTreeMap<String, cuteafd_loader_placement::formats::trellis_core::CoreProjection>,
    fp8_core: &BTreeMap<String, [usize; 2]>,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<(Vec<WeightArenaLayout>, Vec<Vec<WeightArenaLayout>>)> {
    let mut splits = cache::dsa_splits(cfg, mtp && gpus == 2 && sparks == 0).into_iter().map(|cfg| {
        (0..gpus)
            .map(|gpu| {
                WeightArenaLayout::new(
                    format!("nemochonk.r{gpu}.weights"),
                    weights::trunk_core_regions_with_compact(&cfg, tensors, core_mode, gpu, gpus, compact_core, fp8_core)?,
                )
            })
            .collect::<Result<Vec<_>>>()
    });
    let balanced = splits.next().context("NemoChonk has no attention split")??;
    Ok((balanced, splits.collect::<Result<_>>()?))
}

pub fn header_inventory_for(
    cfg: &NemoChonkConfig,
    input: &PlanInput,
    core_mode: CoreNumericsMode,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    let checkpoint = input.checkpoint();
    ensure!(
        checkpoint.missing_shards.is_empty(),
        "NemoChonk owners are header-exact: {} shards are not readable (first {})",
        checkpoint.missing_shards.len(),
        checkpoint.missing_shards[0]
    );
    if fitq2::is_fitq2_checkpoint(checkpoint) {
        let view = checkpoint.view.as_ref().context(
            "NemoChonk native FITQ 2.0 inventory requires CheckpointView::select",
        )?;
        let catalog = fitq2::Fitq2Catalog::open(cfg, view, gpus)?;
        ensure!(
            core_mode == catalog.core_mode,
            "NemoChonk FITQ 2.0 requested core mode {} differs from checkpoint core {}",
            core_mode.label(),
            catalog.core_mode.label()
        );
        let fp8_core = BTreeMap::new();
        let (targets, moved_targets) =
            trunk_arenas(cfg, &catalog.exact_tensors, core_mode, &catalog.core_projections, &fp8_core, mtp, gpus, sparks)?;
        let routed = weights::routed_layers_fitq2(cfg, &catalog, view, gpus, sparks)?;
        let routed_backend = catalog.routed_backend();
        let (mtp_arenas, mtp_expert_backend) = if mtp && catalog.has_mtp {
            if catalog.mtp_routed_is_fitq2 {
                let core = weights::mtp_core_regions_with_compact(
                    cfg,
                    &catalog.exact_tensors,
                    core_mode,
                    &catalog.core_projections,
                    &fp8_core,
                )?;
                let core_arena = WeightArenaLayout::new("nemochonk.mtp.weights", core)?;
                // Sizing-only: both Option-C tile orders (`InputMajor` / `N64Major`) have
                // identical byte sizes; runtime loading resolves the package's actual order.
                let mtp_plan = fitq2::plan_mtp_routed_staging(
                    &catalog,
                    view,
                    cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                )?
                .context("NemoChonk FITQ 2.0 MTP routed staging missing")?;
                let expert_arena = mtp_plan.arena_layout("nemochonk.mtp.experts")?;
                (Some((core_arena, expert_arena)), catalog.mtp_expert_backend())
            } else {
                match weights::mtp_arenas_with_compact(
                    cfg,
                    &catalog.exact_tensors,
                    core_mode,
                    &catalog.core_projections,
                    &fp8_core,
                    None,
                )? {
                    Some((core_arena, expert_arena, backend)) => {
                        (Some((core_arena, expert_arena)), backend)
                    }
                    None => (None, catalog.mtp_expert_backend()),
                }
            }
        } else {
            (None, catalog.mtp_expert_backend())
        };
        let vision = catalog.vision_inventory(cfg, view)?;
        return Ok(recipe::Inventory {
            gpus,
            sparks,
            core_mode,
            routed_backend,
            mtp_expert_backend,
            compact_core: catalog.core_projections,
            fp8_core,
            targets,
            moved_targets,
            routed,
            mtp: mtp_arenas,
            vision,
            a8_block: Some(catalog.a8_block),
        });
    }
    let tensors: Vec<(String, Vec<usize>, u64)> = checkpoint
        .tensors
        .iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length))
        .collect();
    let checkpoint_has_mtp = core::checkpoint_has_mtp(cfg, checkpoint);
    let compact_core = if core_mode.is_trellis() {
        let codebook = cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(
            &checkpoint.config,
        )
        .unwrap_or(cuteafd_loader_io::Exl3Codebook::Mcg);
        core::compact_projections(cfg, checkpoint, checkpoint_has_mtp, codebook, gpus)?
    } else {
        BTreeMap::new()
    };
    let fp8_core = if core_mode.is_block_fp8() {
        core::fp8_projections(cfg, checkpoint, checkpoint_has_mtp)?
    } else {
        BTreeMap::new()
    };
    let (targets, moved_targets) = trunk_arenas(cfg, &tensors, core_mode, &compact_core, &fp8_core, mtp, gpus, sparks)?;

    let moe_sublayers: Vec<usize> = cfg
        .moe_blocks()
        .into_iter()
        .map(|b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let first_sublayer = moe_sublayers
        .first()
        .copied()
        .context("NemoChonk config has no routed MoE blocks")?;
    let routed_is_exl3 = is_nemochonk_exl3_config(&checkpoint.config)
        || checkpoint.contains_tensor(&format!("layers.{first_sublayer}.experts.0.w1.trellis"));
    let (routed, routed_backend, exl3_manifest) = if routed_is_exl3 {
        let default_view;
        let view = match checkpoint.view.as_ref() {
            Some(view) => view,
            None => {
                default_view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                    &checkpoint.snapshot,
                    checkpoint.core_view(),
                )?;
                &default_view
            }
        };
        let mtp_is_exl3 =
            mtp && checkpoint.contains_tensor("mtp_layers.0.experts.0.w1.trellis");
        let shape = cuteafd_loader_io::RoutedExpertShape {
            layers: cfg.n_layers,
            first_layer: first_sublayer,
            experts: cfg.moe.num_experts,
            topk: cfg.moe.num_experts_per_tok,
            hidden: cfg.moe.expert_latent_dim,
            intermediate: cfg.moe.expert_hidden_dim,
            draft_stages: usize::from(mtp_is_exl3),
            draft_experts: if mtp_is_exl3 { cfg.moe.num_experts } else { 0 },
            activation: cuteafd_core::ExpertActivation::ClampedRelu2,
        };
        let manifest = cuteafd_loader_placement::families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest_view_sparse(
            view,
            shape,
            &moe_sublayers,
            checkpoint.tensors.iter().map(|t| &t.meta),
            super::NEMOCHONK_EXL3_PREFERRED_TIERS,
        )?;
        let routed = weights::routed_layers_exl3(cfg, &manifest, gpus, sparks)?;
        let backend = RoutedBackend::Exl3 {
            codebook: manifest.codebook(),
            tiers: manifest.decoder_tiers().to_vec(),
        };
        (routed, backend, Some(manifest))
    } else {
        (weights::routed_layers(cfg, &tensors, sparks)?, RoutedBackend::Mxfp4, None)
    };
    let (mtp, mtp_expert_backend) = if mtp {
        match weights::mtp_arenas_with_compact(
            cfg,
            &tensors,
            core_mode,
            &compact_core,
            &fp8_core,
            exl3_manifest.as_ref(),
        )? {
            Some((core_arena, expert_arena, backend)) => (Some((core_arena, expert_arena)), backend),
            None => (None, MtpExpertBackend::Mxfp4),
        }
    } else {
        (None, MtpExpertBackend::Mxfp4)
    };
    let vision = cfg
        .vision
        .as_ref()
        .filter(|_| checkpoint.contains_tensor("vision_encoder.patch_conv.weight"))
        .map(|vis| StillTowerInventory::from_checkpoint(checkpoint, vis.max_merged_tokens()))
        .transpose()?;
    Ok(recipe::Inventory {
        gpus,
        sparks,
        core_mode,
        routed_backend,
        mtp_expert_backend,
        compact_core,
        fp8_core,
        targets,
        moved_targets,
        routed,
        mtp,
        vision,
        a8_block: None,
    })
}

pub(super) fn layout(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    match solve(model, input, report, opts, requested) {
        Ok(memory) => memory,
        Err(error) => {
            let fits_without_drafter = opts.native_mtp_layers > 0
                && model.has_mtp()
                && cuteafd_loader_placement::placement::expert_cache::is_capacity_shortfall(&error)
                && {
                    let mut probe_report = report.clone();
                    let mut without_mtp = opts.clone();
                    without_mtp.native_mtp_layers = 0;
                    solve(model, input, &mut probe_report, &mut without_mtp, requested).is_ok()
                };
            let (what, how) = if fits_without_drafter {
                (
                    format!(
                        "NemoChonk placement refused: {error:#} \
                         (fits without the MTP drafter; pass --mtp 0 or SPECULATOR=off)"
                    ),
                    "It fits without the MTP drafter: pass --mtp 0 or SPECULATOR=off to serve without it. \
                     Otherwise use more Spark ranks, automatic RTX onboarding, CORE_VIEW=fp8-compact (on \
                     checkpoints with qscale_weight), a smaller KV format, fewer PREFIX_SLOTS, or a larger \
                     --spark-memory-cap.",
                )
            } else {
                (
                    format!("NemoChonk placement refused: {error:#}"),
                    "Use more Spark ranks, automatic RTX onboarding, CORE_VIEW=fp8-compact (on checkpoints \
                     with qscale_weight), a smaller KV format, fewer PREFIX_SLOTS, or a larger --spark-memory-cap.",
                )
            };
            report.refuse_placement(what.clone(), how);
            empty(vec![what])
        }
    }
}

fn solve(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    let cfg = model.cfg();
    let gpus = opts.rtx_bytes.len();
    let sparks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    ensure!(
        matches!(gpus, 1 | 2),
        "NemoChonk runs on 1 or 2 RTX coordinators, not {gpus}"
    );
    // Local MXFP4 execution uses the same registered expert geometry as Spark.
    ensure!(
        model.routed_is_exl3() || super::spark_package_key(cfg).is_some(),
        "NemoChonk MXFP4 geometry {:?} has no registered AOT package",
        recipe::geometry(cfg)
    );
    let max_sparks = if model.routed_is_exl3() {
        (cfg.moe.expert_hidden_dim / 128).min(8)
    } else {
        cfg.moe.expert_hidden_dim / weights::slice_block(cfg.moe.expert_hidden_dim, sparks.max(1))
    };
    ensure!(
        sparks <= max_sparks && sparks <= 8,
        "{sparks} Spark ranks exceed the supported slice capacity ({max_sparks}, transport max 8)"
    );
    ensure!(
        !opts.expert_swap_boundary.is_enabled(),
        "NemoChonk EXPERT_SWAP_BOUNDARY={} requires a native FITQ 2.0 checkpoint",
        opts.expert_swap_boundary
    );
    ensure!(
        !opts.host_embedding,
        "NemoChonk keeps its BF16 embedding on the coordinator GPU"
    );

    let attention = report.requested_attention;
    ensure!(
        attention.is_none_or(|a| a != AttentionPlacement::Context),
        "NemoChonk has no context-split DSA executor (2 RTX split GDP heads and alternate whole DSA owners)"
    );
    ensure!(
        gpus == 1 || attention != Some(AttentionPlacement::Heads),
        "NemoChonk on 2 RTX assigns DSA in alternating whole layers; ATTENTION_PLACEMENT=heads is not an executor (use auto or layers)"
    );
    ensure!(
        gpus == 2 || attention != Some(AttentionPlacement::Layers),
        "NemoChonk on 1 RTX keeps all blocks on GPU 0; ATTENTION_PLACEMENT=layers requires 2 RTX GPUs (use auto or heads)"
    );
    report.attention_placement = if gpus == 1 {
        AttentionPlacement::Heads
    } else {
        AttentionPlacement::Layers
    };
    if opts.inventory {
        return Ok(empty(vec![
            "NemoChonk inventory: run --layout for the joint owner solve".into(),
        ]));
    }

    let limits = super::prefill_limits();
    let prefill = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, sparks, limits)?;
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = p::PrefillShape {
        rows: prefill.unit_rows,
        waves: prefill.waves,
    };

    let decode_rows = u64::from(opts.decode_rows.max(1));
    cache::check_decode_rows(decode_rows)?;
    let slots = opts.resolved_concurrency("nemochonk");
    cuteafd_core::concurrency::validate("nemochonk", slots)?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots),
        "NemoChonk GDP state slots follow CONCURRENCY ({slots})"
    );

    let mtp = opts.native_mtp_layers > 0 && model.has_mtp();
    if opts.kv_tier.is_enabled() {
        ensure!(
            !mtp,
            "NemoChonk KV_TIER={} does not yet support native MTP pooled draft pages; pass --mtp 0 (or use --kv-tier off) (#1521)",
            opts.kv_tier.label()
        );
        if opts.kv_tier.uses_spark() {
            ensure!(
                sparks > 0,
                "NemoChonk KV_TIER={} requires connected Spark ranks (got 0 Sparks; #1521)",
                opts.kv_tier.label()
            );
        }
    }
    let inv = inventory(model, input, mtp, gpus, sparks)?;
    // What the routed experts decode and prefill in: a FITQ 2.0 checkpoint's automatic parts follow the installed bank.
    let (decode, fitq_prefill) = if fitq2::is_fitq2_checkpoint(input.checkpoint()) {
        let view = input.checkpoint().view.as_ref().context(
            "NemoChonk FITQ 2.0 placement requires CheckpointView::select",
        )?;
        let catalog = fitq2::Fitq2Catalog::open(cfg, view, gpus)?;
        let decision = catalog.resolve_decode(
            cfg, input, opts.fitq_decode, super::decode_manifest(Some(opts)),
            gpus, sparks, usize::try_from(decode_rows)?, mtp,
        )?;
        let decode = decision.decode;
        report.exl3_decode = Some(decision);
        let prefill = catalog.resolve_prefill(
            cfg, opts.fitq_prefill, super::decode_manifest(Some(opts)).filter(|path| path.is_file()),
            gpus, sparks, usize::try_from(shape.rows.max(decode_rows))?, decode,
        )?;
        (decode, prefill)
    } else {
        let decode = recipe::check_fitq2_decode(
            opts.fitq_decode, &input.checkpoint().snapshot, &inv.routed_backend,
            false, inv.a8_block, usize::try_from(decode_rows)?, sparks,
        )?;
        (decode, opts.fitq_prefill)
    };
    let kv = opts.nemochonk_kv;

    let ceiling = cfg.max_position_embeddings as u64;
    ensure!(
        opts.context_tokens <= ceiling,
        "requested context {} exceeds NemoChonk max_position_embeddings {ceiling}",
        opts.context_tokens
    );
    let context = if opts.context_tokens == 0 {
        ceiling
    } else {
        opts.context_tokens
    };

    let host_geom = cache::prefix_geometry(cfg, gpus, kv, mtp, decode_rows)?;
    let slot_bytes = host_geom.mark_bytes;
    let (total, free) = cuteafd_loader_plan::plan::layout::recipe_host_memory(opts)?;
    let entries = opts.prefix_entries("nemochonk");
    let prefix = cache::prefix_budget(
        host_geom,
        total,
        cache::PrefixRequest {
            context,
            slots,
            entries,
            mark_budget: opts.mimo_prefix_mark_bytes,
            host_bytes: opts.host_cache_bytes,
            placement: opts.host_cache_placement,
            kv_tier: opts.kv_tier,
        },
    )?;
    let host_prefix = prefix.host_prefix;
    let marks = opts.prefix_slots.unwrap_or(prefix.marks);
    opts.record_marks(slots, entries, slot_bytes, marks, host_prefix.is_some());
    if opts.kv_tier.is_enabled() {
        ensure!(
            marks > 0,
            "NemoChonk KV_TIER={} requires at least 1 device mark slot (got PREFIX_SLOTS=0; #1521)",
            opts.kv_tier.label()
        );
    }
    ensure!(
        host_prefix.is_none() || opts.kv_tier.is_enabled() || marks == prefix.marks,
        "NemoChonk host retention requires {} device staging marks", prefix.marks
    );

    let sampled = opts.measured_cards("nemochonk")?;
    let mut budgets: Vec<p::Budget> = match &sampled {
        Some(sampled) => sampled.iter().map(|card| cuteafd_loader_plan::plan::card_memory::sampled_coordinator_budget(
            card.rank, card, placement::reserve::gpu("nemochonk"), "NemoChonk pre-weight card sample",
        )).collect(),
        None => opts
            .rtx_bytes
            .iter()
            .enumerate()
            .map(|(gpu, &bytes)| recipe::planned_budget(gpu as u8, bytes))
            .collect(),
    };
    budgets.extend((0..sparks).map(|rank| recipe::spark_budget(rank as u8, opts.spark_capacity(rank))));
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: host_headroom,
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });

    let onboard = match opts.resolve_onboard(inv.routed.len()) {
        Some(placement::Onboard::Layers(count)) => p::Pin::Exact(count as u64),
        _ => p::Pin::Auto,
    };
    let vision_mode = if inv.vision.is_some() {
        report.vision
    } else if report.vision == MediaMode::Auto {
        MediaMode::Off
    } else {
        report.vision
    };
    let media_cache_bytes = opts.media_cache_bytes.unwrap_or((8u64 << 30).min(total / 20));
    let spark_exl3_workspaces = if sparks > 0 && inv.routed_backend.is_exl3() {
        let executions = recipe::spark_executions_for(
            cfg,
            &inv.routed_backend,
            decode_rows,
            shape.rows,
            shape.waves,
            decode.routed,
        )?;
        if fitq2::is_fitq2_checkpoint(input.checkpoint()) {
            let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
                unreachable!("checked is_exl3")
            };
            workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                cfg,
                *codebook,
                tiers,
                sparks,
                &executions,
                fitq_prefill,
                decode,
                inv.a8_block,
                opts.workspace_manifest.as_deref(),
            )?
        } else {
            workspace::spark_exl3_workspaces_from_catalog_if_installed(
                input.expert_catalog()?,
                cfg,
                sparks,
                &executions,
                fitq_prefill,
                opts.workspace_manifest.as_deref(),
            )?
        }
    } else {
        None
    };
    let raw_host_quota = host_prefix.map_or(0, |(q, _)| q);
    let kv_tier_host = if opts.kv_tier.is_enabled() {
        let spark_caps: Vec<u64> = (0..sparks).map(|r| opts.spark_capacity(r)).collect();
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                opts.kv_tier,
                raw_host_quota,
                opts.host_cache_bytes.is_some(),
                &spark_caps,
                opts.target_pool_tokens,
                host_geom,
                entries,
                opts.prefix_min_tokens,
            )
            .context("NemoChonk KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let mut settings = recipe::Settings {
        device_sampling: true,
        context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
        pool: opts.pool_tokens,
        target: opts.target_pool_tokens,
        slots,
        marks,
        decode_rows,
        prefill: shape,
        kv,
        onboard,
        mtp,
        vision: vision_mode,
        vision_replicas: opts.vision_replicas,
        vision_peer_ranks: None,
        media_cache_bytes,
        graphs: opts.decode_graphs,
        host_prefix,
        replies: opts.spark_reply_formats,
        weight_limit: (opts.weight_budget_bytes > 0)
            .then_some(placement::ResidentWeights(opts.weight_budget_bytes)),
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill,
        fitq_decode: decode,
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces,
        partial_expert_cache: None,
        dmabuf_kv: opts.kv_tier.uses_spark(),
        kv_tier_host,
    };
    let initial_state = recipe::place_dsa(
        cfg,
        &inv,
        |cfg, inv| recipe::solve(cfg, inv, &settings, budgets.clone()),
        |(plan, _, encoder)| recipe::dsa_rank(plan, encoder.as_ref()),
    )
    .map_err(|refusal| anyhow::anyhow!("{refusal}"))?;
    let spark_cfg = initial_state.0.clone();

    let (kv_tier_host, (cfg, inv, (plan, no_onboard, encoder)), mut spark_kv_plan) =
        recipe::finalize_kv_tier_host_with_readmit(
            &spark_cfg,
            gpus,
            sparks,
            kv.dsa,
            opts.kv_tier,
            raw_host_quota,
            opts.host_cache_bytes.is_some(),
            opts.target_pool_tokens,
            host_geom,
            entries,
            opts.prefix_min_tokens,
            "NemoChonk",
            kv_tier_host,
            initial_state,
            |(_, _, (plan, _, _))| plan,
            |next_host| {
                let mut refined = settings.clone();
                refined.kv_tier_host = next_host;
                recipe::place_dsa(
                    cfg,
                    &inv,
                    |cfg, inv| recipe::solve(cfg, inv, &refined, budgets.clone()),
                    |(plan, _, encoder)| recipe::dsa_rank(plan, encoder.as_ref()),
                )
                .map_err(|refusal| anyhow::anyhow!("{refusal}"))
            },
        )?;
    let cfg = &cfg;
    let _ = &inv;
    settings.kv_tier_host = kv_tier_host;

    let onboarded = plan
        .decisions
        .onboard_layers
        .iter()
        .flatten()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut items = plan.items(p::Location::coordinator(gpu as u8))?;
        if sampled.is_none() {
            items.push(Item::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                placement::ArchContext::coordinator(opts.rtx_bytes[gpu], None).context_bytes,
                Basis::Estimated,
            ));
        }
        items.extend(placement::reserve::gpu_item("nemochonk"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: sampled.as_ref().map_or(opts.rtx_bytes[gpu], |s| s[gpu].logical_bytes),
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let mut widest = 0u64;
    for rank in 0..sparks {
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let items = plan.items(location)?;
        widest = widest.max(
            items
                .iter()
                .filter(|i| i.category == Category::Experts)
                .map(|i| i.bytes)
                .sum(),
        );
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items,
        });
    }

    let mut spark_kv_note = None;
    if let Some(spark_kv_plan) = spark_kv_plan.take() {
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, &spark_kv_plan);
        let host_summary = kv_tier_host.as_ref().map_or_else(
            || format!("HOST_CACHE_BYTES={:.2} GiB", raw_host_quota as f64 / GIB),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary,
        );
        spark_kv_note = Some(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted GDP marks: {host_summary}, other_bytes=0)",
            opts.kv_tier.label(),
            spark_kv_plan.per_rank_arena_bytes as f64 / GIB,
            spark_kv_plan.cluster_arena_bytes as f64 / GIB,
            spark_kv_plan.complete_vault_tokens,
            spark_kv_plan.complete_native_units,
            spark_kv_plan.per_rank_registration_bytes,
        ));
    } else if let Some(host_plan) = kv_tier_host.as_ref() {
        spark_kv_note = Some(format!(
            "KV_TIER={}: {}, other_bytes=0",
            opts.kv_tier.label(),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
        ));
    }

    report.encoder = encoder;

    let effective_host_bytes = kv_tier_host.map_or(raw_host_quota, |p| p.total_pinned_bytes);
    let host = host_ledger(&plan, total, free, host_headroom, effective_host_bytes)?;
    report.host_budget_bytes = host.host_budget_bytes;
    report.host_ledger = Some(host);
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    report.onboard_layers = Some(onboarded);
    report.max_pool_tokens_no_onboard = no_onboard;
    report.solver_placement = Some(
        recipe::execution(cfg, &inv, &settings, &plan, no_onboard)
            .map_err(|refusal| anyhow::anyhow!("{refusal}"))?,
    );
    let routed_bytes: u64 = inv.routed.iter().map(|l| l.whole.bytes()).sum();
    report.bytes_by_owner.insert(
        "coordinator trunk core arenas".into(),
        inv.targets.iter().map(|t| t.bytes() as u64).sum(),
    );
    report.bytes_by_owner.insert(
        if inv.routed_backend.is_exl3() {
            "routed EXL3/FITQ expert weights".into()
        } else {
            "routed MXFP4 expert weights".into()
        },
        routed_bytes,
    );
    if let Some((mtp_core, mtp_experts)) = &inv.mtp {
        if mtp {
            report
                .bytes_by_owner
                .insert("MTP core arena".into(), mtp_core.bytes() as u64);
            report.bytes_by_owner.insert(
                if inv.mtp_expert_backend.is_exl3() {
                    "MTP EXL3/FITQ experts arena".into()
                } else {
                    "MTP MXFP4 experts arena".into()
                },
                mtp_experts.bytes() as u64,
            );
        }
    }
    report.spark_rank_share = if routed_bytes == 0 {
        0.0
    } else {
        widest as f64 / routed_bytes as f64
    };
    report.solved_spark_expert_layers = Some(
        inv.routed[onboarded..]
            .iter()
            .map(|l| l.sublayer as u32)
            .filter(|_| sparks > 0)
            .collect(),
    );
    report.speculator = Some(if mtp { "mtp" } else { "off" });

    let vision_active = report
        .encoder
        .as_ref()
        .is_some_and(EncoderPlacement::vision_on);
    // Emit structured [UNQUALIFIED_WORK] warnings for feasible unmeasured cells (zero topology allowlists).
    let cell = ServingCell {
        cfg,
        checkpoint: input.checkpoint(),
        rtx: gpus,
        sparks,
        concurrency: slots,
        decode_rows,
        mtp_depth: if mtp { opts.native_mtp_layers } else { 0 },
        decode_graphs: opts.decode_graphs,
        prefill_rows: prefill.unit_rows,
        prefill_waves: prefill.waves,
        replies: opts.spark_reply_formats,
        fitq_prefill,
        vision: vision_active,
        kv,
        host_prefix: host_prefix.is_some(),
        fitq_decode: decode,
        rtx_experts: onboarded > 0 || (mtp && inv.mtp_expert_backend.is_exl3()),
        rtx_trunk_experts: onboarded > 0,
        spark_experts: sparks > 0 && onboarded < inv.routed.len(),
    };
    report.unqualified_work_warnings.extend(cell.unmeasured());

    // Memory-admitted sizing result vs shared serving capability admission check
    // (identical to runtime `options::resolve` + `startup::check`).
    let capability = recipe::check_serving_capabilities(&recipe::ServingRequest {
        gpus,
        sparks,
        has_vision: vision_active,
        kv,
        decode_rows,
        decode_graphs: opts.decode_graphs,
        spark_replies: opts.spark_reply_formats,
        prefill_waves: shape.waves,
    });
    report.sizing_admitted = report.fits && report.placement_supported;
    let exl3_export_ready = match &inv.routed_backend {
        weights::RoutedBackend::Mxfp4 => Ok(()),
        weights::RoutedBackend::Exl3 { codebook, tiers, .. } => {
            let pkg = super::spark_exl3_package_key(cfg, *codebook, tiers).ok_or_else(|| {
                anyhow::anyhow!(
                    "NemoChonk EXL3/{} geometry {:?} has no registered AOT package",
                    codebook.marker(),
                    recipe::geometry(cfg)
                )
            });
            match pkg {
                Ok(package) => cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(
                    &package,
                    cfg.moe.expert_hidden_dim,
                    sparks.max(1),
                )
                .map(|_| ())
                .map_err(|err| anyhow::anyhow!("{err}")),
                Err(err) => Err(err),
            }
        }
    };
    report.native_serving_admitted =
        report.sizing_admitted && capability.is_ok() && exl3_export_ready.is_ok();
    if let Err(refusal) = capability {
        report.refuse_placement(
            format!("NemoChonk serving capability refusal: {refusal}"),
            "adjust launch options to the admitted NemoChonk serving surface (1x/2x RTX, fp8/bf16/i8 KV or i8:i4/i4 target KV, DECODE_ROWS=64|128, DECODE_GRAPHS=on|off, local host cache, BF16 Spark replies or release FP8/NVFP4 with Nano MXFP4 experts, 1..=3 prefill waves)",
        );
    }
    if let Err(missing) = exl3_export_ready {
        report.refuse_placement(
            format!("NemoChonk ungated EXL3/FITQ routed package not yet exported: {missing}"),
            "export and register the ungated clamped_relu2 EXL3/FITQ routed package in spark-package-ranges.json and PROGRAMS.json (#923 / #993)",
        );
    }

    let bpt = cache::total_kv_bytes_per_token(cfg, kv, mtp)?;
    let routed_label = if inv.routed_backend.is_exl3() {
        "EXL3/FITQ"
    } else {
        "MXFP4"
    };
    let mut notes = vec![
        format!(
            "NemoChonk shared contract (#962/#967/#993): {gpus} RTX ({}), {sparks} Spark ranks; core={} ({}); \
             pool {} tokens ({bpt} B/tok, GQA_KV_CACHE={}, DRAFT_KV_CACHE={}); C{slots} GDP slots + {marks} device marks \
             ({} B/slot); DECODE_ROWS {decode_rows}; {onboarded} of {} routed MoE blocks onboarded ({})",
            if gpus == 1 {
                "every block on rtx0"
            } else {
                "GDP heads split, DSA blocks alternate whole owners, dense/shared FFN TP2"
            },
            input.checkpoint().core_view().name(),
            inv.core_mode.label(),
            plan.pool_tokens,
            kv.dsa.label(),
            kv.draft.label(),
            slot_bytes,
            inv.routed.len(),
            if gpus == 1 { "whole blocks" } else { "TP2 halves" },
        ),
        if sparks > 0 {
            format!(
                "Spark: LayerShard {routed_label} slices of {} remote MoE blocks; widest rank {:.2} GiB",
                inv.routed.len().saturating_sub(onboarded),
                widest as f64 / GIB
            )
        } else {
            format!("0 Sparks: all routed {routed_label} expert blocks resident on coordinator RTX GPU(s)")
        },
    ];
    if !inv.moved_targets.is_empty() {
        notes.push(recipe::dsa_split_note(cfg));
    }
    if let Some(note) = spark_kv_note {
        notes.push(note);
    }
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: Vec::new(),
        notes,
    })
}

/// Solved memory-admission outcome for [`super::NemoChonk`]'s native FITQ 2.0 executable plan seam.
pub(super) struct Fitq2SolveOutcome {
    pub host_ledger: HostLayout,
    pub warnings: Vec<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    pub memory_layout: MemoryLayout,
    pub onboard_layers: usize,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub decode_rows: usize,
    /// The resolved `EXL3_PREFILL`: its routed part names INT8 or 16 bits.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    pub mtp: bool,
    pub encoder: Option<EncoderPlacement>,
    pub capability: std::result::Result<(), recipe::ServingRefusal>,
    /// When `EXPERT_SWAP_BOUNDARY=static|on` admitted partial experts with `onboard_layers == 0`,
    /// holds `workspace_rows` (`decode_rows`) so the program bank verifies `rtx-tp1` up to that bound.
    pub partial_rtx_workspace_rows: Option<usize>,
}

/// Run the shared NemoChonk contract placement solver (`recipe::solve`) for a native FITQ 2.0
/// checkpoint, producing a real `MemoryLayout` with `other_bytes == 0` across all RTX and Spark
/// devices without touching legacy HF/MC classification paths.
pub(super) fn solve_fitq2(
    cfg: &NemoChonkConfig,
    catalog: &fitq2::Fitq2Catalog,
    ctx: &cuteafd_loader_plan::plan::fitq2::Fitq2PlanContext<'_>,
    opts: &LayoutOptions,
    effective_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    effective_decode: cuteafd_loader_placement::plan::fitq_decode::Decode,
) -> Result<Fitq2SolveOutcome> {
    let gpus = opts.rtx_bytes.len();
    let sparks = ctx.options.placement.spark_ranks();
    ensure!(
        matches!(gpus, 1 | 2),
        "NemoChonk FITQ 2.0 runs on 1 or 2 RTX coordinators, not {gpus}"
    );
    if sparks > 0 {
        let split = cuteafd_core::tp_units::fitq_spark_split(sparks, cfg.moe.expert_hidden_dim)
            .map_err(|_| anyhow::anyhow!(
                "NemoChonk FITQ 2.0 runs on 0 or 1..=8 Sparks (got {sparks}; intermediate {})",
                cfg.moe.expert_hidden_dim
            ))?;
        ensure!(
            split.ep <= cfg.moe.num_experts,
            "NemoChonk FITQ 2.0 EP{} exceeds {} routed experts",
            split.ep,
            cfg.moe.num_experts
        );
    }
    ensure!(
        !opts.host_embedding,
        "NemoChonk keeps its BF16 embedding on the coordinator GPU"
    );

    let attention = ctx.options.attention_placement;
    ensure!(
        attention.is_none_or(|a| a != AttentionPlacement::Context),
        "NemoChonk has no context-split DSA executor (2 RTX split GDP heads and alternate whole DSA owners)"
    );
    ensure!(
        gpus == 1 || attention != Some(AttentionPlacement::Heads),
        "NemoChonk on 2 RTX assigns DSA in alternating whole layers; ATTENTION_PLACEMENT=heads is not an executor (use auto or layers)"
    );
    ensure!(
        gpus == 2 || attention != Some(AttentionPlacement::Layers),
        "NemoChonk on 1 RTX keeps all blocks on GPU 0; ATTENTION_PLACEMENT=layers requires 2 RTX GPUs (use auto or heads)"
    );

    let mut limits = super::prefill_limits();
    let manifest_path = opts.workspace_manifest.as_deref();
    let manifest_for_limits = manifest_path
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
            p.is_file().then_some(p)
        });
    if let Some(mpath) = manifest_for_limits {
        if let Ok(manifest) = ctx.input.manifest(mpath) {
            if let Some(rows) = manifest["capacities"]["prefill_rows"].as_u64() {
                limits.max_unit_rows = limits.max_unit_rows.min(rows);
            }
        }
    }
    let waves = cuteafd_loader_plan::plan::layout::requested_prefill_waves(opts);
    let unit_rows = (opts.prefill_rows > 0)
        .then_some(opts.prefill_rows)
        .or(opts.prefill_unit_rows);
    let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(
        sparks,
        limits,
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
            unit_rows,
            waves,
            span_rows: opts.prefill_span_rows,
            reserve_rows: opts.prefill_reserve_rows,
        },
    )?;
    let shape = p::PrefillShape {
        rows: prefill.unit_rows,
        waves: prefill.waves,
    };

    let decode_rows = u64::from(opts.decode_rows.max(1));
    cache::check_decode_rows(decode_rows)?;
    let slots = opts.resolved_concurrency("nemochonk");
    cuteafd_core::concurrency::validate("nemochonk", slots)?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots),
        "NemoChonk GDP state slots follow CONCURRENCY ({slots})"
    );

    let mtp = opts.native_mtp_layers > 0 && catalog.has_mtp;
    if opts.expert_swap_boundary.is_enabled() && gpus > 1 && catalog.is_ragged {
        anyhow::bail!(
            "NemoChonk EXPERT_SWAP_BOUNDARY={} on {gpus} coordinator GPUs does not yet support ragged FITQ 2.0 checkpoints; \
             use 1 coordinator GPU or EXPERT_SWAP_BOUNDARY=off",
            opts.expert_swap_boundary
        );
    }
    if opts.kv_tier.is_enabled() {
        ensure!(
            !mtp,
            "NemoChonk KV_TIER={} does not yet support native MTP pooled draft pages; pass --mtp 0 (or use --kv-tier off) (#1521)",
            opts.kv_tier.label()
        );
        if opts.kv_tier.uses_spark() {
            ensure!(
                sparks > 0,
                "NemoChonk KV_TIER={} requires connected Spark ranks (got 0 Sparks; #1521)",
                opts.kv_tier.label()
            );
        }
    }
    let inv = header_inventory_for(cfg, ctx.input, catalog.core_mode, mtp, gpus, sparks)?;
    let kv = opts.nemochonk_kv;

    let ceiling = cfg.max_position_embeddings as u64;
    ensure!(
        opts.context_tokens <= ceiling,
        "requested context {} exceeds NemoChonk max_position_embeddings {ceiling}",
        opts.context_tokens
    );
    let context = if opts.context_tokens == 0 {
        ceiling
    } else {
        opts.context_tokens
    };

    let host_geom = cache::prefix_geometry(cfg, gpus, kv, mtp, decode_rows)?;
    let slot_bytes = host_geom.mark_bytes;
    let (total, free) = cuteafd_loader_plan::plan::layout::recipe_host_memory(opts)?;
    let entries = opts.prefix_entries("nemochonk");
    let prefix = cache::prefix_budget(
        host_geom,
        total,
        cache::PrefixRequest {
            context,
            slots,
            entries,
            mark_budget: opts.mimo_prefix_mark_bytes,
            host_bytes: opts.host_cache_bytes,
            placement: opts.host_cache_placement,
            kv_tier: opts.kv_tier,
        },
    )?;
    let host_prefix = prefix.host_prefix;
    let marks = opts.prefix_slots.unwrap_or(prefix.marks);
    opts.record_marks(slots, entries, slot_bytes, marks, host_prefix.is_some());
    if opts.kv_tier.is_enabled() {
        ensure!(
            marks > 0,
            "NemoChonk KV_TIER={} requires at least 1 device mark slot (got PREFIX_SLOTS=0; #1521)",
            opts.kv_tier.label()
        );
    }
    ensure!(
        host_prefix.is_none() || opts.kv_tier.is_enabled() || marks == prefix.marks,
        "NemoChonk host retention requires {} device staging marks",
        prefix.marks
    );

    let sampled = opts.measured_cards("nemochonk")?;
    let mut budgets: Vec<p::Budget> = match &sampled {
        Some(sampled) => sampled.iter().map(|card| cuteafd_loader_plan::plan::card_memory::sampled_coordinator_budget(
            card.rank, card, placement::reserve::gpu("nemochonk"), "NemoChonk pre-weight card sample",
        )).collect(),
        None => opts
            .rtx_bytes
            .iter()
            .enumerate()
            .map(|(gpu, &bytes)| recipe::planned_budget(gpu as u8, bytes))
            .collect(),
    };
    budgets.extend(
        (0..sparks).map(|rank| recipe::spark_budget(rank as u8, opts.spark_capacity(rank))),
    );
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: host_headroom,
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });

    let onboard = match opts.resolve_onboard(inv.routed.len()) {
        Some(placement::Onboard::Layers(count)) => p::Pin::Exact(count as u64),
        _ => p::Pin::Auto,
    };
    let vision_mode = if inv.vision.is_some() {
        ctx.options.vision
    } else if ctx.options.vision == MediaMode::Auto {
        MediaMode::Off
    } else {
        ctx.options.vision
    };
    let media_cache_bytes = opts.media_cache_bytes.unwrap_or((8u64 << 30).min(total / 20));
    // `auto` prefills in INT8 where the installed bank holds the programs of this launch's expert batches.
    let effective_prefill = catalog.resolve_prefill(
        cfg, effective_prefill, super::decode_manifest(Some(opts)).filter(|path| path.is_file()),
        gpus, sparks, usize::try_from(shape.rows.max(decode_rows))?, effective_decode,
    )?;
    let spark_exl3_workspaces = if sparks > 0 {
        let executions = recipe::spark_executions_for(
            cfg,
            &inv.routed_backend,
            decode_rows,
            shape.rows,
            shape.waves,
            effective_decode.routed,
        )?;
        let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
            unreachable!("FITQ 2.0 routed backend is always Exl3(FitqF32)")
        };
        workspace::spark_exl3_workspaces_from_fitq2_if_installed(
            cfg,
            *codebook,
            tiers,
            sparks,
            &executions,
            effective_prefill,
            effective_decode,
            inv.a8_block,
            manifest_path,
        )?
    } else {
        None
    };

    // Prefer exact installed SM120 RTX/MTP manifests (covering the slot class's `slot_sentinel`
    // and multi-package uniform + `-ragged` bindings when ragged layers coexist with filled layers);
    // fall back to the exact offline SM120 formula when no valid C5/C6 SM120 bank is installed yet
    // so pre-C5/C6 plans still preserve their solved `memory_layout` while
    // `verify_fitq2_program_bank` refuses executability.
    let planned_onboard = match onboard {
        p::Pin::Exact(n) => n as usize,
        p::Pin::Auto => inv.routed.len(),
    };
    let trunk_ragged_modes = catalog.trunk_ragged_modes(cfg, planned_onboard);
    let rtx_expert_workspace = if !matches!(onboard, p::Pin::Exact(0)) && !trunk_ragged_modes.is_empty() {
        let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
            unreachable!("FITQ 2.0 routed backend is always Exl3(FitqF32)")
        };
        workspace::rtx_exl3_workspace_from_fitq2_packages_if_installed(
            cfg,
            *codebook,
            tiers,
            gpus,
            shape.rows.max(decode_rows),
            effective_prefill,
            effective_decode,
            inv.a8_block,
            manifest_path,
            &trunk_ragged_modes,
        )
        .ok()
        .flatten()
    } else {
        None
    };
    let mtp_expert_workspace = if mtp && catalog.mtp_routed_is_fitq2 {
        workspace::rtx_exl3_workspace_from_fitq2_packages_if_installed(
            cfg,
            cuteafd_loader_io::Exl3Codebook::FitqF32,
            catalog.routed_manifest.draft_decoder_tiers(),
            1,
            decode_rows,
            effective_prefill,
            effective_decode,
            inv.a8_block,
            manifest_path,
            &[catalog.mtp_is_ragged],
        )
        .ok()
        .flatten()
    } else {
        None
    };

    let raw_host_quota = host_prefix.map_or(0, |(q, _)| q);
    let kv_tier_host = if opts.kv_tier.is_enabled() {
        let spark_caps: Vec<u64> = (0..sparks).map(|r| opts.spark_capacity(r)).collect();
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                opts.kv_tier,
                raw_host_quota,
                opts.host_cache_bytes.is_some(),
                &spark_caps,
                opts.target_pool_tokens,
                host_geom,
                entries,
                opts.prefix_min_tokens,
            )
            .context("NemoChonk FITQ 2.0 KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let mut settings = recipe::Settings {
        device_sampling: true,
        context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
        pool: opts.pool_tokens,
        target: opts.target_pool_tokens,
        slots,
        marks,
        decode_rows,
        prefill: shape,
        kv,
        onboard,
        mtp,
        vision: vision_mode,
        vision_replicas: opts.vision_replicas,
        vision_peer_ranks: None,
        media_cache_bytes,
        graphs: opts.decode_graphs,
        host_prefix,
        replies: opts.spark_reply_formats,
        weight_limit: (opts.weight_budget_bytes > 0)
            .then_some(placement::ResidentWeights(opts.weight_budget_bytes)),
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        rtx_expert_workspace,
        mtp_expert_workspace,
        fitq_prefill: effective_prefill,
        fitq_decode: effective_decode,
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces,
        partial_expert_cache: None,
        dmabuf_kv: opts.kv_tier.uses_spark(),
        kv_tier_host,
    };

    let swap = recipe::ExpertSwapOptions {
        boundary: opts.expert_swap_boundary,
        prefill_on_card: opts.expert_prefill_on_card,
        saved_use: opts.saved_use.clone(),
        ..Default::default()
    };
    let RoutedBackend::Exl3 {
        codebook: routed_codebook,
        tiers: routed_tiers,
    } = &inv.routed_backend
    else {
        unreachable!("FITQ 2.0 routed backend is always Exl3(FitqF32)")
    };
    let rtx_ws_for = |ws_rows: usize, compact: bool| -> Result<workspace::RtxExpertWorkspace> {
        let rows_u64 = u64::try_from(ws_rows)?;
        let modes: &[bool] = if compact && inv.routed.iter().all(|layer| layer.is_ragged) {
            &[true]
        } else if compact {
            &[false, true]
        } else {
            &[false]
        };
        if let Some(ws) = workspace::rtx_exl3_workspace_from_fitq2_packages_if_installed(
            cfg,
            *routed_codebook,
            routed_tiers,
            gpus,
            rows_u64,
            effective_prefill,
            effective_decode,
            inv.a8_block,
            manifest_path,
            modes,
        )
        .ok()
        .flatten()
        {
            return Ok(ws);
        }
        let prefill_policy = crate::placement::families::nemochonk::check_fitq2_prefill(
            effective_prefill,
            &inv.routed_backend,
            inv.a8_block,
        )?;
        let programs = cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
            prefill: prefill_policy,
            decode: effective_decode.routed,
            c6_decode: false,
        };
        workspace::rtx_exl3_workspace_parts_for_backend_packages(
            cfg,
            (cfg.moe.expert_hidden_dim / gpus) as u64,
            rows_u64,
            &inv.routed_backend,
            programs,
            modes.len(),
        )
    };
    let initial_admitted = recipe::place_dsa(
        cfg,
        &inv,
        |cfg, inv| {
            recipe::admit_with_boundary(
                cfg,
                catalog,
                ctx.view,
                inv,
                settings.clone(),
                budgets.clone(),
                cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                &swap,
                &rtx_ws_for,
            )
        },
        |admitted| recipe::dsa_rank(&admitted.solved, admitted.encoder.as_ref()),
    )?;
    let spark_cfg = initial_admitted.0.clone();

    let (kv_tier_host, (cfg, inv, admitted), mut spark_kv_plan) =
        recipe::finalize_kv_tier_host_with_readmit(
            &spark_cfg,
            gpus,
            sparks,
            kv.dsa,
            opts.kv_tier,
            raw_host_quota,
            opts.host_cache_bytes.is_some(),
            opts.target_pool_tokens,
            host_geom,
            entries,
            opts.prefix_min_tokens,
            "NemoChonk FITQ 2.0",
            kv_tier_host,
            initial_admitted,
            |(_, _, adm)| &adm.solved,
            |next_host| {
                let mut refined = settings.clone();
                refined.kv_tier_host = next_host;
                recipe::place_dsa(
                    cfg,
                    &inv,
                    |cfg, inv| {
                        recipe::admit_with_boundary(
                            cfg,
                            catalog,
                            ctx.view,
                            inv,
                            refined.clone(),
                            budgets.clone(),
                            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                            &swap,
                            &rtx_ws_for,
                        )
                    },
                    |admitted| recipe::dsa_rank(&admitted.solved, admitted.encoder.as_ref()),
                )
            },
        )?;
    let cfg = &cfg;
    let _ = &inv;
    settings.kv_tier_host = kv_tier_host;
    let plan = admitted.solved;
    let encoder = admitted.encoder;
    let onboarded = admitted.placement.onboard_layers;

    let mut devices = Vec::with_capacity(gpus + sparks);
    for gpu in 0..gpus {
        let mut items = plan.items(p::Location::coordinator(gpu as u8))?;
        ensure!(
            !items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
            "NemoChonk FITQ 2.0 rtx{gpu} layout contains forbidden \"other\" bytes"
        );
        if sampled.is_none() {
            items.push(Item::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                placement::ArchContext::coordinator(opts.rtx_bytes[gpu], None).context_bytes,
                Basis::Estimated,
            ));
        }
        items.extend(placement::reserve::gpu_item("nemochonk"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: sampled.as_ref().map_or(opts.rtx_bytes[gpu], |s| s[gpu].logical_bytes),
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let mut widest = 0u64;
    for rank in 0..sparks {
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let items = plan.items(location)?;
        ensure!(
            !items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
            "NemoChonk FITQ 2.0 spark{rank} layout contains forbidden \"other\" bytes"
        );
        widest = widest.max(
            items
                .iter()
                .filter(|i| i.category == Category::Experts)
                .map(|i| i.bytes)
                .sum(),
        );
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items,
        });
    }

    let mut spark_kv_note = None;
    if let Some(spark_kv_plan) = spark_kv_plan.take() {
        cuteafd_loader_plan::plan::layout::attach_spark_kv_tier_items(&mut devices, &spark_kv_plan);
        let host_summary = kv_tier_host.as_ref().map_or_else(
            || format!("HOST_CACHE_BYTES={:.2} GiB", raw_host_quota as f64 / GIB),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary,
        );
        spark_kv_note = Some(format!(
            "KV_TIER={}: Spark #1519 vault {:.2} GiB/rank ({:.2} GiB cluster, {} tokens in {} units, reg {} B/rank, vaulted GDP marks: {host_summary}, other_bytes=0)",
            opts.kv_tier.label(),
            spark_kv_plan.per_rank_arena_bytes as f64 / GIB,
            spark_kv_plan.cluster_arena_bytes as f64 / GIB,
            spark_kv_plan.complete_vault_tokens,
            spark_kv_plan.complete_native_units,
            spark_kv_plan.per_rank_registration_bytes,
        ));
    } else if let Some(host_plan) = kv_tier_host.as_ref() {
        spark_kv_note = Some(format!(
            "KV_TIER={}: {}, other_bytes=0",
            opts.kv_tier.label(),
            cuteafd_loader_plan::plan::layout::format_kv_tier_host_vault_summary(host_plan),
        ));
    }

    let vision_active = encoder.as_ref().is_some_and(EncoderPlacement::vision_on);
    let capability = recipe::check_serving_capabilities(&recipe::ServingRequest {
        gpus,
        sparks,
        has_vision: vision_active,
        kv,
        decode_rows,
        decode_graphs: opts.decode_graphs,
        spark_replies: opts.spark_reply_formats,
        prefill_waves: shape.waves,
    });

    let bpt = cache::total_kv_bytes_per_token(cfg, kv, mtp)?;
    let mut notes = vec![
        format!(
            "NemoChonk native FITQ 2.0 (#993/#1061): {gpus} RTX ({}), {sparks} Spark ranks; core={}; \
             pool {} tokens ({bpt} B/tok, GQA_KV_CACHE={}, DRAFT_KV_CACHE={}); C{slots} GDP slots + {marks} device marks \
             ({} B/slot); DECODE_ROWS {decode_rows}; {onboarded} of {} routed MoE blocks onboarded ({})",
            if gpus == 1 {
                "every block on rtx0"
            } else {
                "GDP heads split, DSA blocks alternate whole owners, dense/shared FFN TP2"
            },
            inv.core_mode.label(),
            plan.pool_tokens,
            kv.dsa.label(),
            kv.draft.label(),
            slot_bytes,
            inv.routed.len(),
            if gpus == 1 { "whole blocks" } else { "TP2 halves" },
        ),
        if sparks > 0 {
            format!(
                "Spark: LayerShard FITQ 2.0 slices of {} remote MoE blocks; widest rank {:.2} GiB",
                inv.routed.len().saturating_sub(onboarded),
                widest as f64 / GIB
            )
        } else {
            "0 Sparks: all routed FITQ 2.0 expert blocks resident on coordinator RTX GPU(s)".into()
        },
    ];
    if !inv.moved_targets.is_empty() {
        notes.push(recipe::dsa_split_note(cfg));
    }
    if let Some(cache) = &admitted.partial_expert_cache {
        let pull_note = cache.online.as_ref().map_or_else(String::new, |o| {
            let pull_raw: u64 = (0..o.sizing.rtx_world())
                .filter_map(|c| o.sizing.card_pull(c).ok())
                .map(|c| c.pull_area_raw_bytes)
                .sum();
            format!(", pull_area_bytes={pull_raw}, k_stage={}", o.sizing.k_stage)
        });
        let prefill_note = if cache.split.prefill.is_some() { ", prefill_on_card=all" } else { "" };
        notes.push(format!(
            "EXPERT_SWAP_BOUNDARY={}: rtx_world={}, pinned_layers={}, partial_layers={}, cached_experts={}, arena_bytes={}{pull_note}{prefill_note}",
            cache.plan.boundary,
            cache.rtx_world(),
            onboarded,
            cache.partial_layer_ids.len(),
            cache.plan.cached_expert_count,
            cache.total_arena_bytes(),
        ));
    } else if opts.expert_swap_boundary.is_enabled() {
        let mode = opts.expert_swap_boundary;
        let note = match &admitted.partial_cache_fallback {
            Some(recipe::PartialCacheFallback::SparkCapacityShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: Spark capacity could not fit online expert export allocations ({detail}); kept whole-layer placement (use EXPERT_SWAP_BOUNDARY=static or add Spark headroom)"
            ),
            Some(recipe::PartialCacheFallback::CardVramShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: insufficient card VRAM above the {} token KV pool ({detail}; off onboard_layers={onboarded}); kept whole-layer placement (set POOL_TOKENS below {} to budget card VRAM for partial experts)",
                plan.pool_tokens, plan.pool_tokens,
            ),
            Some(recipe::PartialCacheFallback::HostOrOtherShortfall { detail }) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: host/staging capacity could not fit partial cache staging ({detail}); kept whole-layer placement"
            ),
            Some(recipe::PartialCacheFallback::OnlyCompactLayers) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: every layer on the Sparks is stored compactly and stays whole; kept whole-layer placement"
            ),
            Some(recipe::PartialCacheFallback::AllLayersOnCards) => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: all {onboarded} routed layers already live on cards; kept whole-layer placement"
            ),
            None => format!(
                "EXPERT_SWAP_BOUNDARY={mode}: fell back to whole-layer placement (off onboard_layers={onboarded})"
            ),
        };
        notes.push(note);
    }
    if let Some(note) = spark_kv_note {
        notes.push(note);
    }

    let cell = ServingCell {
        cfg,
        checkpoint: ctx.input.checkpoint(),
        rtx: gpus,
        sparks,
        concurrency: slots,
        decode_rows,
        mtp_depth: if mtp { opts.native_mtp_layers } else { 0 },
        decode_graphs: opts.decode_graphs,
        prefill_rows: prefill.unit_rows,
        prefill_waves: prefill.waves,
        replies: opts.spark_reply_formats,
        fitq_prefill: effective_prefill,
        vision: vision_active,
        kv,
        host_prefix: host_prefix.is_some(),
        fitq_decode: effective_decode,
        rtx_experts: onboarded > 0 || (mtp && catalog.mtp_routed_is_fitq2),
        rtx_trunk_experts: onboarded > 0,
        spark_experts: sparks > 0 && onboarded < inv.routed.len(),
    };
    let mut warnings = cell.unmeasured();
    warnings.extend(fitq2::expert_swap_unqualified_warning(
        cfg,
        opts.expert_swap_boundary,
        gpus,
        sparks,
        mtp,
        catalog.has_ragged_trunk_layers(),
    ));
    let partial_rtx_workspace_rows = admitted
        .partial_expert_cache
        .as_ref()
        .map(|c| c.workspace_rows);
    let effective_host_bytes = kv_tier_host.map_or(raw_host_quota, |p| p.total_pinned_bytes);
    Ok(Fitq2SolveOutcome {
        host_ledger: host_ledger(&plan, total, free, host_headroom, effective_host_bytes)?,
        warnings,
        memory_layout: MemoryLayout {
            devices,
            pool_tokens: plan.pool_tokens,
            waste: Vec::new(),
            notes,
        },
        onboard_layers: onboarded,
        fitq_prefill: effective_prefill,
        prefill_rows: shape.rows,
        prefill_waves: shape.waves,
        decode_rows: usize::try_from(decode_rows)?,
        mtp,
        encoder,
        capability,
        partial_rtx_workspace_rows,
    })
}
