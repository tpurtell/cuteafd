//! Measured startup uses the same placement recipe as offline planning.
use super::{
    backend::Glimmer,
    draft::{self, GlimmerDraft},
    engine::{Engine, Kv, Rank},
    live_rows,
    programs::AttentionProgramFilter,
    serve::{self, ServeArgs},
    vision::Binding,
    weights::{ExactProjections, Weights},
};
use crate::shared::{
    decode_graph::{self, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements},
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{device::Device, weight_arena::DeviceWeightArena},
    prefix::budget::HostBudget,
    speculation::dflash::TAP_ROWS,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, memory_policy::MemoryPolicy};
use cuteafd_ffi::{
    draft_projection::{batch_rows, DraftProjections},
    nvfp4_w4a16_linear::Nvfp4W4a16Linear,
    NativeLibrary,
};
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::Checkpoint,
    plan::{admission, drafter::DEFAULT_DRAFT_SEQUENCES, ID},
};
use cuteafd_loader_placement::{
    placement::{self, graph_reserve, planner as p},
    serving_capacity::peer_wait_diagnostics,
};
use cuteafd_loader_plan::{
    draft_physical::GlmDflashConfig,
    draft_representation::GlmDraftRepresentation,
    plan::{encoder::EncoderKind, layout::LayoutOptions},
};
use std::{collections::BTreeSet, path::Path, rc::Rc};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FitqProgramFilter {
    cores: BTreeSet<String>,
    decode_inputs: BTreeSet<String>,
    stack_programs: BTreeSet<String>,
    inputs: BTreeSet<usize>,
    outputs: BTreeSet<(usize, &'static str)>,
    tp2: bool,
    include_a8: bool,
    include_a8_decode: bool,
}

impl FitqProgramFilter {
    pub(super) fn for_package(
        dense: &[cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging],
        tp2: bool,
        include_a8: bool,
        include_a8_decode: bool,
        family: &serde_json::Value,
    ) -> Result<Self> {
        let mut filter = Self::for_rank(dense, tp2, include_a8, include_a8_decode);
        // Mount can bind both the exact stack and its live twins. Charge both
        // during PreWeight, including the input and output owned by this stack.
        if include_a8_decode {
            if let Some(key) = admission::attention_stack(dense) {
                if let Some(names) = cuteafd_ffi::dense_trellis::A8Stack::declared_names(family, &key)? {
                    filter.stack_programs.extend(names);
                }
            }
        }
        Ok(filter)
    }

    fn for_rank(
        dense: &[cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging],
        tp2: bool,
        include_a8: bool,
        include_a8_decode: bool,
    ) -> Self {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        let mut cores = BTreeSet::new();
        let mut decode_inputs = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut outputs = BTreeSet::new();
        for d in dense {
            let [n, k] = d.local_shape;
            inputs.insert(k);
            let book = cuteafd_loader_io::Exl3Codebook::FitqF32.native_name(d.marker as usize);
            let shape = match d.stem.rsplit('.').next().unwrap() {
                "q_proj" | "gate_proj" if d.stem.contains(".self_attn.") => "q",
                "k_proj" | "v_proj" => "kv",
                "o_proj" => "o",
                "gate_proj" | "up_proj" => "mlp_gu",
                "down_proj" => "mlp_down",
                _ => unreachable!("validated Glimmer dense inventory"),
            };
            let tp = if tp2 { "_tp2" } else { "" };
            let suffix = if d.marker == 8 { "_k8" } else { "" };
            cores.insert(format!("{shape}{tp}_{book}{suffix}"));
            decode_inputs.insert(format!("trellis_input_k{k}_{book}_a8_decode"));
            let dtype = if d.side == TrellisSide::Input {
                "f32"
            } else {
                "bf16"
            };
            outputs.insert((n, dtype));
        }
        Self {
            cores,
            decode_inputs,
            stack_programs: BTreeSet::new(),
            inputs,
            outputs,
            tp2,
            include_a8,
            include_a8_decode,
        }
    }

    /// Load the rank's exact shape/code pairs and shared FITQ2 transforms.
    pub(super) fn matches(&self, name: &str) -> bool {
        if self.inputs.is_empty() && self.outputs.is_empty() {
            return false;
        }
        if self.stack_programs.contains(name.strip_suffix("_live").unwrap_or(name)) {
            return true;
        }
        let Some(stem) = name.strip_prefix("dense_trellis_k6_") else {
            return false;
        };
        let base = stem.strip_suffix("_live").unwrap_or(stem);
        if let Some(rest) = base.strip_prefix("trellis_glimmer_") {
            if rest.contains("_tp2_") != self.tp2 {
                return false;
            }
            return self.cores.contains(rest)
                || (self.include_a8 && rest.strip_suffix("_a8").is_some_and(|s| self.cores.contains(s)))
                || (self.include_a8_decode && rest.strip_suffix("_a8_decode").is_some_and(|s| self.cores.contains(s)))
                || rest.contains("h128");
        }
        if self.include_a8_decode && self.decode_inputs.contains(base) {
            return true;
        }
        if let Some(rest) = base.strip_prefix("glimmer_") {
            return rest.contains("h128")
                && (!rest.contains("_tp2") || rest.contains("_tp2_") == self.tp2);
        }
        if let Some(rest) = base
            .strip_prefix("trellis_input_k")
            .or_else(|| base.strip_prefix("trellis_h128_k"))
        {
            let width = rest
                .strip_suffix("_bf16_fitq2")
                .or_else(|| rest.strip_suffix("_bf16_h128"));
            return width
                .and_then(|s| s.parse::<usize>().ok())
                .is_some_and(|k| self.inputs.contains(&k));
        }
        if let Some(rest) = base.strip_prefix("trellis_output_n") {
            if let Some((width, dtype)) = rest.split_once('_') {
                return width
                    .parse::<usize>()
                    .ok()
                    .is_some_and(|n| self.outputs.contains(&(n, dtype)));
            }
        }
        false
    }
}

fn hash(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn worker(args: &ServeArgs, requests: serve::Requests<'_>) -> Result<()> {
    let ids = args.devices();
    let world = ids.len();
    let width = args.resolved_decode_rows()? as usize;
    ensure!(
        args.prefill_waves.unwrap_or(1) == 1,
        "Glimmer dense prefill uses one wave"
    );
    let prefill = args.prefill_rows.unwrap_or(4096);
    ensure!(
        (1..=4096).contains(&prefill),
        "invalid Glimmer prefill span"
    );
    let view = args
        .attention
        .selected_view
        .as_ref()
        .context("Glimmer checkpoint view")?;
    crate::cli::publish_core_view(view);
    let checkpoint = Checkpoint::open(&args.snapshot)?;
    let binding = Binding::from_view(view, checkpoint.config.vocab_size)?;
    let cfg = Rc::new(checkpoint.config.clone());
    let layouts = (0..world)
        .map(|i| checkpoint.weights(i, world))
        .collect::<Result<Vec<_>>>()?;
    let has_dense = layouts.iter().any(|l| !l.dense.is_empty());
    let manifest_json = if has_dense {
        let raw = std::fs::read(&args.manifest)
            .with_context(|| format!("read Glimmer manifest {}", args.manifest.display()))?;
        Some(
            serde_json::from_slice::<serde_json::Value>(&raw)
                .with_context(|| format!("parse Glimmer manifest {}", args.manifest.display()))?,
        )
    } else {
        None
    };
    let fitq_dense = has_dense.then_some(layouts[0].dense.as_slice());
    let fitq_prefill = admission::fitq_prefill_policy_with_manifest(
        &checkpoint.source,
        args.fitq_prefill,
        width as u32,
        fitq_dense,
        manifest_json.as_ref(),
        width.max(prefill),
    )?;
    let (fitq_decode, fitq_decode_decision) = admission::fitq_decode_decision_with_manifest(
        &checkpoint.source,
        args.fitq_decode,
        width as u32,
        fitq_dense,
        manifest_json.as_ref(),
    )?;
    if let Some(decision) = &fitq_decode_decision {
        if let Some(why) = &decision.why_exact {
            tracing::warn!(
                requested = %args.fitq_decode,
                decode = %decision.decode,
                "EXL3 decode: EXL3_DECODE={} runs at 16 bits, because {why}",
                args.fitq_decode
            );
        } else {
            tracing::info!(
                requested = %args.fitq_decode,
                decode = %decision.decode,
                "EXL3 decode"
            );
        }
    }
    // SAFETY: operator-selected native ABI. Library outlives streams, executables and all device owners.
    let lib = unsafe { NativeLibrary::load(&args.native_lib)? };
    if world == 1 { lib.observe_pinned_registrations(ids[0]); }
    lib.cuda_set_device(ids[0])?;
    let devices = ids
        .iter()
        .map(|&id| Device { library: &lib, id })
        .collect::<Vec<_>>();
    let sms: Vec<u64> = devices
        .iter()
        .map(|d| d.run(|| Ok(lib.sm_count()? as u64)))
        .collect::<Result<_>>()?;
    let programs = devices
        .iter()
        .zip(&sms)
        .map(|(d, &sm)| {
            d.run(|| {
                lib.programs()?
                    .with_manifest_for_sms(&args.manifest, sm as usize)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let draft_preload = args
        .draft
        .as_deref()
        .map(|snapshot| -> Result<_> {
            let raw: serde_json::Value = serde_json::from_slice(
                &std::fs::read(snapshot.join("config.json"))
                    .with_context(|| format!("read Glimmer drafter config {}", snapshot.display()))?,
            )?;
            let representation = GlmDraftRepresentation::from_config(&raw)?
                .unwrap_or(GlmDraftRepresentation::Bf16Only);
            let draft_ranks = if args.tp2_dflash { 2 } else { 1 };
            let draft_cfg = GlmDflashConfig::from_value(&raw)?.for_tp(draft_ranks)?;
            let block = cuteafd_loader_muse_glimmer::plan::drafter::resolve_draft_block(
                draft_cfg.block,
                args.draft_block,
            )?;
            let draft_sequences = usize::from(args.max_sequences)
                .min(DEFAULT_DRAFT_SEQUENCES)
                .max(1);
            let bf16_shapes = draft_cfg.bf16_projection_shapes(representation);
            Ok((representation, block, draft_sequences, bf16_shapes))
        })
        .transpose()?;
    let mut projections = std::collections::BTreeMap::new();
    let peers = &args.vision.vision_peers;
    let vision = args.vision.vision;
    let choose_rank = admission::choose_vision_rank(vision, world, peers.len());
    let mut owner = if choose_rank {
        None
    } else {
        Some(admission::vision_owner(
            vision,
            args.vision.vision_replicas,
            world,
            peers.len(),
        )?)
    };
    // Keep the inventory split so the planner can exclude the expert carveout
    // from the standalone tower budget, just as it does in an offline plan.
    let spark_rank_parts = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_parts(
        &peers.iter().map(ToString::to_string).collect::<Vec<_>>(),
    )?;
    let kv_formats = args.kv_formats()?;
    let kv_ring = cuteafd_loader_muse_glimmer::families::muse_glimmer::KvLayout::new(
        &cfg,
        world,
        kv_formats,
        width as u64,
    )?
    .ring
    .rows;
    let buckets_req = if !args.decode_graphs
        && args.decode_graph_buckets == DecodeGraphBuckets::Auto
    {
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off
    } else {
        args.decode_graph_buckets.into()
    };
    let (effective_buckets, decode_bucket_note) = admission::buckets_for_fitq_decode_with_manifest(
        buckets_req,
        fitq_decode,
        fitq_dense,
        manifest_json.as_ref(),
        width,
    )?;
    let want_live_programs = admission::resolve_buckets(
        effective_buckets,
        world,
        args.decode_graphs,
        width as u32,
    )?;
    let attn_filter =
        AttentionProgramFilter::for_rank(world, kv_formats, kv_ring, want_live_programs)?;
    let mut vision_modules = None;
    let mut inventory = RuntimeInventory::measure(&lib, &ids, InventoryPhase::PreWeight, |id| {
        let rank = ids
            .iter()
            .position(|&x| x == id)
            .context("unknown Glimmer rank")?;
        let package = &programs[rank];
        let (attn_loaded, attn_skipped) = package.load_matching(|s| attn_filter.matches(s))?;
        tracing::info!(
            rank,
            loaded = attn_loaded,
            skipped = attn_skipped,
            "Glimmer Stage B attention programs loaded"
        );
        if !layouts[rank].dense.is_empty() {
            let filter = FitqProgramFilter::for_package(
                &layouts[rank].dense,
                world == 2,
                fitq_prefill.dense(),
                fitq_decode.is_int8(),
                package.family_metadata("dense_trellis_k6")?,
            )?;
            let (loaded, skipped) = package.load_matching(|s| filter.matches(s))?;
            tracing::info!(
                rank,
                loaded,
                skipped,
                a8 = fitq_prefill.dense(),
                a8_decode = fitq_decode.is_int8(),
                "Glimmer FITQ programs loaded"
            );
        }
        projections.insert(
            id,
            ExactProjections::load(package, &layouts[rank], width, prefill)?,
        );
        if let Some((representation, block, draft_sequences, bf16_shapes)) = &draft_preload {
            if rank == 0 || args.tp2_dflash {
                let max_rows = batch_rows(
                    TAP_ROWS,
                    *block,
                    *draft_sequences,
                    package.capacities().decode_rows.unwrap_or(0),
                );
                if *representation == GlmDraftRepresentation::Nvfp4W4a16 {
                    let _ = Nvfp4W4a16Linear::load(package, max_rows)?;
                }
                if !bf16_shapes.is_empty() {
                    let _ = DraftProjections::load(package, bf16_shapes, max_rows)?;
                }
            }
        }
        if owner == Some(EncoderKind::Rtx { gpu: rank }) {
            vision_modules = Some(lib.preload_muse_vision()?);
        }
        if world == 2 {
            lib.cuda_enable_peer(ids[1 - rank])?;
            lib.peer_exchange_initialize()?;
            if args.tp2_dflash && args.draft.is_some() {
                lib.tp2_native_initialize()?;
                if peer_wait_diagnostics() {
                    lib.peer_diagnostic_initialize()?;
                }
            }
        }
        Ok(())
    })?;
    let mut budgets = inventory
        .gpus
        .iter()
        .enumerate()
        .map(|(i, s)| p::Budget {
            id: format!("rtx{i}"),
            locations: vec![p::Location::coordinator(i as u8)],
            physical_bytes: s.total_bytes,
            logical_bytes: MemoryPolicy::current().gpu_cap_bytes(s.total_bytes),
            headroom: placement::reserve::gpu(ID),
            baseline: p::Baseline::Sampled {
                free: s.free_bytes,
                phase: p::Phase::Load,
                source: "Glimmer preweight CUDA inventory".into(),
            },
        })
        .collect::<Vec<_>>();
    let (total, free) = cuteafd_loader_io::formats::mapped_preload::host_memory()?;
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: placement::reserve::host(total, args.prefix.host_cache_headroom_bytes),
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    let mut opts = LayoutOptions {
        rtx_bytes: inventory.gpus.iter().map(|g| g.total_bytes).collect(),
        head_split: world == 2,
        spark_rank_bytes: spark_rank_parts
            .iter()
            .map(|(available, carveout)| available.saturating_add(*carveout))
            .collect(),
        spark_rank_parts,
        vision_replicas: args.vision.vision_replicas,
        media_cache_bytes: args.vision.media_cache_bytes,
        context_tokens: args.max_context.unwrap_or(0),
        decode_rows: width as u32,
        decode_lanes: 1,
        decode_graphs: args.decode_graphs,
        decode_graph_buckets: args.decode_graph_buckets.into(),
        glimmer_kv: args.kv_formats()?,
        pool_tokens: args.pool_tokens,
        concurrency: args.max_sequences as u64,
        weight_budget_bytes: crate::shared::memory::budget::resident_weight_limit().0,
        host_cache_bytes: match args.prefix.host_cache_bytes {
            HostBudget::Auto => None,
            HostBudget::Bytes(n) => Some(n),
        },
        mimo_prefix_entries: args.prefix.prefix_cache_entries as u64,
        mimo_prefix_mark_bytes: (args.prefix.prefix_cache_mark_mib as u64)
            .checked_mul(1 << 20)
            .context("Glimmer prefix mark overflow")?,
        fitq_prefill: args.fitq_prefill,
        fitq_decode: args.fitq_decode,
        workspace_manifest: Some(args.manifest.clone()),
        glimmer_drafter_snapshot: args.draft.clone(),
        draft_block: args.draft_block,
        windowed_draft_kv: Some(args.draft_kv_cache),
        tp2_dflash: args.tp2_dflash,
        physical_sms: Some(u32::try_from(sms[0])?),
        ..Default::default()
    };
    if choose_rank {
        let forecast = admission::forecast(
            &checkpoint.source,
            &mut opts,
            prefill as u64,
            vision,
            peers.len(),
            &budgets,
            &sms,
        )?;
        let EncoderKind::Rtx { gpu } = forecast.encoder.kind else {
            anyhow::bail!("expected a local Glimmer vision tower");
        };
        owner = Some(forecast.encoder.kind);
        // Sample the selected modules before final admission. Retain the
        // attribution from the first (text) window on both devices.
        let mut measured =
            RuntimeInventory::measure(&lib, &ids, InventoryPhase::ExpertModulesPreWeight, |id| {
                if id == ids[gpu] {
                    vision_modules = Some(lib.preload_muse_vision()?);
                }
                Ok(())
            })?;
        for ((sample, prior), budget) in measured
            .gpus
            .iter_mut()
            .zip(&inventory.gpus)
            .zip(&mut budgets)
        {
            sample.module_bytes += prior.module_bytes;
            if let p::Baseline::Sampled { free, .. } = &mut budget.baseline {
                *free = sample.free_bytes;
            }
        }
        inventory = measured;
    }
    let admitted = admission::solve_with_sms(
        &checkpoint.source,
        &mut opts,
        prefill as u64,
        owner.context("unresolved Glimmer vision owner")?,
        budgets,
        &sms,
    )?;
    ensure!(
        admitted.fitq_decode == fitq_decode,
        "Glimmer FITQ decode policy ({}) differs from startup selection ({fitq_decode})",
        admitted.fitq_decode
    );
    if let Some(layout) = draft::drafter_report(&admitted, &ids)? {
        crate::shared::draft::report::publish(layout);
    }
    if let Some(warning) = &admitted.dense_warning {
        warning.emit();
    }
    let plan = &admitted.plan;
    placement::reserve::log_plan(plan, ID);
    let policies = &admitted.graph_policies;
    for (rank, policy) in policies.iter().enumerate() {
        let charge = plan
            .facts
            .allowances
            .iter()
            .filter(|a| {
                a.location == p::Location::coordinator(rank as u8)
                    && graph_reserve::is_source(&a.source)
            })
            .map(|a| a.bytes)
            .sum::<u64>();
        ensure!(
            charge == policy.bytes,
            "Glimmer graph charge differs from admitted reserve"
        );
    }
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance":{
            "schema_version":1,"family":ID,"source_commit":cuteafd_core::build_identity().commit(),
            "source_dirty":cuteafd_core::build_identity().dirty(),"toolchain":crate::shared::BUILD_TOOLCHAIN,
            "native_sha256":hash(lib.loaded_path())?,"programs_sha256":hash(&args.manifest)?,
            "layout":format!("Glimmer/TP{world}/C{}/pool{}/width{width}",args.max_sequences,plan.pool_tokens),
            "devices":inventory.gpus,"spark_world":0,"onboard_layers":0,"prefill":plan.decisions.prefill,
            "graph_basis":{
                "basis":"bytes",
                "enabled":args.decode_graphs,
                "buckets":admitted.decode_graph_buckets,
                "bucket_rungs":&admitted.decode_graph_rungs,
                "reserve_policy":policies
            }
        }
    }));
    cuteafd_bench::context::set_family(ID);
    for (key, value) in [
        ("decode-rows", width.to_string()),
        ("prefill-rows", plan.decisions.prefill.rows.to_string()),
        ("prefill-waves", plan.decisions.prefill.waves.to_string()),
        ("max-context-tokens", plan.served_context().to_string()),
        ("gqa-kv-cache", opts.glimmer_kv.full.label().into()),
        ("swa-kv-cache", opts.glimmer_kv.sliding.label().into()),
    ] {
        cuteafd_bench::context::set_resolved(key, &value);
    }
    if let Some(drafter) = &admitted.drafter {
        cuteafd_bench::context::set_resolved("draft-kv-cache", args.draft_kv_cache.label());
        cuteafd_bench::context::set_resolved("draft-block", &drafter.block.to_string());
    }
    let (prefill_value, prefill_default) = cuteafd_loader_placement::plan::fitq_prefill::reported(
        args.fitq_prefill,
        |request| {
            let policy = admission::fitq_prefill_policy_with_manifest(
                &checkpoint.source,
                request,
                width as u32,
                fitq_dense,
                manifest_json.as_ref(),
                width.max(prefill),
            )?;
            Ok(if has_dense {
                vec![("core", policy)]
            } else {
                vec![]
            })
        },
    )?;
    cuteafd_bench::context::set_resolved_with_default(
        "exl3-prefill",
        &prefill_value,
        &prefill_default,
    );
    let decode_default = if !has_dense {
        "exact".to_owned()
    } else if args.fitq_decode == cuteafd_loader_placement::plan::fitq_decode::Request::AUTO {
        fitq_decode.to_string()
    } else {
        admission::fitq_decode_policy_with_manifest(
            &checkpoint.source,
            cuteafd_loader_placement::plan::fitq_decode::Request::AUTO,
            width as u32,
            fitq_dense,
            manifest_json.as_ref(),
        )
        .unwrap_or(cuteafd_loader_placement::plan::fitq_decode::Policy::Int8)
        .to_string()
    };
    cuteafd_bench::context::set_resolved_with_default(
        "exl3-decode",
        &fitq_decode.to_string(),
        &decode_default,
    );
    let mut ready = serve::Ready::load(
        args,
        &lib,
        &admitted.encoder,
        admitted.host_prefix.unwrap_or_default().0,
        admitted.media_cache_bytes,
    )?;
    // The local encoder now retains both AOT entries on the sampled device.
    drop(vision_modules);
    let arenas = devices
        .iter()
        .zip(&layouts)
        .map(|(&d, l)| {
            DeviceWeightArena::new(d, l.arena.clone(), ArenaTag::weights("glimmer/target"))
        })
        .collect::<Result<Vec<_>>>()?;
    let live_buckets = admitted
        .decode_graph_buckets
        .then(|| admission::decode_graph_rungs(width, true));
    let mut ranks = Vec::new();
    let mut bf16_edges = Vec::new();
    let mut dense_edges = Vec::new();
    for (rank, &device) in devices.iter().enumerate() {
        let weights = device.run(|| {
            Weights::mount(
                device,
                &checkpoint,
                &layouts[rank],
                &arenas[rank],
                &programs[rank],
                projections
                    .remove(&device.id)
                    .context("missing Glimmer projection inventory")?,
                width,
                width.max(prefill),
                admitted.fitq_prefill,
                admitted.fitq_decode,
                live_buckets.as_deref(),
                admitted.dense_scratch[rank].as_ref(),
            )
        })?;
        let kv = Kv::new(
            device,
            &cfg,
            world,
            opts.glimmer_kv,
            width,
            (plan.pool_tokens / 64) as usize,
            admitted.slots as usize,
        )?;
        let r = Rank::new(
            device,
            cfg.clone(),
            Rc::new(kv),
            Rc::new(weights),
            &programs[rank],
            rank,
            world,
            plan.request.context.maximum as usize,
            policies[rank].bytes,
            prefill,
        )?;
        let (rank_bf16, rank_dense) = r.route_thresholds(width)?;
        bf16_edges.extend(rank_bf16);
        dense_edges.extend(rank_dense);
        decode_graph::device::set_reserve_policy(device.id, policies[rank])?;
        ranks.push(r);
    }
    bf16_edges.sort_unstable();
    bf16_edges.dedup();
    dense_edges.sort_unstable();
    dense_edges.dedup();
    let thresholds = live_rows::thresholds(&bf16_edges, &dense_edges);
    let mut missing_live: Vec<String> = ranks
        .iter()
        .flat_map(|r| r.missing_live_programs())
        .collect();
    missing_live.sort();
    missing_live.dedup();
    let graph_state = DecodeGraphState::effective(args.decode_graphs, policies.iter().copied());
    // When admission dropped `DECODE_GRAPH_BUCKETS=auto` to single-graph mode (TP2 or an
    // explicit `GPU_GRAPH_RESERVE` below the multi-rung working set), keep runtime aligned.
    let runtime_buckets_mode = if args.decode_graph_buckets == DecodeGraphBuckets::Auto
        && !admitted.decode_graph_buckets
    {
        if let Some(note) = &decode_bucket_note {
            tracing::info!("{note}");
        } else if world != 1 {
            tracing::info!(
                world,
                "muse_glimmer: DECODE_GRAPH_BUCKETS=auto resolved to single-graph decode on TP{world} (use DECODE_GRAPH_BUCKETS=on to force bucketed graphs)"
            );
        } else {
            let explicit_mib: Vec<f64> = policies
                .iter()
                .map(|p| p.bytes as f64 / (1024.0 * 1024.0))
                .collect();
            tracing::warn!(
                ?explicit_mib,
                "muse_glimmer: DECODE_GRAPH_BUCKETS=auto dropped to single-graph decode because explicit GPU_GRAPH_RESERVE is below the multi-rung working-set minimum"
            );
        }
        DecodeGraphBuckets::Off
    } else {
        args.decode_graph_buckets
    };
    let bucketed = live_rows::resolve(
        runtime_buckets_mode,
        world,
        live_rows::QUALIFIED,
        graph_state,
        width,
        || LiveDecodeRequirements::checked(missing_live, Vec::new()),
        &thresholds,
    )?;
    live_rows::check_charged(bucketed, admitted.decode_graph_buckets)?;
    let bucket_rungs = admission::decode_graph_rungs(width, bucketed);
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance":{
            "schema_version":1,"family":ID,"source_commit":cuteafd_core::build_identity().commit(),
            "source_dirty":cuteafd_core::build_identity().dirty(),"toolchain":crate::shared::BUILD_TOOLCHAIN,
            "native_sha256":hash(lib.loaded_path())?,"programs_sha256":hash(&args.manifest)?,
            "layout":format!("Glimmer/TP{world}/C{}/pool{}/width{width}",args.max_sequences,plan.pool_tokens),
            "devices":inventory.gpus,"spark_world":0,"onboard_layers":0,"prefill":plan.decisions.prefill,
            "graph_basis":{
                "basis":"bytes",
                "enabled":args.decode_graphs,
                "buckets":bucketed,
                "bucket_rungs":bucket_rungs,
                "reserve_policy":policies
            }
        }
    }));
    cuteafd_bench::context::set_resolved(
        "decode-graph-buckets",
        if bucketed { "on" } else { "off" },
    );
    let media = std::mem::take(&mut ready.push);
    if media.records().operands.is_empty() && media.records().steps.is_empty() {
        media.commit()?;
    } else {
        crate::shared::experts::rtx::push::load_alone_with_media(
            &args.snapshot,
            &devices,
            media,
            || Ok(()),
        )?;
    }
    let draft = admitted
        .drafter
        .as_ref()
        .map(|admitted_draft| -> Result<_> {
            let mounted = GlimmerDraft::load(&programs[0], &cfg, &checkpoint, &ranks, admitted_draft)?;
            mounted.prepare_workspace()?;
            Ok(Rc::new(mounted))
        })
        .transpose()?;
    lib.cuda_set_device(ids[0])?;
    let mut engine = Engine::new_with_draft(ranks, bucketed, draft)?;
    engine.prewarm(args.decode_graphs)?;
    let backend = Glimmer::new(
        engine,
        binding,
        admitted.marks as usize,
        plan.served_context() as usize,
        prefill,
        args.prefill_packing,
    );
    serve::schedule(args, requests, &backend, ready)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_filter(tp2: bool, include_a8: bool, include_a8_decode: bool) -> FitqProgramFilter {
        use cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::GLIMMER_EXPORT_SHAPES;
        let mut filter = FitqProgramFilter::for_rank(&[], tp2, include_a8, include_a8_decode);
        for &(shape, k, n, _, dtype) in GLIMMER_EXPORT_SHAPES {
            if shape.ends_with("_tp2") == tp2 {
                let stem = shape.strip_prefix("glimmer_").unwrap();
                filter.cores.insert(format!("{stem}_fitq_q4k6"));
                filter.decode_inputs.insert(format!("trellis_input_k{k}_fitq_q4k6_a8_decode"));
                filter.inputs.insert(k);
                filter.outputs.insert((n, dtype));
            }
        }
        filter
    }

    #[test]
    fn preload_only_the_admitted_planar_stack_and_its_live_twins() -> Result<()> {
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path())?;
        let ck = Checkpoint::open(dir.path())?;
        let mut stacks = Vec::new();
        for (suffix, widths) in [("", [4096, 256, 256, 4096]), ("_tp2", [2048, 128, 128, 2048])] {
            stacks.push(json!({
                "stack": format!("qkv_gate{suffix}"), "input_features": 6656, "output_widths": widths,
                "bits": 6, "codebook": "fitq_q4k6", "input_owner": widths.iter().sum::<usize>(), "planar": true,
                "input_program": format!("trellis_input_glimmer_qkv_gate{suffix}_fitq_q4k6_a8_decode"),
                "core_program": format!("trellis_glimmer_qkv_gate{suffix}_fitq_q4k6_a8_decode"),
                "output_program": format!("trellis_output_glimmer_qkv_gate{suffix}"),
            }));
        }
        let family = json!({"a8_decode_stacks": stacks});
        for (rank, world) in [(0, 1), (0, 2), (1, 2)] {
            let mut dense = ck.weights(rank, world)?.dense;
            let filter = |dense: &[_], decode| FitqProgramFilter::for_package(dense, world == 2, true, decode, &family);
            // The generator assigns separate signs. Share Q's record with the
            // other attention projections exactly as the K6 checkpoint does.
            assert!(filter(&dense, true)?.stack_programs.is_empty());
            let q = dense.iter().find(|d| d.stem.ends_with(".self_attn.q_proj")).unwrap();
            let prefix = q.stem.strip_suffix("q_proj").unwrap().to_owned();
            let signs = (q.sign_in_record.clone(), q.in_signs_part.clone());
            dense.retain(|d| d.stem.starts_with(&prefix) && !d.stem.ends_with(".o_proj"));
            for d in &mut dense {
                (d.sign_in_record, d.in_signs_part) = signs.clone();
            }
            assert!(filter(&dense, false)?.stack_programs.is_empty());
            let admitted = filter(&dense, true)?;
            for (i, stack) in stacks.iter().enumerate() {
                for key in ["input_program", "core_program", "output_program"] {
                    let name = format!("dense_trellis_k6_{}", stack[key].as_str().unwrap());
                    for program in [cuteafd_ffi::live_program_name(&name), name] {
                        assert_eq!(admitted.matches(&program), i + 1 == world, "{program}");
                    }
                }
            }
            let absent = FitqProgramFilter::for_package(&dense, world == 2, true, true, &json!({}))?;
            assert!(absent.stack_programs.is_empty());
            dense[0].marker = 8;
            assert!(filter(&dense, true)?.stack_programs.is_empty());
        }
        Ok(())
    }

    #[test]
    fn mixed_dense_filter_matches_only_requested_shape_code_pairs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture_with_codes(
            dir.path(), None, |_, stem| {
                if stem.ends_with(".q_proj") {
                    "plain8"
                } else if stem.ends_with(".down_proj") {
                    "fq2p5"
                } else {
                    "fq6"
                }
            },
        )?;
        let ck = Checkpoint::open(dir.path())?;
        for (world, tp, k) in [(1, "", 19968), (2, "_tp2", 9984)] {
            let layout = ck.weights(0, world)?;
            let filter = FitqProgramFilter::for_rank(&layout.dense, world == 2, true, true);
            let matches = |s: &str| filter.matches(&format!("dense_trellis_k6_trellis_{s}"));
            for suffix in ["", "_live", "_a8", "_a8_decode", "_a8_decode_live"] {
                // Q and attention gate have identical geometry and different codes.
                assert!(matches(&format!("glimmer_q{tp}_fitq_plain8_k8{suffix}")));
                assert!(matches(&format!("glimmer_q{tp}_fitq_q4k6{suffix}")));
                assert!(matches(&format!("glimmer_mlp_down{tp}_fitq_q3k2p5{suffix}")));
                assert!(!matches(&format!("glimmer_kv{tp}_fitq_plain8_k8{suffix}")));
                assert!(!matches(&format!("glimmer_mlp_down{tp}_fitq_q4k6{suffix}")));
            }
            assert!(matches("input_k6656_fitq_plain8_a8_decode_live"));
            assert!(matches(&format!("input_k{k}_fitq_q3k2p5_a8_decode")));
            assert!(!matches(&format!("input_k{k}_fitq_q4k6_a8_decode")));
        }
        Ok(())
    }

    #[test]
    fn filter_selects_only_glimmer_fq6_and_dependencies_including_fitq2_input_and_a8() -> Result<()> {
        // Verify from real FITQ2 checkpoint fixture that for_rank produces the exact rank widths.
        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path())?;
        let ck = Checkpoint::open(dir.path())?;
        assert_eq!(
            FitqProgramFilter::for_rank(&ck.weights(0, 1)?.dense, false, true, true),
            test_filter(false, true, true)
        );
        assert_eq!(
            FitqProgramFilter::for_rank(&ck.weights(0, 2)?.dense, true, false, false),
            test_filter(true, false, false)
        );

        let tp1_exact = test_filter(false, false, false);
        let tp1_a8 = test_filter(false, true, false);
        let tp1_both = test_filter(false, true, true);
        let tp2_exact = test_filter(true, false, false);
        let tp2_a8 = test_filter(true, true, false);
        let tp2_both = test_filter(true, true, true);

        let tp1_linear = [
            "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_kv_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_o_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_mlp_gu_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_mlp_down_fitq_q4k6",
        ];
        let tp2_linear = [
            "dense_trellis_k6_trellis_glimmer_q_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_kv_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_o_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_mlp_gu_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_mlp_down_tp2_fitq_q4k6",
        ];
        let tp1_deps = [
            "dense_trellis_k6_trellis_input_k4096_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k6656_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k19968_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k6656_bf16_fitq2_live",
            "dense_trellis_k6_trellis_h128_k6656_bf16_fitq2",
            "dense_trellis_k6_trellis_output_n256_bf16",
            "dense_trellis_k6_trellis_output_n4096_bf16",
            "dense_trellis_k6_trellis_output_n6656_bf16",
            "dense_trellis_k6_trellis_output_n19968_bf16",
            "dense_trellis_k6_trellis_output_n6656_bf16_live",
        ];
        let tp2_deps = [
            "dense_trellis_k6_trellis_input_k2048_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k6656_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k9984_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k9984_bf16_fitq2_live",
            "dense_trellis_k6_trellis_output_n128_bf16",
            "dense_trellis_k6_trellis_output_n2048_bf16",
            "dense_trellis_k6_trellis_output_n6656_f32",
            "dense_trellis_k6_trellis_output_n9984_bf16",
            "dense_trellis_k6_trellis_output_n6656_f32_live",
        ];
        let non_glimmer = [
            // Natural-order trellis_input is refused for FITQ2 (#1158) and must not be preloaded.
            "dense_trellis_k6_trellis_input_k2048_bf16",
            "dense_trellis_k6_trellis_input_k4096_bf16",
            "dense_trellis_k6_trellis_input_k6656_bf16",
            "dense_trellis_k6_trellis_input_k9984_bf16",
            "dense_trellis_k6_trellis_input_k19968_bf16",
            "dense_trellis_k6_trellis_input_k6656_bf16_live",
            "dense_trellis_k6_trellis_qwen4moe_qkv_fitq_q4k6",
            "dense_trellis_k6_trellis_qwen4moe_qkv_fitq_q4k6_a8",
            "dense_trellis_k6_trellis_qwen4moe_qkv_fitq_q4k6_a8_decode",
            "dense_trellis_k6_trellis_glmf_q_a_fitq_q4k6",
            "dense_trellis_k6_trellis_glmf_q_a_fitq_q4k6_a8",
            "dense_trellis_k6_trellis_glmf_dense_down_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_nemochonk_flash_dsa_q_fitq_q4k6",
            "dense_trellis_k6_trellis_nemochonk_nano_gdp_q_fitq_q4k6_a8",
            "dense_trellis_k6_trellis_input_k7168_bf16",
            "dense_trellis_k6_trellis_input_k7168_bf16_fitq2",
            "dense_trellis_k6_trellis_input_k6656_bf16_g4",
            "dense_trellis_k6_trellis_output_n248320_f32",
            "dense_trellis_k6_trellis_output_n154880_f32",
            "dense_trellis_k6_v41_h128_ingress_bf16",
            "dense_trellis_k6_v41_h128_quant_a8",
            "glmf_stage_attention",
            "qwen4_gdn_decode",
        ];

        for name in tp1_linear {
            let a8 = format!("{name}_a8");
            let a8d = format!("{name}_a8_decode");
            let a8d_live = format!("{name}_a8_decode_live");
            let live = format!("{name}_live");
            assert!(tp1_exact.matches(name), "tp1 exact must include {name}");
            assert!(tp1_exact.matches(&live), "tp1 exact must include {live}");
            assert!(!tp1_exact.matches(&a8), "tp1 exact must exclude {a8}");
            assert!(!tp1_exact.matches(&a8d), "tp1 exact must exclude {a8d}");
            assert!(!tp1_exact.matches(&a8d_live), "tp1 exact must exclude {a8d_live}");
            assert!(tp1_a8.matches(name), "tp1 a8 must include {name}");
            assert!(tp1_a8.matches(&a8), "tp1 a8 must include {a8}");
            assert!(!tp1_a8.matches(&a8d), "tp1 a8-only must exclude {a8d}");
            assert!(tp1_both.matches(&a8d), "tp1 both must include {a8d}");
            assert!(tp1_both.matches(&a8d_live), "tp1 both must include {a8d_live}");
            assert!(!tp2_exact.matches(name), "tp2 must exclude tp1 {name}");
            assert!(!tp2_a8.matches(&a8), "tp2 must exclude tp1 {a8}");
            assert!(!tp2_both.matches(&a8d), "tp2 must exclude tp1 {a8d}");
            assert!(!tp2_both.matches(&a8d_live), "tp2 must exclude tp1 {a8d_live}");
        }
        for name in tp2_linear {
            let a8 = format!("{name}_a8");
            let a8d = format!("{name}_a8_decode");
            let a8d_live = format!("{name}_a8_decode_live");
            assert!(tp2_exact.matches(name), "tp2 exact must include {name}");
            assert!(!tp2_exact.matches(&a8), "tp2 exact must exclude {a8}");
            assert!(!tp2_exact.matches(&a8d), "tp2 exact must exclude {a8d}");
            assert!(tp2_a8.matches(name), "tp2 a8 must include {name}");
            assert!(tp2_a8.matches(&a8), "tp2 a8 must include {a8}");
            assert!(!tp2_a8.matches(&a8d), "tp2 a8-only must exclude {a8d}");
            assert!(tp2_both.matches(&a8d), "tp2 both must include {a8d}");
            assert!(tp2_both.matches(&a8d_live), "tp2 both must include {a8d_live}");
            assert!(!tp1_exact.matches(name), "tp1 must exclude tp2 {name}");
            assert!(!tp1_a8.matches(&a8), "tp1 must exclude tp2 {a8}");
            assert!(!tp1_both.matches(&a8d), "tp1 must exclude tp2 {a8d}");
        }
        for name in tp1_deps {
            assert!(tp1_exact.matches(name), "tp1 exact must include dep {name}");
            assert!(tp1_a8.matches(name), "tp1 a8 must include dep {name}");
            assert!(tp1_both.matches(name), "tp1 both must include dep {name}");
        }
        for name in tp2_deps {
            assert!(tp2_exact.matches(name), "tp2 exact must include dep {name}");
            assert!(tp2_a8.matches(name), "tp2 a8 must include dep {name}");
            assert!(tp2_both.matches(name), "tp2 both must include dep {name}");
        }
        // #1111/#1147 prequant INT8 decode input steps (exact and *_live) match ONLY when include_a8_decode is enabled.
        for (name, tp1, tp2) in [
            ("dense_trellis_k6_trellis_input_k6656_fitq_q4k6_a8_decode", true, true),
            ("dense_trellis_k6_trellis_input_k4096_fitq_q4k6_a8_decode", true, false),
            ("dense_trellis_k6_trellis_input_k19968_fitq_q4k6_a8_decode", true, false),
            ("dense_trellis_k6_trellis_input_k2048_fitq_q4k6_a8_decode", false, true),
            ("dense_trellis_k6_trellis_input_k9984_fitq_q4k6_a8_decode", false, true),
            ("dense_trellis_k6_trellis_input_k6656_fitq_q4k6_a8_decode_live", true, true),
            ("dense_trellis_k6_trellis_input_k4096_fitq_q4k6_a8_decode_live", true, false),
            ("dense_trellis_k6_trellis_input_k19968_fitq_q4k6_a8_decode_live", true, false),
            ("dense_trellis_k6_trellis_input_k2048_fitq_q4k6_a8_decode_live", false, true),
            ("dense_trellis_k6_trellis_input_k9984_fitq_q4k6_a8_decode_live", false, true),
        ] {
            assert!(!tp1_exact.matches(name) && !tp1_a8.matches(name));
            assert!(!tp2_exact.matches(name) && !tp2_a8.matches(name));
            assert_eq!(tp1_both.matches(name), tp1, "tp1_both {name}");
            assert_eq!(tp2_both.matches(name), tp2, "tp2_both {name}");
        }
        // TP1 does not load TP2's F32 output, and TP2 does not load TP1's BF16 H output.
        assert!(!tp1_both.matches("dense_trellis_k6_trellis_output_n6656_f32"));
        assert!(!tp2_both.matches("dense_trellis_k6_trellis_output_n6656_bf16"));

        for name in non_glimmer {
            for (label, f) in [
                ("tp1_exact", &tp1_exact),
                ("tp1_a8", &tp1_a8),
                ("tp1_both", &tp1_both),
                ("tp2_exact", &tp2_exact),
                ("tp2_a8", &tp2_a8),
                ("tp2_both", &tp2_both),
            ] {
                assert!(!f.matches(name), "{label} must exclude non-Glimmer {name}");
            }
        }
        let empty = FitqProgramFilter::for_rank(&[], false, true, true);
        assert!(!empty.matches("dense_trellis_k6_trellis_glimmer_q_fitq_q4k6"));
        Ok(())
    }

    #[test]
    fn load_matching_excludes_non_glimmer_fitq_programs_from_union_manifest() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use serde_json::json;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let names = [
            "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6",
            "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8",
            "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode",
            "dense_trellis_k6_trellis_input_k6656_fitq_q4k6_a8_decode",
            "dense_trellis_k6_trellis_glimmer_q_tp2_fitq_q4k6",
            "dense_trellis_k6_trellis_input_k6656_bf16",
            "dense_trellis_k6_trellis_input_k6656_bf16_fitq2",
            "dense_trellis_k6_trellis_output_n4096_bf16",
            "dense_trellis_k6_trellis_qwen4moe_qkv_fitq_q4k6",
            "dense_trellis_k6_trellis_qwen4moe_qkv_fitq_q4k6_a8",
            "dense_trellis_k6_trellis_glmf_q_a_fitq_q4k6",
            "dense_trellis_k6_trellis_nemochonk_flash_dsa_q_fitq_q4k6",
            "dense_trellis_k6_trellis_input_k7168_bf16",
        ];
        let entries: Vec<_> = names
            .iter()
            .map(|name| {
                json!({
                    "name": name,
                    "capacity_rows": 4096,
                    "pointers": [{"name": "x"}],
                    "scalars": [{"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {}
                })
            })
            .collect();
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, serde_json::to_vec(&json!({"programs": entries}))?)?;
        let programs = library.programs()?.with_manifest(&manifest)?;

        let tp1_exact = test_filter(false, false, false);
        assert_eq!(programs.load_matching(|n| tp1_exact.matches(n))?, (3, 10));

        let tp1_a8 = test_filter(false, true, false);
        assert_eq!(programs.load_matching(|n| tp1_a8.matches(n))?, (4, 9));

        let tp1_both = test_filter(false, true, true);
        assert_eq!(programs.load_matching(|n| tp1_both.matches(n))?, (6, 7));
        Ok(())
    }

    #[test]
    fn startup_fitq_decode_auto_resolves_complete_empty_and_partial_manifests() -> Result<()> {
        use cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::GLIMMER_EXPORT_SHAPES;
        use cuteafd_loader_placement::{
            plan::fitq_decode::{Decode, Policy, Request},
            serving_capacity::decode_graph_buckets::BucketsMode,
        };
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path())?;
        let ck = Checkpoint::open(dir.path())?;
        let tp1_weights = ck.weights(0, 1)?;

        let build = |with_a8_decode: bool, with_live: bool| -> serde_json::Value {
            let mut policies = Vec::new();
            let mut programs = Vec::new();
            let mut seen_in = BTreeSet::new();
            let mut seen_out = BTreeSet::new();
            let mut seen_a8d_in = BTreeSet::new();
            let mut owners = std::collections::BTreeMap::<usize, usize>::new();
            for &(_, k, n, _, _) in GLIMMER_EXPORT_SHAPES {
                owners.entry(k).and_modify(|v| *v = (*v).max(n)).or_insert(n);
            }
            let push_live = |programs: &mut Vec<serde_json::Value>, spec: serde_json::Value, add: bool| {
                if add {
                    let mut live = spec.clone();
                    live["name"] = json!(cuteafd_ffi::live_program_name(spec["name"].as_str().unwrap()));
                    live["pointers"].as_array_mut().unwrap().push(json!({"name": cuteafd_ffi::LIVE_ROWS_POINTER}));
                    live["geometry"]["live_rows"] = json!(true);
                    programs.push(live);
                }
                programs.push(spec);
            };
            for &(name, k, n, side, out_dtype) in GLIMMER_EXPORT_SHAPES {
                let native = format!("trellis_{name}_fitq_q4k6");
                let input = format!("trellis_input_k{k}_bf16_fitq2");
                let output = format!("trellis_output_n{n}_{out_dtype}");
                let mut policy = json!({
                    "shape": name, "input_features": k, "output_features": n, "sharded_side": side,
                    "codebook": "fitq_q4k6", "native_program": native, "native_input": input,
                    "output_program": output,
                });
                if with_a8_decode {
                    let a8d_in = format!("trellis_input_k{k}_fitq_q4k6_a8_decode");
                    let a8d = format!("{native}_a8_decode");
                    let owner = owners[&k];
                    let counter_owner = n == owner;
                    policy["a8_decode_input"] = json!(a8d_in);
                    policy["a8_decode_program"] = json!(a8d);
                    if seen_a8d_in.insert(k) {
                        let scratch = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, k, owner).unwrap();
                        push_live(&mut programs, json!({
                            "name": format!("dense_trellis_k6_{a8d_in}"), "capacity_rows": 64,
                            "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                            "scalars": [{"type": "int32"}, {"type": "int32"}],
                            "scratch_bytes_at_capacity": {"scratch": scratch},
                            "geometry": {"input_features": k, "output_features": owner, "codebook": "fitq_q4k6",
                                "max_rows": 64, "exact_row_cap": 64, "activation_precision": "int8_k128"}
                        }), with_live);
                    }
                    let core_scratch = cuteafd_ffi::dense_trellis::fitq_a8_decode_core_scratch_bytes(
                        64, k, n, counter_owner,
                    ).unwrap();
                    push_live(&mut programs, json!({
                        "name": format!("dense_trellis_k6_{a8d}"), "capacity_rows": 64,
                        "pointers": [{"name": "payload"}, {"name": "scratch"}, {"name": "output"}],
                        "scalars": [{"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"scratch": core_scratch},
                        "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                            "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                            "activation_precision": "int8_k128", "prequant_input": true,
                            "counter_owner": counter_owner, "max_rows": 64, "exact_row_cap": 64,
                            "decode_route_thresholds": [], "input_dtype": "bf16", "fitq_abi": 1}
                    }), with_live);
                }
                if seen_in.insert(k) {
                    push_live(&mut programs, json!({
                        "name": format!("dense_trellis_k6_{input}"), "capacity_rows": 4096,
                        "pointers": [{"name": "input"}, {"name": "suh"}, {"name": "rotated"}, {"name": "input_block_scales"}],
                        "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                        "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"}
                    }), true);
                }
                if seen_out.insert((n, out_dtype)) {
                    push_live(&mut programs, json!({
                        "name": format!("dense_trellis_k6_{output}"), "capacity_rows": 4096,
                        "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                        "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                        "geometry": {"features": n, "output_dtype": out_dtype, "max_rows": 4096}
                    }), true);
                }
                policies.push(policy);
            }
            json!({"families": {"dense_trellis_k6": {"abi_version": 1, "fitq_abi": 1, "row_policies": policies}}, "programs": programs})
        };

        let complete = build(true, true);
        let empty = build(false, false);

        // Complete bank: auto selects Int8 and feeds include_a8_decode=true into FitqProgramFilter.
        let (p_auto, d_auto) = admission::fitq_decode_decision_with_manifest(
            &ck.source, Request::AUTO, 64, Some(&tp1_weights.dense), Some(&complete),
        )?;
        assert_eq!(p_auto, Policy::Int8);
        assert_eq!(d_auto.as_ref().map(|d| (d.decode, d.why_exact.as_deref())),
            Some((Decode { core: Policy::Int8, routed: Policy::Int8 }, None)));
        let filter_auto = FitqProgramFilter::for_rank(&tp1_weights.dense, false, true, p_auto.is_int8());
        assert!(filter_auto.matches("dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode_live"));
        assert_eq!(
            admission::buckets_for_fitq_decode_with_manifest(
                BucketsMode::On, p_auto, Some(&tp1_weights.dense), Some(&complete), 64,
            )?,
            (BucketsMode::On, None)
        );

        // Empty bank: auto cleanly falls back to Exact with explicit reason; int8 fails closed.
        let (p_empty, d_empty) = admission::fitq_decode_decision_with_manifest(
            &ck.source, Request::AUTO, 64, Some(&tp1_weights.dense), Some(&empty),
        )?;
        assert_eq!(p_empty, Policy::Exact);
        assert!(d_empty.as_ref().and_then(|d| d.why_exact.as_deref()).is_some_and(|w| w.contains("no FITQ INT8 decode programs")));
        let filter_empty = FitqProgramFilter::for_rank(&tp1_weights.dense, false, true, p_empty.is_int8());
        assert!(!filter_empty.matches("dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode"));
        assert!(admission::fitq_decode_decision_with_manifest(
            &ck.source, Request::INT8, 64, Some(&tp1_weights.dense), Some(&empty),
        ).is_err());

        // Partial exact bank (strip one matrix policy): auto fails closed naming the missing program.
        let mut partial_exact = complete.clone();
        for p in partial_exact["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
            if p["shape"] == "glimmer_q" {
                p.as_object_mut().unwrap().retain(|k, _| !k.starts_with("a8_decode"));
            }
        }
        let err = admission::fitq_decode_decision_with_manifest(
            &ck.source, Request::AUTO, 64, Some(&tp1_weights.dense), Some(&partial_exact),
        ).unwrap_err().to_string();
        assert!(err.contains("trellis_glimmer_q_fitq_q4k6_a8_decode"), "{err}");

        // Partial live bank (drop one live twin): startup buckets check refuses under auto & on.
        let mut partial_live = complete.clone();
        partial_live["programs"].as_array_mut().unwrap().retain(|p| {
            p["name"].as_str() != Some("dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode_live")
        });
        for mode in [BucketsMode::Auto, BucketsMode::On] {
            let err = admission::buckets_for_fitq_decode_with_manifest(
                mode, p_auto, Some(&tp1_weights.dense), Some(&partial_live), 64,
            ).unwrap_err().to_string();
            assert!(err.contains("trellis_glimmer_q_fitq_q4k6_a8_decode_live"), "{mode:?}: {err}");
        }
        // Buckets=off stays accepted on partial live bank because live twins are not used.
        assert_eq!(
            admission::buckets_for_fitq_decode_with_manifest(
                BucketsMode::Off, p_auto, Some(&tp1_weights.dense), Some(&partial_live), 64,
            )?,
            (BucketsMode::Off, None)
        );
        Ok(())
    }
}
