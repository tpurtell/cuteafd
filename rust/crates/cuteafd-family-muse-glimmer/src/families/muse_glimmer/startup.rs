//! Measured startup uses the same placement recipe as offline planning.
use super::{
    backend::Glimmer,
    engine::{Engine, Kv, Rank},
    serve::{self, ServeArgs},
    vision::Binding,
    weights::{ExactProjections, Weights},
};
use crate::shared::{
    decode_graph,
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{device::Device, weight_arena::DeviceWeightArena},
    prefix::budget::HostBudget,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, memory_policy::MemoryPolicy};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::Checkpoint,
    plan::{admission, ID},
};
use cuteafd_loader_placement::placement::{self, graph_reserve, planner as p};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, MediaMode};
use std::{path::Path, rc::Rc};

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
    // SAFETY: operator-selected native ABI. Library outlives streams, executables and all device owners.
    let lib = unsafe { NativeLibrary::load(&args.native_lib)? };
    lib.cuda_set_device(ids[0])?;
    let devices = ids
        .iter()
        .map(|&id| Device { library: &lib, id })
        .collect::<Vec<_>>();
    let programs = devices
        .iter()
        .map(|d| {
            d.run(|| {
                lib.programs()?
                    .with_manifest_for_sms(&args.manifest, lib.sm_count()? as usize)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut projections = std::collections::BTreeMap::new();
    let owner = admission::vision_owner(args.vision.vision, args.vision.vision_replicas, world)?;
    let mut vision_modules = None;
    let inventory = RuntimeInventory::measure(&lib, &ids, InventoryPhase::PreWeight, |id| {
        let rank = ids
            .iter()
            .position(|&x| x == id)
            .context("unknown Glimmer rank")?;
        let package = &programs[rank];
        if !layouts[rank].dense.is_empty() {
            package.load_matching(|s| s.contains("fitq_q4k6"))?;
        }
        projections.insert(
            id,
            ExactProjections::load(package, &layouts[rank], width, prefill)?,
        );
        if owner == Some(rank) {
            vision_modules = Some(lib.preload_muse_vision()?);
        }
        if world == 2 {
            lib.cuda_enable_peer(ids[1 - rank])?;
            lib.peer_exchange_initialize()?;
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
    let media_bytes = if args.vision.vision == MediaMode::Off {
        0
    } else {
        args.vision
            .media_cache_bytes
            .unwrap_or((8u64 << 30).min(total / 20))
    };
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: placement::reserve::host(total, args.prefix.host_cache_headroom_bytes)
            .checked_add(media_bytes)
            .context("Glimmer host headroom overflow")?,
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    let mut opts = LayoutOptions {
        rtx_bytes: inventory.gpus.iter().map(|g| g.total_bytes).collect(),
        head_split: world == 2,
        vision_replicas: args.vision.vision_replicas,
        context_tokens: args.max_context.unwrap_or(0),
        decode_rows: width as u32,
        decode_lanes: 1,
        decode_graphs: args.decode_graphs,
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
        ..Default::default()
    };
    let admitted = admission::solve(
        &checkpoint.source,
        &mut opts,
        prefill as u64,
        args.vision.vision,
        budgets,
    )?;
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
            "graph_basis":{"basis":"bytes","enabled":args.decode_graphs,"buckets":false,"reserve_policy":policies}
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
    let mut ready = serve::Ready::load(
        args,
        &lib,
        &admitted.encoder,
        admitted.host_prefix.unwrap_or_default().0,
        media_bytes,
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
    let mut ranks = Vec::new();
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
                width.max(prefill),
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
            rank,
            world,
            plan.request.context.maximum as usize,
            policies[rank].bytes,
            prefill,
        )?;
        decode_graph::device::set_reserve_policy(device.id, policies[rank])?;
        ranks.push(r);
    }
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
    lib.cuda_set_device(ids[0])?;
    let mut engine = Engine::new(ranks)?;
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
