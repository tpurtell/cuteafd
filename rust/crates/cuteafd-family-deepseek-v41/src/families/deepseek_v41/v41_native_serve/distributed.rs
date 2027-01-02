//! Production owners for the 20/20 attention split and bottom-up TP2 experts.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use super::*;
use crate::families::deepseek_v41::v41_backbone_cache::CachePlacement;
use crate::families::deepseek_v41::v41_backbone_execution::DistributedExecution;
use crate::families::deepseek_v41::v41_backbone_shared::tp2::Weights as SharedWeights;
use crate::families::deepseek_v41::v41_engram::placement::{PlacedEngram, PlacedEngramWeights};
use crate::families::deepseek_v41::v41_experts::tp2_ffn;
use crate::shared::memory::device::Device;
use crate::families::deepseek_v41::v41_target_head::distributed_target::DistributedTargetHead;
use crate::families::deepseek_v41::v41_target_pass::{DistributedTargetPass, TargetTapWave};
use std::rc::Rc;
use crate::families::deepseek_v41::v41_projection_tp2::Kind;

/// The drafter of a FITQ 2.0 target, on GPU1 with half its experts on GPU0 under `--tp2-dspark-experts`. It loads by its
/// own snapshot's route, before the target's group: pushed as a group of the cards alone, or through the mount.
#[allow(clippy::too_many_arguments)]
fn load_external_draft<'a>(lib: &'a NativeLibrary, devices: [Device<'a>; 2],
    drafter: &cuteafd_loader_placement::OfficialV41Catalog, args: &crate::cli::NativeServeArgs, capacity: u32, lanes: u8,
    budgets: [usize; 2], width: usize, programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>)
    -> Result<crate::shared::memory::device::DeviceOwner<'a, crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights<'a>>> {
    use crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights;
    use crate::shared::experts::rtx::{dense, push::{self, PushPolicy}};
    const STAGING: usize = 16 << 20;
    if !args.tp2_dspark_experts {
        return push::load_alone(drafter.snapshot(), &[devices[1]], || devices[1].own(|| DsparkWeights::load_serving_with_programs(
            lib, drafter, capacity, args.concurrency, lanes, budgets[1], STAGING, width, programs)));
    }
    let pushed = PushPolicy::for_snapshot(drafter.snapshot())?.plan(|| {
        let (prepared, records) = dense::recording(|| devices[1].own(|| DsparkWeights::prepare_serving_tp2(
            lib, drafter, args.concurrency, lanes, budgets, STAGING, width)))?;
        let stages = super::coordinator_push::draft_halves(drafter, devices, &records, prepared.expert_resident_bytes())?;
        devices[1].own(|| prepared.into_inner().install(stages))
    }).context("V4.1 drafter push")?;
    match pushed {
        Some(weights) => Ok(weights),
        None => devices[1].own(|| DsparkWeights::load_serving_tp2_with_programs(lib, drafter, capacity, args.concurrency,
            lanes, budgets, STAGING, width, programs)),
    }
}

pub(super) fn worker(mut args: crate::cli::NativeServeArgs, work: super::Work<'_>) -> Result<()> {
    if let admission::LocalLayers::Count(count) = args.rtx_expert_layers {
        if args.expert_swap_boundary.is_enabled() {
            ensure!(count <= 40, "dual RTX expert layers must be 0..=40");
        } else {
            cuteafd_loader_placement::families::deepseek_v41::validate_dual_rtx_expert_layers(count)?;
        }
    }
    // AOT kernels keep their full scratch; row storage follows live capacity.
    let capacity = cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
        .context("invalid V4.1 prefill batch")?;
    let decode_rows = args.resolved_decode_rows();
    super::super::graph_policy::set_prefill_rows(args.prefill_batch_tokens)?;
    super::super::graph_policy::set_decode_rows(decode_rows)?;
    let lib = std::sync::Arc::new(unsafe {
        NativeLibrary::load_for_experts(&args.native_lib, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    lib.cuda_set_device(0)?;
    let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
    for device in devices { device.run(|| lib.cuda_enable_peer(1 - device.id))?; }
    let memory_checkpoint = |stage: &str| -> Result<()> {
        let occupied = devices.map(|d| d.run(|| { let (free, total) = lib.cuda_memory_info()?; Ok(total - free) }))
            .into_iter().collect::<Result<Vec<_>>>()?;
        tracing::info!(stage, occupied_bytes=?occupied, "dual RTX startup memory");
        crate::shared::inventory::startup_probe(&lib, &[0, 1], &format!("v41/{stage}"), Default::default())?;
        Ok(())
    };
    memory_checkpoint("CUDA contexts and peer access")?;
    let catalog = super::open_catalog(&args)?;
    cuteafd_bench::context::set_family(catalog.config().family_id());

    let map = CachePlacement::encoder_decoder();
    let started = Instant::now();
    // Sum resident storage plus the largest transient loading excess.
    let format = crate::families::deepseek_v41::v41_experts::routed_format(&catalog);
    // The resolved decode lanes (one or two) at decode width, and `slots`
    // prefill slots on one shared storage set per GPU (PLAN "Prefill
    // contract"). The prefill slots' TP2 FFN is one execution arena per GPU at the unit cap.
    let lanes = args.resolved_decode_lanes();
    let prefill_shape = super::AdmittedPrefill::resolve(&args)?;
    ensure!(prefill_shape.unit_cap == capacity as usize, "V4.1 prefill unit cap {} differs from the live rows {capacity}",
        prefill_shape.unit_cap);
    let slots = prefill_shape.waves;
    let programs = super::super::v41_trellis_core::open_programs_if_exl3(&lib, &catalog)?;
    let mut modules = devices.map(|_| fitq2_rtx::Modules::default());
    memory_checkpoint("before native preload")?;
    let attention_plan = super::attention_plan(&args)?;
    let preweight = admission::prepare_preweight(&lib, &catalog, &args)?;
    let inventory = crate::shared::inventory::RuntimeInventory::measure(&lib,&[0,1], crate::shared::inventory::InventoryPhase::PreWeight, |gpu| {
        admission::preload(&lib, capacity, 2, &catalog)?;
        if args.tp2_attention {
            // Bind both compact kernels and peer copies on each rank before
            // sampling module residency. Storage checks follow allocation.
            lib.v41_sparse_attention_heads32()?.validate_plan(attention_plan, &[])?;
            lib.v41_peer_copy()?;
        }
        // The split waves launch general FP8 plans even for decode. Bind
        // their shard modules inside the pre-weight residency measurement.
        for kind in admission::projections(&args).enabled() {
            let (k, n) = kind.geometry();
            for rows in [decode_rows, capacity] {
                lib.v41_fp8_matrix_plan(rows, k as u32, (n / 2) as u32)?;
            }
            lib.v41_peer_copy()?;
        }
        modules[gpu as usize] = fitq2_rtx::Modules::preload(devices[gpu as usize], programs.as_ref(),
            &catalog, &args, &preweight, capacity, slots)?;
        Ok(())
    })?;
    memory_checkpoint("after native preload")?;
    let preweight_context = inventory.gpus.iter().map(|gpu| gpu.context_bytes).collect::<Vec<_>>();
    let mut pool = admission::admit_startup(&lib, &catalog, &args, &preweight_context, preweight)?;
    args.max_context_tokens = pool.served_context;
    cuteafd_bench::context::set_resolved("max-context-tokens", &args.max_context_tokens.to_string());
    cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
    admission::publish_host_cache_placement(&pool.host_cache_decision);
    admission::publish_engram_placement(&pool.host.engram_decision);
    cuteafd_bench::context::set_resolved("kv-pool-size", &pool.global_bytes.to_string());
    let usage = super::expert_usage(&lib, &args, pool.expert_usage.as_ref())?;
    let remote_layers = admission::spark_expert_layers(&catalog, pool.placement.onboard_layers);
    let remote_experts = !remote_layers.is_empty();
    let expert_world = if remote_experts { args.peers.len() } else { 0 };
    let spark_world = if remote_experts {
        let world = crate::shared::spark_topology::world(expert_world)?;
        crate::shared::spark_topology::require_world(world, &catalog, &remote_layers.collect::<Vec<_>>())?;
        lib.v41_compact_reducer()?.require_rank_count(world.topology().world_size() as u32)?;
        Some(world)
    } else { None };
    // Dense owners allocate exactly as through the mount; with coordinator push
    // possible their bytes are recorded and arrive in the Spark push group.
    let pushing = super::coordinator_push::wanted(&args, &catalog)?;
    let (_, embedding_total) = devices[0].run(|| lib.cuda_memory_info())?;
    let embedding = super::admission::embedding_placement(args.embedding_placement, embedding_total);
    ensure!(
        !super::super::v41_trellis_core::has_exl3_core(&catalog)
            || !(args.tp2_query_projection || args.tp2_output_projection),
        "V4.1 EXL3 checkpoints do not support --tp2-query-projection or --tp2-output-projection"
    );
    let head = crate::families::deepseek_v41::v41_tensors::head_mode(&catalog);
    let target_arenas = crate::families::deepseek_v41::weight_layout::TargetArenas::new(&lib,
        crate::families::deepseek_v41::weight_layout::target_layout(&catalog, Some(map),
            embedding == crate::shared::memory::EmbedPlacement::Gpu, head,
            args.tp2_query_projection, args.tp2_output_projection)?, head)?;
    let recorder = crate::shared::experts::rtx::dense::Recorder::start(pushing)?;
    let weights = BackboneLaneWeights::load_in_with_programs(&lib, &catalog, 16 << 20, Some(map),
        args.tp2_query_projection, args.tp2_output_projection, Some(&target_arenas), programs.as_ref())?;
    weights.check_expert_rows(format)?;
    let query_shards=if args.tp2_query_projection {
        use crate::families::deepseek_v41::v41_projection_tp2::{Kind,Weights};
        Some([0usize,1].map(|rank| (0..40).map(|layer|
            Weights::load_in(devices[rank],&catalog,layer,Kind::QueryB,rank,
                Weights::load_peak_device_bytes(Kind::QueryB),Some(target_arenas.get(rank as i32)?))).collect::<Result<Vec<_>>>())
            .into_iter().collect::<Result<Vec<_>>>()?)
    } else { None };
    let output_shards=if args.tp2_output_projection {
        use crate::families::deepseek_v41::v41_projection_tp2::{Kind,Weights};
        Some([0usize,1].map(|rank| (0..40).map(|layer|
            Weights::load_in(devices[rank],&catalog,layer,Kind::OutputB,rank,
                Weights::load_peak_device_bytes(Kind::OutputB),Some(target_arenas.get(rank as i32)?))).collect::<Result<Vec<_>>>())
            .into_iter().collect::<Result<Vec<_>>>()?)
    } else { None };
    memory_checkpoint("attention mHC router weights")?;
    let producers = CacheProducerWeights::load_in_with_programs(&lib, &catalog, 16 << 20, Some(map), Some(&target_arenas), programs.as_ref())?;
    memory_checkpoint("cache producer weights")?;
    let iw = IndexLaneWeights::load_in_with_programs(&lib, &catalog, 16 << 20, Some(map), Some(&target_arenas), programs.as_ref())?;
    memory_checkpoint("index query weights")?;
    let ew = PlacedEngramWeights::load_in_with_programs(&lib, &catalog, map, 16 << 20, Some(&target_arenas), programs.as_ref())?;
    memory_checkpoint("Engram weights")?;
    let table = devices[0].own(|| {
        NativeRtxTensors::load_embedding_in(&lib, &catalog, embedding, Some(target_arenas.get(0)?))
    })?;
    memory_checkpoint("embedding weights")?;
    let vocab = [
        devices[0].own(|| crate::families::deepseek_v41::v41_tensors::VocabularyShard::load_in_with_programs(&lib, &catalog, 0..64640,
            crate::families::deepseek_v41::v41_tensors::VocabularyShard::load_bytes(&catalog, 0..64640)?,
            16 << 20, Some(target_arenas.get(0)?), programs.as_ref()))?,
        devices[1].own(|| crate::families::deepseek_v41::v41_tensors::VocabularyShard::load_in_with_programs(&lib, &catalog, 64640..129280,
            crate::families::deepseek_v41::v41_tensors::VocabularyShard::load_bytes(&catalog, 64640..129280)?,
            16 << 20, Some(target_arenas.get(1)?), programs.as_ref()))?,
    ];
    memory_checkpoint("vocabulary weights")?;
    let hw = devices[1].own(|| {
        TargetHeadWeights::load_in(
            &lib, &catalog, TargetHeadWeights::device_bytes(&catalog)?,
            16 << 20, Some(target_arenas.get(1)?),
        )
    })?;
    memory_checkpoint("head normalization weights")?;
    let mut shared_owned: [Vec<SharedWeights<'_>>; 2] = [0, 1]
        .map(|r| {
            (0..40)
                .map(|l| {
                    SharedWeights::load_in_with_programs(
                        devices[r], &catalog, l, SharedWeights::load_peak_device_bytes_for(&catalog, l, r)?,
                        Some(target_arenas.get(r as i32)?), programs.as_ref(),
                    )
                })
                .collect::<Result<Vec<_>>>()
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .ok()
        .expect("two ranks");
    let mut records = recorder.map(|r| r.finish());
    crate::families::deepseek_v41::weight_layout::probe_weights(&lib, &[0, 1], "v41/weights-loaded", |inventory| {
        weights.inventory(inventory)?;
        producers.inventory(inventory)?;
        iw.inventory(inventory)?;
        ew.inventory(inventory)?;
        table.inventory(inventory)?;
        for shard in &vocab { shard.inventory(inventory)?; }
        hw.inventory(inventory)?;
        for shards in [&query_shards, &output_shards].into_iter().flatten() {
            for rank in shards {
                for shard in rank { shard.inventory(inventory)?; }
            }
        }
        for rank in &shared_owned {
            for weights in rank { weights.inventory(inventory)?; }
        }
        Ok(())
    })?;
    memory_checkpoint("weights")?;
    // Each source owns its dual arena under a separate ledger label, including
    // the peer half. Decode owns one pair per pass, prefill one across all slots.
    let attention_storage = |scope: &str, unit: u32| {
        use crate::families::deepseek_v41::v41_sparse_attention::dual::DualAttentionStorage;
        if !args.tp2_attention { return Ok([None, None]); }
        admission::scoped(scope, "dual attention", || Ok([
            Some(DualAttentionStorage::new(devices, unit as usize)?),
            Some(DualAttentionStorage::new([devices[1], devices[0]], unit as usize)?),
        ]))
    };
    let lane_bytes = |rows, gpu| BackboneLane::placed_lane_bytes(&weights, rows, gpu, args.tp2_attention);
    tracing::info!(capacity,
        backbone_lane_bytes_gpu0=lane_bytes(capacity, 0)?,
        backbone_lane_bytes_gpu1=lane_bytes(capacity, 1)?,
        producer_bytes=?crate::families::deepseek_v41::v41_backbone_execution::PlacedProducerWaves::device_bytes_for(&producers, map, capacity)?,
        "dual RTX per-lane workspace plan");
    // A decode lane: every owner private at decode width.
    let make_pass = |capacity: u32| -> Result<DistributedTargetPass<'_, '_>> {
        let decoder_capacity = capacity;
        let d = super::DECODE_LANES_SCOPE;
        let [a, b] = attention_storage(d, capacity)?;
        let mut lanes = admission::scoped(d, "backbone", || Ok([
            BackboneLane::with_attention_on_device(&weights, capacity, lane_bytes(capacity, 0)?, 0, a)?,
            BackboneLane::with_attention_on_device(&weights, capacity, lane_bytes(capacity, 1)?, 1, b)?,
        ]))?;
        if let Some(shards)=&query_shards {
            use crate::families::deepseek_v41::v41_projection_tp2::{Kind,Wave};
            for (owner,lane) in lanes.iter_mut().enumerate() {
                let budgets=Wave::device_bytes(&lib,Kind::QueryB,capacity,owner)?;
                admission::scoped(d, Kind::QueryB.group(), ||
                    lane.enable_tp2_query([&shards[0], &shards[1]], budgets))?;
                tracing::info!(owner,capacity,per_gpu_bytes=?budgets,"TP2 query projection workspace");
            }
        }
        if let Some(shards)=&output_shards {
            use crate::families::deepseek_v41::v41_projection_tp2::{Kind,Wave};
            for (owner,lane) in lanes.iter_mut().enumerate() {
                let budgets=Wave::device_bytes(&lib,Kind::OutputB,capacity,owner)?;
                admission::scoped(d, Kind::OutputB.group(), ||
                    lane.enable_tp2_output([&shards[0], &shards[1]], budgets))?;
                tracing::info!(owner,capacity,per_gpu_bytes=?budgets,"TP2 output projection workspace");
            }
        }
        let indices = admission::scoped(d, "index", || Ok([
            Some(IndexLane::new_on_device(
                &iw,
                capacity,
                IndexLane::workspace_bytes_for(&iw, capacity, Some(0))?
                    .iter()
                    .sum(),
                0,
            )?),
            Some(IndexLane::new_on_device(
                &iw,
                decoder_capacity,
                IndexLane::workspace_bytes_for(&iw, decoder_capacity, Some(1))?
                    .iter()
                    .sum(),
                1,
            )?),
        ]))?;
        DistributedTargetPass::new(
            map,
            admission::scoped(d, "embedding", || devices[0].own(|| {
                TargetEmbeddingWave::new(
                    &lib,
                    &table,
                    capacity as usize,
                    TargetEmbeddingWave::device_bytes(capacity as usize)?,
                )
            }))?,
            lanes,
            indices,
            admission::scoped(d, "cache producers", || DistributedExecution::new(
                &producers,
                capacity,
                crate::families::deepseek_v41::v41_backbone_execution::PlacedProducerWaves::device_bytes_for(
                    &producers, map, capacity,
                )?,
            ))?,
            admission::scoped(d, "engram", || PlacedEngram::new(&ew, capacity as usize, PlacedEngram::device_bytes(&ew, capacity as usize)?))?,
            Some(admission::scoped(d, "target head", || DistributedTargetHead::new(devices, &hw, [&vocab[0], &vocab[1]], capacity as usize,
                DistributedTargetHead::device_bytes(capacity as usize, 64640)?))?),
            admission::scoped(d, "target taps", || devices[1]
                .own(|| TargetTapWave::new(&lib, decoder_capacity as usize, TargetTapWave::device_bytes(decoder_capacity as usize)?)))?,
            Duration::from_secs(120),
        )
    };
    let mut pass = make_pass(decode_rows).context("constructing first distributed decode lane")?;
    let mut second = (lanes > 1).then(|| make_pass(decode_rows).context("constructing second distributed decode lane"))
        .transpose()?;
    if let Some(second) = &mut second {
        second.install_expert_usage(usage.clone());
    }
    pass.install_expert_usage(usage.clone());
    memory_checkpoint("decode lanes")?;
    // The prefill slots: one storage set per GPU (row planes at the reserve,
    // scratch at the unit cap), each slot's host objects on it.
    let reserve = prefill_shape.reserve_rows();
    let prefill_reserve = reserve as u64;
    let both = [0, 1];
    let p = super::PREFILL_SLOTS_SCOPE;
    let dual_storage = attention_storage(p, capacity)?;
    let lane_storage = admission::scoped(p, "lane", || {
        let [a, b] = [0usize, 1].map(|gpu| devices[gpu].own(||
            crate::families::deepseek_v41::v41_backbone_lane::LaneStorage::with_attention(
                &weights, prefill_reserve as u32, capacity, &both, dual_storage[gpu].clone())));
        Ok([a?, b?])
    })?;
    let index_storage = admission::scoped(p, "index", || { let [a, b] = [0usize, 1].map(|gpu|
        IndexLane::storage_on_device(&iw, prefill_reserve as u32, capacity, gpu, &both)); Ok([a?, b?]) })?;
    let producer_storage = admission::scoped(p, "cache producers", ||
        crate::families::deepseek_v41::v41_backbone_execution::PlacedProducerStorage::new_for(&producers, map, reserve, capacity as usize))?;
    let embedding_storage = admission::scoped(p, "embedding", || devices[0].own(|| TargetEmbeddingWave::storage(&lib, reserve, capacity as usize)))?;
    let engram_storage = admission::scoped(p, "engram", || PlacedEngram::storage(&ew, reserve, capacity as usize))?;
    let tap_storage = admission::scoped(p, "target taps", || devices[1].own(|| TargetTapWave::storage(&lib, reserve, capacity as usize)))?;
    use crate::families::deepseek_v41::v41_projection_tp2::Storage as ProjectionStorage;
    let projection_storage = |kind: Kind, enabled: bool| -> Result<Option<[Rc<ProjectionStorage<'_>>; 2]>> {
        if !enabled { return Ok(None); }
        admission::scoped(p, kind.group(), || Ok(Some([
            ProjectionStorage::new(devices, kind, capacity, 0)?,
            ProjectionStorage::new(devices, kind, capacity, 1)?,
        ])))
    };
    let query_storage = projection_storage(Kind::QueryB, args.tp2_query_projection)?;
    let output_storage = projection_storage(Kind::OutputB, args.tp2_output_projection)?;
    let mut slot_passes = (0..slots).map(|slot| -> Result<_> {
        let mut lanes = [BackboneLane::on_storage_on_device(&weights, lane_storage[0].get().clone())?,
            BackboneLane::on_storage_on_device(&weights, lane_storage[1].get().clone())?];
        for (owner, lane) in lanes.iter_mut().enumerate() {
            let device = lane.device;
            if let (Some(shards), Some(storage)) = (&query_shards, &query_storage) {
                device.run(|| lane.get_mut().enable_tp2_query_on_storage([&shards[0], &shards[1]], storage[owner].clone()))?;
            }
            if let (Some(shards), Some(storage)) = (&output_shards, &output_storage) {
                device.run(|| lane.get_mut().enable_tp2_output_on_storage([&shards[0], &shards[1]], storage[owner].clone()))?;
            }
        }
        let indices = [Some(IndexLane::on_storage_on_device(&iw, index_storage[0].get().clone())?),
            Some(IndexLane::on_storage_on_device(&iw, index_storage[1].get().clone())?)];
        DistributedTargetPass::new(
            map,
            devices[0].own(|| TargetEmbeddingWave::on_storage(&lib, &table, embedding_storage.get().clone()))?,
            lanes,
            indices,
            DistributedExecution::on_storage(&producers, &producer_storage)?,
            PlacedEngram::on_storage(&ew, &engram_storage)?,
            admission::scoped(p, "target heads", || DistributedTargetHead::for_slot(devices, &hw, [&vocab[0], &vocab[1]],
                cuteafd_core::V41_VERIFY_ROWS, DistributedTargetHead::device_bytes(cuteafd_core::V41_VERIFY_ROWS, 64640)?, slot))?,
            devices[1].own(|| TargetTapWave::on_storage(tap_storage.get().clone()))?,
            Duration::from_secs(120),
        )
    }).collect::<Result<Vec<_>>>().context("constructing distributed prefill slots")?;
    for pass in &mut slot_passes { pass.install_expert_usage(usage.clone()); }
    // The slots hold their components' storage; the set itself owns nothing
    // more.
    drop((lane_storage, index_storage, producer_storage, embedding_storage, engram_storage, tap_storage,
        query_storage, output_storage, dual_storage));
    let packed_suffix = admission::scoped(p, "encoder suffix", ||
        slot_passes[0].new_packed_storage(&lib, capacity as usize, args.concurrency as usize))?;
    let prompt_suffixes = admission::scoped(p, "encoder suffix", || (0..args.concurrency)
        .map(|_| slot_passes[0].new_prompt_storage(&lib)).collect::<Result<Vec<_>>>())?;
    admission::verify_target_charges(&lib, &catalog, &args, &[0, 1], decode_rows, lanes,
        reserve as u64, capacity, slots)?;
    pass.install_attention_plan(attention_plan)?;
    if let Some(second) = &mut second { second.install_attention_plan(attention_plan)?; }
    for slot in &mut slot_passes { slot.install_attention_plan(attention_plan)?; }
    // L2 prefetch serves decode/verify steps only: the decode lanes.
    if let Some(budget) = args.l2.budget(&lib, crate::shared::l2_prefetch::OTHER_DEFAULT)? {
        pass.enable_l2_prefetch(budget)?;
        if let Some(second) = &mut second { second.enable_l2_prefetch(budget)?; }
    }
    memory_checkpoint("prefill slots")?;
    // dSpark is admitted before it exists (#65): plan every retained owner from
    // the native plans and AOT packages, sample with no draft allocation, solve
    // with the drafter as a shared Movable, then load with the admitted bytes.
    // The drafter loads its full native block; history and exploration decide how much of it to verify.
    let draft_width = cuteafd_core::MAX_DSPARK_PROPOSALS;
    ensure!(args.resolved_prefix_entries() <= 128, "invalid retained-turn limit");
    let snapshot_slots = pool.prefix_mark_slots;
    let dspark_inventory = if args.dspark {
        Some(devices[1].run(|| crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::distributed_inventory(
            &lib, catalog.draft(), capacity, decode_rows, args.concurrency, lanes, draft_width, args.tp2_dspark_experts,
            64640, super::prefix::Arenas::draft_mark_bytes(snapshot_slots)?))?)
    } else { None };
    // Only target snapshots are pinned to GPU0. Both allocations precede KV sizing.
    // A local tower records on its owner thread and joins the coordinator group.
    let (mut vision, vision_push) = crate::families::deepseek_v41::v41_vision_encoder::Encoder::load_pushed(
        &args, &catalog, records.is_some())?;
    if let Some(records) = records.as_mut() { records.extend(vision_push.records()); }
    memory_checkpoint("vision")?;
    let prefix_arenas = super::prefix::Arenas::new(devices[0], None, snapshot_slots)?.with_engram_source(super::engram_source(&catalog));
    let snapshot_bytes = super::prefix::Arenas::device_bytes(snapshot_slots, args.dspark)?;
    memory_checkpoint("target snapshot arenas")?;
    // Every other persistent owner is now live. Reserve both transport lanes,
    // minimum routed weights, KV and setup headroom before filling extra layers.
    // TP2 FFN arenas per GPU: the prefill slots' one shared arena (planes at
    // the reserve, scratch at the unit) and each decode lane's own.
    let exl3 = crate::families::deepseek_v41::v41_experts::routed_package(lib.artifact_root(), &catalog, 2)?;
    let routed = crate::families::deepseek_v41::v41_experts::publish_programs(&args, &catalog)?;
    let ffn_bytes = |rows: u32, unit: u32, step: Step| -> Result<usize> { match format {
        crate::families::deepseek_v41::v41_experts::ExpertFormat::Exl3 => tp2_ffn::Storage::exl3_storage_bytes(&lib, &catalog,
            exl3.as_deref().context("EXL3 package")?, rows, unit, step, routed),
        crate::families::deepseek_v41::v41_experts::ExpertFormat::Nvfp4 => tp2_ffn::Storage::storage_bytes(&lib, rows, unit, true),
        crate::families::deepseek_v41::v41_experts::ExpertFormat::Native => tp2_ffn::Storage::storage_bytes(&lib, rows, unit, false),
    } };
    let expert_layers = pool.placement.onboard_layers;
    let has_partial = pool.partial_expert_cache.is_some();
    let prefill_ffn_bytes = if has_partial && expert_layers == 0 {
        tp2_ffn::Storage::shared_only_storage_bytes(&lib, &catalog, prefill_reserve as u32, capacity, Step::Prefill)?
    } else {
        ffn_bytes(prefill_reserve as u32, capacity, Step::Prefill)?
    };
    let ffn_arenas = prefill_ffn_bytes + usize::from(lanes) * ffn_bytes(decode_rows, decode_rows, Step::Decode)?;
    if let Some(cache) = pool.partial_expert_cache.as_ref() {
        let planned_ws: u64 = cache.card_scratch.iter().copied().sum();
        ensure!(
            planned_ws == ffn_arenas as u64,
            "V4.1 TP2 partial expert workspaces: planned {planned_ws} B per GPU, serve admits {ffn_arenas} B ({:+} B)",
            ffn_arenas as i64 - planned_ws as i64
        );
    } else {
        admission::verify_expert_charges(&catalog, &args.native_lib, u32::try_from(lib.sm_count()?)?, 2, capacity,
            slots, prefill_reserve, decode_rows, lanes,
            crate::families::deepseek_v41::v41_experts::launch_prefill(&args, &catalog, args.fitq_prefill)?,
                crate::families::deepseek_v41::v41_core_matrix::fitq_decode(), ffn_arenas as u64)?;
    }
    // Both Spark transport lanes live on GPU1 and reserve one wave each, sized
    // by the physical rank count.
    let spark_ranks = expert_world;
    // Decode lanes' links at their own width (P3); the prefill link at the unit.
    let wave_bytes = if remote_experts { NativeTp4Wave::device_bytes_for(decode_rows, spark_ranks)? } else { 0 };
    let draft_load = dspark_inventory.as_ref().map(|draft| draft.load_phase(2)).transpose()?.unwrap_or_default();
    // The loaders re-check the admitted load phase (their own conservative
    // peak is part of it); retained owners are the Movable's exact bytes.
    let draft_budgets = |gpu: usize| -> usize { draft_load.iter().filter(|d| usize::from(d.gpu) == gpu)
        .map(|d| d.bytes as usize).sum::<usize>() };
    if args.dspark {
        ensure!(cuteafd_loader_plan::placement::draft::home(&pool.placement) == Some(1), "V4.1 dSpark must be placed beside the decoder head");
    }
    let mut draft_weights = catalog.external_drafter().map(|drafter| load_external_draft(&lib, devices, drafter, &args,
        capacity, lanes, [draft_budgets(0), draft_budgets(1)], draft_width, programs.as_ref())).transpose()?;
    let bundled_draft = args.dspark && draft_weights.is_none();
    let recorder = crate::shared::experts::rtx::dense::Recorder::start(records.is_some())?;
    let prepared_draft = if bundled_draft && args.tp2_dspark_experts && records.is_some() && exl3.is_none() {
        Some(devices[1].own(|| crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::prepare_serving_tp2(
            &lib, &catalog, args.concurrency, lanes, [draft_budgets(0), draft_budgets(1)], 16 << 20, draft_width))?)
    } else { None };
    let draft_expert_bytes = prepared_draft.as_ref().map_or(0, |draft| draft.expert_resident_bytes());
    if bundled_draft && prepared_draft.is_none() {
        draft_weights = Some(if args.tp2_dspark_experts {
            devices[1].own(||crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::load_serving_tp2_with_programs(&lib,&catalog,
                capacity,args.concurrency,lanes,[draft_budgets(0),draft_budgets(1)],16<<20,draft_width,programs.as_ref()))?
        } else {devices[1].own(|| crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::load_serving_with_programs(&lib, &catalog,
            capacity, args.concurrency, lanes, draft_budgets(1), 16 << 20, draft_width, programs.as_ref()))?});
    }
    if let (Some(records), Some(recorder)) = (records.as_mut(), recorder) { records.extend(recorder.finish()); }
    memory_checkpoint("draft weights")?;
    pass.bind_execution_plan(&pool.placement)?;
    if let Some(second) = &mut second { second.bind_execution_plan(&pool.placement)?; }
    for slot in &mut slot_passes { slot.bind_execution_plan(&pool.placement)?; }
    // Unlike a local wave, the shared and routed TP2 halves use the same
    // FFN owner pair. Admission must retain at least one local layer or a partial expert cache.
    ensure!(
        expert_layers > 0 || has_partial,
        "V4.1 TP2 FFN execution requires at least one local routed layer or an admitted partial expert cache. Free card/Spark memory, set RTX_EXPERT_LAYERS=1 (with EXPERT_SWAP_BOUNDARY=off), or use RTX_GPUS=1"
    );
    for bank in &mut modules {
        bank.retain_admitted(expert_layers > 0, expert_layers > 0 || has_partial);
    }
    cuteafd_bench::context::set_rtx_expert_layers(pool.placement.onboard_layers);
    let admitted = pool.placement.tp2.context("dual RTX admission has no routed arena")?;
    let rank_budgets = if let Some(cache) = pool.partial_expert_cache.as_ref() {
        [cache.card_arena_layout(0)?.bytes(), cache.card_arena_layout(1)?.bytes()]
    } else {
        std::array::from_fn(|gpu| admitted.peak_bytes[gpu].saturating_sub(ffn_arenas as u64) as usize)
    };
    tracing::info!(
        expert_layers,
        partial_layers = pool.partial_expert_cache.as_ref().map_or(0, |c| c.partial_layer_ids.len()),
        cached_experts = pool.partial_expert_cache.as_ref().map_or(0, |c| c.plan.cached_expert_count),
        rank_peak_bytes = ?rank_budgets,
        cache_bytes = ?pool.cache_bytes,
        pool_tokens = pool.placement.pool_tokens,
        "shared dual RTX admission"
    );
    let fitq = if let Some(cache) = pool.partial_expert_cache.as_ref() {
        Some(super::fitq2_rtx::Cards::<2>::check_partial_multi(
            &catalog,
            exl3.as_deref().context("missing FITQ package")?,
            devices.map(|device| device.id),
            cache,
            routed,
        )?)
    } else if catalog.fitq2().is_some() {
        Some(super::fitq2_rtx::Cards::check(&catalog, exl3.as_deref().context("missing FITQ package")?,
            devices.map(|device| device.id), expert_layers, capacity, rank_budgets, routed)?)
    } else { None };
    let spark_plan = admission::plan_sparks(
        &args,
        &catalog,
        expert_layers,
        capacity,
        pool.host.spark_engram_active,
        pool.spark_host_cache_active(),
    )?;
    // Coordinator ranks join only a pushing group, planned before membership:
    // a planning error leaves them out (the Sparks still push).
    let coordinator = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&args.snapshot)?.plan(|| {
        ensure!(
            spark_plan
                .as_ref()
                .is_none_or(|spark| !remote_experts || spark.coordinator_pushes()),
            "V4.1 Spark admission did not select required push"
        );
        let records = records.as_ref().context("V4.1 required dense push records")?;
        // FITQ and native halves use separate set descriptions in the same dense group.
        super::coordinator_push::plan(&args.snapshot, &catalog, devices, records,
            if exl3.is_some() { 0 } else { expert_layers }, rank_budgets, draft_expert_bytes,
            expert_world, fitq.as_ref().map(|cards| cards.pushed()).transpose()?)
    })?;
    let (coordinator, ranks) = match coordinator {
        Some((planned, ranks)) => (Some(planned), ranks),
        None => (None, None),
    };
    let spark_admission = spark_plan.map(|plan| plan.start_with(&args.peers, ranks)).transpose()?;
    eprintln!("loading bottom {expert_layers} expert layers as TP2");
    let pushed = match coordinator {
        Some(planned) => planned.receive(devices, &catalog)?,
        None => None,
    };
    if pushed.is_none() { if let Some(records) = &records { super::coordinator_push::fill(&lib, records)?; } }
    for (rank, shard) in vocab.iter().enumerate() { devices[rank].run(|| shard.finish_push())?; }
    // Either the group committed or its records (vision included) filled through the mount.
    vision_push.commit()?;
    let pushed = if let Some(prepared) = prepared_draft {
        let [left, right] = pushed.context("V4.1 TP2 dSpark requires committed push")?;
        let mut weights = [left.native()?, right.native()?];
        ensure!(weights.iter().all(|rank| rank.len() == expert_layers + 3), "mixed draft inventory differs from admission");
        let stages = weights.each_mut().map(|rank| rank.split_off(expert_layers));
        draft_weights = Some(devices[1].own(|| prepared.into_inner().install(stages))?);
        Some(weights.map(crate::shared::experts::rtx::push::PushedExperts::Native))
    } else { pushed };
    let routed = match (fitq, pushed) {
        (Some(cards), pushed) => cards.load(devices, pushed)?.map(crate::shared::experts::rtx::pair::OwnerWeights::Exl3),
        (None, _) if exl3.is_some() => tp2_ffn::load_exl3_routed_weights(devices, &catalog, exl3.as_deref().context("EXL3 package")?,
            expert_layers, capacity, rank_budgets, routed)?,
        (None, Some(pushed)) if expert_layers > 0 => {
            let [left, right] = pushed;
            tp2_ffn::pushed_routed_weights(devices, &catalog, expert_layers, capacity, rank_budgets,
                [left.native()?, right.native()?])?
        }
        _ => tp2_ffn::load_routed_weights(devices, &catalog, expert_layers, capacity,
            rank_budgets)?,
    };
    drop(records);
    // Every recorded scale pack ran (Done or mount fill): release raw scales.
    for weights in shared_owned.iter_mut().flatten() { weights.release_raw_scales(); }
    if let Some(draft) = draft_weights.as_ref() { draft.release_raw_scales(); }
    if let (Some(weights), Some(inventory)) = (&draft_weights, &dspark_inventory) {
        // The loaded weights size their lane chains through the same shape the
        // pre-load inventory used; any divergence is an accounting defect.
        let (draft_lanes, lane_requests) = crate::families::deepseek_v41::v41_experts::dspark::draft_lanes(args.concurrency, lanes)?;
        let draft_lanes = draft_lanes as usize;
        let loaded = devices[1].run(|| crate::families::deepseek_v41::v41_experts::dspark::DistributedDsparkChain::device_bytes(
            weights, lane_requests, 64640))?;
        for (gpu, bytes) in loaded.iter().enumerate() {
            let admitted = inventory.runtime.iter().filter(|d| usize::from(d.gpu) == gpu && d.group == "dSpark request lanes")
                .map(|d| d.bytes as usize).sum::<usize>();
            ensure!(bytes * draft_lanes == admitted, "V4.1 dSpark lanes on GPU {gpu}: loaded {} B, admitted {admitted} B",
                bytes * draft_lanes);
        }
    }
    let mut draft = draft_weights.as_ref().map(|weights| DraftRuntime::with_distributed_requests(
        devices, weights, &table, [&vocab[0], &vocab[1]], capacity, decode_rows, args.concurrency, lanes)).transpose()?;
    if let Some(draft) = &mut draft {
        draft.set_length(args.draft_length)?;
    }
    attention_plan.validate_loaded(draft.as_ref().map(|draft| draft.attention_drafts()))?;
    tracing::info!(plan_rows=attention_plan.rows(), capacity=attention_plan.capacity_rows(),
        "V4.1 fixed BF16 AOT compressed/native FP32 window attention plan");
    let prefix_arenas = match &draft { Some(draft) => prefix_arenas.with_draft(draft.mark_device())?, None => prefix_arenas };
    memory_checkpoint("draft runtime and marks")?;
    let shared: [Rc<Vec<SharedWeights<'_>>>; 2] = shared_owned.map(Rc::new);
    let spark_engram_session = if let Some(pending) = spark_admission {
        let outcome = super::complete_spark_engram_admission(
            std::sync::Arc::clone(&lib),
            &args.peers,
            pending,
        );
        super::resolve_live_spark_engram_outcome(&mut pool, outcome)?
    } else {
        None
    };
    let shared_remote_ctx = spark_engram_session
        .as_ref()
        .and_then(|session| session.shared_context());
    let lane_set = crate::shared::serve::lanes::LaneSet::default();
    let timing = crate::families::deepseek_v41::v41_native_serve::protocol_v2_timing();
    // The prefill slots' TP2 FFN: one execution arena per GPU at the unit cap,
    // its planes at the reserve (WP7), every slot's wave on it. When `P == 0`
    // under partial expert caching (`EXPERT_PREFILL_ON_CARD=none`), prefill uses
    // shared-only storage with zero wasted routed `OwnerPair` workspace.
    let ffn_storage = if has_partial && expert_layers == 0 {
        tp2_ffn::Storage::new_shared_only(shared.clone(), prefill_reserve as u32, capacity, Step::Prefill)?
    } else {
        tp2_ffn::Storage::new(routed.clone(), shared.clone(), expert_layers, prefill_reserve as u32,
            capacity, Step::Prefill, [modules[0].prefill()?, modules[1].prefill()?])?
    };
    // Decode lanes own a link each at decode width; prefill slot 0 holds the
    // one prefill link (endpoint after the lanes'), every slot's units send on it.
    let mut decode_transport = |lane: usize| -> Result<_> {
        let mut transport = devices[1].own(|| match spark_world {
            Some(world) => NativeTp4Wave::new(&lib, super::spark_transport(&args.peers, decode_rows,
                timing, world, u32::try_from(lane)?)?, wave_bytes),
            None => NativeTp4Wave::unlinked(&lib, decode_rows),
        })?;
        let wave = if has_partial {
            tp2_ffn::Wave::new_for_layers(routed.clone(), shared.clone(), decode_rows,
                [modules[0].decode()?, modules[1].decode()?])?
        } else {
            tp2_ffn::Wave::new(routed.clone(), shared.clone(), expert_layers, decode_rows,
                [modules[0].decode()?, modules[1].decode()?])?
        };
        transport.install_tp2(wave)?;
        Ok(transport)
    };
    let mut transport = decode_transport(lane_set.lease(0).index())?;
    let mut second_transport = (lanes > 1).then(|| decode_transport(lane_set.lease(1).index())).transpose()?;
    let mut prefill_link = spark_world.map(|world| devices[1].own(|| crate::families::deepseek_v41::v41_experts::coordinator::V41Link::prefill(&lib,
        super::spark_transport(&args.peers, capacity, timing, world, 2)?, slots, capacity))).transpose()?;
    let whole_pinned_set: std::collections::BTreeSet<usize> = (0..expert_layers).collect();
    let slot_transports = (0..slots).map(|slot| -> Result<_> {
        let mut transport = match slot {
            0 if remote_experts => devices[1].own(|| NativeTp4Wave::with_link(&lib, prefill_link.take().context("prefill link")?.into_inner()))?,
            _ => devices[1].own(|| NativeTp4Wave::unlinked(&lib, capacity))?,
        };
        transport.install_tp2(tp2_ffn::Wave::on_storage(ffn_storage.clone()))?;
        if has_partial {
            transport.set_whole_pinned_layers(whole_pinned_set.clone())?;
        }
        Ok(transport)
    }).collect::<Result<Vec<_>>>()?;
    drop(ffn_storage);
    if let Some(cache) = pool.partial_expert_cache.as_ref() {
        let w0 = transport.tp2_immutable_exl3_weights(0)?;
        let w1 = transport.tp2_immutable_exl3_weights(1)?;
        let partial = crate::shared::experts::cache::PartialExpertCache::new_multi_with_landing(
            "DeepSeek-V4.1-Flash",
            &lib,
            &devices,
            1,
            384,
            decode_rows as usize,
            cache,
            &args.peers,
            |card, layer_id| transport.tp2_fitq2_swap_target(card, layer_id),
            vec![vec![Box::new(w0)], vec![Box::new(w1)]],
        )?;
        transport.get_mut().enable_masked_routes()?;
        if let Some(observer) = partial.observer() {
            transport.get_mut().set_route_observer(observer)?;
        }
        transport.get_mut().install_partial_cache(partial, whole_pinned_set)?;
        if let Some(warning) =
            cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_expert_swap_unqualified_warning_for_gpus(
                cache.plan.boundary,
                2,
                expert_world,
                draft.is_some(),
            )
        {
            warning.emit();
        }
    }
    if expert_layers < 40 {
        // The workers serve their layers: open the sessions and start each
        // link's exchange worker using its admitted geometry.
        for transport in std::iter::once(&mut transport).chain(second_transport.as_mut()) {
            devices[1].run(|| transport.get_mut().bootstrap(catalog.nvfp4().is_some()))?;
        }
    }
    let mut prefill_slots = super::prefill_target::PrefillSlots { packed_suffix, prompt_suffixes,
        slots: slot_passes.into_iter().zip(slot_transports).collect() };
    if expert_layers < 40 {
        let link = &mut prefill_slots.slots[0].1;
        devices[1].run(|| link.get_mut().bootstrap(catalog.nvfp4().is_some()))?;
    }
    memory_checkpoint("TP2 transports")?;
    if let Some(draft) = &mut draft { draft.bind_policy((0..40).filter(|&layer| transport.has_local_layer(layer)).count()); }
    let (context, mut staged_prefix) = admission::adopt_measured_pool(
        &lib, &args, &mut pool, draft.is_some(), admission::SparkBootstrap::Complete)?;
    args.max_context_tokens = context;
    cuteafd_bench::context::set_resolved("max-context-tokens", &args.max_context_tokens.to_string());
    cuteafd_bench::context::set_resolved("kv-pool-size", &pool.global_bytes.to_string());
    cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
    admission::publish_host_cache_placement(&pool.host_cache_decision);
    admission::publish_engram_placement(&pool.host.engram_decision);
    let dmabuf_kv = pool.spark_host_cache_active();
    let cache_bytes: [usize; 2] = pool
        .kv_device_budgets()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("dual cache budgets"))?;
    // Allocation consumes exactly the final measured plan's pages (plus admitted dma-buf pad).
    for gpu in 0..2 {
        let (free, _) = devices[gpu].run(|| lib.cuda_memory_info())?;
        ensure!(cache_bytes[gpu] <= free, "TP2 setup exceeded shared cache admission on GPU {gpu}");
    }
    tracing::info!(
        tp2_attention = args.tp2_attention,
        source_pages = ?pool.pages,
        global_bytes = pool.global_bytes,
        cache_bytes = ?pool.cache_bytes,
        dmabuf_kv_pad_bytes = ?pool.dmabuf_kv_pad_bytes,
        reservation_bytes = ?pool.reservation_bytes,
        snapshot_slots,
        snapshot_bytes,
        rtx_expert_layers = expert_layers,
        partial_expert_layers = pool.partial_expert_cache.as_ref().map_or(0, |c| c.partial_layer_ids.len()),
        cached_experts = pool.partial_expert_cache.as_ref().map_or(0, |c| c.plan.cached_expert_count),
        "dual RTX cache reservation after fixed allocations"
    );
    let pipeline = super::engram_pipeline(&lib, &catalog, &args, &pool, spark_engram_session)?;
    let peer = admission::backing::PeerCacheSample::capture(devices[1])?;
    let mut requests = if args.tp2_attention {
        Requests::new_replicated_with_dmabuf(
            &lib,
            pipeline,
            args.concurrency as usize,
            pool.pages,
            map,
            cache_bytes,
            dmabuf_kv,
            staged_prefix.snapshots.take(),
        )?
    } else {
        Requests::new_distributed_with_dmabuf(
            &lib,
            pipeline,
            args.concurrency as usize,
            pool.pages,
            map,
            cache_bytes,
            dmabuf_kv,
            staged_prefix.snapshots.take(),
        )?
    };
    peer.apply(admission::backing::PeerCacheSample::capture(devices[1])?,
        &mut pool, args.concurrency as usize, args.tp2_attention)?;
    pass.configure_cache_replicas(requests.cache())?;
    if let Some(second) = &mut second { second.configure_cache_replicas(requests.cache())?; }
    for (slot, _) in &mut prefill_slots.slots { slot.configure_cache_replicas(requests.cache())?; }
    requests.use_engine_pages()?;
    memory_checkpoint("allocated KV cache")?;
    let mut visit = |f: &mut crate::shared::decode_graph::device::GraphVisitor<'_>| -> Result<()> {
        pass.visit_graph_banks(f)?;
        if let Some(second) = &mut second { second.visit_graph_banks(f)?; }
        for (slot, _) in &mut prefill_slots.slots { slot.visit_graph_banks(f)?; }
        if let Some(draft) = &mut draft { draft.get_mut().visit_graph_banks(f)?; }
        Ok(())
    };
    // Resolve --decode-graph-buckets on this engine thread before any bank
    // attaches or captures (shared switch; V4.1 thresholds and ABI probe).
    use crate::families::deepseek_v41::graph_policy;
    let layout = graph_policy::DecodeLayout { ranks: 2, lanes, dual: args.tp2_attention.then_some(map) };
    graph_policy::configure_buckets(&lib, args.decode_graph_buckets, args.decode_graphs, layout)?;
    graph_policy::attach(&lib, layout, args.decode_graphs, args.decode_graph_buckets, &mut visit)?;
    unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
        crate::shared::decode_graph::device::observe_completed(&lib, &mut visit) }?;
    drop(visit);
    // The loader list is a best-effort preference, not a sealed capture set.
    // Other shapes remain eligible for lazy bounded capture.
    // Spanning banks (gathers, declared drafter children) always prewarm; under
    // `GRAPH_PREWARM=off` rank-local tickets are deferred to first use (#2303).
    if let Some(_startup) = crate::shared::decode_graph::sites::startup(
        crate::families::deepseek_v41::graph_policy::spanning_layout(2)) {
        let memory = || -> Result<Vec<usize>> {
            devices.iter().map(|device| device.run(|| lib.cuda_memory_info().map(|(free, _)| free)))
                .collect()
        };
        let before = memory()?;
        let capture_started = Instant::now();
        // Every site is independent: one rejected geometry must not leave the
        // rest of the warmed set uncaptured.
        macro_rules! prewarm_step {
            ($site:literal, $capture:expr) => {
                if let Err(error) = crate::shared::decode_graph::census::startup_step(
                    &lib, $site, devices.len() as i32, || $capture) {
                    tracing::warn!(%error, site = $site,
                        "V4.1 startup graph prewarm step failed; those geometries run eagerly");
                }
            };
        }
        let local = std::array::from_fn(|layer| {
            transport.has_local_layer(layer)
                || transport.partial_layer_entry(layer).is_some_and(|(_, skip_spark)| skip_spark)
        });
        prewarm_step!("target pass 0", pass.capture_startup(requests.cache(), &local));
        if let Some(second) = &mut second {
            prewarm_step!("target pass 1", second.capture_startup(requests.cache(), &local));
        }
        for index in super::super::graph_policy::PREFILL_PREWARM_SLOTS {
            let (slot, transport) = &mut prefill_slots.slots[index];
            let local = std::array::from_fn(|layer| {
            transport.has_local_layer(layer)
                || transport.partial_layer_entry(layer).is_some_and(|(_, skip_spark)| skip_spark)
        });
            prewarm_step!("prefill chunk", slot.capture_startup_prefill(requests.cache(), &local));
        }
        if let Some(draft) = &mut draft {
            let device = draft.device;
            prewarm_step!("drafter", device.run(|| draft.get_mut().capture_startup()));
        }
        let after = memory()?;
        let growth: Vec<_> = before.iter().zip(&after).map(|(&before, &after)| before.saturating_sub(after)).collect();
        tracing::info!(capture_ms=capture_started.elapsed().as_millis(), free_before_bytes=?before,
            free_after_bytes=?after, allocator_growth_bytes=?growth, target_passes=lanes,
            exact_rows=decode_rows, index_width=512,
            "V4.1 startup graphs warmed");
        memory_checkpoint("startup graphs warmed")?;
    }
    unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
        crate::shared::decode_graph::device::observe_completed(&lib, |f| {
        pass.visit_graph_banks(f)?;
        if let Some(second) = &mut second { second.visit_graph_banks(f)?; }
        for (slot, _) in &mut prefill_slots.slots { slot.visit_graph_banks(f)?; }
        if let Some(draft) = &mut draft { draft.get_mut().visit_graph_banks(f)?; }
        Ok(())
    }) }?;
    crate::shared::memory_report::release_load_staging(&lib)?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    // `prepare_prefix_cache` retains strong `Rc<Allocation<'a>>` owners for every source-cache
    // plane and mark arena inside `HostCopyEngine`, keeping them live through normal drop and any
    // failed-drain / failed-QP-teardown quarantine even if `requests` unwinds.
    let prefixes = scheduler::prepare_prefix_cache(
        &lib,
        &args,
        &requests,
        prefix_arenas,
        draft.is_some(),
        &mut pool,
        staged_prefix,
        shared_remote_ctx,
    )?;
    tracing::info!(elapsed_ms=started.elapsed().as_millis(), "dual RTX serving owners ready");
    vision.connect()?;
    // Same Ready-boundary verification as the single-rank worker: both GPUs'
    // predicted runtime bases against what their devices hold.
    if let Some(draft) = &draft {
        let physical = devices.map(|device| device.id);
        let lead = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?.logical_rank(draft.device.id)?;
        crate::shared::draft::report::publish(super::drafter_report(lead, &physical, &pool.solved)?);
    }
    admission::publish_provenance(&args, &catalog, &inventory, &pool)?;
    admission::log_runtime_base(&lib, &pool)?;
    memory_checkpoint("ready")?;
    crate::shared::memory_report::reconcile::capture("ready");
    let (mut receive, ready, stats) = match work {
        super::Work::Serve { receive, ready, stats } => (receive, ready, stats),
        super::Work::CheckMap(check) => {
            check.check_context(args.max_context_tokens as usize)?;
            return scheduler::map_lossless::run(check, &mut vision, super::PrefillShape::from_args(&args), &lib, &runtime,
                &mut pass, &mut requests, &mut transport, &mut prefill_slots,
                draft.as_mut().context("--map-lossless requires dSpark")?.get_mut(), prefixes);
        }
    };
    let health = vision.health_handle();
    scheduler::serve(&lib, &args, &runtime, &mut receive, &mut pass, second.as_mut(), &mut requests,
        &mut transport, second_transport.as_mut(), &mut prefill_slots, draft.as_mut().map(|d| d.get_mut()), &mut vision, stats, prefixes, || {
            ready.take().context("startup readiness missing")?
                .send(Ok((health, args.max_context_tokens)))
                .map_err(|_| anyhow::anyhow!("API startup cancelled"))
        })
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT, CUTEAFD_DUAL_PEERS, two GPUs and live Sparks"]
    fn distributed_worker_serves_text_requests() -> Result<()> {
        use clap::{Args, FromArgMatches};
        let _ = tracing_subscriber::fmt().with_env_filter("info").try_init();
        let snapshot = std::env::var("CUTEAFD_SNAPSHOT")?;
        let native = std::env::var("CUTEAFD_NATIVE_LIB")?;
        let peers = std::env::var("CUTEAFD_DUAL_PEERS")?;
        let batch = std::env::var("CUTEAFD_WORKER_PREFILL").unwrap_or_else(|_| "80".into());
        let matches = crate::cli::NativeServeArgs::augment_args(clap::Command::new("fixture"))
            .try_get_matches_from(["fixture", "--snapshot", &snapshot, "--native-lib", &native,
                "--peers", &peers, "--dspark", "--rtx-gpus", "2", "--prefill-batch-tokens", &batch])?;
        let args = crate::cli::NativeServeArgs::from_arg_matches(&matches)?;
        let (send, receive) = mpsc::channel(16);
        let mut outputs = Vec::new();
        let arithmetic = if std::env::var_os("CUTEAFD_WORKER_LONG").is_some() {
            format!("{}\nWhat is two plus two? Answer briefly.", "This is background context.\n".repeat(600))
        } else { "What is two plus two? Answer briefly.".into() };
        for text in [arithmetic.as_str(), "Write a Python function that adds two numbers.", arithmetic.as_str()] {
            let (events, output) = mpsc::unbounded_channel();
            send.blocking_send(NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: format!("<｜begin▁of▁sentence｜><｜User｜>{text}<｜Assistant｜></think>"),
                constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(), max_tokens: 8, sampling: Default::default(), stop_token_ids: vec![cuteafd_api::openai::DEEPSEEK_EOS_TOKEN_ID], events, usage: None, probe: None })?;
            outputs.push(output);
        }
        drop(send);
        let (ready, mut readiness) = oneshot::channel();
            let stats = std::sync::Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
            super::super::worker(args, receive, &mut Some(ready), stats)?;
        readiness.try_recv()??;
        for (i, mut output) in outputs.into_iter().enumerate() {
            let mut ready = 0;
            let mut finish = 0;
            let mut response = String::new();
            while let Ok(chunk) = output.try_recv() {
                match chunk {
                    Ok(InferenceChunk::Ready { prompt_usage, .. }) => {
                        ready += 1;
                        if i == 2 { ensure!(prompt_usage.prompt_cache_hit_tokens == prompt_usage.prompt_tokens,
                            "repeated worker prompt did not restore the exact prefix"); }
                    },
                    Ok(InferenceChunk::Text { content, .. }) => response.push_str(&content),
                    Ok(InferenceChunk::Finish { .. }) => finish += 1,
                    Err(error) => anyhow::bail!("worker request {i} failed: {error:?}"),
                    _ => (),
                }
            }
            ensure!(ready == 1 && finish == 1 && !response.is_empty(), "worker request {i} did not complete");
            eprintln!("PASS distributed worker request {i}: {response:?}");
        }
        Ok(())
    }
}
