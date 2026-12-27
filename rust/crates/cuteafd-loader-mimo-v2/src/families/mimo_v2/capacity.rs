//! Compose MiMo's actual loaded representations and reusable workspace
//! description with its rank-partitioned caches before allocating any of them.
//! CUDA module, graph, transport, expert and external-drafter reservations are
//! supplied by the runtime, where their selected implementations are known.
use super::resident::{MimoResidentLayout, MimoResidentOptions};
use super::weight_arena::MimoArenaLayouts;
use super::{MimoKvFormats, MimoV2Config, MimoWorkspaceLayout, MimoWorkspaceOptions};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::{placement::planner::allocation_granularity_forecast, placement::planner::independent_backing_slack, placement::planner::Lifetime};
use cuteafd_loader_placement::{serving_capacity::CacheGeometryError, serving_capacity::WeightArenaLayout};
use crate::{serving_capacity::mimo_cache_geometry_for, serving_capacity::MIMO_RING_ROWS};
use cuteafd_core::serving_capacity::{
    CapacityProfile, ContextLimits, DeviceCosts, MemoryReservation,
};

#[derive(Debug, Clone)]
pub struct MimoRankRuntime {
    /// Independently retired immutable sets, e.g. the selected DFlash arena.
    pub weight_arenas: Vec<MimoWeightArena>,
    /// Retained arena bytes plus checkpoint weights in `additional`.
    pub resident_weights: cuteafd_loader_placement::placement::ResidentWeights,
    pub device: u32,
    /// Every workspace that can remain live together: prefill lanes and decode.
    /// Native scratch comes from the selected manifest, not a guessed headroom.
    pub workspaces: Vec<(String, MimoWorkspaceOptions)>,
    /// Native modules, captures, peer/Spark receive planes, expert stores and
    /// an optional external drafter. The caller must reserve the selected path.
    pub additional: Vec<MemoryReservation>,
    /// Reservations live while target weights load, before target KV exists
    /// (for example loaded CUDA modules). Drafters loaded after target KV
    /// belong in `additional` instead, unless they also load in this phase.
    pub loading_additional: Vec<MemoryReservation>,
}

#[derive(Debug, Clone)]
pub struct MimoCapacityOptions {
    pub checkpoint_max_context_tokens: u64,
    /// The exact context that startup will consume (no silent downgrading).
    pub max_context_tokens: u64,
    pub rings: u64,
    /// Admitted maximum external prefill call span, not a unit width.
    pub prefill_span_rows: usize,
    pub mark_slots: u64,
    pub kv_cache: MimoKvFormats,
    /// Logical rank order, independent of physical device id order.
    pub ranks: Vec<MimoRankRuntime>,
    pub host_prefix_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct MimoCapacityProfiles {
    pub weight_arenas: Vec<Vec<MimoWeightArena>>,
    pub resident_weights: Vec<cuteafd_loader_placement::placement::ResidentWeights>,
    /// Fixed-only admission before any target weight allocation.
    pub loading: Vec<DeviceCosts>,
    /// Actual target storage after KV/peer attachment, before drafter packing,
    /// marks, workspaces, routed experts and Spark transport are allocated.
    /// `pool_unit_bytes` contains only the persistent target record pools.
    /// The runtime adds the selected drafter packing costs and live peer/module
    /// storage to admit that later loading phase separately from steady use.
    pub post_target_kv: Vec<DeviceCosts>,
    /// Persistent admission, including the selected logical KV pool.
    pub steady: CapacityProfile,
    /// Independent page-table slopes (bytes per page) included in each rank's
    /// steady pool unit, in workspace allocation order.
    pub(crate) table_units: Vec<Vec<u64>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MimoWeightArena {
    pub layout: WeightArenaLayout,
    pub kind: cuteafd_core::memory_layout::MemoryKind,
    pub lifetime: Lifetime,
}

impl MimoWeightArena {
    /// Reporting rows mirror the physical root and its one derived tail.
    /// The planner uses the shared arena component constructor instead.
    pub fn reservations(&self) -> Result<Vec<MemoryReservation>, CacheGeometryError> {
        let bytes = self.layout.bytes() as u64;
        let tail = allocation_granularity_forecast(&[bytes])
            .map_err(|error| CacheGeometryError::ResidentTensor {
                name: self.layout.id().into(), what: error.to_string(),
            })?;
        Ok(vec![MemoryReservation { name: self.layout.id().into(), bytes },
            MemoryReservation { name: format!("{}.tail", self.layout.id()), bytes: tail }])
    }
}

fn product(label: &'static str, dims: &[u64]) -> Result<u64, CacheGeometryError> {
    dims.iter()
        .try_fold(1u64, |n, &dim| n.checked_mul(dim))
        .ok_or(CacheGeometryError::Overflow(label))
}

fn add(label: &'static str, left: u64, right: u64) -> Result<u64, CacheGeometryError> {
    left.checked_add(right)
        .ok_or(CacheGeometryError::Overflow(label))
}

fn reserve(costs: &mut Vec<MemoryReservation>, name: &str, bytes: u64) {
    if bytes > 0 {
        costs.push(MemoryReservation {
            name: name.into(),
            bytes,
        });
    }
}

/// The boot decode capacity the decode workspace carries (`MimoDecodeCapacity::rows`).
fn decode_capacity(runtime: &MimoRankRuntime) -> Result<super::decode_graph::MimoDecodeCapacity, CacheGeometryError> {
    let rows = runtime.workspaces.iter().filter(|(_, workspace)| workspace.decode)
        .map(|(_, workspace)| workspace.rows).max().unwrap_or(super::decode_graph::MIMO_DECODE_ROWS as u64);
    super::decode_graph::MimoDecodeCapacity::for_rows(
        usize::try_from(rows).map_err(|_| CacheGeometryError::Overflow("MiMo decode rows"))?)
}

/// One rank's BMS owners (RFC #402 C8), allocated with its KV pages: open-page staging for
/// every request slot (one per ring), the seal list and the rows of its widest launch (a
/// prefill unit, or a verify step). None unless the full-attention records are BMS pages.
fn bms_owners(cfg: &MimoV2Config, layers: usize, ranks: usize, options: &MimoCapacityOptions,
    runtime: &MimoRankRuntime) -> Result<Vec<MemoryReservation>, CacheGeometryError> {
    let share = cfg.head_split(ranks).map_err(|_| CacheGeometryError::Unsupported {
        family: "mimo_v2", what: "KV heads cannot be partitioned over selected ranks" })?;
    let Some(bms) = super::bms::MimoBmsRank::new(&share, options.kv_cache, layers) else { return Ok(Vec::new()) };
    let decode_rows = decode_capacity(runtime)?.rows();
    // BMS pages stage and seal at most one page of rows a step: a wider decode capacity
    // (`_m128`) never admits them, exactly as the daemon's startup inventory refuses it.
    if decode_rows > cuteafd_core::KV_BMS_SEAL_ROWS {
        return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
            what: "BMS KV pages seal at most 64 decode rows a step; DECODE_ROWS above 64 needs non-BMS records" });
    }
    let launch_rows = runtime.workspaces.iter().map(|(_, workspace)| workspace.rows).max().unwrap_or(0);
    let launch_rows = usize::try_from(launch_rows).map_err(|_| CacheGeometryError::Overflow("MiMo BMS launch rows"))?
        .max(decode_rows);
    let slots = usize::try_from(options.rings).map_err(|_| CacheGeometryError::Overflow("MiMo BMS slots"))?;
    let prefill_rows = runtime.workspaces.iter().filter(|(_, workspace)| !workspace.decode)
        .map(|(_, workspace)| workspace.rows).max().unwrap_or(0);
    let prefill_rows = usize::try_from(prefill_rows).map_err(|_| CacheGeometryError::Overflow("MiMo BMS unit rows"))?;
    super::bms::prefill_span_rows(options.prefill_span_rows, prefill_rows).map_err(|_| CacheGeometryError::Unsupported {
        family: "mimo_v2", what: "BMS seal banks require the admitted aligned prefill span" })?;
    bms.owners(slots, decode_rows, launch_rows, options.prefill_span_rows)
}

/// This builder intentionally does not invent missing runtime reservations.
/// The engine obtains native/module/draft/transport costs before it calls this
/// function, then hands the resulting profile to the shared capacity resolver.
pub fn mimo_capacity_profiles(
    checkpoint: &Checkpoint,
    cfg: &MimoV2Config,
    resident_options: MimoResidentOptions,
    options: &MimoCapacityOptions,
) -> Result<MimoCapacityProfiles, CacheGeometryError> {
    if options.max_context_tokens == 0
        || options.checkpoint_max_context_tokens == 0
        || options.max_context_tokens > options.checkpoint_max_context_tokens
        || options.rings == 0
        || options.ranks.len() != resident_options.coordinator_ranks
    {
        return Err(CacheGeometryError::Unsupported {
            family: "mimo_v2",
            what: "capacity context, rings or physical rank mapping",
        });
    }
    let resident = MimoResidentLayout::new(checkpoint, cfg, &resident_options)?;
    let layouts = MimoArenaLayouts::new(checkpoint, &resident)
        .map_err(|error| CacheGeometryError::ResidentTensor {
            name: "MiMo weight arenas".into(), what: error.to_string(),
        })?;
    let mut weight_arenas = layouts.target.into_iter().map(|layout| layout.into_iter()
        .map(|layout| MimoWeightArena { layout, kind: cuteafd_core::memory_layout::MemoryKind::Weights, lifetime: Lifetime::RESIDENT }).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    if let Some(layout) = layouts.mtp {
        weight_arenas[0].push(MimoWeightArena { layout, kind: cuteafd_core::memory_layout::MemoryKind::DrafterWeights, lifetime: Lifetime::RESIDENT });
    }
    // Loading and steady MTP owners (and the SWA ring check) follow the boot decode capacity.
    let decode = options.ranks.first().map(decode_capacity).transpose()?.unwrap_or_default();
    // One boot capacity for every rank: the shared SWA ring check and rank-0 MTP sizing use it.
    for runtime in &options.ranks {
        if decode_capacity(runtime)? != decode {
            return Err(CacheGeometryError::Unsupported { family: "mimo_v2", what: "rank decode capacities differ" });
        }
    }
    let cache = mimo_cache_geometry_for(
        cfg,
        resident_options.layers,
        resident_options.coordinator_ranks,
        options.kv_cache,
        resident_options.native_mtp_layers,
        decode,
    )?;
    let target_cache = mimo_cache_geometry_for(
        cfg,
        resident_options.layers,
        resident_options.coordinator_ranks,
        options.kv_cache,
        0,
        decode,
    )?;
    let before_kv_state = if resident_options.native_mtp_layers > 0 {
        // MTP stage rings/hidden history and fixed buffers are allocated in
        // with_engine before target KV, interleaved with MTP weight loads.
        // Derive their exact increment from the shared cache description.
        let target = &target_cache;
        let active = cache.ranks[0]
            .active_state_per_sequence_bytes
            .checked_sub(target.ranks[0].active_state_per_sequence_bytes)
            .ok_or(CacheGeometryError::Overflow("MiMo pre-KV MTP active state"))?;
        let fixed = cache.ranks[0]
            .fixed_state_bytes
            .checked_sub(target.ranks[0].fixed_state_bytes)
            .ok_or(CacheGeometryError::Overflow("MiMo pre-KV MTP fixed state"))?;
        add(
            "MiMo pre-KV MTP state",
            product("MiMo pre-KV MTP rings", &[options.rings, active])?,
            fixed,
        )?
    } else {
        0
    };
    let mark_bytes = cache
        .ranks
        .iter()
        .try_fold(0u64, |n, rank| n.checked_add(rank.retained_mark_bytes))
        .ok_or(CacheGeometryError::Overflow("MiMo aggregate exact mark"))?;
    let mut devices = Vec::with_capacity(options.ranks.len());
    let mut table_units = vec![Vec::new(); options.ranks.len()];
    let mut loading = Vec::with_capacity(options.ranks.len());
    let mut post_target_kv = Vec::with_capacity(options.ranks.len());
    for (rank, runtime) in options.ranks.iter().enumerate() {
        if options.ranks[..rank]
            .iter()
            .any(|r| r.device == runtime.device)
            || runtime.workspaces.is_empty()
        {
            return Err(CacheGeometryError::Unsupported {
                family: "mimo_v2",
                what: "duplicate physical device or missing live workspace",
            });
        }
        let storage = cache.ranks[rank];
        let target_weights = weight_arenas[rank].iter().map(MimoWeightArena::reservations)
            .collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect::<Vec<_>>();
        let mut loading_costs = target_weights.clone();
        if rank == 0 {
            reserve(
                &mut loading_costs,
                "loading.mtp_state_before_target_kv",
                before_kv_state,
            );
        }
        // Each rank's loader drains its source peak before target KV. This
        // constrains startup without reducing the steady KV/expert budget.
        reserve(
            &mut loading_costs,
            "loading.temporary",
            resident.loading_temporary_rank_bytes[rank],
        );
        loading_costs.extend(runtime.loading_additional.iter().cloned());
        loading_costs
            .iter()
            .try_fold(0u64, |n, reservation| n.checked_add(reservation.bytes))
            .ok_or(CacheGeometryError::Overflow(
                "MiMo loading phase reservations",
            ))?;
        loading.push(DeviceCosts {
            device: runtime.device,
            reservations: loading_costs,
            pool_unit_bytes: 0,
            reserve_bytes: 0,
        });
        let mut costs = target_weights;
        let ring_bytes = product(
            "MiMo active rings",
            &[options.rings, storage.active_state_per_sequence_bytes],
        )?;
        reserve(&mut costs, "state.active_rings", ring_bytes);
        // The runtime keeps one ring buffer per sliding layer, one per MTP
        // stage and one hidden-history ring, each rounded on its own. Charge
        // those backings' SM120 slack beside the payload they belong to.
        let swa = cfg.attention[..resident_options.layers].iter()
            .filter(|attention| **attention == super::MimoAttention::Sliding).count() as u64;
        let mut ring_requests = Vec::new();
        if swa > 0 {
            let total = target_cache.ranks[rank].active_state_per_sequence_bytes;
            if total % swa != 0 {
                return Err(CacheGeometryError::Unsupported {
                    family: "mimo_v2",
                    what: "target SWA rings do not split over the sliding layers",
                });
            }
            ring_requests.extend(std::iter::repeat_n(
                options.rings.checked_mul(total / swa)
                    .ok_or(CacheGeometryError::Overflow("MiMo target ring backing"))?,
                swa as usize));
        }
        // The MTP stage rings and the hidden-history ring live on the lead
        // rank, matching `mimo_cache_geometry`'s rank-0 addition.
        if rank == 0 && resident_options.native_mtp_layers > 0 {
            let record = cfg.record_bytes(super::MimoAttention::Sliding, options.kv_cache) as u64;
            let stage = product("MiMo MTP stage ring",
                &[options.rings, MIMO_RING_ROWS, record])?;
            ring_requests.extend(std::iter::repeat_n(stage,
                resident_options.native_mtp_layers));
            ring_requests.push(product("MiMo MTP hidden ring",
                &[options.rings, MIMO_RING_ROWS, cfg.hidden as u64, 2])?);
        }
        let tail = independent_backing_slack(ring_requests).map_err(|error|
            CacheGeometryError::ResidentTensor { name: "state.active_rings".into(),
                what: error.to_string() })?;
        reserve(&mut costs, "state.active_rings.tail", tail);
        reserve(&mut costs, "state.fixed", storage.fixed_state_bytes);
        costs.extend(bms_owners(cfg, resident_options.layers, resident_options.coordinator_ranks, options, runtime)?);
        post_target_kv.push(DeviceCosts {
            device: runtime.device,
            reservations: costs.clone(),
            pool_unit_bytes: storage.persistent_unit_bytes,
            reserve_bytes: 0,
        });
        if options.mark_slots > 0 && mark_bytes > 0 {
            let logical = product(
                "MiMo retained marks",
                &[options.mark_slots, storage.retained_mark_bytes],
            )?.max(256);
            let marks = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                usize::try_from(logical).map_err(|_| CacheGeometryError::Overflow("MiMo retained marks"))?,
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .map_err(|err| CacheGeometryError::Dmabuf("MiMo retained marks", err))? as u64;
            reserve(&mut costs, "prefix.exact_mark_arena", marks);
            // One device mark arena backing per rank, rounded independently.
            let tail = independent_backing_slack([marks]).map_err(|error|
                CacheGeometryError::ResidentTensor { name: "prefix.exact_mark_arena".into(),
                    what: error.to_string() })?;
            reserve(&mut costs, "prefix.exact_mark_arena.tail", tail);
        }
        reserve(
            &mut costs,
            "state.speculative_replay",
            storage.speculative_replay_bytes,
        );
        let mut unit_bytes = add(
            "MiMo persistent pool metadata",
            storage.persistent_unit_bytes,
            storage.pool_metadata_unit_bytes,
        )?;
        let mut kv_shadow = super::workspace::MimoPrefillKvShadowPlan::default();
        for (name, workspace) in &runtime.workspaces {
            if workspace.max_context != options.max_context_tokens
                || workspace.lead != (rank == 0)
                || workspace.kv_cache != options.kv_cache
            {
                return Err(CacheGeometryError::Unsupported {
                    family: "mimo_v2",
                    what: "workspace context, rank or KV format disagrees with capacity",
                });
            }
            let layout = MimoWorkspaceLayout::new(
                cfg,
                MimoWorkspaceOptions {
                    pool_pages: 0,
                    ..*workspace
                },
            )?;
            costs.extend(kv_shadow.workspace_reservations(name, &layout, *workspace)?);
            // The allocator uses max(256, pages * table_rows * 4). Reserving
            // the fixed minimum plus its linear term is safe at every pool
            // size, overcounting by at most the zero-page minimum (256 bytes
            // for decode, waves * 256 bytes for prefill).
            let table_rows = if workspace.decode { workspace.rows } else { workspace.waves };
            let unit = product("MiMo workspace page indices", &[table_rows, 4])?;
            table_units[rank].push(unit);
            unit_bytes = add("MiMo workspace pool tables", unit_bytes, unit)?;
        }
        costs.extend(kv_shadow.reservation());
        costs.extend(runtime.additional.iter().cloned());
        for arena in &runtime.weight_arenas {
            costs.extend(arena.reservations()?);
        }
        costs
            .iter()
            .try_fold(0u64, |n, reservation| n.checked_add(reservation.bytes))
            .ok_or(CacheGeometryError::Overflow("MiMo full fixed reservations"))?;
        devices.push(DeviceCosts {
            device: runtime.device,
            reservations: costs,
            pool_unit_bytes: unit_bytes,
            reserve_bytes: 0,
        });
    }
    let resident_weights = weight_arenas.iter().zip(&options.ranks).map(|(owners, runtime)| {
        let bytes = owners.iter().try_fold(runtime.resident_weights.0, |sum, owner|
            sum.checked_add(owner.layout.bytes() as u64))
            .ok_or(CacheGeometryError::Overflow("MiMo checkpoint resident weights"))?;
        Ok(cuteafd_loader_placement::placement::ResidentWeights(bytes))
    }).collect::<Result<Vec<_>, CacheGeometryError>>()?;
    for (arenas, runtime) in weight_arenas.iter_mut().zip(&options.ranks) {
        arenas.extend(runtime.weight_arenas.iter().cloned());
    }
    Ok(MimoCapacityProfiles {
        table_units,
        weight_arenas,
        resident_weights,
        loading,
        post_target_kv,
        steady: CapacityProfile {
            // MiMo attention consumes dynamic key/page extents; it does not index
            // the GLM/Qwen MAX_CONTEXT-sized exported attention map.
            context: ContextLimits {
                checkpoint_max_tokens: options.checkpoint_max_context_tokens,
                compiled_index_max_tokens: None,
            },
            pool_unit_rows: cache.logical_unit_rows,
            devices,
            host_prefix_bytes: options.host_prefix_bytes,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::super::{MimoAttentionWorkspace, MimoPrefillOutput};
    use super::*;
    use cuteafd_loader_plan::{plan::testing::mimo_flash_config, plan::testing::mimo_flash_tensors, plan::testing::write_snapshot};

    fn weights(ranks: usize) -> MimoResidentOptions {
        MimoResidentOptions {
            layers: 2,
            coordinator_ranks: ranks,
            checkpoint_tp: 1,
            native_mtp_layers: 0,
            gpu_embedding: true,
            head_format: super::super::projection::MimoProjectionRepresentation::Bf16,
            output_formats: (0..2)
                .map(|layer| {
                    (
                        format!("model.layers.{layer}.self_attn.o_proj.weight"),
                        super::super::projection::MimoProjectionRepresentation::Bf16,
                    )
                })
                .collect(),
        }
    }

    fn options(ranks: usize) -> MimoCapacityOptions {
        MimoCapacityOptions {
            checkpoint_max_context_tokens: 1 << 20,
            max_context_tokens: 32768,
            rings: 20,
            prefill_span_rows: 16384,
            mark_slots: 42,
            kv_cache: MimoKvFormats::default(),
            host_prefix_bytes: 64 << 30,
            ranks: (0..ranks)
                .map(|rank| MimoRankRuntime {
                    weight_arenas: vec![],
                    resident_weights: Default::default(),
                    // Rank0 need not be physical device0.
                    device: (1 - rank) as u32,
                    additional: vec![MemoryReservation {
                        name: "native.modules".into(),
                        bytes: 1 << 20,
                    }],
                    loading_additional: vec![MemoryReservation {
                        name: "native.modules".into(),
                        bytes: 1 << 20,
                    }],
                    workspaces: [("prefill", false, 4096), ("decode", true, 64)]
                        .into_iter()
                        .map(|(name, decode, rows)| {
                            (
                                name.into(),
                                MimoWorkspaceOptions {
                                    rows,
                                    waves: 1,
                                    decode,
                                    lead: rank == 0,
                                    with_head: rank == 0,
                                    spark: rank == 0,
                                    expert_input: super::super::MimoExpertInput::Fp8,
                                    max_context: 32768,
                                    pool_pages: 0,
                                    kv_cache: MimoKvFormats::default(),
                                    attention: MimoAttentionWorkspace::Global,
                                    prefill_output: MimoPrefillOutput::AllRows,
                                    native_scratch_bytes: 16 << 20,
                                    head_workspace_bytes: 32 << 20,
                                },
                            )
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    fn options_with_swa(ranks: usize, sliding: cuteafd_core::MimoKvLayout) -> MimoCapacityOptions {
        let mut options = options(ranks);
        options.kv_cache.sliding = sliding.into();
        for rank in &mut options.ranks {
            for (_, workspace) in &mut rank.workspaces {
                workspace.kv_cache = options.kv_cache;
            }
        }
        options
    }

    #[test]
    fn rank_mapping_keeps_lead_weights_and_partitions_only_kv_heads() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(
            dir.path(),
            &mimo_flash_config(),
            &mimo_flash_tensors(),
            Some(1),
        );
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        for (sliding, record) in [(cuteafd_core::MimoKvLayout::Bf16, 5120),
            (cuteafd_core::MimoKvLayout::I8, 2880), (cuteafd_core::MimoKvLayout::Fp8, 2720)] {
            let options = options_with_swa(2, sliding);
            let phases = mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &options).unwrap();
            let profile = &phases.steady;
            assert_eq!(
                profile.devices.iter().map(|d| d.device).collect::<Vec<_>>(),
                [1, 0]
            );
            assert_eq!(profile.pool_unit_rows, 64);
            // The one full-attention layer has720B/row per rank. All65 page
            // index rows (64decode+1prefill) are owned independently per rank.
            assert_eq!(profile.devices[0].pool_unit_bytes, 64 * 720 + 65 * 4);
            assert_eq!(
                profile.devices[0].pool_unit_bytes,
                profile.devices[1].pool_unit_bytes
            );
            assert!(profile.devices[0]
                .reservations
                .iter()
                .any(|r| r.name == "mimo.target.rank0"));
            assert!(profile.devices[1]
                .reservations
                .iter()
                .all(|r| r.name != "mimo.target.rank0"));
            assert_eq!(profile.host_prefix_bytes, 64 << 30);
            let arena = |rank: usize| {
                profile.devices[rank]
                    .reservations
                    .iter()
                    .find(|r| r.name == "prefix.exact_mark_arena")
                    .unwrap()
                    .bytes
            };
            assert_eq!(
                arena(0),
                cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                    (42 * 128 * record / 2) as usize,
                    cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                )
                .unwrap() as u64
            );
            assert_eq!(arena(0), arena(1));
            assert!(profile
                .devices
                .iter()
                .all(|d| d.reservations.iter().all(|r| r.name != "loading.temporary")));
            assert!(phases.loading.iter().all(|d| d.pool_unit_bytes == 0));
            assert!(phases.loading.iter().all(|device| device.reservations.iter()
                .all(|reservation| reservation.name != "loading.temporary")),
                "native BF16 column shares land directly in final owners");
            for phase in &phases.post_target_kv {
                assert_eq!(phase.pool_unit_bytes, 64 * 720);
                assert!(phase
                    .reservations
                    .iter()
                    .any(|cost| cost.name == "state.active_rings"));
                assert!(phase
                    .reservations
                    .iter()
                    .all(|cost| cost.name != "context.rope_tables"));
                assert!(!phase
                    .reservations
                    .iter()
                    .any(|cost| cost.name.starts_with("prefix.")
                        || cost.name.starts_with("prefill.")
                        || cost.name.starts_with("decode.")
                        || cost.name.starts_with("loading.")
                        || cost.name == "native.modules"));
            }
        }
    }

    /// `options` with full-attention records `full` everywhere (capacity and workspaces).
    fn with_full(mut options: MimoCapacityOptions, full: cuteafd_core::MimoServingKvLayout) -> MimoCapacityOptions {
        options.kv_cache.full = full;
        for rank in &mut options.ranks {
            for (_, workspace) in &mut rank.workspaces { workspace.kv_cache = options.kv_cache; }
        }
        options
    }

    #[test]
    fn bms_pages_charge_named_owners_and_leave_every_k1_charge_unchanged() {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, MimoServingKvLayout::{Bms, Integer}};
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        let names = |device: &DeviceCosts| device.reservations.iter().map(|r| r.name.clone()).collect::<Vec<_>>();
        let charged = |device: &DeviceCosts, name: &str| device.reservations.iter().find(|r| r.name == name).map(|r| r.bytes);
        for ranks in [1, 2] {
            // Default records: no BMS owner and no staging-slot plane, the pool as before.
            let legacy = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &options(ranks)).unwrap();
            for device in &legacy.steady.devices {
                assert!(names(device).iter().all(|name| !name.starts_with("kv bms") && !name.ends_with(".bms_slots")));
                assert_eq!(device.pool_unit_bytes, 64 * 1440 / ranks as u64 + 65 * 4);
            }
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr] {
                let k1 = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks),
                    &with_full(options(ranks), Integer(layout.token_rows()))).unwrap();
                let bms = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks),
                    &with_full(options(ranks), Bms(layout))).unwrap();
                let heads = cfg.full_kv_heads / ranks;
                let page = BmsPageLayout::gqa_rows(layout, heads, 192, 128, 64);
                let channels = layout.channels(heads, 192, 128) as u64;
                for (k1, bms) in k1.steady.devices.iter().zip(&bms.steady.devices) {
                    // Pool slope: one BMS layer's page stride (records + headers) per 64 rows.
                    assert_eq!(bms.pool_unit_bytes, page.stride() as u64 + 65 * 4);
                    assert_eq!(k1.pool_unit_bytes, 64 * page.record as u64 + 65 * 4);
                    // Named owners, exact: 20 slots x 1 BMS layer x 64 rows, the seal list of
                    // bounded prefill span plus commit: 20 + 16384 / 64 + 20 pages,
                    // and the widest launch's rows (not the span).
                    assert_eq!(charged(bms, "kv bms open pages"), Some(20 * 64 * channels * 2));
                    assert_eq!(charged(bms, "kv bms seal list"), Some((20 + 256 + 20) * 8));
                    assert_eq!(charged(bms, "kv bms launch rows"), Some(4096 * channels * 2));
                    assert_eq!(charged(bms, "prefill.bms_slots"), Some(4096 * 4));
                    assert_eq!(charged(bms, "decode.bms_slots"), Some(256));
                    let expected_rht = (layout == GqaBmsKvLayout::I8I4mr).then_some(256);
                    assert_eq!(charged(bms, cuteafd_core::RHT128_SIGN_TABLES_OWNER), expected_rht);
                    // Marks grow by exactly the open-page segment; every other K1 charge is unchanged.
                    let marks = |device| charged(device, "prefix.exact_mark_arena").unwrap();
                    assert_eq!(marks(bms) - marks(k1), 42 * 64 * channels * 2);
                    let added = ["kv bms open pages", "kv bms seal list", "kv bms launch rows", "prefill.bms_slots",
                        "decode.bms_slots", cuteafd_core::RHT128_SIGN_TABLES_OWNER];
                    let kept = |device: &DeviceCosts| device.reservations.iter()
                        .filter(|r| !added.contains(&r.name.as_str()) && !r.name.starts_with("prefix.exact_mark_arena"))
                        .cloned().collect::<Vec<_>>();
                    assert_eq!(kept(bms), kept(k1));
                    assert!(names(bms).iter().all(|name| !name.contains("other")));
                }
                let expected_extra = if layout == GqaBmsKvLayout::I8I4mr { 4 } else { 3 };
                for (k1, bms) in k1.post_target_kv.iter().zip(&bms.post_target_kv) {
                    assert_eq!(names(bms).len(), names(k1).len() + expected_extra, "BMS owners live with the KV pages");
                }
            }
        }
    }

    /// #438: the offline profile refuses a 128-row decode capacity over BMS pages (rotated or
    /// not) before sizing any BMS owner, while non-BMS records admit it.
    #[test]
    fn bms_pages_refuse_a_wide_decode_capacity() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        let widen = |mut opts: MimoCapacityOptions| {
            for rank in &mut opts.ranks {
                for (_, workspace) in &mut rank.workspaces {
                    if workspace.decode { workspace.rows = 128; }
                }
            }
            opts
        };
        for ranks in [1, 2] {
            assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &widen(options(ranks))).is_ok());
            for layout in [cuteafd_core::GqaBmsKvLayout::I4m, cuteafd_core::GqaBmsKvLayout::I8I4m,
                cuteafd_core::GqaBmsKvLayout::I8I4mr] {
                let bms = with_full(options(ranks), cuteafd_core::MimoServingKvLayout::Bms(layout));
                assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &bms).is_ok());
                let error = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &widen(bms)).unwrap_err();
                assert!(matches!(error, CacheGeometryError::Unsupported { what, .. } if what.contains("64 decode rows")),
                    "{layout:?}: {error}");
            }
        }
    }

    /// Review #1863: ranks booted at different decode capacities (M64 beside M128) are refused
    /// before the shared cache/MTP geometry is built, whichever rank is the wide one.
    #[test]
    fn mixed_rank_decode_capacities_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        for wide in [0, 1] {
            let mut opts = options(2);
            for (_, workspace) in &mut opts.ranks[wide].workspaces {
                if workspace.decode { workspace.rows = 128; }
            }
            let error = mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &opts).unwrap_err();
            assert!(matches!(error, CacheGeometryError::Unsupported { what: "rank decode capacities differ", .. }),
                "wide rank {wide}: {error}");
            // Every rank at M128 is consistent and admitted.
            for (_, workspace) in &mut opts.ranks[1 - wide].workspaces {
                if workspace.decode { workspace.rows = 128; }
            }
            assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &opts).is_ok());
        }
    }

    #[test]
    fn bms_span_changes_only_seal_list_owner_not_launch_or_pool() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        for ranks in [1, 2] {
            let mut opts = with_full(options(ranks),
                cuteafd_core::MimoServingKvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I4m));
            let wide = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &opts).unwrap();
            opts.prefill_span_rows = 6144;
            let narrow = mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &opts).unwrap();
            for (wide, narrow) in wide.steady.devices.iter().zip(&narrow.steady.devices) {
                assert_eq!(wide.pool_unit_bytes, narrow.pool_unit_bytes);
                assert_eq!(wide.reservations.len(), narrow.reservations.len());
                for (wide, narrow) in wide.reservations.iter().zip(&narrow.reservations) {
                    assert_eq!(wide.name, narrow.name);
                    if wide.name == cuteafd_core::KV_BMS_SEAL_LIST_OWNER {
                        assert_eq!(wide.bytes, narrow.bytes + (16384 - 6144) / 64 * 8);
                    } else {
                        assert_eq!(wide.bytes, narrow.bytes, "{}", wide.name);
                    }
                }
            }
            for invalid in [1024, 6145, 16448] {
                opts.prefill_span_rows = invalid;
                assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(ranks), &opts).is_err());
            }
        }
    }

    #[test]
    fn serving_last_row_contract_removes_only_the_lead_prefill_logits() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(
            dir.path(),
            &mimo_flash_config(),
            &mimo_flash_tensors(),
            Some(1),
        );
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        let diagnostic = options(2);
        let mut serving = diagnostic.clone();
        for rank in &mut serving.ranks {
            for (_, workspace) in &mut rank.workspaces {
                workspace.prefill_output = MimoPrefillOutput::LastRow;
            }
        }
        let all = mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &diagnostic).unwrap();
        let last = mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &serving).unwrap();
        assert_eq!(all.loading, last.loading);
        assert_eq!(all.post_target_kv, last.post_target_kv);
        assert_eq!(all.steady.host_prefix_bytes, last.steady.host_prefix_bytes);
        for rank in 0..2 {
            let before = &all.steady.devices[rank];
            let after = &last.steady.devices[rank];
            assert_eq!(before.pool_unit_bytes, after.pool_unit_bytes);
            let mut changed = 0;
            for (a, b) in before.reservations.iter().zip(&after.reservations) {
                assert_eq!(a.name, b.name);
                if a.bytes != b.bytes {
                    changed += 1;
                    assert_eq!(rank, 0);
                    assert_eq!(a.name, "prefill.logits");
                    assert_eq!(a.bytes - b.bytes, (64 - 1) * cfg.vocab_size as u64 * 4);
                    assert_eq!(b.bytes, cfg.vocab_size as u64 * 4);
                }
            }
            assert_eq!(changed, usize::from(rank == 0));
        }
    }

    #[test]
    fn pool_affine_reservation_covers_minimum_allocations_at_every_page_count() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(
            dir.path(),
            &mimo_flash_config(),
            &mimo_flash_tensors(),
            Some(1),
        );
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        let options = options(1);
        let profile = mimo_capacity_profiles(&checkpoint, &cfg, weights(1), &options)
            .unwrap()
            .steady;
        let fixed_workspace: u64 = profile.devices[0]
            .reservations
            .iter()
            .filter(|r| {
                r.name.starts_with("prefill.")
                    || r.name.starts_with("decode.")
                    || r.name == "state.prefill_kv_wide"
            })
            .map(|r| r.bytes)
            .sum();
        for pages in [0, 1, 2, 7, 64, 4096] {
            let actual_workspaces: u64 = options.ranks[0]
                .workspaces
                .iter()
                .map(|(_, shape)| {
                    MimoWorkspaceLayout::new(
                        &cfg,
                        MimoWorkspaceOptions {
                            pool_pages: pages,
                            ..*shape
                        },
                    )
                    .unwrap()
                    .device_bytes()
                    .unwrap()
                })
                .sum();
            let records = pages * 64 * 1440;
            let predicted = fixed_workspace + pages * profile.devices[0].pool_unit_bytes;
            assert!(predicted >= actual_workspaces + records, "pages={pages}");
            assert!(
                predicted - actual_workspaces - records <= 2 * 256,
                "pages={pages}"
            );
        }
    }

    #[test]
    fn flash_and_pro_workspace_owners_match_runtime_layout_at_live_shapes() {
        use crate::families::mimo_v2::workspace::MimoPrefillKvShadowPlan;
        use cuteafd_loader_plan::{plan::testing::mimo_pro_config, plan::testing::mimo_pro_tensors};
        for pro in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            write_snapshot(dir.path(), &if pro { mimo_pro_config() } else { mimo_flash_config() },
                &if pro { mimo_pro_tensors() } else { mimo_flash_tensors() }, Some(if pro { 8 } else { 1 }));
            let checkpoint = Checkpoint::open(dir.path()).unwrap();
            let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
            for ranks in [1, 2] {
                for (rows, waves) in [(2048, 4), (2752, 3), (4096, 2)] {
                    let mut options = options(ranks);
                    for (rank, runtime) in options.ranks.iter_mut().enumerate() {
                        runtime.workspaces = super::super::admission::workspace_options(
                            &cfg, ranks, rank, rows as usize, options.max_context_tokens as usize,
                            waves as usize, true, super::super::MimoExpertInput::Fp8,
                            options.kv_cache, 0, MimoPrefillOutput::LastRow, false,
                            super::super::decode_graph::MimoDecodeCapacity::M64, |_| Ok(16 << 20)).unwrap();
                    }
                    let mut resident = weights(ranks);
                    resident.checkpoint_tp = if pro { 8 } else { 1 };
                    let profile = mimo_capacity_profiles(&checkpoint, &cfg, resident, &options).unwrap().steady;
                    let cache = crate::serving_capacity::mimo_cache_geometry(&cfg, 2, ranks, options.kv_cache, 0).unwrap();
                    for rank in 0..ranks {
                        let admitted = &profile.devices[rank];
                        let fixed = admitted.reservations.iter().filter(|r|
                            r.name.starts_with("prefill.") || r.name.starts_with("decode.") || r.name == "state.prefill_kv_wide")
                            .map(|r| r.bytes).sum::<u64>();
                        let records = cache.ranks[rank].persistent_unit_bytes + cache.ranks[rank].pool_metadata_unit_bytes;
                        let table_unit = admitted.pool_unit_bytes - records;
                        for pages in [0, 1, 7, 64, 4096, 16384] {
                            let mut shadow = MimoPrefillKvShadowPlan::default();
                            let mut runtime = Vec::new();
                            let mut minimums = 0;
                            let mut tables = 0;
                            for (name, shape) in &options.ranks[rank].workspaces {
                                let layout = MimoWorkspaceLayout::new(&cfg, MimoWorkspaceOptions { pool_pages: pages, ..*shape }).unwrap();
                                let zero = MimoWorkspaceLayout::new(&cfg, *shape).unwrap();
                                minimums += zero.page_table;
                                tables += layout.page_table;
                                runtime.extend(shadow.workspace_reservations(name, &layout, *shape).unwrap());
                            }
                            runtime.extend(shadow.reservation());
                            let actual = runtime.iter().map(|r| r.bytes).sum::<u64>();
                            // The affine receipt retains each zero-page table minimum.
                            let placeholder_overlap = minimums + pages * table_unit - tables;
                            assert_eq!(fixed + pages * table_unit, actual + placeholder_overlap,
                                "pro={pro} ranks={ranks} rank={rank} rows={rows} waves={waves} pages={pages}");
                            assert!(placeholder_overlap <= minimums);
                            assert_eq!(runtime.iter().filter(|r| r.name == "state.prefill_kv_wide").count(), 1);
                            for owner in runtime.iter().filter(|r| !r.name.ends_with(".page_table")) {
                                let receipt = admitted.reservations.iter().find(|r| r.name == owner.name).unwrap();
                                assert_eq!(receipt.bytes, owner.bytes, "{}", owner.name);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mismatched_physical_or_workspace_inputs_do_not_reach_the_resolver() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(
            dir.path(),
            &mimo_flash_config(),
            &mimo_flash_tensors(),
            Some(1),
        );
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        let mut options = options(2);
        options.ranks[1].device = options.ranks[0].device;
        assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &options).is_err());
        options.ranks[1].device = 0;
        options.ranks[1].workspaces[0].1.max_context = 1 << 20;
        assert!(mimo_capacity_profiles(&checkpoint, &cfg, weights(2), &options).is_err());
    }

    #[test]
    fn native_mtp_state_is_admitted_while_weights_load_before_target_kv() {
        use cuteafd_loader_plan::plan::testing::t;
        let mut tensors = mimo_flash_tensors();
        let stage: Vec<_> = tensors
            .iter()
            .filter_map(|(name, dtype, shape)| {
                let suffix = name.strip_prefix("model.layers.1.")?;
                (suffix.starts_with("self_attn.") || suffix.ends_with("layernorm.weight")).then(
                    || {
                        (
                            format!(
                                "model.mtp.layers.0.{}",
                                suffix.replace("post_attention_layernorm", "pre_mlp_layernorm")
                            ),
                            *dtype,
                            shape.clone(),
                        )
                    },
                )
            })
            .chain(tensors.iter().filter_map(|(name, dtype, shape)| {
                let suffix = name.strip_prefix("model.layers.0.mlp.")?;
                Some((
                    format!("model.mtp.layers.0.mlp.{suffix}"),
                    *dtype,
                    shape.clone(),
                ))
            }))
            .collect();
        tensors.extend(stage);
        tensors.push(t(
            "model.mtp.layers.0.eh_proj.weight",
            "BF16",
            &[4096, 8192],
        ));
        for norm in ["enorm", "hnorm", "final_layernorm"] {
            tensors.push(t(
                format!("model.mtp.layers.0.{norm}.weight"),
                "BF16",
                &[4096],
            ));
        }
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &mimo_flash_config(), &tensors, Some(1));
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
        for (sliding, record) in [(cuteafd_core::MimoKvLayout::Bf16, 5120),
            (cuteafd_core::MimoKvLayout::I8, 2880), (cuteafd_core::MimoKvLayout::Fp8, 2720)] {
            let profiles = mimo_capacity_profiles(
                &checkpoint,
                &cfg,
                MimoResidentOptions {
                    native_mtp_layers: 1,
                    output_formats: weights(2)
                        .output_formats
                        .into_iter()
                        .chain(std::iter::once((
                            "model.mtp.layers.0.self_attn.o_proj.weight".into(),
                            super::super::projection::MimoProjectionRepresentation::Bf16,
                        )))
                        .collect(),
                    ..weights(2)
                },
                &options_with_swa(2, sliding),
            )
            .unwrap();
            let name = "loading.mtp_state_before_target_kv";
            let state = profiles.loading[0]
                .reservations
                .iter()
                .find(|r| r.name == name)
                .unwrap();
            // One unsplit SWA stage, a 256-row hidden history, and the five
            // fixed hidden buffers plus stage ids/index. All are lead-only.
            assert_eq!(
                state.bytes,
                20 * (256 * record + 256 * 4096 * 2) + 12 * 64 * 4096 + 2 * 64 * 4 + 256
            );
            assert!(profiles.loading[1]
                .reservations
                .iter()
                .all(|r| r.name != name));
            assert!(profiles
                .steady
                .devices
                .iter()
                .all(|d| d.reservations.iter().all(|r| r.name != name)));
        }
    }
}
