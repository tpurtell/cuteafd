//! MiMo physical facts. Both planner and runtime declare the same owners and
//! retained representations; only the GPU baseline differs.
pub mod admission;

pub use admission::route_exchange_bytes;

use crate::families::mimo_v2::MimoV2Config;
use cuteafd_loader_placement::{placement::PlacementError, placement::ResidentWeights};
use cuteafd_core::memory_layout::Category;

/// Item category for one profile reservation or pool owner.
pub fn reservation_category(name: &str) -> Category {
    // Driver slack is not itself a device request in the shared small pool.
    if name.ends_with(".tail") { Category::Runtime }
    else if name.contains("embed_tokens") { Category::Embedding }
    else if name == "draft.fp8_scratch" { Category::Workspace }
    else if name.starts_with("draft.") { Category::Drafter }
    else if name.starts_with("workspace.") || name.starts_with("decode.") || name.starts_with("prefill") || name.starts_with("sampling.")
        || name == "transport.spark_intake_planes" || name == "state.prefill_kv_wide" { Category::Workspace }
    else if name.starts_with("transport.") { Category::Transport }
    else if name.starts_with("prefix.") { Category::Prefix }
    else if name == cuteafd_core::RHT128_SIGN_TABLES_OWNER { Category::Tables }
    else if name.starts_with("state.") || name.starts_with("context.") { Category::Kv }
    else if name == "graph reserve" { Category::Runtime }
    else if name == "experts.local_scratch" { Category::Workspace }
    else if name.starts_with("experts.") { Category::Experts }
    else if name.starts_with("runtime.") || name.starts_with("graphs.") { Category::Runtime }
    else { Category::Weights }
}

/// Item group: physical families that keep their own ledger row.
pub fn reservation_group(name: &str) -> &str {
    match name {
        "state.active_rings" => "state",
        "prefix.exact_mark_arena" => "marks",
        "prefix.dflash_context_marks" => "DFlash context marks",
        "prefix.dflash_valid_floor_transfer" => "DFlash valid-floor transfer",
        _ => name,
    }
}

/// Already-loaded tower owners follow physical CUDA ordinals, not rank numbers.
/// Their physical storage is in the baseline; only checkpoint weights are added.
pub fn add_local_media_weights(weights: &mut [ResidentWeights], devices: &[i32],
    media: Option<(i32, ResidentWeights)>, limit: ResidentWeights) -> Result<(), PlacementError> {
    if weights.len() != devices.len() {
        return Err(PlacementError::Inventory("MiMo media owner/rank geometry"));
    }
    if let Some((device, media)) = media {
        if let Some(rank) = devices.iter().position(|&ordinal| ordinal == device) {
            weights[rank] = weights[rank].checked_add(media)?;
        } else {
            let gpu = u8::try_from(device)
                .map_err(|_| PlacementError::Inventory("MiMo media CUDA ordinal"))?;
            media.check(gpu, limit)?;
        }
    }
    Ok(())
}

/// Exact native weight/scale bytes, shared with the allocation path.
pub fn expert_layer_bytes(tensors: &cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors,
    tp: usize, rank: usize, slicing: cuteafd_loader_placement::formats::fp8_experts::Slicing) -> anyhow::Result<u64> {
    use cuteafd_loader_placement::formats::fp8_experts::Fp8Projection;
    Fp8Projection::ALL.iter().try_fold(0u64, |total, &projection| {
        let (weights, _) = tensors.slice_bytes_with(projection, tp, rank, slicing)?;
        let scales = tensors.scale_region_bytes_with(projection, tp, rank, slicing)?;
        total.checked_add((tensors.shape().experts as u64).checked_mul(weights as u64)
            .ok_or_else(|| anyhow::anyhow!("MiMo expert weight size overflow"))?)
            .and_then(|bytes| bytes.checked_add(scales as u64))
            .ok_or_else(|| anyhow::anyhow!("MiMo expert layer size overflow"))
    })
}

/// Select the same BF16-input package and whole-block slices as the runtime,
/// using only package manifests (no CUDA or native-library initialization).
pub fn package_directory(lib: &std::path::Path, cfg: &MimoV2Config,
    format: cuteafd_loader_placement::formats::fp8_experts::ExpertFormat, tp: usize) -> Result<std::path::PathBuf, anyhow::Error> {
    let wire = spark_package_directory(lib, cfg, format, tp)?;
    let package = wire.parent().ok_or_else(|| anyhow::anyhow!("MiMo package parent"))?;
    let sibling = package.with_file_name(format!("{}-bf16", package.file_name()
        .and_then(|name| name.to_str()).ok_or_else(|| anyhow::anyhow!("MiMo package name"))?));
    Ok(if sibling.join(format!("tp{tp}")).is_dir() { sibling.join(format!("tp{tp}")) } else { wire })
}

/// Spark workers select their wire package before the optional BF16 sibling.
pub fn spark_package_directory(lib: &std::path::Path, cfg: &MimoV2Config,
    format: cuteafd_loader_placement::formats::fp8_experts::ExpertFormat, tp: usize) -> Result<std::path::PathBuf, anyhow::Error> {
    use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
    let family = match (cfg.program_family()?, format) {
        ("mimo", ExpertFormat::Mxfp4) => "mimof",
        (family, _) => family,
    };
    let package = lib.join("fp8").join(format.package_name(family));
    Ok(package.join(format!("tp{tp}")))
}

/// A missing implicit manifest makes local onboarding ineligible. A malformed
/// or explicitly selected manifest is an unsupported package, never a fallback.
pub fn package_manifest(directory: &std::path::Path, explicit: Option<&std::path::Path>)
    -> anyhow::Result<Option<serde_json::Value>> {
    let path = explicit.map(std::path::Path::to_path_buf).unwrap_or_else(||
        directory.parent().unwrap_or(directory).join("manifest.json"));
    match std::fs::read(&path) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|error|
            anyhow::anyhow!("MiMo expert manifest {}: {error}", path.display()))?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && explicit.is_none() => Ok(None),
        Err(error) => Err(anyhow::anyhow!("MiMo expert manifest {}: {error}", path.display())),
    }
}

pub fn exact_package(directory: &std::path::Path,
    tensors: &cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors, tp: usize, rank: usize)
    -> (std::path::PathBuf, cuteafd_loader_placement::formats::fp8_experts::Slicing) {
    cuteafd_loader_placement::formats::fp8_experts::exact_layout_directory(directory, tensors, tp, rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats};
    use cuteafd_loader_placement::placement::planner::Pin;
    use cuteafd_loader_placement::{placement::Bytes2, placement::ExpertCost, placement::Onboard};
    use crate::serving_capacity::mimo_cache_geometry;
    use cuteafd_core::serving_capacity::{
        CapacityProfile, ContextLimits, DeviceCosts, MemoryReservation,
    };

    #[test]
    fn media_resources_follow_physical_ordinals_and_check_independent_owners() {
        for devices in [[7, 2], [2, 7]] {
            for rank in 0..2 {
                let mut weights = [ResidentWeights(11), ResidentWeights(22)];
                add_local_media_weights(&mut weights, &devices,
                    Some((devices[rank], ResidentWeights(123))), ResidentWeights(256)).unwrap();
                assert_eq!(weights[rank].0, [11, 22][rank] + 123);
                assert_eq!(weights[1 - rank].0, [11, 22][1 - rank]);
            }
            let mut weights = [ResidentWeights(11), ResidentWeights(22)];
            add_local_media_weights(&mut weights, &devices, None, ResidentWeights(256)).unwrap();
            add_local_media_weights(&mut weights, &devices, Some((9, ResidentWeights(256))), ResidentWeights(256)).unwrap();
            assert_eq!(weights, [ResidentWeights(11), ResidentWeights(22)]);
            assert_eq!(add_local_media_weights(&mut weights, &devices,
                Some((9, ResidentWeights(257))), ResidentWeights(256)),
                Err(PlacementError::ResidentWeightLimit { gpu: 9, required: 257, limit: 256 }));
        }
        assert!(add_local_media_weights(&mut [ResidentWeights(u64::MAX)], &[7],
            Some((7, ResidentWeights(1))), ResidentWeights(u64::MAX)).is_err());
        assert!(add_local_media_weights(&mut [], &[7], None, ResidentWeights(1)).is_err());
    }

    #[test]
    fn route_exchange_matches_native_slot_alignment_and_rejects_overflow() {
        assert_eq!(admission::route_slot_bytes(3, 3, 1, 64).unwrap(), [1536, 1536, 96, 96]);
        assert_eq!(route_exchange_bytes(3, 3, 1, 64).unwrap(), 2 * 1536 + 4 * 256);
        for decode in [64u64, 128] {
            for rows in [1, 3, 64, 4096] {
                for lanes in [1, 2, 3] {
                    let payload = (rows * 8 * 4u64).div_ceil(16) * 32;
                    assert_eq!(route_exchange_bytes(rows, 8, lanes, decode).unwrap(),
                        lanes * 2 * payload.max(256) + 2 * decode * 8 * 8 + ((lanes * 2 + 3) * 16).max(256) + 256);
                }
            }
        }
        for (rows, topk, lanes) in [(u64::MAX, 8, 3), (64, u64::MAX, 3), (64, 8, u64::MAX)] {
            assert!(route_exchange_bytes(rows, topk, lanes, 64).is_err());
        }
        assert_eq!(cuteafd_core::memory_layout::Tag::transport("test/peer-split").kind.category(), Category::Transport);
    }

    #[test]
    fn implicit_missing_explicit_and_malformed_package_contract() {
        let dir = tempfile::tempdir().unwrap();
        let layout = dir.path().join("tp2");
        assert!(package_manifest(&layout, None).unwrap().is_none());
        assert!(package_manifest(&layout, Some(&dir.path().join("missing.json"))).is_err());
        let manifest = dir.path().join("manifest.json");
        std::fs::write(&manifest, "not json").unwrap();
        assert!(package_manifest(&layout, None).is_err());
        std::fs::write(&manifest, "{}").unwrap();
        assert!(package_manifest(&layout, None).unwrap().is_some());
    }

    /// Four backbone layers, one routed slot: enough to exercise the contract
    /// without a checkpoint, at MiMo's real pool quantum.
    fn fixture(ranks: usize, context: u64) -> (MimoV2Config, CapacityProfile, CapacityProfile) {
        let mut cfg = MimoV2Config::from_hf(&cuteafd_loader_plan::plan::testing::mimo_pro_config()).unwrap();
        cfg.layers = 4;
        cfg.dense = vec![true, false, false, false];
        cfg.attention = vec![MimoAttention::Full; 4];
        let cache = mimo_cache_geometry(&cfg, 4, ranks, MimoKvFormats::default(), 0).unwrap();
        let profile = CapacityProfile {
            context: ContextLimits { checkpoint_max_tokens: 1 << 20, compiled_index_max_tokens: None },
            pool_unit_rows: cache.logical_unit_rows,
            host_prefix_bytes: 0,
            devices: cache.ranks.iter().enumerate().map(|(rank, storage)| DeviceCosts {
                device: rank as u32,
                pool_unit_bytes: storage.persistent_unit_bytes + storage.pool_metadata_unit_bytes + 256,
                reservations: vec![MemoryReservation { name: format!("state.rank{rank}"),
                    bytes: 64 << 20 }], reserve_bytes: 0,
            }).collect(),
        };
        let _ = context;
        (cfg, profile.clone(), profile)
    }

    fn phase_profiles(profile: &CapacityProfile) -> crate::families::mimo_v2::capacity::MimoCapacityProfiles {
        crate::families::mimo_v2::capacity::MimoCapacityProfiles { weight_arenas: vec![vec![]; profile.devices.len()], resident_weights: vec![ResidentWeights(0); profile.devices.len()],
            table_units: vec![vec![256]; profile.devices.len()],
            loading: profile.devices.iter().map(|costs| DeviceCosts { device: costs.device, reservations: vec![], pool_unit_bytes: 0, reserve_bytes: 0 }).collect(),
            post_target_kv: profile.devices.clone(), steady: profile.clone() }
    }

    fn input<'a>(cfg: &'a MimoV2Config, spark: &'a CapacityProfile, no_spark: &'a CapacityProfile,
        ranks: usize, context: u64) -> admission::ProductionInput<'a> {
        let cost = ExpertCost { whole: Bytes2 { resident: 1 << 30, staging: 0 },
            half: [Bytes2 { resident: 512 << 20, staging: 0 }; 2], tp2: ranks == 2,
            whole_supported: true, spark_ok: true };
        admission::ProductionInput {
            startup_probe_bytes: 64 << 20,
            expert_usage: false,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, draft_head: false, media_ranks: vec![],
            cfg, layers: 4, kv: MimoKvFormats::default(), mtp_stages: 0, context,
            pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(context, Some(context), spark.pool_unit_rows)).unwrap(),
            prefill: cuteafd_loader_placement::placement::planner::PrefillShape { rows: 4096, waves: 3 },
            prefill_span_rows: 16384, rings: 20,
            lanes: 3, embedding: cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0),
            gpus: ranks, spark_ranks: 6,
            experts: vec![None, Some(cost), Some(cost), Some(cost)],
            expert_workspace: if ranks == 1 { 1 << 20 } else { 0 },
            tp2_workspace: if ranks == 2 { [1 << 20; 2] } else { [0; 2] },
            spark: phase_profiles(spark), no_spark: phase_profiles(no_spark),
            post_kv_additional: vec![vec![]; ranks], draft_packing: vec![vec![]; ranks],
            host: admission::HostOwners { expert_input: Default::default(), output: crate::families::mimo_v2::MimoPrefillOutput::LastRow,
                serving: true, scoring_rows: 64, decode: Default::default(), diagnostic_rows: 256, prefix_bytes: 0,
                media_bytes: 0, headroom: 0 },
            spark_reply_formats: Default::default(),
            resident_weights: vec![ResidentWeights(11 << 30); ranks],
            operation: cuteafd_loader_placement::placement::planner::Operation::Serving,
            budgets: admission::production_budgets(&vec![(96 << 30, 96 << 30); ranks],
                &[0; 2][..ranks], vec![cuteafd_loader_placement::placement::planner::Baseline::Forecast {
                    occupied: 0, source: "unit test".into(), assumed: false }; ranks],
                cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, 108 << 30, 6).unwrap(),
        }
    }

    #[test]
    fn tp2_pool_tables_cross_the_shared_threshold_independently() {
        use cuteafd_loader_placement::placement::planner::{ComponentKind, Operation, Recipe};
        let (cfg, spark, no_spark) = fixture(2, 4096);
        let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
        let tokens = 4097 * spark.pool_unit_rows;
        facts.pool = cuteafd_loader_placement::placement::prepare_pool(
            cuteafd_loader_placement::placement::PoolFacts::new(4096, Some(tokens), spark.pool_unit_rows)).unwrap();
        for profile in [&mut facts.spark, &mut facts.no_spark] {
            for (costs, units) in profile.steady.devices.iter_mut().zip(&mut profile.table_units) {
                units.push(3 * 4);
                costs.pool_unit_bytes += 3 * 4;
            }
        }
        let prepared = facts.prepare().unwrap();
        let request = admission::production_request(4096, Some(tokens), Onboard::Layers(0),
            prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
        let contract = prepared.recipe.prepare(&request).unwrap();
        let table = |index| {
            let id = format!("rtx0.pool.table{index}");
            &contract.components.iter().find(|component| matches!(&component.kind,
                ComponentKind::Allocation { template, .. } if template.id == id)).unwrap().bytes
        };
        assert_eq!(table(0).at(4096).unwrap(), 1 << 20);
        assert_eq!(table(0).at(4097).unwrap(), 2 << 20);
        assert_eq!(table(1).at(4097).unwrap(), 4097 * 12);
    }

    #[test]
    fn tp2_peer_slots_cover_draft_loading_and_routes_follow_onboarding() {
        use crate::families::mimo_v2::admission::{transport_reservations, MimoDecodeCapacity};
        use cuteafd_loader_placement::placement::planner as p;
        let (cfg, spark, no_spark) = fixture(2, 4096);
        for decode in [MimoDecodeCapacity::M64, MimoDecodeCapacity::M128] {
            let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
            facts.prefill.rows = 2752;
            facts.host.decode = decode;
            let raw = transport_reservations(&cfg, 2, 0, 2752, 3, 0,
                cuteafd_core::SparkReplyFormat::Bf16, decode).unwrap();
            let decode_bytes = (decode.rows() * 6144 * 2) as u64;
            let prefill_bytes = 2752 * 6144 * 2;
            let peer_bytes = 4 * decode_bytes + 12 * prefill_bytes + 17 * 16 + 256;
            assert_eq!(raw.iter().map(|r| r.bytes).sum::<u64>(), peer_bytes);
            for rank in 0..2 {
                facts.post_kv_additional[rank] = raw.clone();
                facts.spark.steady.devices[rank].reservations.extend(raw.clone());
                facts.no_spark.steady.devices[rank].reservations.extend(raw.clone());
            }
            let prepared = facts.prepare().unwrap();
            for count in [0, 1, 3] {
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(count),
                    prepared.recipe.prefill, p::Operation::Serving, ResidentWeights(u64::MAX), Default::default());
                let admitted = prepared.admit(request).unwrap();
                let plan = &admitted.solved;
                let capacity = admission::resolved_capacity(&admitted, 1, 1).unwrap();
                let route = route_exchange_bytes(2752, 8, 3, decode.rows() as u64).unwrap();
                assert_eq!(admitted.route(), [if count == 0 { 0 } else { route }; 2]);
                for rank in 0..2 {
                    let gpu = p::Location::coordinator(rank);
                    let prefix = format!("rtx{rank}.transport.");
                    let owners = plan.facts.allocations.iter().filter(|o| o.id.starts_with(&prefix)).collect::<Vec<_>>();
                    assert!(owners.iter().all(|o| o.location == gpu));
                    let mut expected = 0;
                    for (name, slots, bytes, life) in [
                        ("peer", [vec![decode_bytes; 4], vec![prefill_bytes; 12]].concat(), peer_bytes, p::Lifetime::TARGET),
                        ("tp2_routes", [vec![decode.rows() as u64 * 64; 2], vec![2752 * 64; 6]].concat(), route,
                            p::Lifetime { first: p::Phase::Warmup, last: p::Phase::Growth }),
                    ] {
                        let id = format!("{prefix}{name}");
                        let tail = plan.facts.allocation_granularity.iter().find(|o| o.id == format!("{id}.recv.tail"));
                        let selected = owners.iter().filter(|o| o.id.starts_with(&id)).collect::<Vec<_>>();
                        if name == "tp2_routes" && count == 0 {
                            assert!(tail.is_none() && selected.is_empty());
                            continue;
                        }
                        let tail = tail.unwrap();
                        assert_eq!(tail.requests(), slots);
                        assert_eq!(tail.lifetime, life);
                        assert!(selected.iter().all(|o| o.lifetime == life));
                        let diagnostics = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
                        let progress = if diagnostics {
                            ((slots.len() + 1) * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256) as u64
                        } else { 0 };
                        assert_eq!(selected.len(), 3 + usize::from(diagnostics));
                        assert_eq!(selected.iter().map(|o| o.bytes).sum::<u64>(), bytes + progress);
                        if name == "peer" {
                            // Twelve 32.25 MiB requests plus four 0.75 or 1.5 MiB requests.
                            let slack = (21 + if decode_bytes > 1 << 20 { 2 } else { 0 }) << 20;
                            assert_eq!(p::assert_tails_bind(plan, &[&tail.id], gpu), slack);
                        } else {
                            assert_eq!(tail.bytes().unwrap(), 0, "all eight route slots share the small pool");
                        }
                        expected += bytes + progress + tail.bytes().unwrap();
                    }
                    p::assert_pooled_small_rounding(plan, gpu);
                    let receipts = &capacity.devices[rank as usize].reservations;
                    assert_eq!(receipts.iter().filter(|r| r.name.starts_with("transport.")).map(|r| r.bytes).sum::<u64>(), expected);
                }
            }
        }
    }

    #[test]
    fn pushed_expert_weights_start_at_load_without_double_charging_runtime_bytes() {
        use cuteafd_loader_placement::{placement::planner, placement::planner::ComponentKind, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::Recipe};
        for ranks in [1, 2] {
            let (cfg, spark, no_spark) = fixture(ranks, 4096);
            let mut prepared = input(&cfg, &spark, &no_spark, ranks, 4096).prepare().unwrap();
            let request = admission::production_request(4096, Some(4096), Onboard::Layers(1),
                prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
            let mount = prepared.recipe.prepare(&request).unwrap();
            prepared.recipe.pushed_experts = true;
            let push = prepared.recipe.prepare(&request).unwrap();
            for rank in 0..ranks {
                let id = format!("rtx{rank}.experts.arena");
                let owners = |contract: &planner::Contract| contract.components.iter().filter_map(|component|
                    match &component.kind {
                        ComponentKind::Allocation { template, .. } if template.id == id =>
                            Some((component.activation.clone(), template.clone())),
                        _ => None,
                    }).collect::<Vec<_>>();
                let mount_owners = owners(&mount);
                let push_owners = owners(&push);
                assert_eq!(mount_owners.len(), push_owners.len());
                for ((activation, old), (selected, new)) in mount_owners.iter().zip(&push_owners) {
                    assert_eq!(activation, selected);
                    assert_eq!(new.location, Location::coordinator(rank as u8));
                    assert_eq!(old.lifetime.first, Phase::Warmup);
                    assert_eq!(new.lifetime.first, Phase::Load);
                    assert_eq!(new.lifetime.last, Phase::Growth);
                    let workspace = push.components.iter().filter_map(|component| match &component.kind {
                        ComponentKind::Allocation { template, .. } if component.activation == *selected
                            && template.id == format!("rtx{rank}.experts.workspace") => Some(template),
                        _ => None,
                    }).collect::<Vec<_>>();
                    assert_eq!(workspace.len(), 1);
                    assert_eq!(workspace[0].lifetime.first, Phase::Warmup);
                    assert_eq!(new.bytes + workspace[0].bytes, old.bytes);
                }
            }
            prepared.admit(request).unwrap();
        }
    }

    #[test]
    fn tp2_resolved_capacity_matches_tight_growth_budget() {
        use cuteafd_loader_placement::placement::planner::{Location, Operation, Phase, SUB_MIB_POOL_GROUP};
        let tokens = 32768;
        let (cfg, spark, no_spark) = fixture(2, tokens);
        // One prefill buffer fits in the Ready block. Two cross its boundary.
        for buffers in [1, 2] {
            let mut facts = input(&cfg, &spark, &no_spark, 2, tokens);
            for i in 0..buffers {
                facts.spark.steady.devices[1].reservations.push(MemoryReservation {
                    name: format!("prefill.workspace{i}"), bytes: 768 << 10,
                });
            }
            let mut prepared = facts.prepare().unwrap();
            let request = admission::production_request(tokens, Some(tokens), Onboard::Layers(0),
                prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
            let first = prepared.admit(request.clone()).unwrap();
            let items = |phase| first.solved.items_at(Location::coordinator(1), phase).unwrap();
            let slack = |phase| items(phase).iter().filter(|item| item.group.starts_with(SUB_MIB_POOL_GROUP))
                .map(|item| item.bytes).sum::<u64>();
            assert_eq!(slack(Phase::Growth) > slack(Phase::Ready), buffers == 2);
            let growth = items(Phase::Growth).iter().map(|item| item.bytes).sum::<u64>();
            prepared.budgets[1].logical_bytes = growth;
            let tight = prepared.admit(request).unwrap();
            let capacity = admission::resolved_capacity(&tight, 1, 1).unwrap();
            assert_eq!(capacity.devices[1].unused_budget_bytes, 0);
            assert_eq!(capacity.devices[1].reserved_bytes + capacity.devices[1].pool_bytes, growth);
        }
    }

    #[test]
    fn gpu_reserve_keeps_pending_code_and_graphs_in_their_phases() {
        use cuteafd_loader_placement::placement::planner::{Baseline, Location, Operation, Phase};
        use cuteafd_core::memory_policy::MemoryPolicy;
        let (cfg, spark, no_spark) = fixture(2, 4096);
        let graphs = crate::families::mimo_v2::decode_graph::graph_layout(&cfg, 2, true, true).unwrap();
        for reserve in [0, 200 << 20] {
            MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }.scoped(|| {
                let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
                let pending = MemoryReservation { name: "runtime.loaded_code".into(), bytes: 32 << 20 };
                let tails = ["state.active_rings.tail", "prefix.exact_mark_arena.tail",
                    "draft.backing.tail", "transport.spark_intake_planes.tail"]
                    .map(|name| MemoryReservation { name: name.into(), bytes: 512 << 10 });
                for rank in 0..2 {
                    let budget = &mut facts.budgets[rank];
                    budget.baseline = Baseline::Sampled { free: budget.physical_bytes - 686_424_064,
                        phase: Phase::Load, source: "preweight sample".into() };
                    facts.spark.loading[rank].reservations.push(pending.clone());
                    facts.post_kv_additional[rank].push(pending.clone());
                    let steady = &mut facts.spark.steady.devices[rank].reservations;
                    facts.post_kv_additional[rank].push(tails[0].clone());
                    steady.extend(tails.iter().cloned());
                    steady.push(pending.clone());
                    steady.extend(graphs.reservations(rank).unwrap());
                }
                let prepared = facts.prepare().unwrap();
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(0),
                    prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
                let solved = prepared.admit(request).unwrap().solved;
                for rank in 0..2 {
                    assert_eq!(solved.budgets[rank].headroom, reserve);
                    assert!(graphs.reserves[rank] > 0);
                    for phase in [Phase::Load, Phase::PostTargetKv, Phase::DraftLoad, Phase::Warmup, Phase::Ready, Phase::Growth] {
                        let items = solved.items_at(Location::coordinator(rank as u8), phase).unwrap();
                        let bytes = |name: &str| items.iter().filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>();
                        assert_eq!(bytes(&pending.name), pending.bytes, "rank {rank} {phase:?}");
                        let warm = matches!(phase, Phase::Warmup | Phase::Ready | Phase::Growth);
                        assert_eq!(bytes("graph reserve"), if warm { graphs.reserves[rank] } else { 0 });
                        for tail in &tails {
                            let live = warm || (phase != Phase::Load && tail.name == tails[0].name);
                            assert_eq!(bytes(&tail.name), if live { tail.bytes } else { 0 },
                                "{} rank {rank} {phase:?}", tail.name);
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn sampled_context_survives_zero_gpu_reserve() {
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| {
            for ranks in [1, 2] {
                let (cfg, spark, no_spark) = fixture(ranks, 4096);
                let mut facts = input(&cfg, &spark, &no_spark, ranks, 4096);
                let occupancy = 686_424_064;
                for budget in facts.budgets.iter_mut().take(ranks) {
                    budget.baseline = cuteafd_loader_placement::placement::planner::Baseline::Sampled {
                        free: budget.physical_bytes - occupancy, phase: cuteafd_loader_placement::placement::planner::Phase::Load,
                        source: "test preweight sample".into() };
                }
                let prepared = facts.prepare().unwrap();
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(0),
                    prepared.recipe.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
                    ResidentWeights(u64::MAX), Default::default());
                let admitted = prepared.admit(request).unwrap();
                let owners: Vec<_> = admitted.solved.facts.allowances.iter().filter(|owner|
                    cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect();
                assert_eq!(owners.len(), ranks);
                assert!(owners.iter().all(|owner| owner.bytes == occupancy));
            }
        });
    }

    #[test]
    fn measured_context_is_named_once_without_reducing_capacity_twice() {
        use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Location, placement::planner::Operation, placement::planner::Phase};
        for ranks in [1, 2] {
            let (cfg, spark, no_spark) = fixture(ranks, 4096);
            let mut facts = input(&cfg, &spark, &no_spark, ranks, 4096);
            let occupancy = 686_424_064;
            let before = facts.budgets[0].available().unwrap();
            for budget in facts.budgets.iter_mut().take(ranks) {
                budget.baseline = Baseline::Sampled { free: budget.physical_bytes - occupancy,
                    phase: Phase::Load, source: "post-module test sample".into() };
            }
            let prepared = facts.prepare().unwrap();
            for budget in prepared.budgets.iter().take(ranks) {
                assert_eq!(budget.available().unwrap(), before);
                assert!(matches!(budget.baseline, Baseline::Forecast { occupied: 0, .. }));
            }
            let request = admission::production_request(4096, Some(4096), Onboard::Layers(0),
                prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
            let admitted = prepared.admit(request).unwrap();
            let capacity = admission::resolved_capacity(&admitted, 1, 1).unwrap();
            for rank in 0..ranks {
                let location = Location::coordinator(rank as u8);
                for phase in [Phase::Load, Phase::Warmup, Phase::Ready, Phase::Growth] {
                    let items = admitted.solved.items_at(location, phase).unwrap();
                    let owners = items.iter().filter(|item| item.group.starts_with("sampled baseline: MiMo context and selected modules:")).collect::<Vec<_>>();
                    assert_eq!(owners.len(), 1);
                    assert_eq!(owners[0].bytes, occupancy);
                }
                let receipt = &capacity.devices[rank];
                assert_eq!(receipt.non_engine_bytes, 0);
                assert_eq!(receipt.reservations.iter().filter(|item|
                    item.name.starts_with("sampled baseline: MiMo context and selected modules:")).map(|item| item.bytes).sum::<u64>(), occupancy);
                assert_eq!(receipt.engine_budget_bytes, before);
            }
            // Offline forecasts are already itemized outside the recipe.
            let mut offline = input(&cfg, &spark, &no_spark, ranks, 4096);
            offline.budgets[0].baseline = Baseline::Forecast { occupied: occupancy,
                source: "retained context/media items".into(), assumed: false };
            let prepared = offline.prepare().unwrap();
            assert!(prepared.recipe.context_owners.is_empty());
            assert_eq!(prepared.budgets[0].available().unwrap(), before - occupancy);
        }
    }

    #[test]
    fn intake_probe_is_startup_only_and_lazy_prefill_still_publishes() {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Operation, placement::planner::Phase};
        for ranks in [1, 2] {
            let (cfg, mut spark, mut no_spark) = fixture(ranks, 4096);
            for profile in [&mut spark, &mut no_spark] {
                for costs in &mut profile.devices {
                    costs.reservations.push(MemoryReservation { name: "prefill.test".into(), bytes: 128 << 20 });
                    costs.reservations.push(MemoryReservation { name: "state.prefill_kv_wide".into(), bytes: 256 << 20 });
                }
            }
            let prepared = input(&cfg, &spark, &no_spark, ranks, 4096).prepare().unwrap();
            for onboard in [0, 3] {
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(onboard),
                    prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
                let admitted = prepared.admit(request).unwrap();
                for rank in 0..ranks {
                    for phase in [Phase::Warmup, Phase::Ready, Phase::Growth] {
                        let items = admitted.solved.items_at(Location::coordinator(rank as u8), phase).unwrap();
                        let probe = items.iter().filter(|item| item.group == "MiMo startup intake probe").map(|item| item.bytes).sum::<u64>();
                        assert_eq!(probe, if phase == Phase::Warmup && onboard == 0 && rank == 0 { 64 << 20 } else { 0 });
                        let prefill = items.iter().filter(|item| item.group == "prefill.test" || item.group == "state.prefill_kv_wide")
                            .map(|item| item.bytes).sum::<u64>();
                        assert_eq!(prefill, if phase == Phase::Growth { 384 << 20 } else { 0 });
                    }
                    let items = &admitted.placement.items[rank];
                    assert!(!items.iter().any(|item| item.group == "MiMo startup intake probe"));
                    assert_eq!(items.iter().filter(|item| item.group == "prefill.test").count(), 1);
                    assert_eq!(items.iter().filter(|item| item.group == "state.prefill_kv_wide").count(), 1);
                }
            }
        }
    }

    #[test]
    fn arena_charges_replace_payloads_once_across_phases_and_onboarding() {
        use crate::families::mimo_v2::capacity::MimoWeightArena;
        use cuteafd_loader_placement::{placement::planner, placement::planner::ComponentKind, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::Recipe};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        let (cfg, spark, no_spark) = fixture(2, 4096);
        let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
        let arenas = (0..2).map(|rank| vec![
            MimoWeightArena { kind: cuteafd_core::memory_layout::MemoryKind::Weights, layout: WeightArenaLayout::new(format!("mimo.target.rank{rank}"),
                [("payload".into(), (3 << 20) + 1), ("norm".into(), 17)]).unwrap(), lifetime: Lifetime::RESIDENT },
            MimoWeightArena { kind: cuteafd_core::memory_layout::MemoryKind::DrafterWeights, layout: WeightArenaLayout::new(format!("mimo.dflash.rank{rank}"),
                [("draft.payload".into(), (5 << 20) + 1)]).unwrap(),
                lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth } },
        ]).collect::<Vec<_>>();
        for profiles in [&mut facts.spark, &mut facts.no_spark] {
            profiles.weight_arenas = arenas.clone();
            for (rank, arenas) in arenas.iter().enumerate() {
                for arena in arenas {
                    let rows = arena.reservations().unwrap();
                    profiles.steady.devices[rank].reservations.extend(rows.clone());
                    if arena.lifetime == Lifetime::RESIDENT {
                        profiles.loading[rank].reservations.extend(rows.clone());
                        profiles.post_target_kv[rank].reservations.extend(rows);
                    }
                }
            }
        }
        let prepared = facts.prepare().unwrap();
        let request = admission::production_request(4096, Some(4096), Onboard::Layers(1),
            prepared.recipe.prefill, planner::Operation::Serving, ResidentWeights(u64::MAX), Default::default());
        let contract = prepared.recipe.prepare(&request).unwrap();
        let mut roots = Vec::new();
        for component in &contract.components {
            if let ComponentKind::Allocation { template, .. } = &component.kind {
                assert!(!template.id.contains(".mimo."), "no phase-specific duplicate arena rows");
                if template.group == "weight arena" {
                    assert_eq!(component.activation, planner::Activation::always());
                    assert!(template.view.is_none());
                    roots.push(template);
                }
            }
        }
        assert_eq!(roots.len(), 4);
        for (rank, arenas) in arenas.iter().enumerate() {
            for arena in arenas {
                let root = roots.iter().find(|root| root.id == arena.layout.id()).unwrap();
                assert_eq!(root.location, Location::coordinator(rank as u8));
                assert_eq!(root.bytes, arena.layout.bytes() as u64);
                assert_eq!(root.lifetime, arena.lifetime);
                assert_eq!(root.category, arena.kind.category());
                let tails = contract.components.iter().filter_map(|component| match &component.kind {
                    ComponentKind::AllocationGranularity(tail) if tail.id == format!("{}.tail", root.id) => Some(tail),
                    _ => None,
                }).collect::<Vec<_>>();
                assert_eq!(tails.len(), 1);
                assert_eq!(tails[0].backings[0].backing, root.id);
                assert_eq!(tails[0].requests(), [root.bytes]);
                assert_eq!(tails[0].lifetime, root.lifetime);
                assert_eq!(tails[0].bytes().unwrap(), arena.reservations().unwrap()[1].bytes);
            }
        }
        let admitted = prepared.admit(request).unwrap();
        for rank in 0..2 {
            let claimed = admitted.solved.facts.resident_weights.iter()
                .filter(|claim| claim.location == Location::coordinator(rank)).map(|claim| claim.weights.0).sum::<u64>();
            let expert = admitted.solved.facts.resident_weights.iter()
                .filter(|claim| claim.location == Location::coordinator(rank) && claim.id.contains("experts.arena"))
                .map(|claim| claim.weights.0).sum::<u64>();
            assert_eq!(claimed - expert, 11 << 30, "arena claims replace the old aggregate");
        }
    }

    #[test]
    fn expert_usage_prices_one_canonical_producer_even_with_tp2() {
        use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::Location, placement::planner::Operation, placement::planner::Recipe};
        for ranks in [1, 2] {
            let (cfg, spark, no_spark) = fixture(ranks, 4096);
            let off = input(&cfg, &spark, &no_spark, ranks, 4096).prepare().unwrap();
            assert!(off.recipe.expert_usage.is_none());
            let mut facts = input(&cfg, &spark, &no_spark, ranks, 4096);
            facts.expert_usage = true;
            let on = facts.prepare().unwrap();
            let geometry = on.recipe.expert_usage.as_ref().unwrap();
            assert_eq!(geometry.routed_layers, [1, 2, 3]);
            assert_eq!((geometry.layers, geometry.experts, geometry.topk), (4, cfg.experts, cfg.topk));
            let request = admission::production_request(4096, Some(4096), Onboard::Layers(1),
                on.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
            let contract = on.recipe.prepare(&request).unwrap();
            let mut owners = Vec::new();
            let mut unchanged = Vec::new();
            for component in contract.components {
                if let ComponentKind::Allocation { template, .. } = &component.kind {
                    if template.id.starts_with("expert-usage.") {
                        assert_eq!(component.bytes.at(1).unwrap(), component.bytes.at(on.recipe.maximum_pages).unwrap());
                        owners.push(template.clone());
                        continue;
                    }
                }
                unchanged.push(component);
            }
            assert_eq!(format!("{unchanged:?}"), format!("{:?}", off.recipe.prepare(&request).unwrap().components));
            assert_eq!(owners.len(), 4);
            let table = geometry.table_bytes().unwrap() as u64;
            for (suffix, location, bytes) in [
                ("gpu0.counters", Location::coordinator(0), table),
                ("gpu0.snapshot", Location::coordinator(0), table),
                ("gpu0.pinned", Location::PINNED, table),
                ("history", Location::HOST, geometry.host_bytes(1).unwrap() as u64),
            ] {
                let owner = owners.iter().find(|owner| owner.id == format!("expert-usage.{suffix}")).unwrap();
                assert_eq!((owner.location, owner.bytes), (location, bytes));
            }
        }
    }

    #[test]
    fn expert_usage_geometry_follows_backbone_not_expert_costs() {
        let (mut cfg, spark, no_spark) = fixture(1, 4096);
        let mut facts = input(&cfg, &spark, &no_spark, 1, 4096);
        facts.expert_usage = true;
        facts.experts.fill(None);
        let prepared = facts.prepare().unwrap();
        assert!(prepared.recipe.routed.is_empty());
        assert_eq!(prepared.recipe.expert_usage.unwrap().routed_layers, [1, 2, 3]);
        cfg.dense.fill(true);
        let mut facts = input(&cfg, &spark, &no_spark, 1, 4096);
        facts.expert_usage = true;
        facts.experts.fill(None);
        assert!(facts.prepare().unwrap().recipe.expert_usage.is_none());
    }

    #[test]
    fn blas_media_worker_shares_initialization_and_precedes_the_live_sample() {
        use cuteafd_loader_placement::placement::planner::{Location, Phase, Operation, serving};
        for media in [0, 1] {
            for sampled in [false, true] {
                let (cfg, spark, no_spark) = fixture(2, 4096);
                let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
                facts.blas_head = serving::BlasHead::TensorLt;
                facts.draft_head = true;
                facts.media_ranks = vec![media];
                if sampled {
                    facts.budgets[media as usize].baseline = cuteafd_loader_placement::placement::planner::Baseline::Sampled {
                        free: 95 << 30, phase: Phase::Load, source: "post-media sample".into(),
                    };
                }
                let prepared = facts.prepare().unwrap();
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(0),
                    prepared.recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), Default::default());
                let solved = prepared.admit(request).unwrap().solved;
                for rank in [0, 1] {
                    let ready = solved.facts.allowances.iter().filter(|a| a.location == Location::coordinator(rank)
                        && a.lifetime.contains(Phase::Ready, solved.facts.phase_order));
                    assert_eq!(ready.clone().filter(|a| a.source.starts_with(serving::CUBLAS_HANDLE_OWNER)).count(),
                        usize::from(rank == 0) + usize::from(rank == media && !sampled));
                    assert_eq!(ready.filter(|a| a.source.starts_with(serving::BLAS_INITIALIZATION_OWNER)).count(),
                        usize::from(if rank == media { !sampled } else { rank == 0 }));
                }
            }
        }
    }

    #[test]
    fn blas_capacity_receipt_matches_ready_owners_and_pre_body_preparation() {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase, placement::planner::serving::BlasHead};
        for ranks in [1, 2] {
            for head in [BlasHead::Native, BlasHead::TensorLt, BlasHead::Gemm] {
                for draft in [false, true] {
                    let (cfg, spark, no_spark) = fixture(ranks, 4096);
                    let mut facts = input(&cfg, &spark, &no_spark, ranks, 4096);
                    facts.blas_head = head;
                    facts.draft_head = draft;
                    let prepared = facts.prepare().unwrap();
                    let request = admission::production_request(4096, Some(4096), Onboard::Layers(0),
                        prepared.recipe.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
                        ResidentWeights(u64::MAX), Default::default());
                    let admitted = prepared.admit(request).unwrap();
                    let capacity = admission::resolved_capacity(&admitted, 1, 1).unwrap();
                    let solved = &admitted.solved;
                    for rank in 0..ranks {
                        let allowances = |phase| solved.facts.allowances.iter().filter(move |owner|
                            owner.location == Location::coordinator(rank as u8)
                                && owner.lifetime.contains(phase, solved.facts.phase_order));
                        // The CUDA compute stream exists from the first load
                        // copy, so its driver stream slab is resident in every
                        // phase. Small device requests can already share a block
                        // before Ready, independently of the stream slab.
                        let pre_ready = allowances(Phase::DraftLoad).filter(|owner|
                            !owner.source.starts_with(cuteafd_loader_placement::placement::planner::SUB_MIB_POOL_GROUP))
                            .collect::<Vec<_>>();
                        assert_eq!(pre_ready.len(), 1);
                        assert!(pre_ready[0].source.starts_with("mimo/driver-stream-slabs"), "{:?}", pre_ready[0].source);
                        assert_eq!(pre_ready[0].bytes, cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes(
                            admission::startup_peak_live_streams()).unwrap());
                        let gemm = allowances(Phase::Ready).filter(|owner| owner.source.starts_with("cuBLAS handles:"))
                            .map(|owner| owner.bytes).sum::<u64>();
                        assert_eq!(gemm, u64::from(rank == 0 && (head.gemm() || (head.bf16() && draft))) * (64 << 20));
                        for owner in allowances(Phase::Ready) {
                            let receipts = capacity.devices[rank].reservations.iter()
                                .filter(|item| item.name == owner.source).collect::<Vec<_>>();
                            assert_eq!(receipts.len(), 1);
                            assert_eq!(receipts[0].bytes, owner.bytes);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_unaligned_pool_keeps_shared_round_up() {
        let (cfg, spark, no_spark) = fixture(1, 4096);
        let mut facts = input(&cfg, &spark, &no_spark, 1, 4096);
        let page = spark.pool_unit_rows;
        facts.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(4096, Some(4097), page)).unwrap();
        let prepared = facts.prepare().unwrap();
        let request = admission::production_request(4096, Some(4097), Onboard::Auto,
            prepared.recipe.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
            ResidentWeights(u64::MAX), Default::default());
        let admitted = prepared.admit(request).unwrap();
        assert_eq!(admitted.solved.pool_tokens, 4097u64.div_ceil(page) * page);
        assert_eq!(admitted.solved.pool_policy.unwrap().requested(), Some(admitted.solved.pool_tokens));
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_plan::plan::testing::write_snapshot(dir.path(), &cuteafd_loader_plan::plan::testing::mimo_flash_config(),
            &cuteafd_loader_plan::plan::testing::mimo_flash_tensors(), None);
        let options = cuteafd_loader_plan::plan::PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 },
            layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions { rtx_bytes: vec![96 << 30],
                context_tokens: 4096, pool_tokens: Some(4097), host_cache_bytes: Some(0),
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
            ..Default::default()
        };
        let planned = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
        assert!(planned.fits, "{:?}", planned.hints);
        let planned_pool = planned.phase_ledger.unwrap().pool_policy.unwrap();
        assert_eq!(planned_pool.requested(), Some(4097u64.div_ceil(planned_pool.unit_rows()) * planned_pool.unit_rows()));
        assert_eq!(planned.memory_layout.unwrap().pool_tokens, planned_pool.requested().unwrap());
    }

    #[test]
    fn zero_and_unset_pool_admit_identically() {
        let (cfg, spark, no_spark) = fixture(1, 256 << 10);
        let context = 256 << 10;
        let mut facts = input(&cfg, &spark, &no_spark, 1, context);
        facts.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_plan::plan::testing::pool_facts(
            &[96 << 30], context, None, spark.pool_unit_rows, &[spark.devices[0].pool_unit_bytes])).unwrap();
        let prepared = facts.prepare().unwrap();
        let request = |pool| admission::production_request(context, pool, Onboard::Auto,
            prepared.recipe.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
            ResidentWeights(u64::MAX), Default::default());
        let unset = prepared.admit(request(None)).unwrap();
        let zero = prepared.admit(request(Some(0))).unwrap();
        assert!(matches!(unset.solved.request.pool, Pin::Auto));
        assert!(matches!(zero.solved.request.pool, Pin::Auto));
        assert_eq!(unset.placement.pool_tokens, zero.placement.pool_tokens);
        assert_eq!(unset.spark.rtx_layers, zero.spark.rtx_layers);
        assert_eq!(unset.placement.items, zero.placement.items);
    }

    #[test]
    fn host_tables_match_admitted_curves_and_share_embedding_budget() {
        let (cfg, spark, no_spark) = fixture(2, 4096);
        let mut facts = input(&cfg, &spark, &no_spark, 2, 4096);
        facts.embedding = cuteafd_loader_placement::placement::planner::EmbeddingHome::HostPinned;
        let prepared = facts.prepare().unwrap();
        let recipe = &prepared.recipe;
        let components = recipe.host.components(recipe, 1).unwrap();
        for pages in [1, 2, 63, 64, 65, 66, 1024, recipe.maximum_pages].into_iter()
            .filter(|&pages| pages <= recipe.maximum_pages) {
            for (component, (name, bytes)) in components.iter().zip(recipe.host.demands(recipe, pages, 1).unwrap()) {
                assert_eq!(component.bytes.at(pages).unwrap(), bytes, "{name} pages={pages}");
            }
        }
        let request = admission::production_request(4096, Some(4096), Onboard::Layers(1), recipe.prefill,
            cuteafd_loader_placement::placement::planner::Operation::Serving, ResidentWeights(u64::MAX), Default::default());
        let admitted = prepared.admit(request).unwrap();
        let host = admitted.solved.items(cuteafd_loader_placement::placement::planner::Location::PINNED).unwrap();
        assert!(host.iter().any(|item| item.category == Category::Embedding && item.bytes > 0));
        assert!(admitted.solved.phases.iter().any(|row| row.budget == "rtx0"
            && row.phase == cuteafd_loader_placement::placement::planner::Phase::Load));
    }

    #[test]
    fn explicit_reply_formats_are_preserved_by_the_same_contract() {
        use cuteafd_core::spark_reply::{SparkReplyFormat::*, SparkReplyFormats};
        let (cfg, spark, no_spark) = fixture(1, 4096);
        for prefill in [Bf16, Fp8, Nvfp4] {
            for decode in [Bf16, Fp8, Nvfp4] {
                let formats = SparkReplyFormats { prefill: Some(prefill), decode: Some(decode) };
                let mut facts = input(&cfg, &spark, &no_spark, 1, 4096);
                facts.spark_reply_formats = formats;
                let prepared = facts.prepare().unwrap();
                let request = admission::production_request(4096, Some(4096), Onboard::Layers(0), prepared.recipe.prefill,
                    cuteafd_loader_placement::placement::planner::Operation::Serving, ResidentWeights(u64::MAX), formats);
                let admitted = prepared.admit(request).unwrap();
                assert_eq!(admitted.solved.decisions.spark_reply_formats, Some(formats));
            }
        }
    }

    #[test]
    fn unaffordable_card_returns_a_typed_refusal() {
        let (cfg, spark, no_spark) = fixture(1, 256 << 10);
        let context = 256 << 10;
        let mut prepared = input(&cfg, &spark, &no_spark, 1, context);
        prepared.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_plan::plan::testing::pool_facts(
            &[1 << 30], context, None, spark.pool_unit_rows, &[spark.devices[0].pool_unit_bytes])).unwrap();
        prepared.budgets = admission::production_budgets(&[(1 << 30, 1 << 30)], &[0],
            vec![cuteafd_loader_placement::placement::planner::Baseline::Forecast { occupied: 0,
                source: "unit test".into(), assumed: false }], cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram,
            108 << 30, 6).unwrap();
        let prepared = prepared.prepare().unwrap();
        let request = admission::production_request(context, None, Onboard::Auto,
            prepared.recipe.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
            ResidentWeights(u64::MAX), Default::default());
        let refused = prepared.admit(request).err().expect("a 1 GiB card cannot hold the context floor");
        assert!(matches!(refused, cuteafd_loader_placement::placement::planner::Refusal::Capacity { .. }
            | cuteafd_loader_placement::placement::planner::Refusal::FullContextShortfall { .. }
            | cuteafd_loader_placement::placement::planner::Refusal::Unsupported), "unexpected refusal {refused}");
    }

    #[test]
    fn rht128_i8_i4mr_public_prepare_fails_closed_and_candidate_charges_sign_tables_with_zero_other() {
        use crate::families::mimo_v2::bms::MimoBmsRank;
        use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::Phase};
        use cuteafd_core::{GqaBmsKvLayout, MimoKvLayout, MimoServingKvLayout, RHT128_SIGN_TABLES_OWNER};

        for ranks in [1, 2] {
            let (mut cfg, _, _) = fixture(ranks, 4096);
            cfg.attention = vec![MimoAttention::Full, MimoAttention::Sliding, MimoAttention::Full, MimoAttention::Sliding];
            let kv = MimoKvFormats {
                full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I8I4mr),
                sliding: MimoKvLayout::I8.into(),
            };
            let cache = mimo_cache_geometry(&cfg, 4, ranks, kv, 0).unwrap();
            let share = cfg.head_split(ranks).unwrap();
            let bms_rank = MimoBmsRank::new(&share, kv, 4).unwrap();
            let bms_res = bms_rank.owners(20, 64, 4096, 16384).unwrap();
            assert_eq!(bms_rank.rht128_bytes, 2 * 256, "2 full layers x 256 B V-only");
            let profile = CapacityProfile {
                context: ContextLimits { checkpoint_max_tokens: 1 << 20, compiled_index_max_tokens: None },
                pool_unit_rows: cache.logical_unit_rows,
                host_prefix_bytes: 0,
                devices: cache.ranks.iter().enumerate().map(|(rank, storage)| {
                    let mut reservations = vec![MemoryReservation { name: format!("state.rank{rank}"), bytes: 64 << 20 }];
                    reservations.extend(bms_res.clone());
                    DeviceCosts {
                        device: rank as u32,
                        pool_unit_bytes: storage.persistent_unit_bytes + storage.pool_metadata_unit_bytes + 256,
                        reservations,
                        reserve_bytes: 0,
                    }
                }).collect(),
            };

            // 1. Permanent i4mr refusal on public prepare().
            let mut bad_i4mr = input(&cfg, &profile, &profile, ranks, 4096);
            bad_i4mr.kv.full = MimoServingKvLayout::Bms(GqaBmsKvLayout::I4mr);
            assert!(bad_i4mr.prepare().is_err(), "MiMo i4mr must stay refused everywhere");

            // 2. Public prepare() admits Wave 2 V-only i8:i4mr with named rht128-sign-tables,
            //    load-only shared/rht128-upload, and zero other_bytes (without any candidate feature).
            let mut public_facts = input(&cfg, &profile, &profile, ranks, 4096);
            public_facts.kv = kv;
            let prepared = public_facts.prepare().unwrap();
            let request = admission::production_request(
                4096, Some(4096), Onboard::Layers(1), prepared.recipe.prefill,
                Operation::Serving, ResidentWeights(u64::MAX), Default::default(),
            );
            let admitted = prepared.admit(request).unwrap();
            for rank in 0..ranks {
                let signs = admitted.placement.items[rank].iter()
                    .find(|i| i.group == RHT128_SIGN_TABLES_OWNER)
                    .expect("i8:i4mr must charge rht128-sign-tables");
                assert_eq!((signs.category, signs.bytes), (Category::Tables, 512));
                let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                    format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0,
                    &admitted.placement.items[rank],
                );
                assert_eq!(bd.other_bytes, 0, "rht128-sign-tables must not land in other_bytes");
                assert!(bd.reserve.iter().any(|c| c.name == RHT128_SIGN_TABLES_OWNER && c.bytes == 512));
            }
            let uploads: Vec<_> = admitted.solved.facts.allocations.iter()
                .filter(|a| a.group == "shared/rht128-upload")
                .collect();
            assert_eq!(uploads.len(), ranks, "one load-only pinned upload per rank");
            for u in uploads {
                assert_eq!(u.location, Location::PINNED);
                assert_eq!(u.lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
                assert_eq!(u.bytes, 512);
            }
        }
    }
}
