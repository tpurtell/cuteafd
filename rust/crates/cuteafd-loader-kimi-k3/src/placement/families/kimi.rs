//! Kimi K3 physical owners for the shared planner. Callers resolve checkpoint,
//! executor and retention facts once; `planner::solve` is the only admission,
//! and both `cuteafd plan --layout` and live serve admission consume the same
//! facts. Nothing here samples free memory or runs a second fit loop.
use crate::families::kimi_k3::core::{FP8_DRAFT_HEAD_GROUP, K6_DRAFT_HEAD_GROUP};
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::placement::{
    plan_hops, residual_homes, AttentionClass, AttentionPlacement, Bytes2,
    Demand, ExpertHome, ExpertRange, HopSpec, LayerAssignment, LayerMode, ModeBytes, MovableId,
    Placement, PoolLimits, ResidentWeights, Tp2Range,
};
use crate::families::kimi_k3::allocation;
use crate::families::kimi_k3::draft::DraftLayout;
use cuteafd_core::memory_layout::{Basis, Category};
use cuteafd_core::spark_reply::SparkReplyFormats;

mod shaped;
pub use shaped::ShapedOwner;

/// One shared decode/prefill endpoint per lane, using the same finite probe
/// candidates as execution. Its GPU intake is separately owned by the lane.
pub fn production_links(gpu: u8, ranks: usize, lanes: u64, prefill: PrefillShape,
    rings: cuteafd_core::SparkRings, replies: SparkReplyFormats)
    -> Result<Vec<cuteafd_loader_placement::placement::PreparedSparkLink>, Refusal> {
    use cuteafd_loader_placement::{placement::PreparedSparkLink, placement::SparkEndpointOwners, placement::SparkIntakeCandidates};
    if ranks == 0 { return Ok(Vec::new()); }
    (0..lanes).map(|lane| PreparedSparkLink::endpoint(&format!("kimi.lane.{lane}"), gpu,
        SparkEndpointOwners { ranks, geometry: cuteafd_core::ExpertGeometry::KIMI_K3,
            endpoint: cuteafd_core::SparkEndpoint {
                capacity: u32::try_from(prefill.rows).map_err(|_| Refusal::Overflow("Kimi transport rows"))?,
                ingress: cuteafd_core::SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None }, rings },
        usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Kimi transport waves"))?,
        true, true, SparkIntakeCandidates::Probed, replies.prefill(false), Lifetime::TARGET)).collect()
}

pub fn native_load_owners(core: &crate::families::kimi_k3::core::CoreInventory,
    gpus: usize, maximum: u64) -> anyhow::Result<Vec<Component>> {
    Ok(core.native_mount_load(gpus)?.allocations("kimi.native_attention.load").into_iter()
        .map(|owner| Component::allocation(owner.clone(), ByteCurve::fixed(owner.bytes, maximum),
            false, maximum)).collect())
}


/// Local-only routed execution still needs startup/lifetime hardware qualification.
pub const LOCAL_ONLY_REFUSAL: Refusal = Refusal::MissingExecutor {
    family: "Kimi K3", executor: "coordinator-only routed experts", issue: 1395,
};

/// Native page quantum of the retained MLA records.
pub const PAGE_ROWS: u64 = 64;

fn invalid(detail: &str) -> Refusal {
    Refusal::InvalidFact(format!("Kimi component contract: {detail}"))
}

/// One rank-fixed owner. `weights` is the retained-weight part of the same
/// exact allocation, never a second charge.
#[derive(Debug, Clone)]
pub struct FixedOwner {
    pub rank: u8,
    pub category: Category,
    pub group: String,
    pub bytes: u64,
    pub weights: u64,
    pub lifetime: Lifetime,
    pub basis: Basis,
}

impl FixedOwner {
    pub fn ready(demand: &Demand) -> Self {
        Self {
            rank: demand.gpu,
            category: demand.category,
            group: demand.group.clone(),
            bytes: demand.bytes,
            weights: demand.resident_weights.0,
            lifetime: Lifetime::RESIDENT,
            basis: demand.basis,
        }
    }
}

/// One GPU's local expert arena at one admitted onboard count. The peak
/// includes the transient staging the loader needs above the resident halves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arena {
    pub count: usize,
    pub peak: Vec<u64>,
    pub resident: Vec<u64>,
    pub weights: Vec<u64>,
}

/// One Spark rank's retained work at one admitted onboard count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkOwner {
    pub load: cuteafd_loader_placement::placement::SparkLoadOwners,
    pub count: usize,
    pub rank: usize,
    pub experts: u64,
    pub overhead: u64,
    pub runtime: u64,
}

/// One drafter owner whose extent grows with the retained pool.
#[derive(Debug, Clone)]
pub struct DraftOwner {
    pub gpu: u8,
    pub category: Category,
    pub group: String,
    pub bytes_at_first: u64,
    pub bytes_per_page: u64,
    pub weights_at_first: u64,
    pub weights_per_page: u64,
}

/// Drafter owners plus the transient staging that overlaps them while they
/// load. The owners themselves are the resident part of the load peak, so the
/// transient is only the difference above them.
#[derive(Debug, Clone)]
pub struct Draft {
    pub homes: Vec<(DraftHomeAlternative, Box<Draft>)>,
    pub fixed: Vec<FixedOwner>,
    pub final_attn_res_layer: Option<usize>,
    pub context_split: bool,
    pub arenas: Vec<(u8, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)>,
    pub owners: Vec<DraftOwner>,
    pub staging_at_first: u64,
    pub staging_per_page: u64,
}

/// The declared local expert prefix domain. `destination` names the
/// coordinator GPUs that hold a layer; TP2 names both and counts it once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertProfile {
    pub layers: Vec<usize>,
    pub destination: Vec<u8>,
    pub counts: Vec<usize>,
    pub rank_sets: Vec<Vec<u8>>,
}

/// Retained routed-expert halves per routed layer for TP2.
pub fn tp2_arenas(counts: &[usize], workspace: [u64; 2], halves: &[[Bytes2; 2]])
    -> Result<Vec<Arena>, Refusal> {
    // Preserve caller order (including sparse or descending counts) and the
    // per-rank checked arithmetic. Extend each rank only to its next requested
    // prefix, retaining the resident sum and staging maximum.
    let mut prefixes = [vec![(workspace[0], 0u64)], vec![(workspace[1], 0u64)]];
    counts.iter().map(|&count| {
        if count > halves.len() {
            return Err(invalid("arena count exceeds the routed inventory"));
        }
        let mut arena = Arena { count, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] };
        for gpu in 0..2 {
            let prefix = &mut prefixes[gpu];
            while prefix.len() <= count {
                let part = halves[prefix.len() - 1][gpu];
                let (resident, staging) = prefix[prefix.len() - 1];
                prefix.push((resident.checked_add(part.resident)
                    .ok_or(Refusal::Overflow("Kimi TP2 expert arena"))?, staging.max(part.staging)));
            }
            let (resident, staging) = prefix[count];
            arena.resident[gpu] = resident;
            arena.peak[gpu] = resident.checked_add(staging)
                .ok_or(Refusal::Overflow("Kimi TP2 expert staging"))?;
            arena.weights[gpu] = resident.checked_sub(workspace[gpu])
                .ok_or(Refusal::Overflow("Kimi TP2 resident weights"))?;
        }
        Ok(arena)
    }).collect()
}

/// Whole-layer arenas: parts load in order into the same workspace.
pub fn whole_arenas(counts: &[usize], workspace: u64, parts: &[Bytes2])
    -> Result<Vec<Arena>, Refusal> {
    let mut prefixes = vec![(workspace, workspace)];
    counts.iter().map(|&count| {
        if count > parts.len() {
            return Err(invalid("arena count exceeds the routed inventory"));
        }
        while prefixes.len() <= count {
            let part = parts[prefixes.len() - 1];
            let (mut resident, mut peak) = prefixes[prefixes.len() - 1];
            peak = peak.max(resident
                .checked_add(part.resident)
                .and_then(|n| n.checked_add(part.staging))
                .ok_or(Refusal::Overflow("Kimi expert arena"))?);
            resident = resident.checked_add(part.resident)
                .ok_or(Refusal::Overflow("Kimi expert arena"))?;
            prefixes.push((resident, peak));
        }
        let (resident, peak) = prefixes[count];
        Ok(Arena { count, peak: vec![peak], resident: vec![resident], weights: vec![resident - workspace] })
    }).collect()
}

/// Derive the drafter's pool-dependent owners from the admitted layout. The
/// native recipe is linear in whole pages; a non-linear recipe is refused
/// instead of sampled.
pub fn draft_facts(layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    page_rows: u64, maximum_pages: u64, gpu: u8) -> anyhow::Result<Draft> {
    draft_layout_facts(&DraftLayout::Mla(layout.clone()),page_rows,maximum_pages,gpu)
}

pub fn draft_layout_facts(layout: &DraftLayout, page_rows: u64, maximum_pages: u64, gpu: u8)
    -> anyhow::Result<Draft> {
    use anyhow::Context;
    if let DraftLayout::BlockTp2 { ranks,lead }=layout {
        anyhow::ensure!(*lead==usize::from(gpu),"block TP2 lead differs from planner");
        let owners=ranks.iter().enumerate().flat_map(|(rank,l)|l.demands(rank as u8)).map(|d|DraftOwner {
            gpu:d.gpu,category:d.category,group:d.group,bytes_at_first:d.bytes,bytes_per_page:0,
            weights_at_first:0,weights_per_page:0 }).collect();
        return Ok(Draft { homes: vec![], fixed: vec![], final_attn_res_layer: None, context_split:false,arenas:ranks.iter().enumerate()
            .map(|(rank,l)|(rank as u8,l.weights.clone())).collect(),owners,staging_at_first:0,staging_per_page:0 });
    }
    let multiple = if layout.context_split() && page_rows == 64 { 2 } else { 1 };
    anyhow::ensure!(maximum_pages >= multiple, "Kimi draft pool cannot hold one physical pair");
    let at = |pages: u64| -> anyhow::Result<(Vec<(u8, String, Category, u64, u64)>, u64)> {
        let tokens = page_rows.checked_mul(pages).context("Kimi draft pool overflow")?;
        let layout = layout.with_pool_tokens(usize::try_from(tokens).context("Kimi draft pool extent")?)?;
        let (demand, peak) = layout.demands(gpu)?;
        Ok((demand.owned.into_iter().map(|d| (d.gpu, d.group, d.category, d.bytes, d.resident_weights.0)).collect(),
            peak.bytes))
    };
    let last_page = maximum_pages / multiple * multiple;
    let (one, peak_one) = at(multiple)?;
    let (last, peak_last) = at(last_page)?;
    let step = |first: u64, end: u64| -> anyhow::Result<u64> {
        if last_page == multiple { return Ok(0); }
        let total = end.checked_sub(first).context("Kimi draft owner shrinks with the pool")?;
        anyhow::ensure!(total % (last_page - multiple) == 0, "Kimi draft owner is not linear in legal pool pages");
        Ok(total / (last_page - multiple))
    };
    if one.len() != last.len() || one.iter().zip(&last).any(|(a, b)| a.0 != b.0 || a.1 != b.1 || a.2 != b.2) {
        return Err(anyhow::anyhow!("Kimi draft owner set depends on the pool extent"));
    }
    // The load peak is the owners plus transient packing; charging the peak on
    // top of the owners would reserve the resident part twice.
    let resident = |owners: &[(u8, String, Category, u64, u64)]| -> anyhow::Result<u64> {
        owners.iter().try_fold(0u64, |sum, owner| sum.checked_add(owner.3)
            .context("Kimi draft owner total overflow"))
    };
    let staging_one = peak_one.checked_sub(resident(&one)?)
        .context("Kimi draft load peak excludes its own owners")?;
    let staging_last = peak_last.checked_sub(resident(&last)?)
        .context("Kimi draft load peak excludes its own owners")?;
    let owners = one.into_iter().zip(last).map(|((gpu, group, category, bytes, weights), (_, _, _, end, end_weights))| {
        let per_page = step(bytes, end)?;
        let weights_per_page = step(weights, end_weights)?;
        Ok(DraftOwner { gpu, category, group,
            bytes_at_first: bytes.checked_sub(per_page * (multiple - 1)).context("Kimi draft owner intercept")?,
            bytes_per_page: per_page,
            weights_at_first: weights.checked_sub(weights_per_page * (multiple - 1)).context("Kimi draft weights intercept")?,
            weights_per_page })
    }).collect::<anyhow::Result<Vec<_>>>()?;
    let staging_per_page = step(staging_one, staging_last)?;
    let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("kimi/draft/{gpu}"), layout.weight_arena_requests())?;
    if let DraftLayout::Mla(layout) = layout {
        anyhow::ensure!(arena.payload_bytes() as u64 == layout.weights().resident_bytes()?,
            "Kimi draft recipe differs from immutable payload");
    }
    let owners = owners.into_iter().filter(|owner| !matches!(owner.group.as_str(), "MLA DFlash owned weights" | "block dSpark owned weights")).collect::<Vec<_>>();
    anyhow::ensure!(owners.iter().all(|owner| owner.weights_at_first == 0 && owner.weights_per_page == 0),
        "Kimi draft immutable owner outside its arena");
    Ok(Draft { homes: vec![], fixed: vec![], final_attn_res_layer: (layout.hidden_stream() == cuteafd_loader_plan::draft_representation::DraftHiddenStream::AttnRes)
            .then(|| layout.target_taps().last().copied()).flatten(), context_split: layout.context_split(), arenas: vec![(gpu, arena)], owners,
        staging_at_first: staging_one.checked_sub(staging_per_page * (multiple - 1)).context("Kimi draft staging intercept")?,
        staging_per_page })
}

/// Native full vocabulary head replica; markers remain host-only, just like the target.
pub fn draft_head_replica(core: &crate::families::kimi_k3::core::CoreInventory,
    hidden: usize, vocab: usize) -> anyhow::Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    let tensors = if let Some(head) = core.get_weight("language_model.lm_head") {
        cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout::new(head,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output, 0, 1)?.arena_tensors("head")?
    } else if let Some(head) = core.fp8_head()? {
        crate::families::kimi_k3::weight_layout::native_tensors("head", &head)?
    } else {
        vec![("head".into(), hidden.checked_mul(vocab).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("Kimi BF16 head replica overflow"))?)]
    };
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("kimi/draft-head/0", tensors)
}

/// Kimi's physical owners and finite domains. Every field is a resolved fact:
/// attention modes, retention, expert inventory and the transient load peaks.
#[derive(Debug, Clone)]
pub struct KimiRecipe {
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
    pub vision: Option<cuteafd_loader_plan::placement::still_encoder::StillEncoder>,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub context: u64,
    pub gpus: usize,
    /// Executor attention placement this recipe was prepared for.
    pub placement: AttentionPlacement,
    /// One resolved mode per layer, in order.
    pub attention: Vec<LayerMode>,
    pub prefill: PrefillShape,
    pub lanes: u64,
    pub spark_links: bool,
    pub hop_spec: HopSpec,
    /// Context exchange bytes per row, each way, under context placement.
    pub peer_row_bytes: u64,
    /// Biggest pool the build can index, in pages.
    pub maximum_pages: u64,
    /// Per-page MLA bytes per rank for fixed placement, or per whole MLA
    /// layer for profiled TP2 placement.
    pub records_per_page: Vec<u64>,
    /// Per-layer contributions to the packed rank backing for fixed placement.
    /// TP2 layer placement derives the resident layers from each profile.
    pub records_by_layer: Vec<[u64; 2]>,
    /// Full-history index bytes per 64 logical tokens for each resident MLA
    /// layer. This is a separate backing, including under Context placement.
    pub index_bytes_per_page: u64,
    /// Attention weight bytes per rank for each layer.
    pub layer_attention: Vec<ModeBytes>,
    pub first_moe: usize,
    /// Attention classes the checkpoint runs, in layer order.
    pub kinds: Vec<AttentionClass>,
    pub experts: Option<ExpertProfile>,
    pub arenas: Vec<Arena>,
    pub spark: Vec<SparkOwner>,
    pub links: Vec<cuteafd_loader_placement::placement::PreparedSparkLink>,
    pub draft: Option<Draft>,
    pub fixed: Vec<FixedOwner>,
    pub shaped: Vec<ShapedOwner>,
    /// Additional physical owners (context, host retention and loaded code).
    pub owners: Vec<Component>,
}

#[derive(Debug, Clone)]
pub struct AdmittedKimi {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    pub onboard: usize,
}

/// Exact checkpoint geometry; only canonical routed-layer producers own counters.
pub fn usage_geometry(cfg: &crate::families::kimi_k3::config::KimiK3Config, enabled: bool)
    -> Option<cuteafd_core::expert_usage::Geometry> {
    enabled.then(|| cuteafd_core::expert_usage::Geometry { layers: cfg.layers, experts: cfg.experts,
        topk: cfg.topk, routed_layers: cfg.dense.iter().enumerate()
            .filter_map(|(layer, dense)| (!dense).then_some(layer)).collect() })
}

pub fn usage_devices(geometry: &cuteafd_core::expert_usage::Geometry, ranks: usize) -> Vec<u8> {
    (0..ranks.min(geometry.routed_layers.len())).map(|rank| rank as u8).collect()
}

impl KimiRecipe {
    /// TokenIo allocates IDs, logits and the optional BF16 workspace separately.
    /// Keep the lane's single logical demand for runtime reconciliation.
    pub fn add_token_io_tails(&mut self, vocab: usize, rows: usize, decode_rows: usize,
        compact_head: bool) -> anyhow::Result<()> {
        for rank in 0..self.gpus {
            let extents = allocation::io_extents_for_ranks_rows(vocab, rank, rows, compact_head,
                self.gpus, decode_rows)?;
            let requests = extents.into_iter().filter(|&n| n != 0).map(|n| n as u64).collect::<Vec<_>>();
            for lane in 0..self.lanes {
                let group = format!("Kimi lane {lane} token IO");
                let fixed = self.fixed.iter().find(|owner| owner.rank as usize == rank && owner.group == group)
                    .ok_or_else(|| invalid("missing Kimi token IO demand"))?;
                anyhow::ensure!(requests.iter().sum::<u64>() == fixed.bytes,
                    "Kimi token IO requests differ from the admitted lane");
                self.owners.extend(request_list_tail(&format!("{group}.{rank}"), Location::coordinator(fixed.rank),
                    fixed.lifetime, requests.clone(), self.maximum_pages)?);
            }
        }
        Ok(())
    }

    /// The scheduler constructs one TokenSelector after graph warmup. Both
    /// placements retain its output and pinned landing before Ready. Kimi
    /// creates a retained sampling wave only on a sampled or masked device
    /// request. Return the pinned landing and lazy wave for the host table.
    pub fn add_selector(&mut self, capacity: usize, vocab: usize, device_sampling: bool) -> Result<(u64, u64), Refusal> {
        let rank = match self.gpus {
            1 => 0,
            2 => 1,
            _ => return Err(invalid("invalid Kimi selector rank count")),
        };
        let selector = serving::SelectorOwners {
            location: Location::coordinator(rank), capacity, vocab, device_sampling,
        };
        let owners = selector.allocations("selector", Lifetime { first: Phase::Ready, last: Phase::Growth })?;
        let mut landing = 0;
        let mut pinned_wave = 0u64;
        for mut owner in owners {
            if owner.id.starts_with("selector.sampler.") {
                owner.lifetime.first = Phase::Growth;
                if owner.location == Location::PINNED {
                    pinned_wave = pinned_wave.checked_add(owner.bytes).ok_or(Refusal::Overflow("Kimi sampler staging"))?;
                }
            } else if owner.id == "selector.landing" {
                landing = owner.bytes;
            }
            let bytes = ByteCurve::fixed(owner.bytes, self.maximum_pages);
            self.owners.push(Component::allocation(owner, bytes, false, self.maximum_pages));
        }
        Ok((landing, pinned_wave))
    }

    /// Physical whole-MLA homes share the same tap/embedding producer (rank 0).
    /// Only startup copies the native head; each cycle transfers actual tap and input rows.
    pub fn draft_homes(&mut self, layout: &DraftLayout,
        core: &crate::families::kimi_k3::core::CoreInventory) -> anyhow::Result<()> {
        let DraftLayout::Mla(_) = layout else { return Ok(()) };
        if self.gpus != 2 || layout.context_split() { return Ok(()) }
        let Some(base) = self.draft.as_ref() else { return Ok(()) };
        anyhow::ensure!(base.homes.is_empty(), "Kimi draft alternatives prepared twice");
        let mut base = base.clone();
        let movable = |group: &str| matches!(group, "DFlash bridge exchange" |
            K6_DRAFT_HEAD_GROUP | FP8_DRAFT_HEAD_GROUP | "Kimi exact draft windows");
        base.fixed = self.fixed.iter().filter(|owner| movable(&owner.group)).cloned().collect();
        self.fixed.retain(|owner| !movable(&owner.group));
        let replica = draft_head_replica(core, layout.target_hidden(), layout.target_vocab())?;
        let rows = layout.capacity().block_rows as u64;
        let traffic = rows.checked_mul(layout.target_hidden() as u64)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(layout.target_taps().len() as u64 + 1))
            .ok_or_else(|| anyhow::anyhow!("Kimi draft cycle transfer extent overflow"))?;
        let mut homes = Vec::new();
        for gpu in [0u8, 1] {
            let mut facts = base.clone();
            for (rank, arena) in &mut facts.arenas {
                *rank = gpu;
                let mut views = arena.views().iter().collect::<Vec<_>>();
                views.sort_by_key(|(_, view)| view.offset());
                *arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("kimi/draft/{gpu}"),
                    views.into_iter().map(|(name, view)| (name.clone(), view.bytes())))?;
            }
            for owner in &mut facts.owners { owner.gpu = gpu; }
            facts.fixed.retain(|owner| gpu != 0 || owner.group != "DFlash bridge exchange");
            for owner in &mut facts.fixed {
                if owner.group != "DFlash bridge exchange" { owner.rank = gpu; }
            }
            if gpu == 0 { facts.arenas.push((gpu, replica.clone())); }
            homes.push((DraftHomeAlternative { gpu, traffic_bytes_per_cycle: if gpu == 0 { 0 } else { traffic } }, Box::new(facts)));
        }
        self.draft.as_mut().unwrap().homes = homes;
        Ok(())
    }

    /// Context placement stores half of every page pair on each rank.
    pub fn page_rows(&self) -> u64 {
        if self.attention.iter().any(|mode| *mode == LayerMode::ContextSplit) {
            PAGE_ROWS * 2
        } else {
            PAGE_ROWS
        }
    }

    pub fn admit(&self, request: Request, budgets: Vec<Budget>) -> Result<AdmittedKimi, Refusal> {
        if self.spark_links && self.experts.as_ref().is_some_and(|profile|
            request.onboard == Pin::Exact(profile.layers.len() as u64)) {
            return Err(LOCAL_ONLY_REFUSAL);
        }
        let mut solved = cuteafd_loader_placement::placement::planner::solve_prepared(request, budgets, self, &self.pool)?;
        self.refine_shaped(&mut solved)?;
        let placement = self.execution(&solved)?;
        if self.spark_links && self.experts.is_some()
            && !placement.layers.iter().any(|layer| layer.experts == ExpertHome::Spark) {
            return Err(LOCAL_ONLY_REFUSAL);
        }
        let onboard = solved.decisions.onboard_layers.iter().map(Vec::len).max().unwrap_or(0);
        Ok(AdmittedKimi { placement, solved, onboard })
    }

    /// Mechanical executor output. Every byte an executor check names comes
    /// from the admitted owners; nothing is re-sampled here.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = &solved.decisions.attention;
        if !self.attention_profiles().contains(modes)
            || solved.decisions.prefill != self.prefill
            || solved.decisions.lanes != self.lanes
            || solved.decisions.onboard_layers.len() != self.gpus
        {
            return Err(invalid("resolved execution differs from the prepared facts"));
        }
        let count = solved.decisions.onboard_layers.first().map(Vec::len).unwrap_or(0);
        if solved.decisions.onboard_layers.iter().any(|layers| layers.len() != count) {
            return Err(invalid("resolved onboarding is not one count on every rank"));
        }
        let mut local_by_rank = vec![Vec::new(); self.gpus];
        let mut assignments = Vec::with_capacity(modes.len());
        for (layer, &mode) in modes.iter().enumerate() {
            let experts = match solved.decisions.expert_homes.get(&layer) {
                None if self.experts.is_none() || layer < self.first_moe => ExpertHome::Dense,
                None => return Err(invalid("resolved routed layer has no expert home")),
                Some(_) if self.experts.is_none() || layer < self.first_moe =>
                    return Err(invalid("resolved expert home names a dense layer")),
                Some(ExpertDestination::Coordinator { gpus }) => {
                    if self.experts.as_ref().is_none_or(|profile| *gpus != profile.destination) {
                        return Err(invalid("resolved local home differs from prepared destination"));
                    }
                    for &gpu in gpus {
                        local_by_rank[usize::from(gpu)].push(layer);
                    }
                    match gpus.as_slice() {
                        [0, 1] if self.gpus == 2 => ExpertHome::RtxTp2,
                        [gpu] if usize::from(*gpu) < self.gpus => ExpertHome::RtxWhole { gpu: *gpu },
                        _ => return Err(invalid("executor cannot bind the resolved local expert home")),
                    }
                }
                Some(ExpertDestination::Sparks { ranks }) => {
                    if ranks.is_empty() || ranks.len() > 8
                        || ranks.iter().enumerate().any(|(rank, &value)| usize::from(value) != rank)
                    {
                        return Err(invalid("executor requires a Spark rank prefix starting at logical rank 0"));
                    }
                    if self.experts.as_ref().is_none_or(|profile| !profile.rank_sets.contains(ranks)) {
                        return Err(invalid("resolved Spark layers are not a prepared rank set"));
                    }
                    ExpertHome::Spark
                }
            };
            assignments.push(LayerAssignment { mode, experts });
        }
        if solved.decisions.expert_homes.keys().any(|&layer| layer >= modes.len())
            || local_by_rank != solved.decisions.onboard_layers
            || self.experts.as_ref().is_some_and(|profile| !profile.counts.contains(&count))
            || self.arenas.iter().all(|arena| arena.count != count)
        {
            return Err(invalid("resolved onboarding is not the declared ordered prefix"));
        }
        let arena = self.arenas.iter().find(|arena| arena.count == count).expect("checked above");
        if arena.peak.len() != self.gpus || arena.resident.len() != self.gpus || arena.weights.len() != self.gpus {
            return Err(invalid("arena rank geometry differs from the coordinator count"));
        }
        let whole = assignments.iter().any(|a| matches!(a.experts, ExpertHome::RtxWhole { .. }));
        let tp2 = (self.gpus == 2 && count > 0 && !whole).then(|| Tp2Range {
            first: self.first_moe,
            layers: count,
            peak_bytes: [arena.peak[0], arena.peak[1]],
        });
        let expert_ranges = (0..self.gpus).map(|rank| {
            if tp2.is_some() || count == 0 || self.gpus != 1 {
                ExpertRange { first: 0, layers: 0, peak_bytes: 0 }
            } else {
                ExpertRange { first: self.first_moe, layers: count, peak_bytes: arena.peak[rank] }
            }
        }).collect();
        let residual = residual_homes(modes, &self.hop_spec).map_err(|error| invalid(&error.to_string()))?;
        let hops = plan_hops(modes, &self.hop_spec).map_err(|error| invalid(&error.to_string()))?;
        let peer_row_bytes = if modes.iter().any(|mode| *mode == LayerMode::ContextSplit) {
            self.peer_row_bytes
        } else {
            0
        };
        let attention_by_kind = self.kind_order().into_iter()
            .map(|kind| (kind, self.placement)).collect();
        Ok(Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: self.placement,
            attention_by_kind,
            peer_row_bytes,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: assignments,
            movables: solved.decisions.draft_home.map(|gpu| (MovableId::Drafter, gpu)).into_iter().collect(),
            expert_ranges,
            residual,
            hops,
            tp2,
            draft_experts: None,
            items: (0..self.gpus)
                .map(|rank| solved.items(Location::coordinator(rank as u8)))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Equal count and its nearest two boundaries on either side. The shared
    /// solver prices these correlated choices against every other owner.
    pub fn attention_profiles(&self) -> Vec<Vec<LayerMode>> {
        if self.gpus != 2 || self.placement != AttentionPlacement::Layers {
            return vec![self.attention.clone()];
        }
        let count = self.attention.iter().filter(|mode| matches!(mode, LayerMode::Whole { .. })).count();
        let middle = count.div_ceil(2);
        (middle.saturating_sub(2)..=(middle + 2).min(count)).map(|boundary| {
            let mut index = 0;
            self.attention.iter().map(|&mode| {
                if matches!(mode, LayerMode::Whole { .. }) {
                    let mode = LayerMode::Whole { gpu: u8::from(index >= boundary),
                        ffn: cuteafd_loader_placement::placement::FfnMode::Split };
                    index += 1;
                    mode
                } else { mode }
            }).collect()
        }).collect()
    }

    /// Only preparatory geometry callers use this representative assignment;
    /// execution always consumes the selected profile from the solved decisions.
    pub fn resolved_attention(&self) -> Vec<LayerMode> {
        let profiles = self.attention_profiles();
        let middle = self.attention.iter().filter(|mode| matches!(mode, LayerMode::Whole { .. })).count().div_ceil(2);
        profiles[if self.gpus == 2 && self.placement == AttentionPlacement::Layers { middle.min(2) } else { 0 }].clone()
    }

    /// Reconstruct each selected physical arena, including exact inter-view padding.
    /// Replace the old tensor payloads and forecasts with one backing and one tail.
    pub fn arena_padding(&mut self,
        cfg: &crate::families::kimi_k3::config::KimiK3Config,
        core: &crate::families::kimi_k3::core::CoreInventory) -> anyhow::Result<()> {
        use crate::{families::kimi_k3::weight_layout::coordinator_arena, families::kimi_k3::weight_layout::GlobalLayout, families::kimi_k3::weight_layout::LayerLayout};
        anyhow::ensure!(!self.owners.iter().any(|component| matches!(&component.kind,
            ComponentKind::Allocation { template, .. } if template.id.starts_with("kimi/coordinator/"))),
            "Kimi weight arenas supplied twice");
        anyhow::ensure!(self.fixed.iter().filter(|owner| owner.category == Category::Weights)
            .all(|owner| owner.group == "Kimi global weights" || owner.group.starts_with("Kimi layer ")),
            "Kimi fixed weights contain an unknown immutable owner");
        let final_tap = self.draft.as_ref().and_then(|draft| draft.final_attn_res_layer)
            == cfg.layers.checked_sub(1);
        let globals = GlobalLayout::ranks_with_core(cfg, core, self.gpus)?.into_iter()
            .map(|layout| layout.with_final_attn_res(cfg, final_tap)).collect::<anyhow::Result<Vec<_>>>()?;
        let profiled = self.gpus == 2 && self.placement == AttentionPlacement::Layers;
        for (option, modes) in self.attention_profiles().iter().enumerate() {
            let layers = modes.iter().enumerate().map(|(layer, &mode)|
                LayerLayout::ranks_with_core(cfg, layer, mode, core, self.gpus)).collect::<anyhow::Result<Vec<_>>>()?;
            for (rank, global) in globals.iter().enumerate() {
                let rank_layers = layers.iter().map(|pair| &pair[rank]).collect::<Vec<_>>();
                let layout = coordinator_arena(rank, global, &rank_layers)?;
                let fixed = self.fixed.iter().filter(|owner| owner.rank as usize == rank && owner.category == Category::Weights)
                    .try_fold(0u64, |sum, owner| sum.checked_add(owner.bytes).ok_or_else(|| anyhow::anyhow!("Kimi fixed weight overflow")))?;
                let attention = modes.iter().zip(&self.layer_attention).try_fold(0u64, |sum, (mode, weights)| {
                    let bytes = match mode {
                        LayerMode::HeadSplit | LayerMode::ContextSplit => weights.split[rank],
                        LayerMode::Whole { gpu, .. } if usize::from(*gpu) == rank => weights.whole,
                        LayerMode::Whole { .. } => 0,
                    };
                    sum.checked_add(bytes).ok_or_else(|| anyhow::anyhow!("Kimi attention weight overflow"))
                })?;
                anyhow::ensure!(fixed.checked_add(attention) == Some(layout.payload_bytes() as u64),
                    "Kimi arena differs from selected native payload");
                let mut components = weight_arena_components(&layout, Location::coordinator(rank as u8),
                    Lifetime::RESIDENT, self.maximum_pages, cuteafd_core::memory_layout::MemoryKind::Weights)?;
                if global.core_head.is_some() || rank_layers.iter().any(|layer| !layer.core.is_empty()) {
                    components.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(rank as u8, self.maximum_pages));
                }
                if profiled {
                    for component in &mut components { component.activation = Activation::choice(0, option); }
                }
                self.owners.extend(components);
            }
        }
        self.fixed.retain(|owner| owner.category != Category::Weights);
        Ok(())
    }

    /// Vocabulary plans retain private scratch but borrow one serving-thread pool
    /// on the head device. A native target callback needs no generic draft head.
    pub fn blas_owners(&mut self, head: serving::BlasHead) -> Result<(), Refusal> {
        use cuteafd_loader_placement::placement::planner::serving::{blas_components, BlasOwners};
        if !(1..=2).contains(&self.gpus) || self.lanes == 0 {
            return Err(invalid("invalid BLAS physical rank or lane geometry"));
        }
        if self.owners.iter().any(|component| matches!(&component.kind,
            ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner)
                if owner.source.starts_with("BLAS device initialization") || owner.source.contains("kimi/blas/"))) {
            return Err(invalid("BLAS owners already prepared"));
        }
        let location = Location::coordinator((self.gpus - 1) as u8);
        let mut handles = Vec::new();
        if head.bf16() {
            handles.push(BlasOwners { name: "Kimi target projections".into(), process: "coordinator".into(),
                thread: "kimi/blas/serve".into(), location, gemm: head.gemm(), lt: head.lt(),
                lifetime: Lifetime::TARGET, activation: Activation::always() });
            if self.draft.is_some() {
                let draft = self.draft.as_ref().unwrap();
                let variable = (if self.gpus == 2 && self.placement == AttentionPlacement::Layers { 1 } else { self.attention.len() })
                    + 2 + self.experts.as_ref().map_or(0, |profile| 1 + usize::from(!profile.rank_sets.is_empty()));
                let homes = if draft.homes.is_empty() { vec![(self.gpus - 1) as u8] }
                    else { draft.homes.iter().map(|(home, _)| home.gpu).collect() };
                for (option, gpu) in homes.into_iter().enumerate() {
                    handles.push(BlasOwners { name: format!("Kimi MLA DFlash projection.{gpu}"), process: "coordinator".into(),
                        thread: "kimi/blas/serve".into(), location: Location::coordinator(gpu), gemm: true, lt: false,
                        lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth }, activation: Activation::choice(variable, option) });
                }
            }
        }
        self.owners.extend(blas_components("sm_120", &handles, self.maximum_pages, PhaseOrder::DRAFT_THEN_TARGET)?);
        Ok(())
    }

    fn kind_order(&self) -> Vec<AttentionClass> {
        self.kinds.clone()
    }
}

impl Recipe for KimiRecipe {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if !(1..=2).contains(&self.gpus)
            || self.context == 0
            || request.context.maximum != self.context
            || self.attention.is_empty()
            || self.layer_attention.len() != self.attention.len()
            || self.records_per_page.len() != self.gpus
            || self.kinds.is_empty()
            || self.prefill.rows == 0
            || self.prefill.waves == 0
            || self.lanes == 0
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
        {
            return Err(invalid("invalid extent or empty domain"));
        }
        self.page_rows()
            .checked_mul(self.maximum_pages)
            .ok_or(Refusal::Overflow("Kimi pool extent"))?;
        if self.attention.iter().any(|mode| match mode {
            LayerMode::HeadSplit | LayerMode::ContextSplit => self.gpus != 2,
            LayerMode::Whole { gpu, .. } => usize::from(*gpu) >= self.gpus,
        }) || self.fixed.iter().any(|owner| usize::from(owner.rank) >= self.gpus)
            || self.draft.as_ref().is_some_and(|draft|
                (draft.context_split && self.gpus != 2)
                    || draft.owners.iter().any(|owner| usize::from(owner.gpu) >= self.gpus))
        {
            return Err(invalid("attention ownership or fixed owner rank"));
        }
        let mut contract = Contract {
            resident_weight_limit: request.resident_weight_limit,
            phase_order: PhaseOrder::DRAFT_THEN_TARGET,
            spark_reply_formats: self.spark_links.then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(
                    cuteafd_core::ExpertGeometry::KIMI_K3.partial_replies())),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            page_rows: self.page_rows(),
            pool_page_multiple: if self.draft.as_ref().is_some_and(|draft| draft.context_split)
                && self.page_rows() == PAGE_ROWS { 2 } else { 1 },
            maximum_pages: self.maximum_pages,
            gpus: self.gpus,
            variables: if self.gpus == 2 && self.placement == AttentionPlacement::Layers {
                vec![Variable::AttentionProfiles { layers: (0..self.attention.len()).collect(),
                    values: self.attention_profiles() }]
            } else {
                self.attention.iter().enumerate().map(|(layer, &mode)|
                    Variable::Attention { layer, values: vec![mode] }).collect()
            },
            requires: vec![],
            components: vec![],
        };
        let profiles = self.attention_profiles();
        let profiled = self.gpus == 2 && self.placement == AttentionPlacement::Layers;
        contract.components.extend(self.owners.clone());
        if let Some(geometry) = &self.expert_usage {
            contract.components.extend(cuteafd_loader_placement::placement::expert_usage::components(
                geometry, &usage_devices(geometry, self.gpus), self.maximum_pages)?);
        }
        // A lane has one fixed payload, but SparkIntake::with_waves allocates
        // a separate plane per rank. Bind the physical requests to that payload
        // before fixed_request_tails can round the aggregate a second time.
        for (lane, link) in self.links.iter().enumerate() {
            let group = allocation::spark_intake_group(lane);
            let fixed = self.fixed.iter().find(|owner| owner.group == group)
                .ok_or_else(|| invalid(&format!("missing Spark intake owner for lane {lane}")))?;
            let intake = link.geometry().intake;
            let location = Location::coordinator(fixed.rank);
            let requests = intake.allocations(&group, fixed.lifetime)?.into_iter()
                .filter(|plane| plane.location == location).map(|plane| plane.bytes).collect::<Vec<_>>();
            let bytes = requests.iter().try_fold(0u64, |sum, n| sum.checked_add(*n));
            if requests.len() != intake.ranks || bytes != Some(fixed.bytes) {
                return Err(invalid("Spark intake planes differ from the fixed lane owner"));
            }
            let id = format!("{group}.{}", fixed.rank);
            contract.components.extend(request_list_tail(&id, location, fixed.lifetime, requests, self.maximum_pages)?);
            // The payload itself stays with the lane. Only host/pinned storage
            // comes from the transport envelope.
            contract.components.extend(link.components(self.maximum_pages)?.into_iter().filter(|component|
                matches!(&component.kind, ComponentKind::Allowance(owner)
                    if matches!(owner.location, Location::HOST | Location::PINNED))));
        }
        contract.variables.push(Variable::Prefill(vec![self.prefill]));
        contract.variables.push(Variable::Lanes(vec![self.lanes]));
        let onboard = self.experts.as_ref().map(|profile| -> Result<(usize, &ExpertProfile), Refusal> {
            if profile.layers.is_empty()
                || profile.layers != (self.first_moe..self.attention.len()).collect::<Vec<_>>()
                || profile.destination.is_empty()
                || profile.destination.iter().any(|&gpu| usize::from(gpu) >= self.gpus)
                || profile.destination.windows(2).any(|pair| pair[0] >= pair[1])
                || profile.counts.is_empty()
                || profile.counts.iter().any(|&count| count > profile.layers.len())
                || profile.counts.windows(2).any(|pair| pair[0] >= pair[1])
                || profile.rank_sets.iter().enumerate().any(|(index, ranks)| {
                    ranks.is_empty() || ranks.len() > 8
                        || ranks.iter().enumerate().any(|(rank, &value)| usize::from(value) != rank)
                        || profile.rank_sets[..index].contains(ranks)
                })
            {
                return Err(invalid("invalid expert profile"));
            }
            let variable = contract.variables.len();
            contract.variables.push(Variable::Onboard {
                layers: profile.layers.clone(),
                destination: profile.destination.clone(),
                counts: profile.counts.clone(),
            });
            Ok((variable, profile))
        }).transpose()?;
        if let Some((variable, profile)) = onboard {
            // Arenas and rank sets are prepared from exported executors. Exclude
            // unavailable shapes before optimizing, not after choosing a winner.
            for (option, &count) in profile.counts.iter().enumerate() {
                let local = count == 0 || self.arenas.iter().any(|arena| arena.count == count);
                let remote = count == profile.layers.len() || !profile.rank_sets.is_empty();
                let executor = !self.spark_links || count < profile.layers.len();
                if !local || !remote || !executor {
                    contract.requires.push(Requires { when: Choice { variable, option }, any_of: vec![] });
                }
            }
            if !profile.rank_sets.is_empty() {
                contract.variables.push(Variable::ExpertHome {
                    layers: profile.layers.clone(),
                    rank_sets: profile.rank_sets.clone(),
                });
            }
        }
        let option = |count: usize| -> Result<Choice, Refusal> {
            let (variable, profile) = onboard.ok_or_else(|| invalid("arena without an expert profile"))?;
            let option = profile.counts.iter().position(|&value| value == count)
                .ok_or_else(|| invalid("arena count is not in the declared profile"))?;
            Ok(Choice { variable, option })
        };
        if !profiled && self.records_by_layer.len() != self.attention.len() {
            return Err(invalid("per-layer record inventory differs from the attention layers"));
        }
        for (option, modes) in profiles.iter().enumerate() {
            for (rank, &record_unit) in self.records_per_page.iter().enumerate() {
                let (layers, records) = if profiled {
                    let count = modes.iter().filter(|mode|
                        matches!(mode, LayerMode::Whole { gpu, .. } if usize::from(*gpu) == rank)).count() as u64;
                    (count, record_unit.checked_mul(count).ok_or(Refusal::Overflow("Kimi MLA record pages"))?)
                } else {
                    let total = self.records_by_layer.iter().try_fold(0u64, |sum, layer|
                        sum.checked_add(layer[rank]).ok_or(Refusal::Overflow("Kimi MLA record pages")))?;
                    if total != record_unit {
                        return Err(invalid("per-layer record inventory differs from the per-page total"));
                    }
                    (self.records_by_layer.iter().filter(|layer| layer[rank] != 0).count() as u64, total)
                };
                let index = self.index_bytes_per_page.checked_mul(layers).ok_or(Refusal::Overflow("Kimi index pages"))?;
                for (id, group, bytes) in [("records", "records", records), ("index.records", "index records", index)] {
                    if bytes == 0 { continue; }
                    // Each rank allocates one packed backing per record kind.
                    // A context page pair contributes one local page per layer.
                    let owner = Allocation::buffer(format!("{id}.{option}.{rank}"), Location::coordinator(rank as u8),
                        bytes, Lifetime::RESIDENT, Category::Kv, group);
                    let mut component = Component::allocation(owner, ByteCurve::linear_rounded(
                        bytes, bytes, self.maximum_pages, cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES),
                        false, self.maximum_pages);
                    if profiled { component.activation = Activation::choice(0, option); }
                    contract.components.push(component);
                }
            }
        }
        for fixed in &self.fixed {
            if fixed.group == allocation::CONTEXT_MEASURED {
                if fixed.weights != 0 || fixed.category != Category::Runtime || fixed.basis != Basis::Exact
                    || fixed.lifetime != Lifetime::RESIDENT {
                    return Err(invalid("measured context must be an Exact opaque resident owner"));
                }
                if fixed.bytes == 0 { continue; }
                contract.components.push(Component { activation: Activation::always(),
                    bytes: ByteCurve::fixed(fixed.bytes, self.maximum_pages),
                    kind: ComponentKind::Allowance(Allowance { location: Location::coordinator(fixed.rank),
                        bytes: fixed.bytes, lifetime: fixed.lifetime, assumed: false,
                        source: cuteafd_loader_placement::placement::sampled_baseline::source(&fixed.group) }) });
                continue;
            }
            if fixed.group == allocation::CODE_OWNER {
                if fixed.weights != 0 || fixed.category != Category::Runtime || fixed.basis != Basis::Estimated
                    || fixed.lifetime != Lifetime::RESIDENT {
                    return Err(invalid("selected-program code must be an Estimated opaque resident owner"));
                }
                if fixed.bytes == 0 { continue; }
                contract.components.push(Component { activation: Activation::always(),
                    bytes: ByteCurve::fixed(fixed.bytes, self.maximum_pages),
                    kind: ComponentKind::PhysicalAllowance(Allowance { location: Location::coordinator(fixed.rank),
                        bytes: fixed.bytes, lifetime: fixed.lifetime, assumed: true,
                        source: fixed.group.clone() }) });
                continue;
            }
            if fixed.bytes == 0 { continue; }
            let owner = Allocation::buffer(format!("{}.{}", fixed.group, fixed.rank),
                Location::coordinator(fixed.rank),
                fixed.bytes, fixed.lifetime, fixed.category, fixed.group.clone());
            if fixed.weights > 0 {
                if fixed.weights > fixed.bytes {
                    return Err(invalid("retained weights exceed their allocation"));
                }
                contract.components.push(Component::resident_weight(
                    ResidentWeight::from_allocation(&owner, ResidentWeights(fixed.weights)),
                    ByteCurve::fixed(fixed.weights, self.maximum_pages)));
            }
            contract.components.push(if matches!(fixed.group.as_str(), allocation::CONTEXT_ESTIMATE | allocation::GRAPH_RESERVE) {
                Component::fixed_occupancy(owner, self.maximum_pages)
            } else {
                Component::allocation(owner, ByteCurve::fixed(fixed.bytes, self.maximum_pages), false, self.maximum_pages)
            });
        }
        if self.gpus == 2 && self.hop_spec.row_bytes > 0 && self.hop_spec.rows > 0
            && self.hop_spec.lanes > 0 && self.hop_spec.storage == cuteafd_loader_placement::placement::HopStorage::ReceiveSlots {
            for (option, modes) in profiles.iter().enumerate() {
                let hops = plan_hops(modes, &self.hop_spec).map_err(|error| invalid(&error.to_string()))?;
                let layout = cuteafd_loader_placement::placement::HopLinkLayout::new(&hops, &self.hop_spec)
                    .ok_or(Refusal::Overflow("Kimi hop layout"))?;
                let prefix = format!("kimi.hops.{option}");
                let mut components = layout.control_components(&prefix, Lifetime::RESIDENT, self.maximum_pages);
                components.extend(layout.receive_components(&prefix, Lifetime::RESIDENT, self.maximum_pages));
                if profiled {
                    for component in &mut components { component.activation = Activation::choice(0, option); }
                }
                contract.components.extend(components);
            }
        }
        for arena in &self.arenas {
            if self.experts.is_none() && arena.count == 0 { continue; }
            let choice = option(arena.count)?;
            if arena.peak.len() != self.gpus || arena.resident.len() != self.gpus || arena.weights.len() != self.gpus {
                return Err(invalid("arena rank geometry differs from the coordinator count"));
            }
            let group = match arena.count {
                0 => continue,
                count if self.gpus == 2 => format!("TP2 expert layer halves {first}..{end}",
                    first = self.first_moe, end = self.first_moe + count),
                count => format!("resident routed layers {:?}",
                    &self.experts.as_ref().map(|profile| profile.layers[..count].to_vec()).unwrap_or_default()),
            };
            for rank in 0..self.gpus {
                let peak = arena.peak[rank];
                if peak == 0 { continue; }
                let weight_arena = arena.resident[rank];
                let owner = Allocation::buffer(format!("experts.{}.{rank}", arena.count),
                    Location::coordinator(rank as u8), weight_arena, Lifetime::RESIDENT,
                    Category::Experts, group.clone());
                if arena.weights[rank] > 0 {
                    if arena.weights[rank] > peak {
                        return Err(invalid("resident experts exceed their arena peak"));
                    }
                    let mut weights = Component::resident_weight(
                        ResidentWeight::from_allocation(&owner, ResidentWeights(arena.weights[rank])),
                        ByteCurve::fixed(arena.weights[rank], self.maximum_pages));
                    weights.activation = Activation::choice(choice.variable, choice.option);
                    contract.components.push(weights);
                }
                let mut component = Component::allocation(owner,
                    ByteCurve::fixed(weight_arena, self.maximum_pages), false, self.maximum_pages);
                component.activation = Activation::choice(choice.variable, choice.option);
                contract.components.push(component);
                let staging = peak.checked_sub(arena.resident[rank]).ok_or_else(|| invalid("expert peak below resident"))?;
                if staging > 0 {
                    let owner = Allocation::buffer(format!("experts.staging.{}.{rank}", arena.count),
                        Location::coordinator(rank as u8), staging,
                        Lifetime { first: Phase::Load, last: Phase::Load }, Category::Experts, "expert load staging");
                    let mut component = Component::allocation(owner, ByteCurve::fixed(staging, self.maximum_pages), false, self.maximum_pages);
                    component.activation = Activation::choice(choice.variable, choice.option);
                    contract.components.push(component);
                }
            }
        }
        for spark in &self.spark {
            let activation = if self.experts.is_none() && spark.count == 0 { Activation::always() }
                else { let choice = option(spark.count)?; Activation::choice(choice.variable, choice.option) };
            for (owner_kind, group, bytes, category, lifetime) in [
                ("experts", "routed experts (balanced H128, replicated 3584 rotations)", spark.experts, Category::Experts, Lifetime::RESIDENT),
                ("overhead", "Spark rank I/O and execution owners", spark.overhead, Category::Workspace, Lifetime::RESIDENT),
                ("startup", cuteafd_core::memory_layout::spark_runtime_reserve_group(), spark.runtime, Category::Runtime, Lifetime::RESIDENT),
                ("upload", spark.load.source, spark.load.load_peak, Category::Staging, Lifetime { first: Phase::Load, last: Phase::Load }),
            ] {
                if bytes == 0 { continue; }
                let owner = Allocation::buffer(format!("spark.{}.{owner_kind}.{}", spark.rank, spark.count),
                    Location { device: Device::Spark(spark.rank as u8), domain: Domain::Managed },
                    bytes, lifetime, category, group);
                let mut component = Component::allocation(owner,
                    ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages);
                component.activation = activation.clone();
                contract.components.push(component);
            }
            if spark.experts != 0 {
                contract.components.push(Component {
                    activation,
                    bytes: ByteCurve::fixed(spark.experts, self.maximum_pages),
                    kind: ComponentKind::DriverPageTables {
                        model: DriverPageTableModel::Sm121Arena,
                        location: Location { device: Device::Spark(spark.rank as u8), domain: Domain::Managed },
                        lifetime: Lifetime::RESIDENT,
                        backing: format!("spark.{}.experts.{}", spark.rank, spark.count),
                    },
                });
            }
        }
        if let Some(base) = &self.draft {
            let variable = contract.variables.len();
            let pinned = [(DraftHomeAlternative { gpu: (self.gpus - 1) as u8, traffic_bytes_per_cycle: 0 }, Box::new(base.clone()))];
            let homes = if base.homes.is_empty() { &pinned[..] } else { &base.homes[..] };
            contract.variables.push(Variable::DraftHomeTraffic(homes.iter().map(|(home, _)| *home).collect()));
            for (option, (home, draft)) in homes.iter().enumerate() {
            let rank = home.gpu;
            let start = contract.components.len();
            for fixed in &draft.fixed {
                let owner = Allocation::buffer(format!("{}.{}", fixed.group, fixed.rank),
                    Location::coordinator(fixed.rank), fixed.bytes, fixed.lifetime, fixed.category, fixed.group.clone());
                contract.components.push(Component::allocation(owner, ByteCurve::fixed(fixed.bytes, self.maximum_pages), false, self.maximum_pages));
            }
            // Kimi constructs the drafter before target loading, so its backing
            // already exists throughout Load (unlike post-target GQA drafters).
            let lifetime = Lifetime::RESIDENT;
            for (gpu, arena) in &draft.arenas {
                contract.components.extend(weight_arena_components(arena, Location::coordinator(*gpu), lifetime, self.maximum_pages, cuteafd_core::memory_layout::MemoryKind::DrafterWeights)?);
            }
            for (index, owner) in draft.owners.iter().enumerate() {
                let allocation = Allocation::buffer(format!("draft.{index}"),
                    Location::coordinator(owner.gpu), owner.bytes_at_first, lifetime,
                    owner.category, owner.group.clone());
                if owner.weights_at_first > 0 || owner.weights_per_page > 0 {
                    contract.components.push(Component::resident_weight(
                        ResidentWeight::from_allocation(&allocation, ResidentWeights(owner.weights_at_first)),
                        ByteCurve::linear(owner.weights_at_first, owner.weights_per_page, self.maximum_pages)));
                }
                // Draft buffers can grow out of the shared small-request pool.
                // Search their physical curves, then restore exact payloads in refine_shaped.
                let granularity = if owner.bytes_per_page != 0 {
                    SM120_ALLOCATION_GRANULARITY_BYTES
                } else { 1 };
                let curve = ByteCurve::linear_rounded(owner.bytes_at_first, owner.bytes_per_page,
                    self.maximum_pages, granularity);
                contract.components.push(Component::allocation(allocation, curve, false, self.maximum_pages));
            }
            // Both mount and push FP8 packing reuse one bounded device staging
            // owner outside the packed weight arena during DraftLoad only.
            if draft.staging_at_first > 0 || draft.staging_per_page > 0 {
                let staging = Allocation::buffer("draft.load_staging", Location::coordinator(rank),
                    draft.staging_at_first, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad },
                    Category::Staging, "MLA DFlash bounded device staging");
                contract.components.push(Component::allocation(staging,
                    ByteCurve::linear(draft.staging_at_first, draft.staging_per_page, self.maximum_pages),
                    false, self.maximum_pages));
            }
            for component in &mut contract.components[start..] { component.activation = Activation::choice(variable, option); }
            }
        }
        // Every fixed device owner is one cudaMalloc of its own bytes; charge
        // the driver's 2 MiB rounding as its own named tail. Page-scaled owners
        // carry granularity on their own curve, packed arenas already own a
        // tail, and the measured context plus captured-graph reserves are
        // physical baselines, not single driver requests.
        if let Some(vision) = &self.vision {
            vision.extend(&mut contract.variables, &mut contract.components, self.maximum_pages)?;
            vision.require_spark_worker(&contract.variables, &mut contract.requires);
        }
        cuteafd_loader_placement::placement::planner::fixed_request_tails(&mut contract.components, self.maximum_pages,
            &[allocation::GRAPH_RESERVE, allocation::CODE_OWNER,
                allocation::CONTEXT_ESTIMATE, allocation::CONTEXT_MEASURED])?;
        contract.components.extend(self.shaped_components(request)?);
        // Resolve the small-request pool at the selected page count. This includes
        // per-request lane and context curves without enumerating placement combinations.
        contract.add_small_request_pool();
        Ok(contract)
    }
}

/// Physical capacities and operator ceilings are independent inputs. `occupied`
/// is what the process already holds at `Load` (the CUDA context), not a second
/// subtraction of owners the recipe charges.
pub fn budgets(cards: &[(u64, u64)], headroom: u64, occupied: &[u64],
    sparks: &[u64]) -> Result<Vec<Budget>, Refusal> {
    if !(1..=2).contains(&cards.len()) || occupied.len() != cards.len() {
        return Err(invalid("invalid physical capacities"));
    }
    let forecast = |bytes: u64| Baseline::Forecast {
        occupied: bytes,
        source: "measured CUDA context; every Kimi owner charged in the recipe".into(),
        assumed: true,
    };
    let mut budgets = cards.iter().enumerate().map(|(rank, &(physical, logical))| Budget {
        id: format!("rtx{rank}"),
        locations: vec![Location::coordinator(rank as u8)],
        physical_bytes: physical,
        logical_bytes: logical,
        baseline: forecast(occupied[rank]),
        headroom,
    }).collect::<Vec<_>>();
    budgets.extend(sparks.iter().enumerate().map(|(rank, &bytes)| Budget {
        id: format!("spark{rank}"),
        locations: vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        baseline: forecast(0),
        headroom: 0,
    }));
    Ok(budgets)
}

pub use cuteafd_loader_placement::placement::shared_helpers::host_budget;

/// Estimated retained upload storage: #1329 K6 max smoke observed 39,656,288 B
/// in staging/sync-h2d after loading. This is independent of the link receipts.
pub const HOST_UPLOAD_BYTES: u64 = 64 << 20;

pub fn host_upload_owner(maximum: u64) -> Component {
    Component { activation: Activation::always(), bytes: ByteCurve::fixed(HOST_UPLOAD_BYTES, maximum),
        kind: ComponentKind::Allowance(Allowance { location: Location::PINNED,
            bytes: HOST_UPLOAD_BYTES, lifetime: Lifetime::RESIDENT,
            source: "Kimi reusable H2D staging (estimated): #1329 K6 max smoke 2026-11-06 measured 39,656,288 B".into(),
            assumed: true }) }
}

/// Retained CUDA stream slabs are driver storage that survives every destroyed
/// stream, so one owner per coordinator GPU charges the startup live peak. This
/// is not a cudaMalloc request and receives no allocation-tail charge (#1511).
pub fn stream_slab_owners(ranks: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
    stream_slab_owners_with_block(ranks,maximum,false)
}
pub fn stream_slab_owners_with_block(ranks:usize,maximum:u64,block_tp2:bool)->Result<Vec<Component>,Refusal> {
    let base = crate::plan::families::kimi::startup_peak_live_streams();
    (0..ranks).map(|rank| {
    // Dedicated exchange: abort publisher per GPU, peer compute, local mark copy per GPU.
    let peak=base+if block_tp2 { if rank+1==ranks { 2 } else { 3 } } else { 0 };
    let bytes=cuda_stream_slab_bytes(peak)?;
    Ok(Component {
        activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::PhysicalAllowance(Allowance { location: Location::coordinator(rank as u8),
            bytes, lifetime: Lifetime::RESIDENT, assumed: false,
            source: format!("kimi/driver-stream-slabs/gpu{rank} ({peak} peak live streams, SM120 driver/runtime 13020 LAZY, #1511 2026-11-08)") }),
    }) }).collect()
}

pub fn host_scoring_bytes(decode_rows: usize, prefill_rows: usize, vocab: usize) -> Result<u64, Refusal> {
    cuteafd_core::memory_layout::host_logits_bytes(decode_rows as u64, prefill_rows as u64, vocab as u64)
        .ok_or(Refusal::Overflow("Kimi host scoring logits"))
}

pub fn host_scoring_owner(bytes: u64, maximum: u64) -> Component {
    Component::allocation(
        Allocation::buffer("kimi.host.scoring", Location::HOST, bytes,
            Lifetime { first: Phase::Ready, last: Phase::Growth }, Category::Staging, "Kimi host scoring logits"),
        ByteCurve::fixed(bytes, maximum), true, maximum,
    )
}

/// The retained prefix quota is one portable mapped pin, allocated when the
/// shared scheduler builds the cache before readiness. `add_driver_page_tables`
/// therefore charges one SM120 mapping per coordinator context at
/// ceil(bytes / 512) from Ready, matching Step-5's portable host prefix.
/// Inputs to the shared Kimi K3 host prefix quota calculation used by both
/// offline planning (`cuteafd plan`) and live serving admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPrefixRequest {
    /// Explicit host quota (`None` = `auto`, `Some(0)` = disabled).
    pub explicit: Option<u64>,
    /// Retained prefix entry limit (`0` disables host retention).
    pub prefix_entries: u64,
    /// Configured serving context (explicit `--max-context-tokens` pin when set,
    /// otherwise the model maximum — never the raw compiled capacity when pinned lower).
    pub context: Context,
    /// Serving concurrency (active sequence slots).
    pub concurrency: u64,
    /// Coordinator host RAM total in bytes.
    pub host_total: u64,
}

/// Resolved host prefix geometry and quota shared by plan and server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedHostPrefix {
    pub geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub quota_bytes: u64,
    pub chunk_bytes: u64,
}

/// The retained-prefix size classes offline admission and the serving admission share: one
/// unit of target MLA records, the KDA marks plus the drafter's window marks, and the drafter's
/// full-context pages (`KimiPrefix::layout`).
pub fn host_prefix_geometry(page_bytes: u64, mark_bytes: u64,
    draft: Option<&crate::families::kimi_k3::draft::DraftLayout>) -> anyhow::Result<cuteafd_core::prefix::HostCacheGeometry> {
    let window = draft.map(|layout| layout.window_mark_bytes()).transpose()?.unwrap_or(0) as u64;
    let pages = draft.map(|layout| layout.draft_page_bytes()).transpose()?.unwrap_or(0) as u64;
    Ok(cuteafd_core::prefix::HostCacheGeometry { unit_rows: PAGE_ROWS, page_bytes, mark_bytes: mark_bytes + window,
        draft_bytes: 0, draft_page_bytes: pages })
}

/// Resolve Kimi K3's host-tier prefix geometry from the resolved layer modes,
/// physical rank count, MLA KV record layout, and optional drafter.
pub fn host_prefix_geometry_for_modes(
    cfg: &crate::families::kimi_k3::config::KimiK3Config,
    modes: &[LayerMode],
    ranks: usize,
    cache_format: cuteafd_core::MlaKvLayout,
    context_split: bool,
    draft: Option<&crate::families::kimi_k3::draft::DraftLayout>,
) -> anyhow::Result<cuteafd_core::prefix::HostCacheGeometry> {
    let resident = modes.iter().enumerate().fold(vec![0usize; ranks], |mut resident, (layer, mode)| {
        if cfg.attention[layer] == crate::families::kimi_k3::config::KimiAttention::Mla {
            for (rank, layers) in resident.iter_mut().enumerate() {
                if !matches!(mode, LayerMode::Whole { gpu, .. } if usize::from(*gpu) != rank) {
                    *layers += 1;
                }
            }
        }
        resident
    });
    prefix_geometry(cfg, &resident, cache_format, context_split, draft)
}

/// The aggregate mark size is known before layer placement. Whole layers contribute
/// once across the ranks, while split layers keep an open BMS page on each rank.
pub fn prefix_budget_geometry(
    cfg: &crate::families::kimi_k3::config::KimiK3Config,
    ranks: usize,
    attention: AttentionPlacement,
    cache_format: cuteafd_core::MlaKvLayout,
    draft: Option<&DraftLayout>,
) -> anyhow::Result<cuteafd_core::prefix::HostCacheGeometry> {
    let mut resident = vec![cfg.mla_layers(); ranks];
    if attention == AttentionPlacement::Layers {
        resident.iter_mut().skip(1).for_each(|layers| *layers = 0);
    }
    prefix_geometry(cfg, &resident, cache_format, attention == AttentionPlacement::Context, draft)
}

fn prefix_geometry(
    cfg: &crate::families::kimi_k3::config::KimiK3Config,
    resident: &[usize],
    cache_format: cuteafd_core::MlaKvLayout,
    context_split: bool,
    draft: Option<&DraftLayout>,
) -> anyhow::Result<cuteafd_core::prefix::HostCacheGeometry> {
    let geometry = crate::families::kimi_k3::kda::cache_geometry_for_ranks(
        cfg, resident, cache_format, context_split)?;
    let page_bytes = geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>();
    let mark_bytes = geometry.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>();
    host_prefix_geometry(page_bytes, mark_bytes, draft)
}

/// Shared Kimi K3 host prefix cache sizing for both offline planning and live serving admission.
/// Sizes against `request.context.configured()` (the explicit `--max-context-tokens` pin when set,
/// else the model maximum) rather than `compiled_context()` so plan and server never drift.
pub fn resolve_host_prefix(
    geometry: cuteafd_core::prefix::HostCacheGeometry,
    request: HostPrefixRequest,
) -> anyhow::Result<ResolvedHostPrefix> {
    use anyhow::Context as _;
    anyhow::ensure!(geometry.unit_rows == PAGE_ROWS, "Kimi host prefix unit rows");
    let chunk = geometry.chunk_bytes();
    if request.explicit == Some(0) || request.prefix_entries == 0 {
        return Ok(ResolvedHostPrefix { geometry, quota_bytes: 0, chunk_bytes: 0 });
    }
    let quota_bytes = geometry
        .resolve(
            request.explicit,
            request.context.configured(),
            request.concurrency,
            request.host_total,
            chunk,
        )
        .context("Kimi retained host prefix quota")?;
    Ok(ResolvedHostPrefix {
        geometry,
        quota_bytes,
        chunk_bytes: if quota_bytes == 0 { 0 } else { chunk.min(quota_bytes) },
    })
}

pub fn host_prefix_owner(bytes: u64, maximum: u64) -> Component {
    Component::allocation(Allocation::buffer("kimi.host.prefix", Location::PINNED, bytes,
        Lifetime { first: Phase::Ready, last: Phase::Growth }, Category::Prefix,
        "Kimi retained host prefix quota"),
        ByteCurve::fixed(bytes, maximum), true, maximum)
}

/// Zero and omission normalize identically; an explicit pin stays exact.
pub fn request(context: impl Into<cuteafd_loader_placement::placement::planner::Context>, pool: Option<u64>, onboard: cuteafd_loader_placement::placement::Onboard,
    prefill: PrefillShape, operation: Operation, weight_limit: ResidentWeights,
    spark_reply_formats: SparkReplyFormats) -> Request {
    Request {
        context: context.into(),
        pool: cuteafd_loader_placement::placement::PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard {
            cuteafd_loader_placement::placement::Onboard::Auto => Pin::Auto,
            cuteafd_loader_placement::placement::Onboard::Layers(count) => Pin::Exact(count as u64),
        },
        prefill: Pin::Exact(prefill),
        operation,
        resident_weight_limit: Some(weight_limit),
        spark_reply_formats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::placement::FfnMode;

    #[test]
    fn cached_expert_prefixes_match_individual_counts() {
        let halves = (0..8u64).map(|i| [
            Bytes2 { resident: 5 + i, staging: 11 - i },
            Bytes2 { resident: 13 - i, staging: i * 3 },
        ]).collect::<Vec<_>>();
        let counts = [0, 3, 1, 8, 5, 3, 0, 7];
        let workspace = [17, 29];
        let parts = halves.iter().map(|pair| pair[0]).collect::<Vec<_>>();
        for order in [&counts[..], &[8, 0, 9, 1][..], &[0, 1, 2][..], &[0, 1, 8, 99][..], &[][..]] {
            for workspace in [workspace, [u64::MAX, 0], [0, u64::MAX - 20], [u64::MAX - 70, 1]] {
                let tp2_expected = order.iter().map(|&count|
                    tp2_arenas(&[count], workspace, &halves).map(|mut arenas| arenas.remove(0)))
                    .collect::<Result<Vec<_>, _>>();
                assert_eq!(tp2_arenas(order, workspace, &halves), tp2_expected);
                let whole_expected = order.iter().map(|&count|
                    whole_arenas(&[count], workspace[0], &parts).map(|mut arenas| arenas.remove(0)))
                    .collect::<Result<Vec<_>, _>>();
                assert_eq!(whole_arenas(order, workspace[0], &parts), whole_expected);
            }
        }
        let arena = tp2_arenas(&[3, 1], workspace, &halves).unwrap().remove(0);
        assert_eq!(arena.resident, vec![35, 65]);
        assert_eq!(arena.peak, vec![46, 71]);
        assert_eq!(arena.weights, vec![18, 36]);
        let arena = whole_arenas(&[3, 1], workspace[0], &parts).unwrap().remove(0);
        assert_eq!(arena.resident, vec![35]);
        assert_eq!(arena.peak, vec![44]);
        assert_eq!(arena.weights, vec![18]);
    }

    #[test]
    fn trellis_staging_follows_the_selected_target_rank() -> anyhow::Result<()> {
        use crate::{families::kimi_k3::config::KimiK3Config, families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreProjection, families::kimi_k3::core::CoreSplit, families::kimi_k3::weight_layout::GlobalLayout, families::kimi_k3::weight_layout::LayerLayout};
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        let cfg = KimiK3Config::from_hf(&crate::families::kimi_k3::config::tests::release_config())?;
        for compact in [false, true] {
            let mut core = CoreInventory::default();
            if compact {
                let stem = "language_model.lm_head";
                core.projections.insert(stem.into(), CoreProjection { stem: stem.into(), bits: 6,
                    shape: [cfg.vocab_size, cfg.hidden], stored_outputs: cfg.vocab_size.div_ceil(128) * 128,
                    split: CoreSplit::Whole, codebook: Exl3Codebook::Mcg, source_bytes: 0 });
            }
            let mut recipe = recipe();
            recipe.owners.clear();
            recipe.gpus = 2;
            recipe.attention.fill(LayerMode::HeadSplit);
            recipe.records_per_page.push(0);
            recipe.experts.as_mut().unwrap().destination = vec![0, 1];
            for arena in &mut recipe.arenas {
                arena.peak.push(0);
                arena.resident.push(0);
                arena.weights.push(0);
            }
            for (rank, global) in GlobalLayout::ranks_with_core(&cfg, &core, 2)?.iter().enumerate() {
                let bytes = recipe.attention.iter().enumerate().try_fold(global.bytes()?, |bytes, (layer, &mode)| {
                    Ok::<_, anyhow::Error>(bytes + LayerLayout::ranks_with_core(&cfg, layer, mode, &core, 2)?[rank].bytes()?)
                })? as u64;
                recipe.fixed.push(FixedOwner { rank: rank as u8, category: Category::Weights,
                    group: "Kimi global weights".into(), bytes, weights: bytes,
                    lifetime: Lifetime::RESIDENT, basis: Basis::Exact });
            }
            recipe.layer_attention.fill(ModeBytes { whole: 0, split: [0; 2] });
            recipe.arena_padding(&cfg, &core)?;
            let contract = recipe.prepare(&single())?;
            let facts = contract.facts(&vec![0; contract.variables.len()], 1)?;
            cuteafd_loader_placement::shared::dense_read::assert_trellis_device_staging(&facts, if compact { &[1] } else { &[] });
        }
        Ok(())
    }

    #[test]
    fn expert_usage_recipe_charges_exact_canonical_device_and_host_owners() {
        use cuteafd_core::expert_usage::{device_owner, Geometry};
        for ranks in [1, 2] {
            let mut recipe = recipe();
            recipe.gpus = ranks;
            recipe.records_per_page = vec![128, 0][..ranks].to_vec();
            recipe.records_by_layer = vec![[64, 0], [64, 0]];
            for arena in &mut recipe.arenas {
                arena.peak.resize(ranks, 0);
                arena.resident.resize(ranks, 0);
                arena.weights.resize(ranks, 0);
            }
            let off = recipe.prepare(&single()).unwrap();
            assert!(!off.components.iter().any(|component| matches!(&component.kind, ComponentKind::Allocation { template, .. } if template.id.starts_with("expert-usage."))));
            let geometry = Geometry { layers: 5, experts: 896, topk: 16, routed_layers: vec![1, 2, 3, 4] };
            // The ownership split is by routed-layer ordinal, not global layer parity.
            assert_eq!(usage_devices(&geometry, ranks), (0..ranks as u8).collect::<Vec<_>>());
            recipe.expert_usage = Some(geometry.clone());
            let on = recipe.prepare(&single()).unwrap();
            let owners = on.components.iter().filter(|component| matches!(&component.kind, ComponentKind::Allocation { template, .. } if template.id.starts_with("expert-usage.")))
                .collect::<Vec<_>>();
            assert_eq!(owners.len(), ranks * 3 + 1);
            for rank in 0..ranks {
                for suffix in ["counters", "snapshot", "pinned"] {
                    let component = owners.iter().find(|owner| matches!(&owner.kind, ComponentKind::Allocation { template, .. } if template.id == device_owner(rank as u8, suffix))).unwrap();
                    assert_eq!(component.bytes.at(1).unwrap(), geometry.table_bytes().unwrap() as u64);
                    assert_eq!(component.bytes.at(recipe.maximum_pages).unwrap(), geometry.table_bytes().unwrap() as u64);
                }
            }
            let history = owners.iter().find(|owner| matches!(&owner.kind, ComponentKind::Allocation { template, .. } if template.id == "expert-usage.history")).unwrap();
            assert_eq!(history.bytes.at(1).unwrap(), geometry.host_bytes(ranks).unwrap() as u64);
        }
    }

    pub(super) fn single() -> Request {
        request_with(Some(0))
    }

    fn request_with(pool: Option<u64>) -> Request {
        crate::placement::families::kimi::request(256, pool, cuteafd_loader_placement::placement::Onboard::Auto,
            PrefillShape { rows: 64, waves: 1 },
            cuteafd_loader_placement::placement::planner::Operation::Serving, ResidentWeights(1 << 30),
            SparkReplyFormats::default())
    }

    fn toy_weight_owners(recipe: &mut KimiRecipe) {
        recipe.owners.clear();
        let profiled = recipe.gpus == 2 && recipe.placement == AttentionPlacement::Layers;
        for (option, modes) in recipe.attention_profiles().iter().enumerate() {
            for rank in 0..recipe.gpus {
                let bytes = modes.iter().zip(&recipe.layer_attention).map(|(mode, weights)| match mode {
                    LayerMode::HeadSplit | LayerMode::ContextSplit => weights.split[rank],
                    LayerMode::Whole { gpu, .. } if usize::from(*gpu) == rank => weights.whole,
                    LayerMode::Whole { .. } => 0,
                }).sum();
                if bytes == 0 { continue; }
                let mut components = weight_arena_extent_components(&format!("kimi/coordinator/{rank}"), bytes,
                    Location::coordinator(rank as u8), Lifetime::RESIDENT, recipe.maximum_pages, cuteafd_core::memory_layout::MemoryKind::Weights).unwrap();
                if profiled { for component in &mut components { component.activation = Activation::choice(0, option); } }
                recipe.owners.extend(components);
            }
        }
    }

    pub(super) fn recipe() -> KimiRecipe {
        let mut recipe = KimiRecipe {
            pool: cuteafd_loader_placement::placement::prepare_pool(crate::plan::testing::pool_facts(&[96 << 30], 256, None, 64, &[128])).unwrap(),
            vision: None,
            expert_usage: None,
            shaped: Vec::new(),
            context: 256,
            gpus: 1,
            placement: AttentionPlacement::Heads,
            attention: vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; 2],
            prefill: PrefillShape { rows: 64, waves: 1 },
            lanes: 1,
            spark_links: false,
            hop_spec: HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots, row_bytes: 0,
                rows: 0, lanes: 0, entry_gpu: 0, head_gpu: 0,
                terminal: cuteafd_loader_placement::placement::TerminalHome::AttentionOwner },
            peer_row_bytes: 0,
            maximum_pages: 4,
            records_per_page: vec![128],
            records_by_layer: vec![[64, 0], [64, 0]],
            index_bytes_per_page: 0,
            layer_attention: vec![ModeBytes { whole: 100, split: [0; 2] }; 2],
            first_moe: 1,
            kinds: vec![AttentionClass::Kda],
            experts: Some(ExpertProfile { layers: vec![1], destination: vec![0],
                counts: vec![0, 1], rank_sets: vec![] }),
            arenas: vec![
                Arena { count: 0, peak: vec![0], resident: vec![0], weights: vec![0] },
                Arena { count: 1, peak: vec![1000], resident: vec![1000], weights: vec![900] },
            ],
            spark: vec![],
            links: vec![],
            draft: None,
            owners: vec![],
            fixed: vec![FixedOwner { rank: 0, category: Category::Prefix, group: "Kimi exact KDA marks".into(),
                bytes: 32, weights: 0, lifetime: Lifetime::RESIDENT, basis: Basis::Exact }],
        };
        toy_weight_owners(&mut recipe);
        recipe
    }

    #[test]
    fn k31_packs_mla_and_index_pages_independently_per_rank_and_profile() {
        use cuteafd_loader_placement::placement::planner::sm120_request_backing;
        for placement in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
            let mut recipe = recipe();
            recipe.gpus = 2;
            recipe.placement = placement;
            recipe.context = 32768;
            recipe.maximum_pages = recipe.context / if placement == AttentionPlacement::Context { 128 } else { 64 };
            recipe.attention = vec![match placement {
                AttentionPlacement::Heads => LayerMode::HeadSplit,
                AttentionPlacement::Context => LayerMode::ContextSplit,
                AttentionPlacement::Layers => LayerMode::Whole { gpu: 0, ffn: FfnMode::Split },
            }; 2];
            let record = 64 * 1152;
            recipe.records_by_layer = vec![[record; 2]; 2];
            recipe.records_per_page = vec![record * if placement == AttentionPlacement::Layers { 1 } else { 2 }; 2];
            recipe.index_bytes_per_page = 8448;
            recipe.layer_attention = vec![ModeBytes { whole: 100, split: [50; 2] }; 2];
            recipe.experts = None;
            recipe.arenas = vec![Arena { count: 0, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] }];
            toy_weight_owners(&mut recipe);
            let contract = recipe.prepare(&Request { context: recipe.context.into(), ..single() }).unwrap();
            for (option, modes) in recipe.attention_profiles().iter().enumerate() {
                let mut choices = vec![0; contract.variables.len()];
                choices[0] = option;
                for pages in [1, 137, recipe.maximum_pages] {
                    let facts = contract.facts(&choices, pages).unwrap();
                    for rank in 0..2 {
                        let layers = modes.iter().filter(|mode|
                            !matches!(mode, LayerMode::Whole { gpu, .. } if *gpu != rank)).count() as u64;
                        for (group, per_page) in [("records", record), ("index records", 8448)] {
                            let owners = facts.allocations.iter().filter(|owner|
                                owner.group == group && owner.location == Location::coordinator(rank))
                                .map(|owner| owner.bytes).collect::<Vec<_>>();
                            let expected = sm120_request_backing(layers * per_page * pages).unwrap();
                            assert_eq!(owners, (layers != 0).then_some(expected).into_iter().collect::<Vec<_>>(),
                                "{placement:?} profile {option}, rank {rank}, {pages} pages, {group}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn planned_context_and_graphs_survive_gpu_reserve() {
        let bytes = cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES;
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), unsampled_cards: true,
            ..Default::default() }.scoped(|| {
            let mut recipe = recipe();
            recipe.fixed.push(FixedOwner { rank: 0, category: Category::Runtime,
                group: allocation::CONTEXT_ESTIMATE.into(), bytes, weights: 0,
                lifetime: Lifetime::RESIDENT, basis: Basis::Estimated });
            let graphs = allocation::graph_reserve_demands(
                crate::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 1, true).unwrap();
            assert!(graphs[0].bytes > 0);
            recipe.fixed.extend(graphs.iter().map(FixedOwner::ready));
            let admitted = recipe.admit(single(), budgets(&[(96 << 30, 96 << 30)], 0, &[0], &[]).unwrap()).unwrap();
            let items = admitted.solved.items(Location::coordinator(0)).unwrap();
            for (group, expected) in [(allocation::CONTEXT_ESTIMATE, bytes), (allocation::GRAPH_RESERVE, graphs[0].bytes)] {
                assert_eq!(items.iter().filter(|item| item.group == group)
                    .map(|item| item.bytes).collect::<Vec<_>>(), [expected], "{group}");
            }
        });
    }

    #[test]
    fn sampled_context_survives_zero_gpu_reserve() {
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| {
            let mut recipe = recipe();
            recipe.fixed.push(FixedOwner { rank: 0, category: Category::Runtime,
                group: allocation::CONTEXT_MEASURED.into(), bytes: 686_424_064, weights: 0,
                lifetime: Lifetime::RESIDENT, basis: Basis::Exact });
            let admitted = recipe.admit(single(), budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap()).unwrap();
            let owners: Vec<_> = admitted.solved.facts.allowances.iter().filter(|owner|
                cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect();
            assert_eq!(owners.len(), 1);
            assert_eq!(owners[0].bytes, 686_424_064);
        });
    }

    #[test]
    fn draft_resident_weights_are_counted_once_in_target_load_peak() {
        let mut recipe = recipe();
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("kimi/draft/0", [("weights".into(), 512)]).unwrap();
        recipe.draft = Some(Draft { homes: vec![], fixed: vec![], final_attn_res_layer: None, context_split: false, arenas: vec![(0, arena)], owners: vec![],
            staging_at_first: 128, staging_per_page: 0 });
        let contract = recipe.prepare(&single()).unwrap();
        let selected = vec![0; contract.variables.len()];
        let facts = contract.facts(&selected, 1).unwrap();
        assert_eq!(facts.phase_order, PhaseOrder::DRAFT_THEN_TARGET);
        let owners = facts.allocations.iter().filter(|owner| owner.id == "kimi/draft/0").collect::<Vec<_>>();
        assert_eq!(owners.len(), 1);
        assert_eq!(owners[0].lifetime, Lifetime::RESIDENT);
        assert_eq!(facts.resident_weights.iter().filter(|owner| owner.id == "kimi/draft/0")
            .map(|owner| owner.weights.0).sum::<u64>(), 512);
        let budget = Budget { id: "gpu0".into(), locations: vec![Location::coordinator(0)],
            physical_bytes: 1 << 30, logical_bytes: 1 << 30, headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false } };
        let with_draft = evaluate(&facts, &[budget.clone()]).unwrap();
        let mut without = facts.clone();
        without.allocations.retain(|owner| !owner.id.starts_with("draft.") && owner.id != "kimi/draft/0");
        without.resident_weights.retain(|owner| owner.id != "kimi/draft/0");
        without.allocation_granularity.retain(|owner| owner.id != "kimi/draft/0.tail");
        let without_draft = evaluate(&without, &[budget]).unwrap();
        for (with, without) in with_draft.iter().zip(without_draft) {
            assert_eq!(with.owned - without.owned, if with.phase == Phase::DraftLoad { 640 } else { 512 });
            assert_eq!(with.opaque - without.opaque, (2 << 20) - 512);
        }
    }

    #[test]
    fn blas_owners_follow_actual_target_and_draft_constructors() {
        use serving::BlasHead;
        let order = PhaseOrder::DRAFT_THEN_TARGET;
        for gpus in [1, 2] {
            for lanes in [1, 2] {
                for head in [BlasHead::Native, BlasHead::TensorLt, BlasHead::Gemm] {
                    for draft in [false, true] {
                        let mut recipe = recipe();
                        recipe.gpus = gpus;
                        recipe.lanes = lanes;
                        recipe.draft = draft.then(|| Draft { homes: vec![], fixed: vec![], final_attn_res_layer: None, context_split: false, arenas: vec![], owners: vec![],
                            staging_at_first: 0, staging_per_page: 0 });
                        recipe.owners.clear();
                        recipe.blas_owners(head).unwrap();
                        let owners = recipe.owners.iter().map(|component| {
                            let ComponentKind::PhysicalAllowance(owner) = &component.kind else { panic!("BLAS is opaque") };
                            assert!(!owner.assumed);
                            assert_eq!(owner.location, Location::coordinator((gpus - 1) as u8));
                            owner
                        }).collect::<Vec<_>>();
                        for &phase in order.phases() {
                            let target = head.bf16() && order.at_or_before(Phase::PostTargetKv, phase);
                            let draft = head.bf16() && draft && order.at_or_before(Phase::DraftLoad, phase);
                            let gemm = (target && head.gemm()) || draft;
                            let initialized = target || draft;
                            let active = owners.iter().filter(|owner| owner.lifetime.contains(phase, order)).collect::<Vec<_>>();
                            assert_eq!(active.iter().filter(|owner| owner.source.starts_with("cuBLAS handles:")).count(),
                                usize::from(gemm));
                            assert_eq!(active.iter().map(|owner| owner.bytes).sum::<u64>(),
                                u64::from(gemm) * (64 << 20) + u64::from(initialized) * (2 << 20));
                        }
                        if head.bf16() { assert!(recipe.blas_owners(head).is_err()); }
                    }
                }
            }
        }
        for (gpus, lanes) in [(0, 1), (3, 1), (1, 0)] {
            let mut recipe = recipe();
            recipe.gpus = gpus;
            recipe.lanes = lanes;
            assert!(recipe.blas_owners(BlasHead::TensorLt).is_err());
        }
    }

    #[test]
    fn selected_program_code_remains_an_estimated_opaque_owner() {
        use crate::families::kimi_k3::allocation;
        let mut recipe = recipe();
        let demand = allocation::code_demand(0, 12345, 1).unwrap();
        let owner = FixedOwner::ready(&demand);
        recipe.fixed.push(owner.clone());
        let contract = recipe.prepare(&single()).unwrap();
        let code = contract.components.iter().filter_map(|component| match &component.kind {
            ComponentKind::PhysicalAllowance(value) if value.source == allocation::CODE_OWNER => Some(value),
            _ => None,
        }).collect::<Vec<_>>();
        assert_eq!(code.len(), 1);
        assert_eq!((code[0].bytes, code[0].assumed, code[0].lifetime), (12345, true, Lifetime::RESIDENT));
        assert!(!contract.components.iter().any(|component| matches!(&component.kind,
            ComponentKind::Allocation { template, .. } if template.group == allocation::CODE_OWNER)));
        for invalid in [FixedOwner { weights: 1, ..owner.clone() },
            FixedOwner { category: Category::Workspace, ..owner.clone() },
            FixedOwner { basis: Basis::Exact, ..owner.clone() },
            FixedOwner { lifetime: Lifetime::TARGET, ..owner.clone() },
            FixedOwner { bytes: 0, basis: Basis::Exact, ..owner.clone() }] {
            recipe.fixed = vec![invalid];
            assert!(recipe.prepare(&single()).is_err());
        }
    }

    #[test]
    fn peer_exchange_rounds_one_receive_and_pools_the_words_on_each_gpu() -> anyhow::Result<()> {
        use crate::families::kimi_k3::core::{CoreInventory, CoreSplit};
        use cuteafd_loader_placement::formats::native_attention::NativeProjection;
        let mut recipe = recipe();
        recipe.gpus = 2;
        recipe.owners.clear();
        recipe.attention.fill(LayerMode::HeadSplit);
        recipe.records_per_page = vec![0; 2];
        recipe.records_by_layer.fill([0; 2]);
        recipe.experts = None;
        recipe.arenas.clear();
        let mut native = CoreInventory::default();
        native.native.insert("language_model.model.layers.0.self_attn.o_proj".into(),
            NativeProjection { shape: [7168, 12288], split: CoreSplit::Input, fp8: false });
        for (core, width) in [(CoreInventory::default(), 2), (native, 4)] {
            for (rows, diagnostics) in [(64, false), (640, true), (2752, false), (4096, true)] {
                let demands = allocation::exchange_demands(&core, rows, diagnostics)?;
                recipe.fixed = demands.iter().map(FixedOwner::ready).collect();
                let contract = recipe.prepare(&single())?;
                let facts = contract.facts(&vec![0; contract.variables.len()], 1)?;
                let receive = (rows * 7168 * width) as u64;
                let block = 2_u64 << 20;
                let peak = if receive <= 1 << 20 { block } else { receive.next_multiple_of(block) + block };
                let mut limits = budgets(&[(peak, peak); 2], 0, &[0; 2], &[])?;
                let usage = evaluate(&facts, &limits)?;
                assert!(usage.iter().all(|row| row.owned + row.opaque == peak));
                for rank in 0..2 {
                    let mut sizes = facts.allocations.iter().filter(|a| a.location == Location::coordinator(rank))
                        .map(|a| a.bytes).collect::<Vec<_>>();
                    sizes.sort_unstable();
                    let mut expected = vec![256, 256, receive];
                    if diagnostics {
                        expected.push((2 * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>() as u64).max(256));
                        expected.sort_unstable();
                    }
                    assert_eq!(sizes, expected);
                    limits[rank as usize].logical_bytes -= 1;
                    assert!(matches!(evaluate(&facts, &limits), Err(Refusal::Capacity { .. })));
                    limits[rank as usize].logical_bytes += 1;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn single_gpu_token_ids_share_the_small_pool_instead_of_rounding_with_logits() -> anyhow::Result<()> {
        // #16348 had 33,024 B of IDs alongside exactly 40 MiB of logits.
        for compact in [true, false] {
            let mut recipe = recipe();
            let mut requests = vec![33_024u64, 40 << 20];
            if !compact { requests.push(4 << 20); }
            let demand = Demand::new(0, Category::Workspace, "Kimi lane 0 token IO",
                requests.iter().sum(), Basis::Exact);
            recipe.fixed.push(FixedOwner::ready(&demand));
            assert!(recipe.clone().add_token_io_tails(163_840, 2752 * 3, 64, !compact).is_err());
            recipe.add_token_io_tails(163_840, 2752 * 3, 64, compact)?;
            let limits = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[])?;
            let admitted = recipe.admit(single(), limits)?;
            let tail = admitted.solved.facts.allocation_granularity.iter()
                .find(|owner| owner.id == "Kimi lane 0 token IO.0.tail").unwrap();
            assert_eq!(tail.requests(), requests);
            assert_eq!(tail.bytes()?, 0);
            assert!(assert_pooled_small_rounding(&admitted.solved, Location::coordinator(0)) >= 33_024);
        }
        Ok(())
    }

    #[test]
    fn intake_tail_tracks_rank_planes_instead_of_the_lane_total() {
        let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
            slot_bytes: 8 << 20, alignment: 4096 };
        // #16348 measured six 59,183,104-byte requests, each spanning all three waves.
        for (rows, waves, ranks, plane, tail) in [
            (2752, 3, 6, 59_183_104, 9_805_824),
            (2752, 3, 1, 59_183_104, 1_634_304),
            (128, 1, 6, 921_600, 0), // shared small requests, even when the lane exceeds 1 MiB
            (192, 1, 2, 1_380_352, 1_433_600),
        ] {
            let mut recipe = recipe();
            let shape = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: rows, waves };
            let demand = allocation::spark_demand_on(shape, 0, ranks, 0, cuteafd_core::SparkReplyFormat::Bf16).unwrap();
            assert_eq!(demand.bytes, plane * ranks as u64);
            recipe.fixed.push(FixedOwner::ready(&demand));
            recipe.links = production_links(0, ranks, 1, PrefillShape { rows, waves },
                rings, SparkReplyFormats::default()).unwrap();
            let contract = recipe.prepare(&single()).unwrap();
            let id = format!("{}.0", demand.group);
            let tails = contract.components.iter().filter_map(|component| match &component.kind {
                ComponentKind::AllocationGranularity(owner) if owner.backings.iter()
                    .any(|b| b.backing == id) => Some(owner),
                _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(tails.len(), 1);
            assert_eq!(tails[0].bytes().unwrap(), tail);
            assert_eq!(tails[0].requests(), vec![plane; ranks]);

            let facts = contract.facts(&[0, 0, 0, 0, 0], 1).unwrap();
            let mut limits = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap();
            limits.push(host_budget(64 << 30, 64 << 30));
            let peak = evaluate(&facts, &limits).unwrap().into_iter()
                .filter(|row| row.budget == "rtx0").map(|row| row.owned + row.opaque).max().unwrap();
            limits[0].logical_bytes = peak;
            evaluate(&facts, &limits).unwrap();
            limits[0].logical_bytes -= 1;
            assert!(matches!(evaluate(&facts, &limits), Err(Refusal::Capacity { .. })));

            recipe.fixed.last_mut().unwrap().bytes -= 1;
            assert!(recipe.prepare(&single()).is_err());
        }
    }

    #[test]
    fn transport_host_receipts_share_capacity_without_duplicate_device_intake() {
        let mut recipe = recipe();
        let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
            slot_bytes: 8 << 20, alignment: 4096 };
        let links = production_links(0, 6, 1, PrefillShape { rows: 2752, waves: 3 },
            rings, SparkReplyFormats::default()).unwrap();
        let host_bytes = links[0].envelope().iter().filter(|(location, _)|
            matches!(**location, Location::HOST | Location::PINNED)).map(|(_, bytes)| *bytes).sum::<u64>();
        assert!(host_bytes >= 1_466_499_072, "host envelope: {host_bytes}");
        let before = recipe.prepare(&single()).unwrap();
        recipe.links = links;
        assert!(matches!(recipe.prepare(&single()), Err(Refusal::InvalidFact(reason))
            if reason.contains("missing Spark intake owner")));
        let shape = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2752, waves: 3 };
        let demand = allocation::spark_demand_on(shape, 0, 6, 0, cuteafd_core::SparkReplyFormat::Bf16).unwrap();
        recipe.fixed.push(FixedOwner::ready(&demand));
        let contract = recipe.prepare(&single()).unwrap();
        let device_allowances = |contract: &Contract| contract.components.iter().filter(|component|
            matches!(&component.kind, ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner)
                if owner.location == Location::coordinator(0))).count();
        assert_eq!(device_allowances(&contract), device_allowances(&before));
        let mut budgets = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap();
        let mut host = host_budget(4 << 30, 4 << 30);
        host.headroom = 0;
        host.logical_bytes = host_bytes;
        budgets.push(host);
        let admitted = recipe.admit(single(), budgets.clone()).unwrap();
        assert_eq!(admitted.solved.remaining("host", Phase::Ready), Some(0));
        budgets.last_mut().unwrap().logical_bytes -= 1;
        assert!(recipe.admit(single(), budgets).is_err());
        assert!(production_links(0, 0, 1, recipe.prefill, rings, SparkReplyFormats::default()).unwrap().is_empty());
    }

    #[test]
    fn host_retention_and_scoring_share_one_physical_budget() {
        let mut recipe = recipe();
        let scoring = host_scoring_bytes(64, 1024, 100).unwrap();
        assert_eq!(scoring, 64 * 100 * 4);
        recipe.owners.push(host_prefix_owner(1024, recipe.maximum_pages));
        recipe.owners.push(host_scoring_owner(scoring, recipe.maximum_pages));
        let mut budgets = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap();
        let mut host = host_budget(1 << 30, 1 << 30);
        host.headroom = 0;
        host.logical_bytes = 1024 + scoring;
        budgets.push(host);
        let admitted = recipe.admit(single(), budgets.clone()).unwrap();
        assert_eq!(admitted.solved.remaining("host", Phase::Ready), Some(0));
        // The portable prefix is retained from Ready, so Load holds no host bytes.
        assert_eq!(admitted.solved.remaining("host", Phase::Load), Some(1024 + scoring));
        budgets.last_mut().unwrap().logical_bytes -= 1;
        assert!(recipe.admit(single(), budgets).is_err());
    }

    #[test]
    fn selector_is_retained_once_on_the_terminal_rank_and_pinned_host() {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
        for gpus in [1, 2] {
            let mut recipe = recipe();
            recipe.gpus = gpus;
            recipe.records_per_page = vec![128, 0][..gpus].to_vec();
            recipe.records_by_layer = vec![[64, 0], [64, 0]];
            recipe.arenas = recipe.arenas.iter().map(|arena| Arena { count: arena.count,
                peak: vec![arena.peak[0]; gpus], resident: vec![arena.resident[0]; gpus],
                weights: vec![arena.weights[0]; gpus] }).collect();
            for (capacity, device_sampling) in [(64, false), (64, true), (128, false), (128, true)] {
                let mut recipe = recipe.clone();
                let bytes = 12 * capacity as u64;
                let wave = cuteafd_core::target_sampler_allocations(capacity, 163_840).unwrap()
                    .into_iter().filter(|_| device_sampling).collect::<Vec<_>>();
                let pinned = wave.iter().filter(|a| a.pinned).map(|a| a.bytes as u64).sum::<u64>();
                assert_eq!(recipe.add_selector(capacity, 163_840, device_sampling).unwrap(), (bytes, pinned));
                let mut contract = recipe.prepare(&single()).unwrap();
                contract.add_driver_page_tables();
                let facts = contract.facts(&vec![0; contract.variables.len()], 1).unwrap();
                let owners = facts.allocations.iter().filter(|a| a.id.starts_with("selector.")).collect::<Vec<_>>();
                assert_eq!(owners.len(), 2 + wave.len());
                for plane in wave {
                    let id = format!("selector.sampler.{}", plane.id);
                    let owner = owners.iter().find(|a| a.id == id).unwrap();
                    let location = if plane.pinned { Location::PINNED } else { Location::coordinator((gpus - 1) as u8) };
                    assert_eq!((owner.location, owner.bytes), (location, plane.bytes as u64));
                    assert_eq!(owner.lifetime, Lifetime { first: Phase::Growth, last: Phase::Growth });
                    let mappings = facts.driver_page_tables.iter().filter(|m| m.backing == id).collect::<Vec<_>>();
                    assert_eq!(mappings.len(), if plane.pinned { gpus } else { 0 });
                    assert!(mappings.iter().all(|m| m.lifetime == owner.lifetime));
                }
                for (id, location) in [("selector.output", Location::coordinator((gpus - 1) as u8)),
                    ("selector.landing", Location::PINNED)] {
                    let owner = owners.iter().find(|owner| owner.id == id).unwrap();
                    assert_eq!((owner.location, owner.bytes), (location, bytes));
                    assert!(!owner.lifetime.contains(Phase::Warmup, facts.phase_order));
                    assert!(owner.lifetime.contains(Phase::Ready, facts.phase_order));
                    assert!(owner.lifetime.contains(Phase::Growth, facts.phase_order));
                }
                assert_eq!(facts.driver_page_tables.iter().filter(|m| m.backing == "selector.landing").count(), gpus);
            }
        }
    }

    #[test]
    fn portable_host_prefix_maps_once_per_coordinator_context_only_while_retained() {
        use cuteafd_loader_placement::{placement::planner::driver_page_table_bytes, placement::planner::Location, placement::planner::Phase};
        for gpus in [1, 2] {
            let mut recipe = recipe();
            recipe.gpus = gpus;
            recipe.records_per_page = vec![128, 0][..gpus].to_vec();
            recipe.records_by_layer = vec![[64, 0], [64, 0]];
            recipe.arenas = recipe.arenas.iter().map(|arena| Arena { count: arena.count,
                peak: vec![arena.peak[0]; gpus], resident: vec![arena.resident[0]; gpus],
                weights: vec![arena.weights[0]; gpus] }).collect();
            let bytes = 1 << 30;
            recipe.owners.push(host_prefix_owner(bytes, recipe.maximum_pages));
            let mut contract = recipe.prepare(&single()).unwrap();
            contract.add_driver_page_tables();
            let selected = vec![0; contract.variables.len()];
            let facts = contract.facts(&selected, 1).unwrap();
            let prefix = facts.deferred.iter().find(|owner| owner.id == "kimi.host.prefix").unwrap();
            assert_eq!((prefix.location, prefix.bytes), (Location::PINNED, bytes));
            assert!(prefix.lifetime.contains(Phase::Ready, facts.phase_order));
            assert!(prefix.lifetime.contains(Phase::Growth, facts.phase_order));
            assert!(!prefix.lifetime.contains(Phase::Load, facts.phase_order));
            let mappings = facts.driver_page_tables.iter().filter(|owner|
                owner.backing == prefix.id).collect::<Vec<_>>();
            assert_eq!(mappings.len(), gpus);
            for rank in 0..gpus {
                let mapping = mappings.iter().find(|owner|
                    owner.location == Location::coordinator(rank as u8)).unwrap();
                assert_eq!(mapping.mapped_bytes, bytes);
                assert_eq!(mapping.bytes(), driver_page_table_bytes(bytes));
                assert!(!mapping.lifetime.contains(Phase::Load, facts.phase_order));
                assert!(mapping.lifetime.contains(Phase::Ready, facts.phase_order));
                assert!(mapping.lifetime.contains(Phase::Growth, facts.phase_order));
            }
        }
    }

    #[test]
    fn stream_slab_owner_charges_the_startup_live_peak_per_coordinator_context() {
        let peak = crate::plan::families::kimi::startup_peak_live_streams();
        assert_eq!(peak, 7);
        let bytes = cuda_stream_slab_bytes(peak).unwrap();
        assert_eq!(bytes, 4 << 20);
        let owners = stream_slab_owners(2, 4).unwrap();
        assert_eq!(owners.len(), 2);
        for (rank, component) in owners.iter().enumerate() {
            let ComponentKind::PhysicalAllowance(owner) = &component.kind else { panic!("stream slabs are one allowance") };
            assert!(!owner.assumed);
            assert_eq!(owner.location, Location::coordinator(rank as u8));
            assert_eq!(owner.bytes, bytes);
            assert_eq!(owner.lifetime, Lifetime::RESIDENT);
            assert!(owner.source.starts_with(&format!("kimi/driver-stream-slabs/gpu{rank} ({peak} peak live streams")));
            assert_eq!(component.bytes.at(4).unwrap(), bytes);
        }
    }

    #[test]
    fn hop_control_follows_pair_lifecycle_when_heads_have_only_entry_broadcast() {
        let mut recipe = recipe();
        let control_count = |contract: &Contract| contract.components.iter().filter(|component|
            matches!(&component.kind, ComponentKind::Allocation { template, .. }
                if template.group == "residual hop control")).count();
        assert_eq!(control_count(&recipe.prepare(&single()).unwrap()), 0);
        recipe.gpus = 2;
        recipe.hop_spec = HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
            row_bytes: 16, rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0,
            terminal: cuteafd_loader_placement::placement::TerminalHome::Replicated };
        recipe.records_per_page = vec![128; 2];
        recipe.records_by_layer = vec![[64, 64]; 2];
        recipe.attention = vec![LayerMode::HeadSplit; 2];
        recipe.layer_attention = vec![ModeBytes { whole: 100, split: [50; 2] }; 2];
        recipe.experts = None;
        recipe.arenas = vec![Arena { count: 0, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] }];
        toy_weight_owners(&mut recipe);
        let hops = plan_hops(&recipe.attention, &recipe.hop_spec).unwrap();
        assert_eq!(hops, [cuteafd_loader_placement::placement::Hop {
            at: cuteafd_loader_placement::placement::HopPoint::Entry, from: 0, to: 1,
            kind: cuteafd_loader_placement::placement::HopKind::Broadcast,
            storage: recipe.hop_spec.storage, row_bytes: recipe.hop_spec.row_bytes,
        }]);
        assert!(!hops[0].charged());
        assert_eq!(cuteafd_loader_placement::placement::hop_buffer_bytes(&hops, &recipe.hop_spec, 2).unwrap(), [0, 0]);
        let layout = cuteafd_loader_placement::placement::HopLinkLayout::new(&hops, &recipe.hop_spec).unwrap();
        assert!(layout.receive.iter().all(Vec::is_empty));
        let contract = recipe.prepare(&single()).unwrap();
        assert_eq!(control_count(&contract), 2);
        assert!(!contract.components.iter().any(|component|
            matches!(&component.kind, ComponentKind::Allocation { template, .. }
                if template.group == "residual hops")));
        for rank in 0..2 {
            let controls = contract.components.iter().filter_map(|component| match &component.kind {
                ComponentKind::Allocation { template, .. }
                    if template.id == format!("kimi.hops.0.{rank}.control") => Some(template),
                _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(controls.len(), 1);
            assert_eq!(controls[0].bytes, layout.control_bytes);
            assert_eq!(controls[0].location, Location::coordinator(rank));
            assert_eq!(controls[0].lifetime, Lifetime::RESIDENT);
        }
    }

    #[test]
    fn residual_hops_round_each_receive_for_the_selected_attention_profile() -> anyhow::Result<()> {
        let mut recipe = recipe();
        recipe.gpus = 2;
        recipe.placement = AttentionPlacement::Layers;
        recipe.attention.fill(LayerMode::Whole { gpu: 0, ffn: FfnMode::Split });
        recipe.records_per_page = vec![64; 2];
        recipe.experts = None;
        recipe.arenas.clear();
        recipe.hop_spec = HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
            row_bytes: 7168 * 2, rows: 640, lanes: 1, entry_gpu: 0, head_gpu: 1,
            terminal: cuteafd_loader_placement::placement::TerminalHome::Replicated };
        toy_weight_owners(&mut recipe);
        let contract = recipe.prepare(&single())?;
        for (option, counts) in [[2, 0], [1, 1], [0, 2]].into_iter().enumerate() {
            let mut choices = vec![0; contract.variables.len()];
            choices[0] = option;
            let facts = contract.facts(&choices, 1)?;
            for (rank, count) in counts.into_iter().enumerate() {
                let location = Location::coordinator(rank as u8);
                let tails = facts.allocation_granularity.iter().filter(|owner|
                    owner.location == location && owner.id.starts_with("kimi.hops.")).collect::<Vec<_>>();
                assert_eq!(tails.len(), count);
                for tail in tails {
                    assert_eq!(tail.requests(), [640 * 7168 * 2]);
                    assert_eq!(tail.bytes()?, 1280 << 10);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn zero_pool_pin_normalizes_like_omission() {
        assert_eq!(request_with(Some(0)).pool, request_with(None).pool);
        assert_ne!(request_with(Some(256)).pool, request_with(None).pool);
    }

    #[test]
    fn context_draft_preserves_physical_homes_and_requires_whole_page_pairs() {
        let mut recipe = recipe();
        recipe.gpus = 2;
        recipe.hop_spec.terminal = cuteafd_loader_placement::placement::TerminalHome::Replicated;
        recipe.records_per_page = vec![128; 2];
        recipe.records_by_layer = vec![[64, 64], [64, 64]];
        recipe.attention = vec![LayerMode::HeadSplit; 2];
        recipe.layer_attention = vec![ModeBytes { whole: 100, split: [50; 2] }; 2];
        recipe.experts = None;
        recipe.arenas = vec![Arena { count: 0, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] }];
        recipe.draft = Some(Draft { homes: vec![], fixed: vec![], final_attn_res_layer: None, context_split: true, arenas: vec![], staging_at_first: 100,
            staging_per_page: 0, owners: (0..2).map(|gpu| DraftOwner { gpu,
                category: Category::Drafter, group: "physical draft cache".into(),
                bytes_at_first: 32, bytes_per_page: 32, weights_at_first: 0,
                weights_per_page: 0 }).collect() });
        toy_weight_owners(&mut recipe);
        let budget = budgets(&[(1 << 30, 1 << 30); 2], 0, &[0; 2], &[]).unwrap();
        let contract = recipe.prepare(&single()).unwrap();
        assert_eq!(contract.pool_page_multiple, 2);
        let admitted = recipe.admit(single(), budget.clone()).unwrap();
        for rank in 0..2 {
            let owners: Vec<_> = admitted.placement.items[rank].iter()
                .filter(|owner| owner.group == "physical draft cache").collect();
            assert_eq!(owners.len(), 1);
            assert_eq!(owners[0].bytes, 128);
        }
        // The first legal page pair fits the small pool. At four pages each
        // buffer is a separate 2 MiB backing with a 1.25 MiB runtime request.
        for owner in &mut recipe.draft.as_mut().unwrap().owners {
            owner.bytes_at_first = 320 << 10;
            owner.bytes_per_page = 320 << 10;
        }
        let full = recipe.admit(single(), budget.clone()).unwrap();
        for rank in 0..2 {
            let location = Location::coordinator(rank);
            assert_pooled_small_rounding(&full.solved, location);
            let tail = full.solved.facts.allocation_granularity.iter().find(|o|
                o.id == format!("draft.{rank}.tail")).unwrap();
            assert_eq!(tail.requests(), [1280 << 10]);
            assert_eq!(tail.bytes().unwrap(), 768 << 10);
        }
        let request = |pool| Request { context: (128).into(), ..request_with(Some(pool)) };
        recipe.context = 128;
        recipe.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(128, Some(192), 64)).unwrap();
        assert!(recipe.admit(request(192), budget.clone()).is_err());
        recipe.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(128, Some(128), 64)).unwrap();
        let pair = recipe.admit(request(128), budget).unwrap();
        assert_eq!(pair.solved.pool_tokens, 128);
        for rank in 0..2 {
            assert!(assert_pooled_small_rounding(&pair.solved, Location::coordinator(rank)) >= 640 << 10);
        }
    }

    #[test]
    fn pool_domain_covers_every_page_and_only_the_selected_onboard_count_charges() {
        let recipe = recipe();
        let contract = recipe.prepare(&single()).unwrap();
        // Two attention layers, prefill, lanes, and the onboard count profile.
        assert_eq!(contract.variables.len(), 5);
        for pages in 1..=recipe.maximum_pages {
            let idle = contract.facts(&[0, 0, 0, 0, 0], pages).unwrap();
            let records = idle.allocations.iter().find(|owner| owner.group == "records").unwrap();
            assert_eq!(records.bytes, pages * 128);
            let weights: u64 = idle.resident_weights.iter().map(|owner| owner.weights.0).sum();
            assert_eq!(weights, 200);
            assert!(!idle.allocations.iter().any(|owner| owner.category == Category::Experts));
            let onboarded = contract.facts(&[0, 0, 0, 0, 1], pages).unwrap();
            let arena: Vec<_> = onboarded.allocations.iter()
                .filter(|owner| owner.category == Category::Experts).collect();
            assert_eq!(arena.len(), 1);
            assert_eq!(arena[0].bytes, 1000);
            assert_eq!(onboarded.resident_weights.iter().map(|owner| owner.weights.0).sum::<u64>(), 1100);
        }
    }

    #[test]
    fn admission_resolves_the_declared_prefix_and_refuses_a_pin_above_it() {
        let recipe = recipe();
        let budgets = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap();
        let admitted = recipe.admit(single(), budgets.clone()).unwrap();
        assert_eq!(admitted.solved.pool_tokens, 256);
        assert_eq!(admitted.placement.attention_placement, AttentionPlacement::Heads);
        assert_eq!(admitted.placement.layers.len(), 2);
        assert_eq!(admitted.onboard,
            admitted.solved.decisions.onboard_layers.iter().map(Vec::len).max().unwrap_or(0));
        let pinned = crate::placement::families::kimi::request(256, Some(320), cuteafd_loader_placement::placement::Onboard::Auto,
            PrefillShape { rows: 64, waves: 1 }, cuteafd_loader_placement::placement::planner::Operation::Serving,
            ResidentWeights(1 << 30), SparkReplyFormats::default());
        assert!(recipe.admit(pinned, budgets).is_err());
    }

    #[test]
    fn linked_executor_refuses_all_local_but_pure_solver_still_admits() {
        let mut recipe = recipe();
        let budgets = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[]).unwrap();
        let admitted = recipe.admit(single(), budgets.clone()).unwrap();
        assert!(!admitted.placement.layers.iter().any(|layer| layer.experts == ExpertHome::Spark));
        recipe.spark_links = true;
        let mut request = single();
        request.onboard = Pin::Exact(1);
        assert!(matches!(recipe.admit(request, budgets), Err(Refusal::MissingExecutor { issue: 1395, .. })));
    }

    #[test]
    fn linked_search_selects_the_only_feasible_partial_executor() {
        let mut recipe = recipe();
        recipe.spark_links = true;
        recipe.attention.push(recipe.attention[0]);
        recipe.layer_attention.push(recipe.layer_attention[0].clone());
        recipe.records_by_layer.push(recipe.records_by_layer[0]);
        recipe.records_per_page[0] += recipe.records_by_layer[0][0];
        recipe.experts = Some(ExpertProfile { layers: vec![1, 2], destination: vec![0],
            counts: vec![0, 1, 2], rank_sets: vec![vec![0]] });
        recipe.arenas.push(Arena { count: 2, peak: vec![2000], resident: vec![2000], weights: vec![1800] });
        recipe.spark = vec![
            SparkOwner { load: Default::default(), count: 0, rank: 0, experts: 200, overhead: 0, runtime: 0 },
            SparkOwner { load: Default::default(), count: 1, rank: 0, experts: 100, overhead: 0, runtime: 0 },
        ];
        toy_weight_owners(&mut recipe);
        let budgets = budgets(&[(1 << 30, 1 << 30)], 0, &[0], &[150]).unwrap();
        let admitted = recipe.admit(single(), budgets).unwrap();
        assert_eq!(admitted.onboard, 1);
        assert_eq!(admitted.placement.layers[1].experts, ExpertHome::RtxWhole { gpu: 0 });
        assert_eq!(admitted.placement.layers[2].experts, ExpertHome::Spark);
        let row = admitted.solved.phases.iter().find(|row| row.budget == "spark0" && row.phase == Phase::Ready).unwrap();
        assert_eq!((row.owned, row.opaque), (100, 48));
        let driver = &admitted.solved.facts.driver_page_tables[0];
        assert_eq!(driver.model, DriverPageTableModel::Sm121Arena);
        assert_eq!(driver.backing, "spark.0.experts.1");
        assert!(!admitted.solved.facts.allocations.iter().any(|owner| owner.id.contains("arena-growth")));
    }

    #[test]
    fn shipped_max_layers_gap_is_no_worse_than_best_single_layer_move() {
        let mut recipe = recipe();
        recipe.gpus = 2;
        recipe.hop_spec.terminal = cuteafd_loader_placement::placement::TerminalHome::Replicated;
        recipe.placement = AttentionPlacement::Layers;
        recipe.context = 2_097_152;
        recipe.maximum_pages = recipe.context / PAGE_ROWS;
        // v5 readiness replay, K2 experts / K6 core, FP8 KV, 2M pool.
        let per_layer = 1_566_104_832;
        recipe.attention = vec![LayerMode::Whole { gpu: 0, ffn: cuteafd_loader_placement::placement::FfnMode::Split }; 24];
        recipe.layer_attention = vec![ModeBytes { whole: per_layer - 64 * recipe.maximum_pages,
            split: [0; 2] }; 24];
        recipe.records_per_page = vec![64; 2];
        recipe.experts = None;
        recipe.arenas = vec![Arena { count: 0, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] }];
        recipe.fixed = [96_382_880_182, 100_432_126_894].into_iter().enumerate().map(|(rank, bytes)|
            FixedOwner { rank: rank as u8, category: Category::Runtime, group: "replayed max owners".into(),
                bytes: bytes - 12 * per_layer, weights: 0, lifetime: Lifetime::RESIDENT, basis: Basis::Exact }).collect();
        toy_weight_owners(&mut recipe);
        recipe.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(recipe.context, Some(recipe.context), PAGE_ROWS)).unwrap();
        let request = request(recipe.context, Some(recipe.context), cuteafd_loader_placement::placement::Onboard::Auto,
            recipe.prefill, Operation::Serving, ResidentWeights(u64::MAX), SparkReplyFormats::default());
        // A search-cost guard: thread CPU time, so descheduling under parallel gates is not charged.
        let admitted = crate::plan::testing::within_cpu_limit(std::time::Duration::from_millis(100), "kimi max admission",
            || recipe.admit(request, budgets(&[(102 << 30, 102 << 30); 2], 2 << 30, &[0; 2], &[]).unwrap())).unwrap();
        let totals = admitted.placement.items.iter().map(|items| items.iter().map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
        let best_move_gap = (96_382_880_182u64 + per_layer).abs_diff(100_432_126_894 - per_layer);
        assert!(totals[0].abs_diff(totals[1]) <= best_move_gap, "{totals:?}");
        assert_eq!(admitted.placement.layers.iter().filter(|layer|
            matches!(layer.mode, LayerMode::Whole { gpu: 0, .. })).count(), 13);
        assert_eq!(admitted.placement.layers.iter().map(|layer| layer.mode).collect::<Vec<_>>(),
            admitted.solved.decisions.attention);
    }

    #[test]
    fn a_missing_physical_budget_is_refused_before_any_fit() {
        let recipe = recipe();
        assert!(recipe.admit(single(), Vec::new()).is_err());
        assert!(recipe.prepare(&Request { context: (512).into(), ..single() }).is_err());
    }

    #[test]
    fn mla_draft_load_staging_charges_bounded_step_at_draft_load_only() -> anyhow::Result<()> {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation::*};
        use cuteafd_loader_plan::formats::block_dspark::DsparkRotaryPlan;
        use cuteafd_loader_plan::formats::dflash::MlaDflashConfig;
        use cuteafd_loader_io::formats::mla::MlaGeometry;
        use cuteafd_core::coordinator_programs::MlaDraftKind;
        use cuteafd_core::MlaKvLayout;
        let step = cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64;
        let configs = [
            // lightseek h64 (5 taps -> 490 MiB full FC2 source)
            MlaDflashConfig { hidden_stream: Default::default(),
                mla: MlaGeometry { hidden: 7168, heads: 64, q_rank: 1536, kv_rank: 512, nope: 128, rope: 64, value: 128 },
                intermediate: 14336, eps: 1e-5, block: 8, group: 16, selector_rank: 256, selector_top_k: 16,
                taps: vec![19, 37, 55, 73, 91], vocab: 163840, mask_token: 163839, max_context: 262144,
                windows: vec![Some(4096), Some(4096), Some(4096), Some(4096), None],
                rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
                kind: MlaDraftKind::Dflash2, markov_rank: 0 },
            // RadixArk h96 (6 taps -> 588 MiB full FC2 source)
            MlaDflashConfig { hidden_stream: Default::default(),
                mla: MlaGeometry { hidden: 7168, heads: 96, q_rank: 1536, kv_rank: 512, nope: 128, rope: 64, value: 128 },
                intermediate: 14336, eps: 1e-5, block: 8, group: 16, selector_rank: 256, selector_top_k: 32,
                taps: vec![1, 19, 37, 55, 73, 91], vocab: 163840, mask_token: 163839, max_context: 262144,
                windows: vec![Some(1024); 5],
                rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
                kind: MlaDraftKind::CausalDflash2, markov_rank: 0 },
        ];
        for cfg in configs {
            let cap = GlmDraftCapacity::new(8, 8, cfg.block)?;
            let modes = [
                ("partial-fp8", cfg.runtime_layout(Fp8Only, cap, 8192, 16384, 188, 0, MlaKvLayout::Fp8)?, step),
                ("complete-fp8", cfg.complete_fp8_runtime_layout(cap, 8192, 16384, 188, 0, MlaKvLayout::Fp8)?, step),
                ("bf16-only", cfg.runtime_layout(Bf16Only, cap, 8192, 16384, 188, 0, MlaKvLayout::Fp8)?, 0),
            ];
            for (label, layout, expected_staging) in modes {
                let mut r = recipe();
                r.experts = None;
                r.arenas = vec![Arena { count: 0, peak: vec![0], resident: vec![0], weights: vec![0] }];
                r.draft = Some(draft_facts(&layout, PAGE_ROWS, r.maximum_pages, 0)?);
                let contract = r.prepare(&single())?;
                let selected = vec![0; contract.variables.len()];
                let min_pages = r.context / PAGE_ROWS;
                let facts = contract.facts(&selected, min_pages)?;
                let staging: Vec<_> = facts.allocations.iter()
                    .filter(|owner| owner.id == "draft.load_staging").collect();
                if expected_staging == 0 {
                    assert!(staging.is_empty(), "{label} should emit no device staging owner");
                } else {
                    assert_eq!(staging.len(), 1, "{label} should emit exactly one staging owner");
                    let owner = staging[0];
                    assert_eq!(owner.location, Location::coordinator(0));
                    assert_eq!(owner.bytes, expected_staging);
                    assert_eq!(owner.category, Category::Staging);
                    assert_eq!(owner.lifetime, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad });
                    assert!(owner.view.is_none());
                    assert!(!facts.resident_weights.iter().any(|w| w.id == "draft.load_staging"));
                    assert_eq!(expected_staging % SM120_ALLOCATION_GRANULARITY_BYTES, 0);
                }
                // Tight budget: fits resident + STEP_BYTES (would fail on dev's 490/588 MiB charge).
                let probe = evaluate(&facts, &[Budget { id: "gpu0".into(),
                    locations: vec![Location::coordinator(0)],
                    physical_bytes: 128 << 30, logical_bytes: 128 << 30, headroom: 0,
                    baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false } }])?;
                let at = |phase| probe.iter().find(|row| row.phase == phase).unwrap();
                let draft_load = at(Phase::DraftLoad);
                let ready = at(Phase::Ready);
                assert_eq!(draft_load.owned - ready.owned, expected_staging, "{label}");
                assert_eq!(draft_load.opaque, ready.opaque, "{label} STEP_BYTES must carry 0 B tail");
                let tight = draft_load.owned + draft_load.opaque;
                let req = Request { resident_weight_limit: Some(ResidentWeights(u64::MAX)), ..single() };
                let admitted = r.admit(req.clone(), budgets(&[(tight, tight)], 0, &[0], &[])?)?;
                assert_eq!(admitted.placement.pool_tokens, r.context, "{label} should admit at exact bounded DraftLoad peak");
                assert!(r.admit(req, budgets(&[(tight - 1, tight - 1)], 0, &[0], &[])?).is_err());
            }
        }
        Ok(())
    }

    /// Real 3 MiB unequal-GPU difference (the exact totals two RTX PRO 6000 cards in one host
    /// reported in #68, plus a wider gap): `KimiRecipe` plans both `layers` (even and odd MLA
    /// counts) and `context` cleanly across every MLA KV record without a page-domain error.
    #[test]
    fn unequal_gpus_plan_kimi_layers_and_context_cleanly() -> anyhow::Result<()> {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        let (first, second) = (101_396_774_912u64, 101_393_629_184u64);
        assert_eq!(first - second, 3 << 20);
        for kv in MlaKvLayout::ALL.iter().copied() {
            let record_bytes = kv.record_bytes() as u64;
            for placement in [AttentionPlacement::Layers, AttentionPlacement::Context] {
                for mla_layers in [23usize, 24] {
                    for totals in [[first, second], [second, first], [96 << 30, 80 << 30], [80 << 30, 96 << 30]] {
                        let label = format!("{kv} {placement} layers={mla_layers} totals={totals:?}");
                        let mut r = recipe();
                        r.gpus = 2;
                        r.hop_spec.terminal = cuteafd_loader_placement::placement::TerminalHome::Replicated;
                        r.placement = placement;
                        r.context = 262_144;
                        r.maximum_pages = 2_097_152 / PAGE_ROWS;
                        let mode = if placement == AttentionPlacement::Context {
                            LayerMode::ContextSplit
                        } else {
                            LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }
                        };
                        r.attention = vec![mode; mla_layers];
                        r.layer_attention = vec![ModeBytes { whole: 512 << 20, split: [256 << 20; 2] }; mla_layers];
                        let page_per_layer = PAGE_ROWS * record_bytes;
                        if placement == AttentionPlacement::Context {
                            r.records_per_page = vec![page_per_layer * mla_layers as u64 / 2; 2];
                            r.records_by_layer = vec![[page_per_layer / 2, page_per_layer / 2]; mla_layers];
                        } else {
                            r.records_per_page = vec![page_per_layer; 2];
                            r.records_by_layer = vec![[page_per_layer, 0]; mla_layers];
                        }
                        r.experts = None;
                        r.arenas = vec![Arena { count: 0, peak: vec![0; 2], resident: vec![0; 2], weights: vec![0; 2] }];
                        r.fixed = (0..2u8).map(|rank| FixedOwner {
                            rank, category: Category::Runtime, group: "kimi fixed".into(),
                            bytes: 32 << 30, weights: 16 << 30, lifetime: Lifetime::RESIDENT, basis: Basis::Exact,
                        }).collect();
                        let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(r.context, None, PAGE_ROWS);
                        pool_facts.memory = vec![cuteafd_loader_placement::placement::PoolMemory {
                            available_bytes: totals[0] + totals[1],
                            bytes_per_unit: mla_layers as u64 * page_per_layer,
                        }];
                        r.pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts)?;
                        r.maximum_pages = r.pool.maximum_tokens().div_ceil(PAGE_ROWS);
                        toy_weight_owners(&mut r);
                        let req = request(r.context, None, cuteafd_loader_placement::placement::Onboard::Auto,
                            r.prefill, Operation::Serving, ResidentWeights(u64::MAX), SparkReplyFormats::default());
                        let gpu_budgets = budgets(&[(totals[0], totals[0]), (totals[1], totals[1])], 2 << 30, &[0; 2], &[])?;
                        let admitted = r.admit(req, gpu_budgets)
                            .map_err(|e| anyhow::anyhow!("{label}: {e}"))?;
                        assert!(admitted.placement.pool_tokens >= r.context, "{label}: pool {}", admitted.placement.pool_tokens);
                        assert_eq!(admitted.placement.layers.len(), mla_layers, "{label}");
                        if placement == AttentionPlacement::Context {
                            assert!(admitted.placement.layers.iter().all(|l| l.mode == LayerMode::ContextSplit), "{label}");
                        } else {
                            assert!(admitted.placement.layers.iter().all(|l| matches!(l.mode, LayerMode::Whole { .. })), "{label}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn resolve_host_prefix_sizes_for_configured_context_not_compiled_maximum() -> anyhow::Result<()> {
        use crate::families::kimi_k3::config::KimiK3Config;
        let cfg = KimiK3Config::from_hf(&crate::families::kimi_k3::config::tests::release_config())?;
        let modes = vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; cfg.layers];
        let geometry = host_prefix_geometry_for_modes(
            &cfg, &modes, 1, cuteafd_core::MlaKvLayout::Fp8, false, None)?;
        let host_total = 183u64 << 30;
        let concurrency = 16;
        // Server builds Context::resolve(1_048_576, Some(49_152)) while plan builds
        // Context::resolve(49_152, Some(49_152)); both must yield the exact same quota below the 32 GiB cap.
        let plan_ctx = Context::resolve(49_152, Some(49_152));
        let server_ctx = Context::resolve(cfg.max_position as u64, Some(49_152));
        let auto_ctx = Context::resolve(cfg.max_position as u64, None);
        assert_eq!(plan_ctx.configured(), 49_152);
        assert_eq!(server_ctx.configured(), 49_152);
        assert_eq!(server_ctx.maximum, 1_048_576);
        assert_eq!(auto_ctx.configured(), 1_048_576);

        let plan_resolved = resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: None, prefix_entries: 20, context: plan_ctx, concurrency, host_total,
        })?;
        let server_resolved = resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: None, prefix_entries: 20, context: server_ctx, concurrency, host_total,
        })?;
        let auto_resolved = resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: None, prefix_entries: 20, context: auto_ctx, concurrency, host_total,
        })?;
        let chunk = geometry.chunk_bytes();
        let expected_cap = cuteafd_core::prefix::default_host_cache_bytes(host_total) / chunk * chunk;
        assert_eq!(plan_resolved, server_resolved);
        assert_eq!(auto_resolved.quota_bytes, expected_cap, "1M context hits the rounded 32 GiB auto cap");
        assert!(server_resolved.quota_bytes < auto_resolved.quota_bytes,
            "configured 49,152-token context ({}) must stay below 1M auto cap ({})",
            server_resolved.quota_bytes, auto_resolved.quota_bytes);
        // Zero entries or explicit 0 disable cleanly; undersized explicit refuses; tiny host auto-disables.
        assert_eq!(resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: Some(0), prefix_entries: 20, context: server_ctx, concurrency, host_total,
        })?.quota_bytes, 0);
        assert_eq!(resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: None, prefix_entries: 0, context: server_ctx, concurrency, host_total,
        })?.quota_bytes, 0);
        assert_eq!(resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: None, prefix_entries: 20, context: server_ctx, concurrency, host_total: 1 << 30,
        })?.quota_bytes, 0);
        assert!(resolve_host_prefix(geometry, HostPrefixRequest {
            explicit: Some(1), prefix_entries: 20, context: server_ctx, concurrency, host_total,
        }).is_err());
        Ok(())
    }
}
