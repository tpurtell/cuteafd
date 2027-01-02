//! Hy4 (`hy_v4_vl`) physical owners for the shared contract planner (#2550).
//!
//! One `Recipe` over `placement::planner::solve_prepared` shared by
//! `cuteafd plan --layout` and `serve-hy4`:
//! - packed target arena per coordinator GPU (globals + 78 layers, split or whole),
//! - optional RTX routed-expert onboarding arena per prefix count (whole on 1 GPU,
//!   TP2 halves on 2 GPUs; 77 MoE layers x 256 x 3 EXL3 K4 MUL1),
//! - Spark experts + owners + runtime residual + SM121 arena page tables when remote,
//! - 78 DSA MLA layers' paged KV + 21 full IndexCache layers' index K cache (linear
//!   curve in pages; zero SWA rings, zero pending state, zero prefix marks, zero Engram),
//! - packed rank & per-wave scratch arenas, FP32 vocabulary head workspace, TP2
//!   PeerExchange & ContextExchange, canonical `graph reserve`, loaded code, stream slabs,
//!   selector, and host prefix quota.
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;

use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::placement::{
    plan_hops, residual_homes, AttentionClass, AttentionPlacement, ExecutorModes, ExpertHome,
    ExpertRange, FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, Placement, PoolLimits,
    ResidentWeights, TerminalHome, Tp2Range,
};
use crate::{families::hy4::execution::hy4_context_buffers, families::hy4::execution::hy4_peer_slot_sizes, families::hy4::execution::wave_metadata_layout_for_rank, families::hy4::execution::CacheLayout, families::hy4::execution::ContextStagingLayout, families::hy4::execution::IndexTopkScratch, families::hy4::execution::SharedScratchLayout, families::hy4::execution::WaveScratchLayout, families::hy4::execution::HOST_TAIL_BYTES};
use crate::families::hy4::weight_layout::CoordinatorWeights;
use crate::families::hy4::Hy4Config;
use cuteafd_core::MlaKvLayout;
use crate::families::hy4_common::PAGE_ROWS;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

pub const LANES: u64 = 1;
pub const DECODE_ROWS: u32 = 64;
pub const WIDE_DECODE_ROWS: u32 = 128;
const WHOLE: LayerMode = LayerMode::Whole {
    gpu: 0,
    ffn: FfnMode::Owner,
};

/// Supported coordinator attention placements for Hy4:
/// - `context` (default on 2 GPUs): context-split DSA across all 78 layers
///   (page-parity KV + IndexCache across GPUs, zero KV replication).
/// - `heads`: explicit opt-in head-split across both GPUs (replicates KV + IndexCache).
pub use cuteafd_loader_placement::placement::executor_modes::HY4;

pub fn layer_modes(cfg: &Hy4Config, gpus: usize, placement: AttentionPlacement) -> Vec<LayerMode> {
    if gpus == 1 {
        return vec![WHOLE; cfg.layers];
    }
    let cut = cfg.layers.div_ceil(2);
    (0..cfg.layers)
        .map(|layer| match placement {
            AttentionPlacement::Heads => LayerMode::HeadSplit,
            AttentionPlacement::Context => LayerMode::ContextSplit,
            AttentionPlacement::Layers => LayerMode::Whole {
                gpu: u8::from(layer >= cut),
                ffn: FfnMode::Owner,
            },
        })
        .collect()
}

pub fn planned_budget(gpu: u8, physical: u64, logical: u64, context: u64) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes: physical,
        logical_bytes: logical,
        baseline: Baseline::Forecast {
            occupied: context,
            source: "CUDA context and modules on the coordinator GPU".into(),
            assumed: true,
        },
        headroom: cuteafd_loader_placement::placement::reserve::gpu("hy4"),
    }
}

pub fn measured_budget(gpu: u8, physical: u64, logical: u64, free: u64) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes: physical,
        logical_bytes: logical,
        baseline: Baseline::Sampled {
            free,
            phase: Phase::Load,
            source: "Hy4 pre-weight CUDA sample".into(),
        },
        headroom: cuteafd_loader_placement::placement::reserve::gpu("hy4"),
    }
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("Hy4 component contract: {detail}"))
}

fn refusal(error: anyhow::Error) -> Refusal {
    invalid(format!("{error:#}"))
}

fn buffer(
    id: impl Into<String>,
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    category: Category,
    group: &str,
    maximum: u64,
) -> Option<Component> {
    (bytes > 0).then(|| {
        Component::allocation(
            Allocation::buffer(id, location, bytes, lifetime, category, group),
            ByteCurve::fixed(bytes, maximum),
            false,
            maximum,
        )
    })
}

fn allowance(
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    source: String,
    assumed: bool,
    maximum: u64,
) -> Option<Component> {
    (bytes > 0).then(|| Component {
        activation: Activation::always(),
        bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::Allowance(Allowance {
            location,
            bytes,
            lifetime,
            source,
            assumed,
        }),
    })
}

fn physical_allowance(
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    source: String,
    assumed: bool,
    maximum: u64,
) -> Option<Component> {
    (bytes > 0).then(|| Component {
        activation: Activation::always(),
        bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::PhysicalAllowance(Allowance {
            location,
            bytes,
            lifetime,
            source,
            assumed,
        }),
    })
}

fn with(mut components: Vec<Component>, activation: &Activation) -> Vec<Component> {
    for component in &mut components {
        component.activation = activation.clone();
    }
    components
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBacking {
    pub gpu: usize,
    pub layers: Vec<usize>,
    pub arena: WeightArenaLayout,
    pub workspace: Vec<(String, u64)>,
    pub tp2_rows: Option<cuteafd_loader_placement::serving_capacity::OwnerTp2Rows>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalPackage {
    Installed { backings: Vec<Vec<LocalBacking>> },
    Missing(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkCharge {
    pub experts: u64,
    pub owners: u64,
    pub runtime: u64,
}

#[derive(Debug, Clone)]
pub struct Hy4Inputs {
    pub cfg: Hy4Config,
    pub kv_format: MlaKvLayout,
    pub gpus: usize,
    pub spark_ranks: usize,
    pub context: Context,
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
    pub prefill: PrefillShape,
    pub decode_rows: u32,
    pub sequences: u64,
    /// Device mark slots: a BMS launch's positional marks (its open pages); 0 otherwise.
    pub prefix_mark_slots: usize,
    pub targets: Vec<CoordinatorWeights>,
    /// Whether the installed SM120 manifest exports fused MUL1 decode for the target `lm_head`.
    pub fused_mul1_head: bool,
    /// Private qualification only, independent of head and draft.
    pub target_prefill: Option<crate::families::hy4_common::prefill::TargetPrefill>,
    pub target_mount_load: cuteafd_loader_placement::shared::dense_read::MountLoad,
    pub draft: Option<crate::families::hy4::draft::Admission>,
    pub index_topk: IndexTopkScratch,
    pub placement: AttentionPlacement,
    pub modes: Vec<LayerMode>,
    pub routed: Vec<usize>,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub local: LocalPackage,
    pub spark: Vec<Vec<SparkCharge>>,
    pub links: Vec<cuteafd_loader_placement::placement::PreparedSparkLink>,
    pub budgets: Vec<Budget>,
    pub code: Vec<u64>,
    pub graph_reserve: Vec<u64>,
    pub host_prefix: serving::HostPrefixOwners,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Bundled 40-layer ViT owner candidates; None when VISION=off or no vision_config.
    pub vision: Option<cuteafd_loader_plan::placement::still_encoder::StillEncoder>,
    /// True ONLY when `KV_TIER=spark|spark-ddr5` requires 4 KiB dma-buf exportable KV pools
    /// (`DMABUF_AFFINE_OVERALLOC_BYTES` per KV backing, `other_bytes == 0`; `false` when `off`).
    pub dmabuf_kv: bool,
}

#[derive(Debug, Clone)]
pub struct AdmittedHy4 {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    pub onboard: usize,
}

impl AdmittedHy4 {
    pub fn host_ledger(
        &self,
        quota: u64,
    ) -> Result<cuteafd_core::memory_layout::HostLayout, Refusal> {
        use cuteafd_core::memory_layout::{Basis, HostLayout, Item, ItemLifetime};
        let budget = self
            .solved
            .budgets
            .iter()
            .find(|b| b.locations.contains(&Location::HOST))
            .ok_or_else(|| invalid("missing host budget"))?;
        let available = budget.available()?;
        let peak = self
            .solved
            .phases
            .iter()
            .filter(|p| p.budget == budget.id)
            .map(|p| p.owned + p.opaque)
            .max()
            .unwrap_or(0);
        let mut items = self.solved.items(Location::HOST)?;
        items.extend(self.solved.items(Location::PINNED)?);
        items.retain(|item| item.group != "host prefix cache");
        let ready = items.iter().map(|i| i.bytes).sum::<u64>() + quota;
        if peak > ready {
            items.push(
                Item::new(
                    Category::Staging,
                    "load phase above retained host owners",
                    "",
                    peak - ready,
                    Basis::Exact,
                )
                .with_lifetime(ItemLifetime::ReadyResident),
            );
        }
        Ok(HostLayout {
            total_bytes: budget.physical_bytes,
            available_bytes: available,
            reserve_bytes: budget.headroom,
            host_budget_bytes: quota,
            resident_bytes: peak.saturating_sub(quota),
            deferred_bytes: 0,
            headroom_bytes: available.saturating_sub(peak),
            shortfall_bytes: peak.saturating_sub(available),
            items,
        })
    }
}

pub fn request(
    context: Context,
    pool: Option<u64>,
    onboard: cuteafd_loader_placement::placement::Onboard,
    prefill: PrefillShape,
    operation: Operation,
    resident_weight_limit: Option<ResidentWeights>,
    replies: SparkReplyFormats,
) -> Request {
    Request {
        context,
        pool: cuteafd_loader_placement::placement::PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard {
            cuteafd_loader_placement::placement::Onboard::Auto => Pin::Auto,
            cuteafd_loader_placement::placement::Onboard::Layers(count) => Pin::Exact(count as u64),
        },
        prefill: Pin::Exact(prefill),
        operation,
        resident_weight_limit,
        spark_reply_formats: replies,
    }
}

pub fn spark_link(
    gpu: u8,
    ranks: usize,
    prefill: PrefillShape,
    replies: SparkReplyFormats,
) -> Result<Vec<cuteafd_loader_placement::placement::PreparedSparkLink>, Refusal> {
    use cuteafd_loader_placement::{placement::PreparedSparkLink, placement::SparkEndpointOwners, placement::SparkIntakeCandidates};
    if ranks == 0 {
        return Ok(Vec::new());
    }
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks).map_err(invalid)?;
    Ok(vec![PreparedSparkLink::endpoint(
        "hy4.spark",
        gpu,
        SparkEndpointOwners {
            ranks,
            geometry: cuteafd_core::ExpertGeometry::HY4,
            endpoint: cuteafd_core::SparkEndpoint {
                ring_depth: None,
                capacity: u32::try_from(prefill.rows)
                    .map_err(|_| Refusal::Overflow("Hy4 transport rows"))?,
                ingress: cuteafd_core::SparkIngress::Fp8K32,
                partial_reply_bytes: None,
            },
            rings,
        },
        usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Hy4 transport waves"))?,
        true,
        true,
        SparkIntakeCandidates::Probed,
        replies.prefill(false),
        Lifetime::TARGET,
    )?])
}

impl Hy4Inputs {
    pub fn page_rows(&self) -> u64 {
        if self.modes.iter().any(|m| *m == LayerMode::ContextSplit) {
            2 * PAGE_ROWS as u64
        } else {
            PAGE_ROWS as u64
        }
    }

    pub fn maximum_pages(&self) -> u64 {
        self.pool.maximum_tokens().div_ceil(self.page_rows())
    }

    fn rank_owned_cache_layers(&self, gpu: usize) -> Result<(usize, usize), Refusal> {
        let mut owned_kv = 0usize;
        let mut owned_full_idx = 0usize;
        for (layer, &mode) in self.modes.iter().enumerate() {
            let owns = match mode {
                LayerMode::Whole { gpu: owner, .. } => {
                    let owner = usize::from(owner);
                    if owner >= self.gpus {
                        return Err(invalid("Hy4 LayerMode::Whole owner GPU out of range"));
                    }
                    owner == gpu
                }
                LayerMode::HeadSplit | LayerMode::ContextSplit => true,
            };
            if !owns {
                continue;
            }
            owned_kv += 1;
            if self.cfg.is_full_indexer(layer) {
                owned_full_idx += 1;
            }
        }
        Ok((owned_kv, owned_full_idx))
    }

    /// Exact homogeneous single-GPU `#1519` KV vault component specs (`(group_banks, KvBankPage)`)
    /// matching `PrefixFamilyPageMapper::from_family_with_devices` 1-to-1 across 1x RTX, 2x RTX
    /// ContextSplit (Parity), 2x RTX Heads (Uniform), and 2x RTX Layers (Uniform per-GPU split).
    pub fn spark_kv_components(
        &self,
    ) -> Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>, Refusal> {
        if !(1..=2).contains(&self.gpus) || self.modes.len() != self.cfg.layers {
            return Err(invalid(
                "Hy4 Spark KV component layout requires valid GPU count and layer modes",
            ));
        }
        let context_split = self.modes.iter().any(|m| *m == LayerMode::ContextSplit);
        if context_split
            && (self.gpus != 2 || !self.modes.iter().all(|m| *m == LayerMode::ContextSplit))
        {
            return Err(invalid(
                "Hy4 ContextSplit must apply uniformly to all layers on 2 GPUs",
            ));
        }
        let cache = CacheLayout::new(
            self.kv_format,
            self.cfg.layers,
            self.cfg.index_cache.full_count(),
        )
        .map_err(refusal)?;
        let kv_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: cache.kv_page_bytes as u64,
            records_per_page: PAGE_ROWS as u64,
            record_bytes: (cache.kv_page_bytes / PAGE_ROWS) as u64,
            format_version: 1,
            bms: None,
        };
        let idx_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: cache.index_page_bytes as u64,
            records_per_page: PAGE_ROWS as u64,
            record_bytes: (cache.index_page_bytes / PAGE_ROWS) as u64,
            format_version: 1,
            bms: None,
        };
        // Under 1x RTX (Uniform) or 2x RTX ContextSplit (Parity), each physical page lives wholly
        // on 1 GPU (even pages on GPU 0, odd pages on GPU 1 under Parity, each owning all layers).
        // Under 2x RTX Heads or Layers (Uniform), each logical page carries segments from GPU 0
        // and GPU 1, so the mapper creates one homogeneous component group per `(gpu, page_bytes)`
        // using each GPU's actual owned KV and full-indexer layer counts.
        let gpu_count = if context_split { 1 } else { self.gpus };
        let mut groups: Vec<(usize, cuteafd_core::remote_arena::KvBankPage, u32)> = Vec::new();
        let mut push_group = |gpu: usize,
                              page: cuteafd_core::remote_arena::KvBankPage,
                              banks: usize|
         -> Result<(), Refusal> {
            if banks == 0 {
                return Ok(());
            }
            let banks_u32 = u32::try_from(banks)
                .map_err(|_| Refusal::Overflow("Hy4 Spark KV group_banks"))?;
            if let Some((_, _, existing)) = groups
                .iter_mut()
                .find(|(g, p, _)| *g == gpu && p.page_bytes == page.page_bytes)
            {
                *existing = existing
                    .checked_add(banks_u32)
                    .ok_or(Refusal::Overflow("Hy4 Spark KV group_banks"))?;
            } else {
                groups.push((gpu, page, banks_u32));
            }
            Ok(())
        };
        for gpu in 0..gpu_count {
            let (owned_kv, owned_full_idx) = self.rank_owned_cache_layers(gpu)?;
            push_group(gpu, kv_page, owned_kv)?;
            push_group(gpu, idx_page, owned_full_idx)?;
        }
        Ok(groups
            .into_iter()
            .map(|(_, page, banks)| (banks, page))
            .collect())
    }

    fn head_gpu(&self) -> u8 {
        if self
            .modes
            .iter()
            .all(|m| matches!(m, LayerMode::HeadSplit | LayerMode::ContextSplit))
        {
            0
        } else {
            (self.gpus - 1) as u8
        }
    }

    fn hop_spec(&self) -> HopSpec {
        let terminal = if self.modes.iter().all(|m| matches!(m, LayerMode::Whole { .. })) {
            TerminalHome::AttentionOwner
        } else {
            TerminalHome::Head
        };
        HopSpec {
            storage: HopStorage::ReceiveSlots,
            row_bytes: (self.cfg.hc_mult * self.cfg.hidden * 2) as u64,
            rows: self.prefill.rows.max(u64::from(self.decode_rows)),
            lanes: LANES,
            entry_gpu: 0,
            head_gpu: self.head_gpu(),
            terminal,
        }
    }

    pub fn counts(&self) -> Vec<usize> {
        (0..=self.routed.len()).collect()
    }

    pub fn admit(&self, request: Request) -> Result<AdmittedHy4, Refusal> {
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(request, self.budgets.clone(), self,
            &self.pool, "Hy4")?;
        let placement = self.execution(&solved)?;
        let onboard = placement.onboard_layers;
        Ok(AdmittedHy4 {
            placement,
            solved,
            onboard,
        })
    }

    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = self.modes.clone();
        if solved.decisions.attention != modes
            || solved.decisions.prefill != self.prefill
            || solved.decisions.lanes != LANES
        {
            return Err(invalid("resolved execution differs from prepared facts"));
        }
        let local: Vec<usize> = solved
            .decisions
            .onboard_layers
            .iter()
            .flatten()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let count = local.len();
        if local != self.routed[..count] {
            return Err(invalid("resolved onboarding is not the declared ordered prefix"));
        }
        let pair = self.gpus == 2;
        let peaks = self.arena_bytes(count)?;
        let layers = modes
            .iter()
            .enumerate()
            .map(|(layer, &mode)| LayerAssignment {
                mode,
                experts: if self.cfg.dense_layer[layer] {
                    ExpertHome::Dense
                } else if local.contains(&layer) {
                    if pair {
                        ExpertHome::RtxTp2
                    } else {
                        ExpertHome::RtxWhole { gpu: 0 }
                    }
                } else {
                    ExpertHome::Spark
                },
            })
            .collect();
        let tp2 = (pair && count > 0).then(|| Tp2Range {
            first: local[0],
            layers: count,
            peak_bytes: peaks,
        });
        let expert_ranges = (0..self.gpus)
            .map(|gpu| {
                if pair || count == 0 {
                    ExpertRange {
                        first: 0,
                        layers: 0,
                        peak_bytes: 0,
                    }
                } else {
                    ExpertRange {
                        first: local[0],
                        layers: count,
                        peak_bytes: peaks[gpu],
                    }
                }
            })
            .collect();
        let spec = self.hop_spec();
        let residual = residual_homes(&modes, &spec).map_err(invalid)?;
        let hops = plan_hops(&modes, &spec).map_err(invalid)?;
        let attention = if pair {
            self.placement
        } else {
            AttentionPlacement::Heads
        };
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![(AttentionClass::Mla, attention)],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers,
            movables: Vec::new(),
            expert_ranges,
            residual,
            hops,
            tp2,
            draft_experts: None,
            items: (0..self.gpus)
                .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<_, _>>()?,
        };
        HY4.check(&placement).map_err(invalid)?;
        Ok(placement)
    }

    fn arena_bytes(&self, count: usize) -> Result<[u64; 2], Refusal> {
        let mut out = [0u64; 2];
        if count == 0 {
            return Ok(out);
        }
        let LocalPackage::Installed { backings } = &self.local else {
            return Err(invalid("onboarded layers require installed Hy4 RTX expert backings"));
        };
        for backing in backings
            .get(count)
            .ok_or_else(|| invalid("missing onboarding prefix"))?
        {
            let ws = backing
                .workspace
                .iter()
                .try_fold(0u64, |sum, (_, b)| sum.checked_add(*b))
                .ok_or(Refusal::Overflow("Hy4 expert workspace"))?;
            out[backing.gpu] = out[backing.gpu]
                .checked_add(backing.arena.bytes() as u64)
                .and_then(|v| v.checked_add(ws))
                .ok_or(Refusal::Overflow("Hy4 local expert bytes"))?;
        }
        Ok(out)
    }

    /// A BMS launch's owners on `gpu` holding `layers` DSA layers (RFC #402 C4, C6, C8): the
    /// open-page staging, the seal list, the writer operands with their pinned uploads, and the
    /// positional marks of its open pages.
    fn bms_owners(&self, gpu: usize, layers: usize, rows: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let waves = usize::try_from(self.prefill.waves).map_err(|_| Refusal::Overflow("Hy4 waves"))?;
        let owners = crate::families::hy4_bms::BmsOwners::new("hy4", gpu, layers, self.sequences as usize,
            self.decode_rows as usize, rows, waves).map_err(refusal)?;
        let marks = (owners.staging.mark_segment().bytes() as u64).checked_mul(self.prefix_mark_slots as u64)
            .ok_or(Refusal::Overflow("Hy4 BMS prefix marks"))?;
        Ok([
            buffer(crate::families::hy4_bms::BmsOwners::staging_id("hy4", gpu), location, owners.staging_bytes().map_err(refusal)?,
                Lifetime::TARGET, Category::Kv, cuteafd_core::KV_BMS_STAGING_OWNER, maximum),
            buffer(crate::families::hy4_bms::BmsOwners::seal_list_id("hy4", gpu), location, owners.seal_bytes().map_err(refusal)?,
                Lifetime::TARGET, Category::Kv, cuteafd_core::KV_BMS_SEAL_LIST_OWNER, maximum),
            buffer(crate::families::hy4_bms::BmsOwners::seal_upload_id("hy4", gpu), Location::PINNED,
                owners.seal_bytes().map_err(refusal)?, Lifetime::TARGET, Category::Staging, "BMS seal list upload", maximum),
            buffer(owners.operands.id(), location, owners.operands.bytes() as u64, Lifetime::TARGET, Category::Workspace,
                "BMS writer latent, RoPE and staging slots", maximum),
            buffer(owners.uploads.id(), Location::PINNED, owners.uploads.bytes() as u64, Lifetime::TARGET, Category::Staging,
                "BMS staging-slot uploads", maximum),
            buffer(format!("hy4.cache.{gpu}.marks"), location, marks, Lifetime::TARGET, Category::Prefix,
                "exact retained BMS open-page prefix marks", maximum),
        ].into_iter().flatten().chain(self.gathered_seal_owners(gpu, &owners, maximum)?).collect())
    }

    /// A ContextSplit rank's second seal list, over its gathered-prefill staging (#483).
    fn gathered_seal_owners(&self, gpu: usize, owners: &crate::families::hy4_bms::BmsOwners, maximum: u64)
        -> Result<Vec<Component>, Refusal> {
        use crate::families::hy4_bms::BmsOwners;
        if !self.modes.iter().any(|m| *m == LayerMode::ContextSplit) { return Ok(Vec::new()); }
        let bytes = owners.seal_bytes().map_err(refusal)?;
        Ok([
            buffer(BmsOwners::gathered_seal_list_id("hy4", gpu), Location::coordinator(gpu as u8), bytes, Lifetime::TARGET,
                Category::Kv, cuteafd_core::KV_BMS_SEAL_LIST_OWNER, maximum),
            buffer(BmsOwners::gathered_seal_upload_id("hy4", gpu), Location::PINNED, bytes, Lifetime::TARGET,
                Category::Staging, "BMS seal list upload", maximum),
        ].into_iter().flatten().collect())
    }

    fn rank_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let cfg = &self.cfg;
        let rows = usize::try_from(self.prefill.rows)
            .map_err(|_| Refusal::Overflow("Hy4 prefill rows"))?;
        let capacity_rows = rows.max(self.decode_rows as usize);
        let mut out = Vec::new();

        let target = self
            .targets
            .get(gpu)
            .ok_or_else(|| invalid("missing target arena"))?;
        out.extend(target.weight_components(maximum)?);
        if let Some(draft) = &self.draft {
            if let Some(local) = draft.rank(gpu) {
                out.extend(weight_arena_components(
                    &local.weights.arena,
                    location,
                    Lifetime::RESIDENT,
                    maximum,
                    MemoryKind::DrafterWeights,
                )?);
                let ws_id = local.workspace.id().to_owned();
                let ws_bytes = local.workspace.bytes() as u64;
                out.extend(buffer(
                    ws_id.clone(),
                    location,
                    ws_bytes,
                    Lifetime::TARGET,
                    Category::Drafter,
                    "DFly2 proposal workspace",
                    maximum,
                ));
                if ws_bytes > 0 {
                    out.extend(exact_owner_tail(
                        format!("{ws_id}.tail"),
                        ws_id,
                        location,
                        Lifetime::TARGET,
                        vec![ws_bytes],
                        maximum,
                    )?);
                }
                let trellis_id = crate::families::hy4::draft::trellis_id(gpu, draft.tp);
                let trellis_bytes = local.trellis_bytes as u64;
                out.extend(buffer(
                    trellis_id.clone(),
                    location,
                    trellis_bytes,
                    Lifetime::TARGET,
                    Category::Drafter,
                    "DFly2 serialized K8 projection",
                    maximum,
                ));
                if trellis_bytes > 0 {
                    out.extend(exact_owner_tail(
                        format!("{trellis_id}.tail"),
                        trellis_id,
                        location,
                        Lifetime::TARGET,
                        vec![trellis_bytes],
                        maximum,
                    )?);
                }
                let mount_life = Lifetime {
                    first: Phase::DraftLoad,
                    last: Phase::DraftLoad,
                };
                for (i, &bytes) in local.conversion_requests.iter().enumerate() {
                    let mount_id = if draft.tp == 1 {
                        format!("hy4/dfly2/kv-b-mount/{i}")
                    } else {
                        format!("hy4/dfly2/kv-b-mount/gpu{gpu}/{i}")
                    };
                    out.extend(buffer(
                        mount_id.clone(),
                        location,
                        bytes,
                        mount_life,
                        Category::Staging,
                        "DFly2 absorbed KV-B conversion",
                        maximum,
                    ));
                    if bytes > 0 {
                        out.extend(exact_owner_tail(
                            format!("{mount_id}.tail"),
                            mount_id,
                            location,
                            mount_life,
                            vec![bytes],
                            maximum,
                        )?);
                    }
                }
            }
        }
        if !target.core.is_empty() {
            out.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(
                gpu as u8, maximum,
            ));
        }
        let chain_rows = if let Some(prefill) = &self.target_prefill {
            let (chain_rows, slot) = prefill.admit_rank(
                &target.core, !target.fp8.is_empty(), self.gpus, rows as usize, self.decode_rows as usize,
            ).map_err(refusal)?;
            for (owner, bytes) in slot.owners {
                out.extend(buffer(
                    format!("hy4.target.{gpu}.native_scratch.{owner}"),
                    location,
                    bytes as u64,
                    Lifetime::TARGET,
                    Category::Workspace,
                    "Hy4 target MUL1 prefill",
                    maximum,
                ));
            }
            chain_rows
        } else { capacity_rows };
        if let Some(scratch) = target.native_core_scratch(chain_rows).map_err(refusal)? {
            out.extend(buffer(
                format!("hy4.target.{gpu}.native_scratch"),
                location,
                scratch.packed_bytes().map_err(refusal)? as u64,
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4 native compact-core scratch",
                maximum,
            ));
        }
        if let Some(head_scratch) = target
            .native_head_scratch_with_mul1(capacity_rows.min(DECODE_ROWS as usize), self.fused_mul1_head)
            .map_err(refusal)?
        {
            if head_scratch.is_mul1_fused() {
                for (&owner, &bytes) in &head_scratch.extents {
                    out.extend(buffer(
                        format!("hy4.target.{gpu}.native_head_scratch.{owner}"),
                        location,
                        bytes as u64,
                        Lifetime::TARGET,
                        Category::Workspace,
                        "Hy4 native compact-head scratch",
                        maximum,
                    ));
                }
            } else {
                out.extend(buffer(
                    format!("hy4.target.{gpu}.native_head_scratch"),
                    location,
                    head_scratch.packed_bytes().map_err(refusal)? as u64,
                    Lifetime::TARGET,
                    Category::Workspace,
                    "Hy4 native compact-head scratch",
                    maximum,
                ));
            }
        }
        if target.has_bf16_head() {
            out.extend(buffer(
                format!("hy4.head.{gpu}.workspace"),
                location,
                cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64,
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4 FP32 vocabulary head cuBLAS workspace",
                maximum,
            ));
        }

        // Contiguous multi-layer DSA KV (78 layers) and IndexCache (21 full layers only)
        // matching `Hy4CacheRank`.
        let (owned_kv, owned_full_idx) = self.rank_owned_cache_layers(gpu)?;
        let cache = CacheLayout::new(self.kv_format, owned_kv, owned_full_idx).map_err(refusal)?;
        let dmabuf_pad = if self.dmabuf_kv {
            cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
        } else {
            0
        };
        if owned_kv > 0 {
            let kv_page = (owned_kv as u64)
                .checked_mul(cache.kv_page_bytes as u64)
                .ok_or(Refusal::Overflow("Hy4 DSA KV page"))?;
            let kv_first = kv_page
                .checked_add(dmabuf_pad)
                .ok_or(Refusal::Overflow("Hy4 DSA KV dmabuf pad"))?;
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("hy4.cache.{gpu}.dsa_kv"),
                    location,
                    kv_first,
                    Lifetime::TARGET,
                    Category::Kv,
                    "DSA MLA paged KV records",
                ),
                ByteCurve::linear_rounded(
                    kv_first,
                    kv_page,
                    maximum,
                    SM120_ALLOCATION_GRANULARITY_BYTES,
                ),
                false,
                maximum,
            ));
            out.extend(buffer(
                format!("hy4.cache.{gpu}.host_tail"),
                location,
                HOST_TAIL_BYTES as u64,
                Lifetime::TARGET,
                Category::Prefix,
                "Hy4 mark-less host prefix tail scratch",
                maximum,
            ));
        }
        if owned_full_idx > 0 {
            let idx_page = (owned_full_idx as u64)
                .checked_mul(cache.index_page_bytes as u64)
                .ok_or(Refusal::Overflow("Hy4 DSA index page"))?;
            let idx_first = idx_page
                .checked_add(dmabuf_pad)
                .ok_or(Refusal::Overflow("Hy4 DSA index dmabuf pad"))?;
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("hy4.cache.{gpu}.dsa_index"),
                    location,
                    idx_first,
                    Lifetime::TARGET,
                    Category::Kv,
                    "DSA IndexCache per-token key cache (full layers only)",
                ),
                ByteCurve::linear_rounded(
                    idx_first,
                    idx_page,
                    maximum,
                    SM120_ALLOCATION_GRANULARITY_BYTES,
                ),
                false,
                maximum,
            ));
        }

        if self.kv_format.is_bms() && owned_kv > 0 {
            out.extend(self.bms_owners(gpu, owned_kv, capacity_rows, maximum)?);
        }

        // Packed rank scratch arena + packed per-wave scratch arenas (with per-wave IndexCache selection).
        let context_split = self.modes.iter().any(|m| *m == LayerMode::ContextSplit);
        let max_seq_pages = usize::try_from(self.context.maximum)
            .map_err(|_| Refusal::Overflow("Hy4 context pages"))?
            .div_ceil(PAGE_ROWS)
            .max(16);
        let local_vocab = cfg.vocab_size / self.gpus;
        let shared = SharedScratchLayout::new(
            cfg,
            gpu,
            self.gpus,
            capacity_rows,
            self.decode_rows as usize,
            local_vocab,
            context_split,
            self.index_topk,
        )
        .map_err(refusal)?;
        out.extend(buffer(
            SharedScratchLayout::arena_id(gpu),
            location,
            shared.arena.bytes() as u64,
            Lifetime::TARGET,
            Category::Workspace,
            "Hy4 packed rank scratch arena",
            maximum,
        ));
        for slot in 0..usize::try_from(self.prefill.waves)
            .map_err(|_| Refusal::Overflow("Hy4 waves"))?
        {
            let wave = WaveScratchLayout::new_with_context(
                cfg,
                gpu,
                slot,
                self.gpus,
                capacity_rows,
                max_seq_pages,
                self.sequences as usize,
                context_split,
            )
            .map_err(refusal)?;
            out.extend(buffer(
                WaveScratchLayout::arena_id(gpu, slot),
                location,
                wave.arena.bytes() as u64,
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4 packed wave scratch arena",
                maximum,
            ));
            if gpu == 0 || context_split {
                let host =
                    wave_metadata_layout_for_rank(gpu, slot, &wave.arena).map_err(refusal)?;
                out.extend(buffer(
                    host.id(),
                    Location::PINNED,
                    host.bytes() as u64,
                    Lifetime::TARGET,
                    Category::Staging,
                    "hy4/wave-metadata",
                    maximum,
                ));
            }
        }

        if self.gpus == 2 {
            let peer_rows = capacity_rows.max(
                self.draft
                    .as_ref()
                    .filter(|d| d.tp == 2)
                    .map_or(0, |d| d.draft_rows()),
            );
            let sizes = hy4_peer_slot_sizes(cfg, peer_rows);
            let peer = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                sizes.len(),
                sizes[1],
                cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
            )
            .map_err(refusal)?;
            for (name, bytes) in [
                ("peer.recv.0", sizes[0].max(256) as u64),
                ("peer.recv.1", sizes[1].max(256) as u64),
                ("peer.control", peer.control_bytes as u64),
                ("peer.progress", peer.progress_bytes as u64),
                ("peer.abort", 256),
            ] {
                out.extend(buffer(
                    format!("hy4.peer.{gpu}.{name}"),
                    location,
                    bytes,
                    Lifetime::TARGET,
                    Category::Transport,
                    "Hy4 TP2 peer exchange",
                    maximum,
                ));
            }
            if context_split {
                let ctx_bytes = cuteafd_loader_placement::placement::ContextExchangeLayout::new(&hy4_context_buffers(
                    cfg,
                    self.decode_rows as usize,
                ))
                .bytes()
                .ok_or(Refusal::Overflow("Hy4 ContextSplit exchange"))?;
                out.extend(buffer(
                    format!("hy4.context_exchange.{gpu}"),
                    location,
                    ctx_bytes,
                    Lifetime::TARGET,
                    Category::Transport,
                    "Hy4 ContextSplit exchange",
                    maximum,
                ));
                let staging = ContextStagingLayout::new(cfg, self.kv_format, gpu, max_seq_pages)
                    .map_err(refusal)?;
                out.extend(buffer(
                    ContextStagingLayout::arena_id(gpu),
                    location,
                    staging.arena.bytes() as u64,
                    Lifetime::TARGET,
                    Category::Workspace,
                    "Hy4 ContextSplit prefill staging",
                    maximum,
                ));
            }
        }

        // Canonical graph reserve, loaded code, and driver stream slabs.
        out.extend(allowance(
            location,
            self.graph_reserve[gpu],
            Lifetime {
                first: Phase::Warmup,
                last: Phase::Growth,
            },
            cuteafd_loader_placement::placement::graph_reserve::source(&format!("hy4.graphs.{gpu}")),
            true,
            maximum,
        ));
        out.extend(physical_allowance(
            location,
            self.code[gpu],
            Lifetime::RESIDENT,
            "Hy4 loaded program code (estimated module residency)".into(),
            true,
            maximum,
        ));
        let peak_streams = 1 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64 + 1;
        out.extend(physical_allowance(
            location,
            cuda_stream_slab_bytes(peak_streams)?,
            Lifetime::RESIDENT,
            format!("hy4/driver-stream-slabs/gpu{gpu} ({peak_streams} peak live streams)"),
            false,
            maximum,
        ));
        Ok(out)
    }
}

impl Recipe for Hy4Inputs {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        let maximum = self.maximum_pages();
        if !(1..=2).contains(&self.gpus)
            || self.spark_ranks > 8
            || maximum == 0
            || maximum == u64::MAX
            || request.context.maximum != self.context.maximum
            || self.targets.len() != self.gpus
            || self.modes.len() != self.cfg.layers
            || self.graph_reserve.len() != self.gpus
            || self.code.len() != self.gpus
            || self.spark.len() != self.routed.len() + 1
            || self.prefill.rows == 0
            || self.prefill.waves == 0
            || !(1..=WIDE_DECODE_ROWS).contains(&self.decode_rows)
            || self.sequences > u64::from(DECODE_ROWS)
            || self.sequences > u64::from(self.decode_rows)
            || self.sequences == 0
        {
            return Err(invalid("invalid extent or empty domain"));
        }
        let pair = self.gpus == 2;
        let head = self.head_gpu();
        let mut components = Vec::new();
        for gpu in 0..self.gpus {
            components.extend(self.rank_owners(gpu, maximum)?);
        }
        if let Some(geometry) = &self.expert_usage {
            components.extend(cuteafd_loader_placement::placement::expert_usage::components(
                geometry,
                &[0],
                maximum,
            )?);
        }
        for reader in ["dense", "native"] {
            components.extend(
                self.target_mount_load
                    .allocations(&format!("hy4.{reader}.mount"))
                    .into_iter()
                    .map(|owner| {
                        let bytes = owner.bytes;
                        Component::allocation(
                            owner,
                            ByteCurve::fixed(bytes, maximum),
                            false,
                            maximum,
                        )
                    }),
            );
        }
        components.extend(
            serving::ServingOwners {
                selector: serving::SelectorOwners {
                    location: Location::coordinator(head),
                    capacity: usize::try_from(self.sequences)
                        .map_err(|_| Refusal::Overflow("Hy4 selector"))?
                        .max(self.decode_rows as usize),
                    vocab: self.cfg.vocab_size,
                    device_sampling: true,
                },
                prefix: self.host_prefix,
            }
            .components(maximum)?,
        );

        let mut contract_variables = Vec::new();
        for (layer, &mode) in self.modes.iter().enumerate() {
            contract_variables.push(Variable::Attention {
                layer,
                values: vec![mode],
            });
        }
        contract_variables.push(Variable::Prefill(vec![self.prefill]));
        contract_variables.push(Variable::Lanes(vec![LANES]));

        let spec = self.hop_spec();
        let hops = plan_hops(&self.modes, &spec).map_err(invalid)?;
        let hop_bytes = cuteafd_loader_placement::placement::hop_buffer_bytes(&hops, &spec, self.gpus)
            .ok_or(Refusal::Overflow("Hy4 residual hop buffers"))?;
        for (gpu, &bytes) in hop_bytes.iter().enumerate() {
            components.extend(buffer(
                format!("hy4.hops.{gpu}"),
                Location::coordinator(gpu as u8),
                bytes,
                Lifetime::TARGET,
                Category::Transport,
                "iHC residual hops",
                maximum,
            ));
        }

        let counts = self.counts();
        let onboard = contract_variables.len();
        contract_variables.push(Variable::Onboard {
            layers: self.routed.clone(),
            destination: if pair { vec![0, 1] } else { vec![0] },
            counts: counts.clone(),
        });
        if self.spark_ranks > 0 {
            contract_variables.push(Variable::ExpertHome {
                layers: self.routed.clone(),
                rank_sets: vec![(0..self.spark_ranks as u8).collect()],
            });
        }

        let mut requires = Vec::new();
        for (option, &count) in counts.iter().enumerate() {
            let activation = Activation::choice(onboard, option);
            let local = count == 0 || matches!(self.local, LocalPackage::Installed { .. });
            let remote = count == self.routed.len() || self.spark_ranks > 0;
            let linked = self.spark_ranks == 0 || count < self.routed.len();
            if !local || !remote || !linked {
                requires.push(Requires {
                    when: Choice {
                        variable: onboard,
                        option,
                    },
                    any_of: vec![],
                });
                continue;
            }
            if count > 0 {
                let LocalPackage::Installed { backings } = &self.local else {
                    unreachable!()
                };
                for (group, backing) in backings
                    .get(count)
                    .ok_or_else(|| invalid("missing onboarding prefix"))?
                    .iter()
                    .enumerate()
                {
                    let location = Location::coordinator(backing.gpu as u8);
                    components.extend(with(
                        weight_arena_components(
                            &backing.arena,
                            location,
                            Lifetime::RESIDENT,
                            maximum,
                            MemoryKind::Experts,
                        )?,
                        &activation,
                    ));
                    for (name, bytes) in &backing.workspace {
                        components.extend(with(
                            buffer(
                                format!(
                                    "hy4.expert_workspace.{}.{}.{}.{}",
                                    backing.gpu, count, group, name
                                ),
                                location,
                                *bytes,
                                Lifetime::RESIDENT,
                                Category::Workspace,
                                "Hy4 RTX expert workspace",
                                maximum,
                            )
                            .into_iter()
                            .collect(),
                            &activation,
                        ));
                    }
                }
            }
            if count < self.routed.len() {
                for (rank, charge) in self.spark[count].iter().enumerate() {
                    let location = Location {
                        device: Device::Spark(rank as u8),
                        domain: Domain::Managed,
                    };
                    for (kind, group, bytes, category) in [
                        (
                            "experts",
                            "routed experts (header-exact intermediate slices)",
                            charge.experts,
                            Category::Experts,
                        ),
                        (
                            "owners",
                            "Spark rank I/O and execution owners",
                            charge.owners,
                            Category::Workspace,
                        ),
                        (
                            "startup",
                            cuteafd_core::memory_layout::spark_runtime_reserve_group(),
                            charge.runtime,
                            Category::Runtime,
                        ),
                    ] {
                        components.extend(
                            buffer(
                                format!("hy4.spark.{rank}.{kind}.{count}"),
                                location,
                                bytes,
                                Lifetime::RESIDENT,
                                category,
                                group,
                                maximum,
                            )
                            .map(|mut c| {
                                c.activation = activation.clone();
                                c
                            }),
                        );
                    }
                    if charge.experts > 0 {
                        components.push(Component {
                            activation: activation.clone(),
                            bytes: ByteCurve::fixed(charge.experts, maximum),
                            kind: ComponentKind::DriverPageTables {
                                model: DriverPageTableModel::Sm121Arena,
                                location,
                                lifetime: Lifetime::RESIDENT,
                                backing: format!("hy4.spark.{rank}.experts.{count}"),
                            },
                        });
                    }
                }
                for link in &self.links {
                    components.extend(with(link.components(maximum)?, &activation));
                }
            }
        }

        // Independent bundled 40-layer ViT shares the target/KV/expert joint solve.
        if let Some(vision) = &self.vision {
            vision.extend(&mut contract_variables, &mut components, maximum)?;
            vision.require_spark_worker(&contract_variables, &mut requires);
        }
        fixed_request_tails(&mut components, maximum, &[])?;
        // Sub-MiB requests (device sampler planes, selector and small words)
        // share SM120 driver blocks: one rounding per GPU and phase.
        let pooled = pooled_small_request_selections(&components, &contract_variables,
            PhaseOrder::TARGET_THEN_DRAFT, maximum)?;
        components.extend(pooled);
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.spark_ranks > 0).then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            resident_weight_limit: request.resident_weight_limit,
            page_rows: self.page_rows(),
            pool_page_multiple: 1,
            maximum_pages: maximum,
            gpus: self.gpus,
            variables: contract_variables,
            requires,
            components,
        };
        contract.add_driver_page_tables();
        Ok(contract)
    }
}
