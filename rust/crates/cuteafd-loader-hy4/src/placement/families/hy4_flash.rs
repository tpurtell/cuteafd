//! Hy4-flash physical owners for the shared contract planner (#2478).
//!
//! One `Recipe` over `placement::planner::solve` shared by `cuteafd plan --layout`
//! and runtime admission:
//! - packed target arena per coordinator GPU (globals + 42 layers, head-split or whole),
//! - optional RTX routed-expert onboarding arena per prefix count (whole on 1 GPU,
//!   TP2 halves on 2 GPUs; 41 MoE layers × 512 × 3 EXL3 K4 MUL1),
//! - Spark experts + owners + runtime residual + SM121 arena page tables when remote,
//! - 12 DSA layers' paged KV + compressed-indexer group cache (linear curve in pages),
//! - 30 SWA-512 layers' fixed per-sequence circular rings + exact ~16.9 MiB prefix marks,
//! - decode + prefill unit workspaces, FP32 vocabulary head rows, canonical `graph reserve`,
//!   loaded code, stream slabs, BLAS, and host mapped-table staging/prefix quota.
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;

use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::placement::{
    plan_hops, residual_homes, AttentionClass, AttentionPlacement, ExecutorModes, ExpertHome,
    ExpertRange, FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, Placement, PoolLimits,
    ResidentWeights, TerminalHome, Tp2Range,
};
use crate::{families::hy4_flash::execution::hy4_context_buffers, families::hy4_flash::execution::hy4_peer_slot_sizes, families::hy4_flash::execution::wave_metadata_layout_for_rank, families::hy4_flash::execution::CacheLayout, families::hy4_flash::execution::ContextStagingLayout, families::hy4_flash::execution::SharedScratchLayout, families::hy4_flash::execution::WaveScratchLayout, families::hy4_flash::execution::PAGE_ROWS};
use crate::families::hy4_flash::weight_layout::CoordinatorWeights;
use crate::families::hy4_flash::Hy4FlashConfig;
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

pub const LANES: u64 = 1;
pub const DECODE_ROWS: u32 = 64;
pub const WIDE_DECODE_ROWS: u32 = 128;
const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

/// Supported coordinator attention placements for Hy4-flash:
/// - `context` (default on 2 GPUs): head-split SWA + context-split DSA (page-parity KV across GPUs, zero KV replication).
/// - `layers`: contiguous whole-layer halves (21/21, one boundary hop, zero KV replication).
/// - `heads`: explicit opt-in head-split across both GPUs (replicates DSA KV).
pub use cuteafd_loader_placement::placement::executor_modes::HY4_FLASH;

/// Width of a single target projection, independent of the number of devices
/// holding the model. Context and Heads both shard the projection weights.
pub fn target_parts(gpus: usize, placement: AttentionPlacement) -> usize {
    match placement {
        AttentionPlacement::Layers => 1,
        AttentionPlacement::Heads | AttentionPlacement::Context => gpus,
    }
}

pub fn layer_modes(cfg: &Hy4FlashConfig, gpus: usize, placement: AttentionPlacement) -> Vec<LayerMode> {
    if gpus == 1 {
        return vec![WHOLE; cfg.layers];
    }
    let cut = cfg.layers.div_ceil(2);
    (0..cfg.layers)
        .map(|layer| match placement {
            AttentionPlacement::Heads => LayerMode::HeadSplit,
            AttentionPlacement::Context => {
                if cfg.sparse_layer[layer] { LayerMode::ContextSplit } else { LayerMode::HeadSplit }
            }
            AttentionPlacement::Layers => LayerMode::Whole { gpu: u8::from(layer >= cut), ffn: FfnMode::Owner },
        })
        .collect()
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("Hy4-flash component contract: {detail}"))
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
        kind: ComponentKind::Allowance(Allowance { location, bytes, lifetime, source, assumed }),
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
        kind: ComponentKind::PhysicalAllowance(Allowance { location, bytes, lifetime, source, assumed }),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkCharge {
    pub experts: u64,
    pub owners: u64,
    pub runtime: u64,
    /// Held only while the experts load, or why the Spark can't load them. The owners come after it.
    pub load: Result<u64, String>,
}

/// What the encoded dense part of a FITQ 2.0 package needs on one card besides its weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2Card {
    /// Scratch of the matrices that stay encoded.
    pub scratch: Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>,
    /// The most that decoding one matrix takes while loading.
    pub load_bytes: u64,
}

/// Unified `#1572` partial/online expert cache contract override for `EXPERT_SWAP_BOUNDARY=static|on`
/// on 1×RTX + Sparks FITQ 2.0 launches (`None` in default `off` mode).
#[derive(Debug, Clone)]
pub struct PartialCacheContract {
    pub pinned_layers: usize,
    /// Unified single-card weight arena covering whole-pinned `0..pinned_layers` plus partial-cached
    /// remote layers (`None` during `P == 0` zero-partial dry-run).
    pub arena_layout: Option<WeightArenaLayout>,
    /// Exact row capacity bound on GPU 0 RTX expert workspace (`decode_rows` when `P == 0`, `capacity_rows` when `P > 0`).
    pub workspace_rows: usize,
    pub card_workspace: [u64; 2],
    pub card_scratch: Vec<u64>,
    pub split: cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing,
    pub online: Option<cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing>,
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialCacheFallback {
    /// All routed layers already live on cards (`ref_off_onboard_layers >= routed.len()`).
    AllLayersOnCards,
    /// GPU 0 had insufficient VRAM above the locked KV pool for split/pull buffers or partial experts.
    CardVramShortfall { detail: String },
    /// One or more Sparks lacked capacity for the remote expert layers plus online export buffers.
    SparkCapacityShortfall { detail: String },
    /// Another non-GPU / non-Spark budget (e.g. pinned host memory) lacked headroom.
    HostOrOtherShortfall { detail: String },
}

#[derive(Debug, Clone)]
pub struct Hy4Inputs {
    pub cfg: Hy4FlashConfig,
    pub kv_format: MlaKvLayout,
    /// SWA-512 ring records (`SWA_KV_CACHE` latent, `kv_format`'s RoPE key).
    pub swa_format: MlaKvLayout,
    pub gpus: usize,
    pub spark_ranks: usize,
    pub context: Context,
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
    pub prefill: PrefillShape,
    pub decode_rows: u32,
    pub sequences: u64,
    pub prefix_mark_slots: usize,
    pub targets: Vec<CoordinatorWeights>,
    /// Whether the installed SM120 manifest exports fused MUL1 decode for the target `lm_head`.
    pub fused_mul1_head: bool,
    pub bf16_target_head: serving::BlasHead,
    /// Private qualification only, independent of head and draft.
    pub target_prefill: Option<crate::families::hy4_common::prefill::TargetPrefill>,
    /// By card, for a FITQ 2.0 package only.
    pub fitq2: Option<Vec<Fitq2Card>>,
    pub target_mount_load: cuteafd_loader_placement::shared::dense_read::MountLoad,
    pub draft: Option<crate::families::hy4_flash::draft::Admission>,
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
    /// Admitted raw `HOST_CACHE_BYTES` ceiling before `#1521`/`#1623` KV-tier sizing.
    pub raw_host_quota_bytes: u64,
    /// Host prefix snapshot geometry shared with `#1521`/`#1623` KV-tier host vault sizing.
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    /// Admitted `PREFIX_CACHE_ENTRIES` limit used by `#1521`/`#1623` KV-tier host vault sizing.
    pub prefix_entries: u64,
    /// Minimum prefix snapshot length in tokens (`--prefix-cache-min-tokens`; `None` uses
    /// `DEFAULT_KV_TIER_MIN_TOKENS = 64` for offline `cuteafd plan`).
    pub prefix_min_tokens: Option<u64>,
    /// Exact byte-based `#1521`/`#1623` KV-tier coordinator host vault plan (`None` when `KV_TIER=off`).
    pub kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    /// Mapped Engram inventory determines the shared table-read workspace.
    pub engram_mapped: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    /// Measured per-layer `RowCache` host bytes (`Hy4EngramShape::cache_bytes_for_placement()`).
    pub engram_row_cache_bytes: u64,
    /// Measured per-layer registered uncached-read scratch pool bytes across all 4 Engram layers
    /// (`0` for local placement, `Hy4EngramShape::spark_scratch_total_bytes(1)` for Spark).
    pub engram_scratch_bytes: u64,
    /// Measured pinned host staging bytes for prefill & decode Engram gathers (`Hy4EngramShape::staging_bytes()`).
    pub engram_staging_bytes: u64,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Bundled ViT owner candidates; None when VISION=off.
    pub vision: Option<cuteafd_loader_plan::placement::still_encoder::StillEncoder>,
    /// Opt-in `#1572` unified partial/online expert cache contract (`None` when `EXPERT_SWAP_BOUNDARY=off`).
    pub partial_expert_cache: Option<PartialCacheContract>,
    /// When true (`KV_TIER=spark|spark-ddr5`), DSA KV and index backings are allocated as 4 KiB-aligned
    /// dma-buf exportable allocations (`+ DMABUF_AFFINE_OVERALLOC_BYTES` per allocation).
    pub dmabuf_kv: bool,
}

#[derive(Debug, Clone)]
pub struct AdmittedHy4 {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    pub onboard: usize,
    /// Admitted `#1572` unified partial/online expert cache (`None` in `EXPERT_SWAP_BOUNDARY=off`
    /// or when fallback to whole-layer `off` occurs).
    pub partial_expert_cache: Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    /// Exact cause when an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off`.
    pub partial_cache_fallback: Option<PartialCacheFallback>,
}

impl AdmittedHy4 {
    /// Projection of the admitted shared host budget, including host-mapped Engram tables.
    pub fn host_ledger(&self, quota: u64) -> Result<cuteafd_core::memory_layout::HostLayout, Refusal> {
        use cuteafd_core::memory_layout::{Basis, HostLayout, Item, ItemLifetime};
        let budget = self.solved.budgets.iter().find(|b| b.locations.contains(&Location::HOST))
            .ok_or_else(|| invalid("missing host budget"))?;
        let available = budget.available()?;
        let peak = self.solved.phases.iter().filter(|p| p.budget == budget.id)
            .map(|p| p.owned + p.opaque).max().unwrap_or(0);
        let mut items = self.solved.items(Location::HOST)?;
        items.extend(self.solved.items(Location::PINNED)?);
        items.retain(|item| item.group != "host prefix cache");
        let ready = items.iter().map(|i| i.bytes).sum::<u64>() + quota;
        if peak > ready {
            items.push(Item::new(Category::Staging, "load phase above retained host owners", "", peak - ready,
                Basis::Exact).with_lifetime(ItemLifetime::ReadyResident));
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
    spark_link_with_masks(gpu, ranks, prefill, replies, false)
}

/// Like [`spark_link`], opting into `#1520` §5.4 per-row `u32` cold-route mask staging when
/// `masked_routes` is `true`. Default `false` stays bit-identical to v10.
pub fn spark_link_with_masks(
    gpu: u8,
    ranks: usize,
    prefill: PrefillShape,
    replies: SparkReplyFormats,
    masked_routes: bool,
) -> Result<Vec<cuteafd_loader_placement::placement::PreparedSparkLink>, Refusal> {
    use cuteafd_loader_placement::{placement::PreparedSparkLink, placement::SparkEndpointOwners, placement::SparkIntakeCandidates};
    if ranks == 0 {
        return Ok(Vec::new());
    }
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks).map_err(invalid)?;
    let owners = SparkEndpointOwners {
        ranks,
        geometry: cuteafd_core::ExpertGeometry::HY4_FLASH,
        endpoint: cuteafd_core::SparkEndpoint {
            ring_depth: None,
            capacity: u32::try_from(prefill.rows).map_err(|_| Refusal::Overflow("Hy4 transport rows"))?,
            ingress: cuteafd_core::SparkIngress::Fp8K32,
            partial_reply_bytes: None,
        },
        rings,
    };
    let waves = usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Hy4 transport waves"))?;
    let link = if masked_routes {
        PreparedSparkLink::endpoint_with_masks(
            "hy4_flash.spark",
            gpu,
            owners,
            waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            replies.prefill(false),
            Lifetime::TARGET,
        )?
    } else {
        PreparedSparkLink::endpoint(
            "hy4_flash.spark",
            gpu,
            owners,
            waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            replies.prefill(false),
            Lifetime::TARGET,
        )?
    };
    Ok(vec![link])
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

    /// Computes the exact `#1521`/`#1623` coordinator host vault plan from finalized Spark
    /// capacity units and `self.prefix_min_tokens` (`None` when `mode == Off`).
    pub fn exact_kv_tier_host_plan(
        &self,
        mode: cuteafd_core::prefix::KvTierPlanMode,
        explicit_host_budget: bool,
        spark_vault_units: u64,
    ) -> anyhow::Result<Option<cuteafd_core::prefix::KvTierHostVaultPlan>> {
        if !mode.is_enabled() {
            return Ok(None);
        }
        Ok(Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                mode,
                self.raw_host_quota_bytes,
                explicit_host_budget,
                spark_vault_units,
                self.host_geometry,
                self.prefix_entries,
                self.prefix_min_tokens,
            )?,
        ))
    }

    /// Exact homogeneous single-GPU `#1519` KV vault component specs (`(group_banks, KvBankPage)`)
    /// matching `PrefixFamilyPageMapper::from_family_with_devices` 1-to-1 across 1x RTX, 2x RTX
    /// ContextSplit (Parity), 2x RTX Heads (Uniform), and 2x RTX Layers (Uniform per-GPU split),
    /// for both non-BMS and BMS (`I4m`, `I4mRopeI8`) launches.
    pub fn spark_kv_components(
        &self,
    ) -> Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>, Refusal> {
        if !(1..=2).contains(&self.gpus)
            || self.modes.len() != self.cfg.layers
            || self.targets.len() != self.gpus
        {
            return Err(invalid(
                "Hy4-flash Spark KV component layout requires valid GPU count, layer modes, and targets",
            ));
        }
        let context_split = self.modes.iter().any(|m| *m == LayerMode::ContextSplit);
        if context_split {
            let valid_ctx = self.gpus == 2
                && self.modes.iter().enumerate().all(|(layer, mode)| {
                    if self.cfg.sparse_layer[layer] {
                        *mode == LayerMode::ContextSplit
                    } else {
                        *mode == LayerMode::HeadSplit
                    }
                });
            if !valid_ctx {
                return Err(invalid(
                    "Hy4-flash ContextSplit must apply to all DSA layers (and HeadSplit to SWA layers) on 2 GPUs",
                ));
            }
        }
        let unit_rows = usize::try_from(self.prefill.rows.max(u64::from(self.decode_rows)))
            .map_err(|_| Refusal::Overflow("Hy4-flash Spark KV unit rows"))?;
        let cache = CacheLayout::for_unit(
            &self.cfg,
            self.kv_format,
            self.swa_format,
            self.sequences as usize,
            self.cfg.sparse_layers().len(),
            self.cfg.swa_layers().len(),
            unit_rows,
        )
        .map_err(refusal)?;
        if cache.dsa_kv_page_bytes == 0 || cache.dsa_kv_page_bytes % PAGE_ROWS != 0 {
            return Err(invalid(format!(
                "Hy4-flash DSA KV page bytes ({}) must be a positive multiple of {PAGE_ROWS}",
                cache.dsa_kv_page_bytes
            )));
        }
        if cache.dsa_index_page_bytes == 0 || cache.dsa_index_page_bytes % PAGE_ROWS != 0 {
            return Err(invalid(format!(
                "Hy4-flash DSA index page bytes ({}) must be a positive multiple of {PAGE_ROWS}",
                cache.dsa_index_page_bytes
            )));
        }
        let kv_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: cache.dsa_kv_page_bytes as u64,
            records_per_page: PAGE_ROWS as u64,
            record_bytes: (cache.dsa_kv_page_bytes / PAGE_ROWS) as u64,
            format_version: 1,
            bms: None,
        };
        let idx_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: cache.dsa_index_page_bytes as u64,
            records_per_page: PAGE_ROWS as u64,
            record_bytes: (cache.dsa_index_page_bytes / PAGE_ROWS) as u64,
            format_version: 1,
            bms: None,
        };
        // Under 1x RTX (Uniform) or 2x RTX ContextSplit (Parity), each physical page lives wholly
        // on 1 GPU (even pages on GPU 0, odd pages on GPU 1 under Parity, each owning all DSA layers).
        // Under 2x RTX Heads or Layers (Uniform), each logical page carries segments from GPU 0
        // and GPU 1, so the mapper creates one homogeneous component group per `(gpu, page_bytes)`.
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
                .map_err(|_| Refusal::Overflow("Hy4-flash Spark KV group_banks"))?;
            if let Some((_, _, existing)) = groups
                .iter_mut()
                .find(|(g, p, _)| *g == gpu && p.page_bytes == page.page_bytes)
            {
                *existing = existing
                    .checked_add(banks_u32)
                    .ok_or(Refusal::Overflow("Hy4-flash Spark KV group_banks"))?;
            } else {
                groups.push((gpu, page, banks_u32));
            }
            Ok(())
        };
        for gpu in 0..gpu_count {
            let owned_dsa = self.targets[gpu]
                .layers
                .iter()
                .filter(|&&layer| self.cfg.sparse_layer[layer])
                .count();
            push_group(gpu, kv_page, owned_dsa)?;
            push_group(gpu, idx_page, owned_dsa)?;
        }
        Ok(groups
            .into_iter()
            .map(|(_, page, banks)| (banks, page))
            .collect())
    }

    fn head_gpu(&self) -> u8 {
        if self.modes.iter().all(|m| matches!(m, LayerMode::HeadSplit | LayerMode::ContextSplit)) {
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
            storage: if self.placement == AttentionPlacement::Layers {
                HopStorage::DirectInput
            } else {
                HopStorage::ReceiveSlots
            },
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

    /// Returns a clone of these admission inputs with coordinator host Engram backing configured
    /// for either Spark RemoteArena (`spark_engram == true`: 4 independently 2 MiB THP-rounded
    /// `RowCache`s + 4 `RegisteredScratchPool`s of `(1 + decode_lanes)` slots under
    /// `"remote-arena/engram-scratch"`) or local mapped tables (`spark_engram == false`:
    /// non-THP `RowCache`s + `0` scratch bytes).
    pub fn with_spark_engram(&self, spark_engram: bool) -> Result<Self, Refusal> {
        use crate::families::hy4_flash::engram::{Hy4EngramShape, HY4_ENGRAM_DECODE_LANES};
        let shape = Hy4EngramShape::new(
            usize::try_from(self.prefill.rows).map_err(|_| Refusal::Overflow("Hy4 prefill rows"))?,
            usize::try_from(self.prefill.waves).map_err(|_| Refusal::Overflow("Hy4 prefill waves"))?,
            self.decode_rows as usize,
            self.cfg.engram_layers.len(),
            self.cfg.engram_table_rows(),
        )
        .map_err(refusal)?;
        let mut updated = self.clone();
        updated.engram_row_cache_bytes = shape.cache_bytes_for_placement(spark_engram) as u64;
        updated.engram_scratch_bytes = shape
            .scratch_bytes_for_placement(HY4_ENGRAM_DECODE_LANES, spark_engram)
            .map_err(refusal)? as u64;
        Ok(updated)
    }

    /// Host staging of the target's mounted load.
    pub fn mount_owners(&self) -> Vec<Allocation> {
        ["dense", "native"].into_iter().flat_map(|reader| {
            // One set of staging lanes loads the whole package.
            let fitq2_lanes = if reader == "dense" { self.target_mount_load.fitq2_lanes } else { 0 };
            cuteafd_loader_placement::shared::dense_read::MountLoad { fitq2_lanes, ..self.target_mount_load }
                .allocations(&format!("hy4_flash.{reader}.mount"))
        }).collect()
    }

    /// The last expert layer the Sparks cannot load and the reason for refusal.
    pub fn unloadable(&self) -> Option<String> {
        let why = self.spark.iter().flatten().rev().find_map(|spark| spark.load.as_ref().err())?;
        Some(format!("Sparks can't load {why}"))
    }

    pub fn admit(&self, request: Request) -> Result<AdmittedHy4, Refusal> {
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(request, self.budgets.clone(), self,
            &self.pool, "Hy4-flash").map_err(|error| match self.unloadable() {
                Some(why) => Refusal::InvalidFact(format!("{error}; {why}")),
                None => error,
            })?;
        let placement = self.execution(&solved)?;
        let onboard = placement.onboard_layers;
        Ok(AdmittedHy4 {
            placement,
            solved,
            onboard,
            partial_expert_cache: None,
            partial_cache_fallback: None,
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
        if let Some(pc) = &self.partial_expert_cache {
            if self.gpus != 1 {
                return Err(invalid(format!(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires 1 coordinator GPU, not {}",
                    self.gpus
                )));
            }
            if self.spark_ranks == 0 {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires active Sparks",
                ));
            }
            if self.fitq2.is_none() {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires a FITQ 2.0 checkpoint",
                ));
            }
            if pc.pinned_layers >= self.routed.len() {
                return Err(invalid(format!(
                    "partial expert cache pins {} layers, leaving no Spark-backed remote layers out of {}",
                    pc.pinned_layers,
                    self.routed.len()
                )));
            }
            if pc.online.is_some() && self.draft.is_some() {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY=on refuses speculative drafting until Step 4 residency-independent combine",
                ));
            }
            let capacity_rows = usize::try_from(self.prefill.rows.max(u64::from(self.decode_rows)))
                .map_err(|_| Refusal::Overflow("Hy4 partial workspace rows"))?;
            if pc.workspace_rows == 0 || pc.workspace_rows > capacity_rows {
                return Err(invalid(format!(
                    "partial expert cache workspace_rows {} outside 1..={capacity_rows}",
                    pc.workspace_rows
                )));
            }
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
                    if pair { ExpertHome::RtxTp2 } else { ExpertHome::RtxWhole { gpu: 0 } }
                } else {
                    ExpertHome::Spark
                },
            })
            .collect();
        let tp2 = (pair && count > 0).then(|| Tp2Range { first: local[0], layers: count, peak_bytes: peaks });
        let expert_ranges = (0..self.gpus)
            .map(|gpu| {
                if pair {
                    ExpertRange { first: 0, layers: 0, peak_bytes: 0 }
                } else if count == 0 {
                    ExpertRange { first: 0, layers: 0, peak_bytes: peaks[gpu] }
                } else {
                    ExpertRange { first: local[0], layers: count, peak_bytes: peaks[gpu] }
                }
            })
            .collect();
        let spec = self.hop_spec();
        let residual = residual_homes(&modes, &spec).map_err(invalid)?;
        let hops = plan_hops(&modes, &spec).map_err(invalid)?;
        let attention = if pair { self.placement } else { AttentionPlacement::Heads };
        let context = modes.iter().any(|m| *m == LayerMode::ContextSplit);
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![
                (AttentionClass::Swa, if context { AttentionPlacement::Heads } else { attention }),
                (AttentionClass::Mla, attention),
            ],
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
        HY4_FLASH.check(&placement).map_err(invalid)?;
        Ok(placement)
    }

    fn arena_bytes(&self, count: usize) -> Result<[u64; 2], Refusal> {
        let mut out = [0u64; 2];
        if let Some(pc) = &self.partial_expert_cache {
            let ws = pc.card_workspace[0]
                .checked_add(pc.card_workspace[1])
                .ok_or(Refusal::Overflow("Hy4 partial expert workspace"))?;
            let arena = pc.arena_layout.as_ref().map_or(0, |a| a.bytes() as u64);
            out[0] = arena
                .checked_add(ws)
                .ok_or(Refusal::Overflow("Hy4 partial expert bytes"))?;
            return Ok(out);
        }
        if count == 0 {
            return Ok(out);
        }
        let LocalPackage::Installed { backings } = &self.local else {
            return Err(invalid("onboarded layers require installed Hy4-flash RTX expert backings"));
        };
        for backing in backings.get(count).ok_or_else(|| invalid("missing onboarding prefix"))? {
            let ws = backing.workspace.iter().try_fold(0u64, |sum, (_, b)| sum.checked_add(*b))
                .ok_or(Refusal::Overflow("Hy4 expert workspace"))?;
            out[backing.gpu] = out[backing.gpu]
                .checked_add(backing.arena.bytes() as u64)
                .and_then(|v| v.checked_add(ws))
                .ok_or(Refusal::Overflow("Hy4 local expert bytes"))?;
        }
        Ok(out)
    }

    fn rank_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let cfg = &self.cfg;
        let rows = u32::try_from(self.prefill.rows).map_err(|_| Refusal::Overflow("Hy4 prefill rows"))?;
        let capacity_rows = (rows as usize).max(self.decode_rows as usize);
        let mut out = Vec::new();

        let target = self.targets.get(gpu).ok_or_else(|| invalid("missing target arena"))?;
        out.extend(target.weight_components(maximum)?);
        let layers = crate::families::hy4_flash::execution::CacheLayers::new(cfg, &target.layers)
            .map_err(refusal)?;
        let (owned_dsa, owned_swa) = (layers.dsa.len(), layers.swa.len());
        let parts = if self.modes.iter().all(|m| matches!(m, LayerMode::Whole { .. })) { 1 } else { self.gpus };
        if let Some(draft) = &self.draft {
            let verify_id = format!("hy4_flash/dfly2/verify-keys/gpu{gpu}");
            let verify_bytes = draft.verify_bytes(owned_dsa) as u64;
            out.extend(buffer(
                verify_id.clone(),
                location,
                verify_bytes,
                Lifetime::TARGET,
                Category::Workspace,
                "DFly2 provisional index keys",
                maximum,
            ));
            if verify_bytes > 0 {
                out.extend(exact_owner_tail(
                    format!("{verify_id}.tail"),
                    verify_id,
                    location,
                    Lifetime::TARGET,
                    vec![verify_bytes],
                    maximum,
                )?);
            }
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
                let trellis_id = crate::families::hy4_flash::draft::trellis_id(gpu, draft.tp);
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
                let mount_life = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
                for (i, &bytes) in local.conversion_requests.iter().enumerate() {
                    let mount_id = if draft.tp == 1 {
                        format!("hy4_flash/dfly2/kv-b-mount/{i}")
                    } else {
                        format!("hy4_flash/dfly2/kv-b-mount/gpu{gpu}/{i}")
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

        let fitq2 = self.fitq2.as_ref().map(|cards| cards.get(gpu).ok_or_else(|| invalid("missing FITQ 2.0 card")))
            .transpose()?;
        if let Some(card) = fitq2 {
            // The records go straight into the arena. A matrix that is decoded needs buffers of its own.
            out.extend(buffer(
                format!("hy4_flash.target.{gpu}.decode"),
                location,
                card.load_bytes,
                Lifetime { first: Phase::Load, last: Phase::Load },
                Category::Staging,
                "Hy4-flash matrices decoded while loading",
                maximum,
            ));
        } else if !target.core.is_empty() {
            out.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(gpu as u8, maximum));
        }
        let chain_rows = if let Some(prefill) = &self.target_prefill {
            let (chain_rows, slot) = prefill.admit_rank(
                &target.core, !target.fp8.is_empty(), parts, rows as usize, self.decode_rows as usize,
            ).map_err(refusal)?;
            for (owner, bytes) in slot.owners {
                out.extend(buffer(
                    format!("hy4_flash.target.{gpu}.native_scratch.{owner}"),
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
        let core_scratch = match fitq2 {
            Some(card) => card.scratch.clone(),
            None => target.native_core_scratch(chain_rows).map_err(refusal)?,
        };
        if let Some(scratch) = core_scratch {
            out.extend(buffer(
                format!("hy4_flash.target.{gpu}.native_scratch"),
                location,
                scratch.packed_bytes().map_err(refusal)? as u64,
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4-flash native compact-core scratch",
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
                        format!("hy4_flash.target.{gpu}.native_head_scratch.{owner}"),
                        location,
                        bytes as u64,
                        Lifetime::TARGET,
                        Category::Workspace,
                        "Hy4-flash native compact-head scratch",
                        maximum,
                    ));
                }
            } else {
                out.extend(buffer(
                    format!("hy4_flash.target.{gpu}.native_head_scratch"),
                    location,
                    head_scratch.packed_bytes().map_err(refusal)? as u64,
                    Lifetime::TARGET,
                    Category::Workspace,
                    "Hy4-flash native compact-head scratch",
                    maximum,
                ));
            }
        }
        if target.has_bf16_head() {
            // DFly2 calls the shared target head. The generic Hy4 tower
            // has no BLAS workspace (vision_runtime.cu).
            out.extend(serving::blas_components("sm_120", &[serving::BlasOwners {
                name: "Hy4-flash vocabulary".into(), process: "coordinator".into(),
                thread: "hy4_flash/blas/serve".into(), location, lifetime: Lifetime::TARGET,
                gemm: self.bf16_target_head.gemm(), lt: self.bf16_target_head.lt(),
                activation: Activation::always(),
            }], maximum, PhaseOrder::TARGET_THEN_DRAFT)?);
            out.extend(buffer(
                format!("hy4_flash.head.{gpu}.workspace"),
                location,
                cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64,
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4-flash FP32 vocabulary head cuBLAS workspace",
                maximum,
            ));
        }

        let cache = CacheLayout::for_unit(
            cfg,
            self.kv_format,
            self.swa_format,
            self.sequences as usize,
            owned_dsa,
            owned_swa,
            capacity_rows,
        )
        .map_err(refusal)?;
        // Contiguous multi-layer DSA KV and compressed-indexer backings matching `Hy4CacheRank`.
        if owned_dsa > 0 {
            let kv_page = (owned_dsa as u64)
                .checked_mul(cache.dsa_kv_page_bytes as u64)
                .ok_or(Refusal::Overflow("Hy4 DSA KV page"))?;
            let idx_page = (owned_dsa as u64)
                .checked_mul(cache.dsa_index_page_bytes as u64)
                .ok_or(Refusal::Overflow("Hy4 DSA index page"))?;
            let dmabuf_pad = if self.dmabuf_kv {
                cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
            } else {
                0
            };
            let kv_first = kv_page
                .checked_add(dmabuf_pad)
                .ok_or(Refusal::Overflow("Hy4 DSA KV dmabuf pad"))?;
            let idx_first = idx_page
                .checked_add(dmabuf_pad)
                .ok_or(Refusal::Overflow("Hy4 DSA index dmabuf pad"))?;
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("hy4_flash.cache.{gpu}.dsa_kv"),
                    location,
                    kv_first,
                    Lifetime::TARGET,
                    Category::Kv,
                    "DSA MLA paged KV records",
                ),
                ByteCurve::linear_rounded(kv_first, kv_page, maximum, SM120_ALLOCATION_GRANULARITY_BYTES),
                false,
                maximum,
            ));
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("hy4_flash.cache.{gpu}.dsa_index"),
                    location,
                    idx_first,
                    Lifetime::TARGET,
                    Category::Kv,
                    "DSA compressed-indexer group cache",
                ),
                ByteCurve::linear_rounded(idx_first, idx_page, maximum, SM120_ALLOCATION_GRANULARITY_BYTES),
                false,
                maximum,
            ));
        }

        // BMS pages on the DSA layers (RFC #402 C4, C8): the open-page staging, the seal list and
        // the writer operands. The SWA-512 rings never store BMS pages.
        if self.kv_format.is_bms() && owned_dsa > 0 {
            use crate::families::hy4_bms::BmsOwners;
            let waves = usize::try_from(self.prefill.waves).map_err(|_| Refusal::Overflow("Hy4 waves"))?;
            let bms = BmsOwners::new("hy4_flash", gpu, owned_dsa, self.sequences as usize, self.decode_rows as usize,
                capacity_rows, waves).map_err(refusal)?;
            out.extend(buffer(BmsOwners::staging_id("hy4_flash", gpu), location, bms.staging_bytes().map_err(refusal)?,
                Lifetime::TARGET, Category::Kv, cuteafd_core::KV_BMS_STAGING_OWNER, maximum));
            out.extend(buffer(BmsOwners::seal_list_id("hy4_flash", gpu), location, bms.seal_bytes().map_err(refusal)?,
                Lifetime::TARGET, Category::Kv, cuteafd_core::KV_BMS_SEAL_LIST_OWNER, maximum));
            out.extend(buffer(BmsOwners::seal_upload_id("hy4_flash", gpu), Location::PINNED, bms.seal_bytes().map_err(refusal)?,
                Lifetime::TARGET, Category::Staging, "BMS seal list upload", maximum));
            out.extend(buffer(bms.operands.id(), location, bms.operands.bytes() as u64, Lifetime::TARGET,
                Category::Workspace, "BMS writer latent, RoPE and staging slots", maximum));
            out.extend(buffer(bms.uploads.id(), Location::PINNED, bms.uploads.bytes() as u64, Lifetime::TARGET,
                Category::Staging, "BMS staging-slot uploads", maximum));
            // A ContextSplit rank also seals its gathered-prefill staging (#483).
            if self.modes.iter().any(|m| *m == LayerMode::ContextSplit) {
                out.extend(buffer(BmsOwners::gathered_seal_list_id("hy4_flash", gpu), location, bms.seal_bytes().map_err(refusal)?,
                    Lifetime::TARGET, Category::Kv, cuteafd_core::KV_BMS_SEAL_LIST_OWNER, maximum));
                out.extend(buffer(BmsOwners::gathered_seal_upload_id("hy4_flash", gpu), Location::PINNED,
                    bms.seal_bytes().map_err(refusal)?, Lifetime::TARGET, Category::Staging, "BMS seal list upload", maximum));
            }
        }

        // Fixed per-sequence SWA-512 rings + pending indexer tokens + exact retained prefix marks.
        out.extend(buffer(
            format!("hy4_flash.cache.{gpu}.swa_rings"),
            location,
            cache.active_swa_ring_bytes as u64,
            Lifetime::TARGET,
            Category::Kv,
            "active SWA-512 circular rings",
            maximum,
        ));
        out.extend(buffer(
            format!("hy4_flash.cache.{gpu}.pending_keys"),
            location,
            cache.active_indexer_pending_bytes as u64,
            Lifetime::TARGET,
            Category::Kv,
            "pending incomplete compressed-indexer token keys",
            maximum,
        ));
        let mark_bytes = (cache.mark_bytes_per_slot as u64)
            .checked_mul(self.prefix_mark_slots as u64)
            .ok_or(Refusal::Overflow("Hy4 prefix marks"))?;
        out.extend(buffer(
            format!("hy4_flash.cache.{gpu}.marks"),
            location,
            mark_bytes,
            Lifetime::TARGET,
            Category::Prefix,
            "exact retained SWA-512 and indexer prefix marks",
            maximum,
        ));

        // Packed hook-local scratch arena (one per rank) + packed per-wave scratch arenas (one per rank per wave).
        let context_split = self.modes.iter().any(|m| *m == LayerMode::ContextSplit);
        let max_seq_pages = usize::try_from(self.context.maximum)
            .map_err(|_| Refusal::Overflow("Hy4 context pages"))?
            .div_ceil(PAGE_ROWS)
            .max(16);
        let local_vocab = target.local_vocab(cfg, parts);
        let shared = SharedScratchLayout::for_target(
            cfg,
            gpu,
            parts,
            capacity_rows,
            self.decode_rows as usize,
            max_seq_pages,
            self.sequences as usize,
            local_vocab,
            context_split,
            gpu == usize::from(self.head_gpu()),
        )
        .map_err(refusal)?;
        out.extend(buffer(
            SharedScratchLayout::arena_id(gpu),
            location,
            shared.arena.bytes() as u64,
            Lifetime::TARGET,
            Category::Workspace,
            "Hy4-flash packed rank scratch arena",
            maximum,
        ));
        for slot in 0..usize::try_from(self.prefill.waves).map_err(|_| Refusal::Overflow("Hy4 waves"))? {
            let wave = WaveScratchLayout::new_with_context(
                cfg,
                gpu,
                slot,
                parts,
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
                "Hy4-flash packed wave scratch arena",
                maximum,
            ));
            if gpu == 0 || context_split {
                let host = wave_metadata_layout_for_rank(gpu, slot, &wave.arena).map_err(refusal)?;
                out.extend(buffer(
                    host.id(), Location::PINNED, host.bytes() as u64, Lifetime::TARGET,
                    Category::Staging, "hy4_flash/wave-metadata", maximum,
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
                    format!("hy4_flash.peer.{gpu}.{name}"),
                    location,
                    bytes,
                    Lifetime::TARGET,
                    Category::Transport,
                    "Hy4-flash TP2 peer exchange",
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
                    format!("hy4_flash.context_exchange.{gpu}"),
                    location,
                    ctx_bytes,
                    Lifetime::TARGET,
                    Category::Transport,
                    "Hy4-flash ContextSplit exchange",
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
                    "Hy4-flash ContextSplit prefill staging",
                    maximum,
                ));
            }
        }

        // Canonical graph reserve, loaded code, and driver stream slabs.
        out.extend(allowance(
            location,
            self.graph_reserve[gpu],
            Lifetime { first: Phase::Warmup, last: Phase::Growth },
            cuteafd_loader_placement::placement::graph_reserve::source(&format!("hy4_flash.graphs.{gpu}")),
            true,
            maximum,
        ));
        out.extend(physical_allowance(
            location,
            self.code[gpu],
            Lifetime::RESIDENT,
            "Hy4-flash loaded program code (estimated module residency)".into(),
            true,
            maximum,
        ));
        let peak_streams = 1
            + cuteafd_loader_placement::push_load::COPY_STREAMS as u64
            + 1
            + u64::from(gpu == 0 && self.partial_expert_cache.as_ref().is_some_and(|pc| pc.online.is_some()));
        out.extend(physical_allowance(
            location,
            cuda_stream_slab_bytes(peak_streams)?,
            Lifetime::RESIDENT,
            format!("hy4_flash/driver-stream-slabs/gpu{gpu} ({peak_streams} peak live streams)"),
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
            || self.fitq2.as_ref().is_some_and(|cards| cards.len() != self.gpus)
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
        if let Some(pc) = &self.partial_expert_cache {
            if self.gpus != 1 {
                return Err(invalid(format!(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires 1 coordinator GPU, not {}",
                    self.gpus
                )));
            }
            if self.spark_ranks == 0 {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires active Sparks",
                ));
            }
            if self.fitq2.is_none() {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires a FITQ 2.0 checkpoint",
                ));
            }
            if pc.pinned_layers >= self.routed.len() {
                return Err(invalid(format!(
                    "partial expert cache pins {} layers, leaving no Spark-backed remote layers out of {}",
                    pc.pinned_layers,
                    self.routed.len()
                )));
            }
            if pc.online.is_some() && self.draft.is_some() {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY=on refuses speculative drafting until Step 4 residency-independent combine",
                ));
            }
            let capacity_rows = usize::try_from(self.prefill.rows.max(u64::from(self.decode_rows)))
                .map_err(|_| Refusal::Overflow("Hy4 partial workspace rows"))?;
            if pc.workspace_rows == 0 || pc.workspace_rows > capacity_rows {
                return Err(invalid(format!(
                    "partial expert cache workspace_rows {} outside 1..={capacity_rows}",
                    pc.workspace_rows
                )));
            }
        }
        let pair = self.gpus == 2;
        let head = self.head_gpu();
        let mut components = Vec::new();
        for gpu in 0..self.gpus {
            components.extend(self.rank_owners(gpu, maximum)?);
        }
        if let Some(geometry) = &self.expert_usage {
            components.extend(cuteafd_loader_placement::placement::expert_usage::components(geometry, &[0], maximum)?);
        }
        components.extend(self.mount_owners().into_iter().map(|owner| {
            let bytes = owner.bytes;
            Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum)
        }));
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
            .components_with_kv_tier(maximum, self.kv_tier_host.as_ref())?,
        );
        // Mapped files are reclaimable. Charge the reactor, row caches, optional Spark
        // RemoteArena registered scratch pools, and pinned staging.
        components.extend(buffer(
            "hy4_flash.engram.reactor",
            Location::HOST,
            cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(self.engram_mapped.mapped) as u64,
            Lifetime::RESIDENT,
            Category::Workspace,
            "workspace/table-read-reactor",
            maximum,
        ));
        let row_cache_loc = if self.engram_scratch_bytes > 0 {
            Location::PINNED
        } else {
            Location::HOST
        };
        components.extend(buffer(
            "hy4_flash.engram.row_cache",
            row_cache_loc,
            self.engram_row_cache_bytes,
            Lifetime::RESIDENT,
            Category::Workspace,
            "hy4_flash/engram-row-cache",
            maximum,
        ));
        components.extend(buffer(
            "hy4_flash.engram.engram_scratch",
            Location::PINNED,
            self.engram_scratch_bytes,
            Lifetime::RESIDENT,
            Category::Transport,
            "remote-arena/engram-scratch",
            maximum,
        ));
        components.extend(buffer(
            "hy4_flash.engram.staging",
            Location::PINNED,
            self.engram_staging_bytes,
            Lifetime::RESIDENT,
            Category::Staging,
            "hy4_flash/engram-staging",
            maximum,
        ));

        let mut contract_variables = Vec::new();
        for (layer, &mode) in self.modes.iter().enumerate() {
            contract_variables.push(Variable::Attention { layer, values: vec![mode] });
        }
        contract_variables.push(Variable::Prefill(vec![self.prefill]));
        contract_variables.push(Variable::Lanes(vec![LANES]));

        let spec = self.hop_spec();
        let hops = plan_hops(&self.modes, &spec).map_err(invalid)?;
        let hop_bytes = cuteafd_loader_placement::placement::hop_buffer_bytes(&hops, &spec, self.gpus)
            .ok_or(Refusal::Overflow("Hy4 residual hop buffers"))?;
        for (gpu, &bytes) in hop_bytes.iter().enumerate() {
            components.extend(buffer(
                format!("hy4_flash.hops.{gpu}"),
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

        let active_partial_cache = self.partial_expert_cache.as_ref();
        let mut requires = Vec::new();
        for (option, &count) in counts.iter().enumerate() {
            let activation = Activation::choice(onboard, option);
            let local = count == 0
                || active_partial_cache.is_some()
                || matches!(self.local, LocalPackage::Installed { .. });
            let remote = count == self.routed.len()
                || self.spark_ranks > 0 && self.spark[count].iter().all(|spark| spark.load.is_ok());
            let linked = self.spark_ranks == 0 || count < self.routed.len();
            if !local
                || !remote
                || !linked
                || active_partial_cache.is_some_and(|pc| pc.pinned_layers != count)
            {
                requires.push(Requires { when: Choice { variable: onboard, option }, any_of: vec![] });
                continue;
            }
            if let Some(pc) = active_partial_cache.filter(|pc| pc.pinned_layers == count) {
                let location = Location::coordinator(0);
                if let Some(arena) = &pc.arena_layout {
                    components.extend(with(
                        weight_arena_components(
                            arena,
                            location,
                            Lifetime::RESIDENT,
                            maximum,
                            MemoryKind::Experts,
                        )?,
                        &activation,
                    ));
                }
                for (index, &bytes) in pc.card_scratch.iter().enumerate() {
                    components.extend(with(
                        buffer(
                            format!("hy4_flash.expert_workspace.0.{count}.0.scratch.{index}"),
                            location,
                            bytes,
                            Lifetime::RESIDENT,
                            Category::Workspace,
                            "Hy4-flash RTX expert workspace",
                            maximum,
                        )
                        .into_iter()
                        .collect(),
                        &activation,
                    ));
                }
                components.extend(with(
                    buffer(
                        format!("hy4_flash.expert_workspace.0.{count}.0.output"),
                        location,
                        pc.card_workspace[1],
                        Lifetime::RESIDENT,
                        Category::Workspace,
                        "Hy4-flash RTX expert workspace",
                        maximum,
                    )
                    .into_iter()
                    .collect(),
                    &activation,
                ));
                components.extend(with(
                    cuteafd_loader_placement::placement::expert_cache::fitq2_partial_cache_components(
                        "hy4_flash",
                        0,
                        &pc.split,
                        pc.online.as_ref(),
                        maximum,
                    )?,
                    &activation,
                ));
            } else if count > 0 {
                let LocalPackage::Installed { backings } = &self.local else { unreachable!() };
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
                    if let Some(rows) = backing.tp2_rows {
                        let peer = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                            2,
                            usize::try_from(rows.exchange_slot_bytes)
                                .map_err(|_| Refusal::Overflow("Hy4 expert peer slot"))?,
                            cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
                        )
                        .map_err(refusal)?;
                        for (name, bytes) in [
                            ("send", rows.bytes),
                            ("reduced", rows.reduction_bytes),
                            ("peer.recv.0", peer.receive_bytes as u64),
                            ("peer.recv.1", peer.receive_bytes as u64),
                            ("peer.control", peer.control_bytes as u64),
                            ("peer.progress", peer.progress_bytes as u64),
                            ("peer.abort", 256),
                        ] {
                            components.extend(with(
                                buffer(
                                    format!("hy4_flash.tp2.{group}.{name}"),
                                    location,
                                    bytes,
                                    Lifetime::TARGET,
                                    Category::Transport,
                                    "shared resident expert exchange",
                                    maximum,
                                )
                                .into_iter()
                                .collect(),
                                &activation,
                            ));
                        }
                    }
                    for (name, bytes) in &backing.workspace {
                        components.extend(with(
                            buffer(
                                format!("hy4_flash.expert_workspace.{}.{}.{}.{}", backing.gpu, count, group, name),
                                location,
                                *bytes,
                                Lifetime::RESIDENT,
                                Category::Workspace,
                                "Hy4-flash RTX expert workspace",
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
                    let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                    let load = Lifetime { first: Phase::Load, last: Phase::Load };
                    for (kind, group, bytes, category, lifetime) in [
                        ("experts", "routed experts (header-exact intermediate slices)", charge.experts, Category::Experts, Lifetime::RESIDENT),
                        ("load", "Spark expert loading", *charge.load.as_ref().unwrap_or(&0), Category::Staging, load),
                        ("owners", "Spark rank I/O and execution owners", charge.owners, Category::Workspace, Lifetime::TARGET),
                        ("startup", cuteafd_core::memory_layout::spark_runtime_reserve_group(), charge.runtime, Category::Runtime, Lifetime::RESIDENT),
                    ] {
                        components.extend(
                            buffer(
                                format!("hy4_flash.spark.{rank}.{kind}.{count}"),
                                location,
                                bytes,
                                lifetime,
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
                                backing: format!("hy4_flash.spark.{rank}.experts.{count}"),
                            },
                        });
                    }
                    if let Some(online) = active_partial_cache
                        .filter(|pc| pc.pinned_layers == count)
                        .and_then(|pc| pc.online.as_ref())
                    {
                        for (name, group, bytes, category) in [
                            (
                                "expert_export",
                                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                                online.spark_export_arena_bytes,
                                Category::Experts,
                            ),
                            (
                                "expert_export_reg",
                                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
                                online.spark_export_reg_bytes,
                                Category::Transport,
                            ),
                        ] {
                            components.extend(
                                buffer(
                                    format!("hy4_flash.spark.{rank}.{name}.{count}"),
                                    location,
                                    bytes,
                                    Lifetime::TARGET,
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
                    }
                }
                for link in &self.links {
                    components.extend(with(link.components(maximum)?, &activation));
                }
            }
        }

        // Independent bundled tower shares the target/KV/expert joint solve.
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

pub fn planned_budget(gpu: u8, physical: u64, logical: u64, context: u64) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes: physical,
        logical_bytes: logical,
        headroom: cuteafd_loader_placement::placement::reserve::gpu("hy4_flash"),
        baseline: Baseline::Forecast {
            occupied: context,
            source: "CUDA context and modules on the coordinator GPU".into(),
            assumed: true,
        },
    }
}

/// The measured edge: one CUDA sample per GPU before weights.
pub fn measured_budget(gpu: u8, physical: u64, logical: u64, free: u64) -> Budget {
    Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes: physical,
        logical_bytes: logical,
        headroom: cuteafd_loader_placement::placement::reserve::gpu("hy4_flash"),
        baseline: Baseline::Sampled {
            free,
            phase: Phase::Load,
            source: "Hy4-flash pre-weight CUDA sample".into(),
        },
    }
}

pub fn spark_budget(rank: u8, bytes: u64) -> Budget {
    Budget {
        id: format!("spark{rank}"),
        locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        headroom: 0,
        baseline: Baseline::Forecast {
            occupied: 0,
            source: "Spark worker arena owned by the serving process".into(),
            assumed: false,
        },
    }
}
