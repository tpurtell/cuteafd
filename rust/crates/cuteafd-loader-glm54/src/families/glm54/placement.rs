//! Every byte a GLM-5.4 launch allocates, as named owners for the shared contract planner.
//!
//! No size is computed here that the engine computes too: buffers come from [`CacheLayout`], [`MarkLayout`],
//! [`StepLayout`] and [`ContextLayout`], weights and scratch from [`Launch`], the drafter's from [`LoopDrafter`].
//! The names of the owners are those the engine reports its allocations under.
mod record_scratch;
pub use record_scratch::RecordScratchPlan;

use super::{
    cache::bms_banks,
    dense::DenseCore,
    draft::{DraftHome, LoopDrafter},
    launch::{CardExperts, SparkCharge},
    routed::GEOMETRY,
    step::pinned_tables,
    window::PAGE_ROWS,
    CacheLayout, ContextLayout, GlmLoopConfig, LayerPlan, MarkLayout, StepLayout, StepShape,
};
use anyhow::Context as _;
use cuteafd_core::memory_layout::{Category, HostLayout, MemoryKind};
use std::collections::BTreeSet;
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_loader_placement::placement::executor_modes::GLM54;
use cuteafd_loader_placement::placement::planner::*;
use serving::{allowance, arena, buffer, physical_allowance, pinned, when};
use cuteafd_loader_placement::placement::{
    bms::BmsCharges, graph_reserve, plan_hops, residual_homes, AttentionClass, AttentionPlacement, ExpertHome, ExpertRange,
    FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, Onboard, Placement, PoolFacts, PoolLimits, PoolPolicy,
    PreparedSparkLink, ResidentWeights, SparkEndpointOwners, SparkIntakeCandidates, TerminalHome, Tp2Range,
};
use cuteafd_loader_placement::serving_capacity::{peer_wait_diagnostics, PackedRoutes, PeerStorageLayout, WeightArenaLayout};
use cuteafd_loader_plan::{placement::{draft::remote_dflash_bridge_owners, still_encoder::StillEncoder}, plan::encoder::EncoderKind};

/// GLM-5.4 decodes on one lane.
pub const LANES: u64 = 1;

/// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`) for a
/// GLM-5.4 [`CacheLayout`], matching `PrefixFamilyPageMapper::from_family_with_devices` 1:1 on both
/// 1-GPU (`Uniform`) and 2-GPU (`Parity` ContextSplit) layouts (`78` latent history banks + `21`
/// indexer banks), both non-BMS and BMS (`I4m`, `I4mRopeI8`).
pub fn spark_kv_components_for_layout(
    layout: &CacheLayout,
) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
    let rows = PAGE_ROWS as u64;
    anyhow::ensure!(
        layout.page_bytes > 0 && layout.page_bytes % PAGE_ROWS == 0,
        "invalid GLM-5.4 KV bank page bytes ({}) for {PAGE_ROWS} rows",
        layout.page_bytes
    );
    anyhow::ensure!(
        layout.index_page_bytes > 0 && layout.index_page_bytes % PAGE_ROWS == 0,
        "invalid GLM-5.4 indexer bank page bytes ({}) for {PAGE_ROWS} rows",
        layout.index_page_bytes
    );
    let kv_page = cuteafd_core::remote_arena::KvBankPage {
        page_bytes: layout.page_bytes as u64,
        records_per_page: rows,
        record_bytes: (layout.page_bytes / PAGE_ROWS) as u64,
        format_version: 1,
        bms: None,
    };
    let idx_page = cuteafd_core::remote_arena::KvBankPage {
        page_bytes: layout.index_page_bytes as u64,
        records_per_page: rows,
        record_bytes: (layout.index_page_bytes / PAGE_ROWS) as u64,
        format_version: 1,
        bms: None,
    };
    let kv_banks = u32::try_from(layout.banks)?;
    let idx_banks = u32::try_from(layout.index_banks)?;
    if kv_page == idx_page {
        Ok(vec![(
            kv_banks
                .checked_add(idx_banks)
                .context("GLM-5.4 bank count overflow")?,
            kv_page,
        )])
    } else {
        Ok(vec![(kv_banks, kv_page), (idx_banks, idx_page)])
    }
}

/// The drafter and what loading it takes.
#[derive(Debug, Clone)]
pub struct Draft {
    pub drafter: LoopDrafter,
    pub arena: WeightArenaLayout,
    load: DraftLoad,
}

#[derive(Debug, Clone, Copy)]
enum DraftLoad {
    Mount { file_bytes: u64, upload: usize },
    Push { staging: usize, upload: usize },
}

impl DraftLoad {
    fn new(drafter: &LoopDrafter) -> anyhow::Result<Self> {
        use cuteafd_loader_placement::push_load::{namespace, required_namespace};
        use cuteafd_loader_plan::draft_physical::GqaLoad;
        // Startup calls load_alone on the drafter, independently of the target's transfer.
        let snapshot = &drafter.snapshot;
        let push = required_namespace(snapshot, namespace(snapshot))?.is_some();
        let load = GqaLoad::new(snapshot, &drafter.config, drafter.representation, 0, 1, push)?;
        Ok(if push {
            Self::Push { staging: load.push_staging_bytes, upload: load.sync_upload_bytes }
        } else {
            let file_bytes = std::fs::metadata(snapshot.join("model.safetensors"))?.len();
            Self::Mount { file_bytes, upload: load.sync_upload_bytes }
        })
    }
}

impl Draft {
    pub fn new(drafter: LoopDrafter) -> anyhow::Result<Self> {
        let home = usize::from(drafter.home == DraftHome::Gpu1);
        let arena = WeightArenaLayout::new(format!("glm54/draft/{home}"), drafter.weights.iter().cloned())?;
        let load = DraftLoad::new(&drafter)
            .with_context(|| format!("loading the drafter in {}", drafter.snapshot.display()))?;
        let draft = Self { drafter, arena, load };
        let removed: u64 = draft.drafter.layout.owners().iter().filter(|owner| draft.in_arena(&owner.id)).map(|owner| owner.bytes).sum();
        anyhow::ensure!(removed == draft.arena.payload_bytes() as u64,
            "the drafter's weights take {removed} bytes, and its arena has {}", draft.arena.payload_bytes());
        Ok(draft)
    }

    fn location(&self) -> Location { Location::coordinator(u8::from(self.drafter.home == DraftHome::Gpu1)) }

    /// Whether an owner of the drafter's layout lies in its one weight arena.
    fn in_arena(&self, id: &str) -> bool {
        id == "markov_norms" || self.drafter.layout.weight_owners().any(|owner| owner.id == id)
    }

    fn components(&self, gpus: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = self.location();
        let mut out = weight_arena_components(&self.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::DrafterWeights)?;
        for owner in self.drafter.layout.allocations("", location) {
            let id = owner.id.trim_start_matches('.').to_owned();
            if self.in_arena(&id) { continue; }
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            out.push(Component::allocation(Allocation { id: format!("glm54.draft.{id}"), ..owner }, bytes, false, maximum));
        }
        // The target is loaded before Drafter::start. Both routes retire their staging before readiness.
        let load = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
        let upload = match self.load {
            DraftLoad::Mount { file_bytes, upload } => {
                out.extend(allowance(Location::HOST, file_bytes, load, "the drafter's weight file".into(), false, maximum));
                // Each joined BF16 source retires once its conversion has drained.
                let members = self.drafter.layout.weight_owners().filter_map(|owner| {
                    let matrix = owner.id.strip_suffix(".values")?;
                    Some(Allocation::buffer(format!("glm54.draft.load.{matrix}"), location, (2 * owner.bytes).max(256), load,
                        Category::Staging, "BF16 source of an FP8 drafter matrix"))
                }).collect::<Vec<_>>();
                if !members.is_empty() {
                    let group = Sequential { id: "glm54.draft.load".into(), members };
                    out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(group.peak(), maximum),
                        kind: ComponentKind::Sequential(group) });
                }
                upload
            }
            DraftLoad::Push { staging, upload } => {
                use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
                use cuteafd_loader_placement::shared::dense_read::{DEVICE_STAGING_OWNER, STEP_BYTES};
                let ring = RegisteredRing::registered_bytes(DEFAULT_SLOTS, DEFAULT_SLOT_BYTES).map_err(refusal)?;
                for rank in 0..gpus {
                    out.extend(buffer(format!("glm54.draft.load.ring.{rank}"), Location::PINNED, ring as u64,
                        load, Category::Staging, "drafter push receive ring", maximum));
                }
                if staging > 0 {
                    out.extend(buffer("glm54.draft.load.steps", Location::PINNED, staging as u64, load,
                        Category::Staging, "drafter push transform pool", maximum));
                    out.extend(buffer("glm54.draft.load.scratch", location, STEP_BYTES as u64, load,
                        Category::Staging, DEVICE_STAGING_OWNER, maximum));
                }
                upload
            }
        };
        out.extend(buffer("glm54.draft.load.sync_h2d", Location::PINNED, upload as u64, load,
            Category::Staging, "synchronous drafter uploads", maximum));
        let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        for owner in remote_dflash_bridge_owners(&self.drafter.bridge).map_err(refusal)? {
            out.extend(buffer(format!("glm54.draft.bridge.{}", owner.leaf), Location::coordinator(owner.gpu), owner.bytes,
                lifetime, owner.category, &owner.group, maximum));
        }
        Ok(out)
    }
}

/// Unified `#1567` partial/online expert cache contract override for `EXPERT_SWAP_BOUNDARY=static|on`
/// on 1×RTX + Sparks (`None` in default `off` mode).
#[derive(Debug, Clone)]
pub struct PartialCacheContract {
    pub pinned_layers: usize,
    /// Unified single-card weight arena covering whole-pinned `0..pinned_layers` plus partial-cached
    /// remote layers (`None` during `P == 0` zero-partial dry-run).
    pub arena_layout: Option<WeightArenaLayout>,
    /// Exact row capacity bound on GPU 0 RTX expert workspace (`decode_rows` when `P == 0`, `most_rows` when `P > 0`).
    pub workspace_rows: usize,
    pub card_workspace: [u64; 2],
    pub card_scratch: Vec<u64>,
    pub split: cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing,
    pub online: Option<cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing>,
}

#[derive(Debug, Clone)]
pub struct NativeDraft {
    pub depth: usize,
    /// One final-normed BF16 row per live request and per prefix mark, on the lead GPU only.
    pub pending_bytes: usize,
    /// One BF16 open page for each live request and each mark, after F-1 committed rows.
    pub open: Option<cuteafd_core::BmsStaging>,
    pub ranks: std::sync::Arc<[super::mtp::MtpStaging]>,
    pub workspace: cuteafd_loader_placement::formats::fitq2::RtxWorkspace,
    scratch: Vec<(String, u64)>,
}

impl NativeDraft {
    pub fn expert_allocations(&self) -> impl Iterator<Item = (&str, u64)> {
        self.scratch.iter().map(|(name, bytes)| (name.as_str(), *bytes))
            .chain([("output", self.workspace.requests[1] as u64)])
    }
}

/// Everything the solver needs of one launch.
#[derive(Debug, Clone)]
pub struct Glm54Inputs {
    /// With the KV format of the launch.
    pub cfg: GlmLoopConfig,
    pub plan: LayerPlan,
    pub shape: StepShape,
    pub context: Context,
    pub pool: PoolPolicy,
    /// What [`Self::pool`] was made from.
    pub pool_facts: PoolFacts,
    pub dense: DenseCore,
    /// The most scratch one attention, indexer or loop program takes.
    pub program_scratch: u64,
    pub steps: Vec<StepLayout>,
    /// By card; two cards only.
    pub contexts: Vec<ContextLayout>,
    /// Snapshots of the window that a card keeps.
    pub mark_slots: usize,
    /// What one of them counts for against the mark budget.
    pub mark_bytes: u64,
    pub weight_load: Vec<Allocation>,
    pub draft: Option<Draft>,
    pub(super) mtp: Option<NativeDraft>,
    pub vision: Option<StillEncoder>,
    /// The physical layers with experts, in the order they go to the cards.
    pub routed: Vec<usize>,
    pub card_experts: CardExperts,
    pub sparks: usize,
    pub spark_experts: Vec<Vec<SparkCharge>>,
    pub links: Vec<PreparedSparkLink>,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub code: Vec<u64>,
    pub graph_reserve: Vec<graph_reserve::Resolved>,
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
    pub budgets: Vec<Budget>,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Opt-in `#1520` Step 2 deterministic static expert cache charge (`None` by default,
    /// preserving 100% bit-identical v10 placement and owners when off).
    pub static_expert_cache: Option<cuteafd_loader_placement::placement::expert_cache::StaticExpertCacheCharge>,
    /// Opt-in `#1567` unified partial/online expert cache contract (`None` by default when `EXPERT_SWAP_BOUNDARY=off`).
    pub partial_expert_cache: Option<PartialCacheContract>,
    /// True when `KV_TIER=spark|spark-ddr5` requires 4 KiB dma-buf exportable KV/index allocations
    /// (`DMABUF_AFFINE_OVERALLOC_BYTES` per KV/index backing, `other_bytes == 0`; `false` when `off|host-ddr5`).
    pub dmabuf_kv: bool,
    pub(super) record_scratch: Option<RecordScratchPlan>,
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
pub use cuteafd_loader_placement::placement::expert_cache::PartialCacheFallback;

#[derive(Debug, Clone)]
pub struct Admitted {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    /// Admitted `#1567` unified partial/online expert cache (`None` in `EXPERT_SWAP_BOUNDARY=off`
    /// or when fallback to whole-layer `off` occurs).
    pub partial_expert_cache: Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    /// Exact cause when an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off`
    /// (`partial_expert_cache.is_none()`), so `plan` notes attribute Spark export vs card VRAM
    /// shortfalls accurately.
    pub partial_cache_fallback: Option<PartialCacheFallback>,
}

/// What a launch lacks that does not fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortfall {
    /// The smallest pool that the launch may have.
    pub pool_tokens: u64,
    /// The expert layers on the cards: as many as they have room for, so that the Sparks hold the fewest.
    pub held: usize,
    /// By budget: the bytes that are missing.
    pub missing: Vec<(String, u64)>,
}

impl std::fmt::Display for Shortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let missing = self.missing.iter().map(|(budget, bytes)| match *bytes as f64 / (1u64 << 20) as f64 {
            mib if mib < 1024.0 => format!("{budget} lacks {mib:.1} MiB"),
            mib => format!("{budget} lacks {:.1} GiB", mib / 1024.0),
        });
        write!(f, "with {} tokens of KV and {} expert layers on the cards, {}", self.pool_tokens, self.held,
            missing.collect::<Vec<_>>().join(" and "))
    }
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("GLM-5.4 memory: {detail}"))
}

fn refusal(error: anyhow::Error) -> Refusal { invalid(format!("{error:#}")) }

/// What remains of CUDA's use once everything is loaded, after subtracting the sample before the weights, the tracked
/// bytes and their rounding, the mapping of pinned memory, the stream slabs and, with the tower, its 64 MiB cuBLAS
/// buffer. The slabs are not in this figure; they have their own charge below. It appears while the expert programs load.
/// Measured on RTX PRO 6000 cards on 2026-12-26 and 27 with real weights and 4 MiB subtracted for the slabs
/// (`cuda_stream_slab_bytes`):
/// - One card: 10 MiB in five starts without the tower; 8, 10, 12 and 12 MiB in four with it.
/// - Two cards, each: 12 MiB with 3-bit and 16 MiB with 4-bit experts (#1212); 14 to 18 MiB with decode graphs on, after
///   subtracting the graphs' memory (#1266, #1388). A run under nsys had 32 MiB; that is not charged.
fn late_driver_bytes(gpus: usize) -> u64 { if gpus == 1 { 12 << 20 } else { 20 << 20 } }

/// The routes that `gpu` keeps for the check of one call of a layer's experts.
pub fn route_check(gpu: usize, slot: usize, layer: usize, call: usize) -> String {
    serving::RouteCheckOwners::id("glm54", gpu, slot, layer, call)
}

pub use serving::spark_location;

// vision_runtime.cu borrows a GEMM handle on the encoder thread. Its explicit
// workspace is already in the tower scratch, separate from library residency.
fn vision_blas(location: Location, option: usize, activation: Activation) -> serving::BlasOwners {
    serving::BlasOwners {
        name: format!("GLM-5.4 vision candidate {option}"), thread: "shared/blas/media".into(),
        process: match location.device {
            Device::Spark(rank) => format!("expertd-{rank}"),
            _ => "coordinator".into(),
        },
        location, gemm: true, lt: false, lifetime: Lifetime::RESIDENT, activation,
    }
}

/// Worker media loads before expert admission. Reconcile its sample with the
/// same resident SM121 owners that the joint solve charges on each replica.
pub fn spark_vision_blas_bytes(rank: usize) -> Result<u64, Refusal> {
    let owner = vision_blas(spark_location(rank), 0, Activation::always());
    let order = PhaseOrder::TARGET_THEN_DRAFT;
    Ok(serving::blas_components("sm_121", &[owner], 1, order)?.iter().filter_map(|component| match &component.kind {
        ComponentKind::PhysicalAllowance(a) if a.lifetime.contains(Phase::Load, order) => Some(a.bytes),
        _ => None,
    }).sum())
}

/// What the Sparks and card 0 exchange.
pub fn spark_links(sparks: usize, shape: &StepShape, replies: SparkReplyFormats) -> Result<Vec<PreparedSparkLink>, Refusal> {
    spark_links_with_masks(sparks, shape, replies, false)
}

/// Like [`spark_links`], opting into `#1520` §5.4 per-row `u32` cold-route mask staging when
/// `masked_routes` is `true`. Default `false` stays bit-identical to v10.
pub fn spark_links_with_masks(
    sparks: usize,
    shape: &StepShape,
    replies: SparkReplyFormats,
    masked_routes: bool,
) -> Result<Vec<PreparedSparkLink>, Refusal> {
    if sparks == 0 { return Ok(Vec::new()); }
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks).map_err(invalid)?;
    let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: shape.most_rows() as u32,
        ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
    let owners = SparkEndpointOwners { ranks: sparks, geometry: GEOMETRY, endpoint, rings };
    let link = if masked_routes {
        PreparedSparkLink::endpoint_with_masks("glm54.spark", 0, owners, shape.waves, true, true,
            SparkIntakeCandidates::Probed, replies.prefill(false), Lifetime::TARGET)?
    } else {
        PreparedSparkLink::endpoint("glm54.spark", 0, owners, shape.waves, true, true,
            SparkIntakeCandidates::Probed, replies.prefill(false), Lifetime::TARGET)?
    };
    Ok(vec![link])
}

impl Glm54Inputs {
    /// Opt in before solving so the native drafter and target share placement and page sizing.
    pub(super) fn plan_mtp(&mut self, launch: &super::Launch, depth: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.draft.is_none(), "native MTP and DFlash2 cannot share a launch");
        anyhow::ensure!(self.cfg == launch.catalog.cfg && self.gpus() == launch.bank.cards, "MTP launch mismatch");
        let ranks = (0..self.gpus()).map(|rank| super::mtp::MtpStaging::open(&launch.view, rank,
            self.gpus(), launch.bank.tile_order)).collect::<anyhow::Result<Vec<_>>>()?;
        for (rank, card) in ranks.iter().zip(&self.dense.cards) {
            if self.gpus() == 2 && rank.dense.iter().any(|p| p.stem.ends_with(".self_attn.o_proj")) {
                anyhow::ensure!(card.partial_bytes() == 4, "native MTP TP2 O projection requires FP32 exchange");
            }
        }
        let mut bank = launch.bank.clone();
        bank.rows = self.shape.decode_rows;
        let workspace = cuteafd_loader_placement::formats::fitq2::RtxWorkspace {
            rows: bank.rows, policy: super::routed::PROGRAMS, requests: bank.card_workspace()? };
        let slots = self.shape.sequences.checked_add(self.mark_slots).context("native MTP slots overflow")?;
        let pending_bytes = slots.checked_mul(self.cfg.hidden * 2).context("native MTP pending rows overflow")?;
        let open = if self.cfg.kv_cache.is_bms() {
            anyhow::ensure!(self.gpus() == 1, "GLM-5.4 BMS requires a single GPU");
            Some(cuteafd_core::BmsStaging::new(slots, 1, cuteafd_core::KV_BMS_MLA_CHANNELS, self.shape.decode_rows)
                .map_err(|error| anyhow::anyhow!("{error:?}"))?)
        } else { None };
        self.mtp = Some(NativeDraft { depth, pending_bytes, open, ranks: ranks.into(), workspace, scratch: bank.card_scratch_receipts()? });
        Ok(())
    }

    pub fn mtp(&self) -> Option<&[super::mtp::MtpStaging]> { self.mtp.as_ref().map(|mtp| &*mtp.ranks) }
    pub fn native_draft(&self) -> Option<&NativeDraft> { self.mtp.as_ref() }

    fn gpus(&self) -> usize { self.shape.gpus }

    fn mode(&self) -> LayerMode {
        if self.gpus() == 2 { LayerMode::ContextSplit } else { LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner } }
    }

    /// Tokens of one page of the pool. Two cards hold one of each pair of pages.
    pub fn page_rows(&self) -> u64 { (PAGE_ROWS * self.gpus()) as u64 }

    pub fn prefill(&self) -> PrefillShape {
        PrefillShape { rows: self.shape.prefill_rows as u64, waves: self.shape.waves as u64 }
    }

    fn maximum_pages(&self) -> u64 { self.pool.maximum_tokens().div_ceil(self.page_rows()) }

    /// The cache of each card for a pool of `pages`.
    pub fn cache(&self, pages: usize) -> anyhow::Result<CacheLayout> {
        CacheLayout::new(&self.cfg, self.gpus(), pages, self.shape.sequences, self.shape.most_rows())
    }

    /// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`)
    /// matching `PrefixFamilyPageMapper::from_family_with_devices` 1:1 on both 1-GPU (`Uniform`)
    /// and 2-GPU (`Parity` ContextSplit) layouts (`78` latent history banks + `21` indexer banks).
    pub fn spark_kv_components(&self) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
        spark_kv_components_for_layout(&self.cache(1)?)
    }

    fn hop_spec(&self) -> HopSpec {
        HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (self.cfg.hidden * 2) as u64,
            rows: self.shape.most_rows() as u64, lanes: LANES, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Head }
    }

    pub fn request(&self, onboard: Onboard, replies: SparkReplyFormats) -> Request {
        Request {
            context: self.context,
            pool: self.pool.requested().map_or(Pin::Auto, Pin::Exact),
            onboard: match onboard { Onboard::Auto => Pin::Auto, Onboard::Layers(count) => Pin::Exact(count as u64) },
            prefill: Pin::Exact(self.prefill()),
            operation: Operation::Serving,
            resident_weight_limit: self.resident_weight_limit,
            spark_reply_formats: replies,
        }
    }

    pub fn admit(&self, request: Request) -> Result<Admitted, Refusal> {
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(request, self.budgets.clone(), self,
            &self.pool, "GLM-5.4")?;
        Ok(Admitted {
            placement: self.execution(&solved)?,
            solved,
            partial_expert_cache: None,
            partial_cache_fallback: None,
        })
    }

    /// What the devices lack for `request`, or nothing if memory is not what it fails for.
    pub fn shortfall(&self, request: Request) -> Result<Option<Shortfall>, Refusal> {
        const ROOM: u64 = 1 << 44;
        let mut wide = self.clone();
        for budget in &mut wide.budgets {
            budget.physical_bytes += ROOM;
            budget.logical_bytes += ROOM;
            // A measured device has as much more free; what was in use on it stays the same.
            if let Baseline::Sampled { free, .. } = &mut budget.baseline { *free += ROOM; }
        }
        // Left to itself, the launch would go without the tower.
        wide.vision = wide.vision.filter(|vision| vision.candidates.iter().all(|home| home.kind != EncoderKind::Off));
        let mut smallest = PoolFacts { requested: Some(self.pool.floor()), ..self.pool_facts.clone() };
        for card in &mut smallest.memory { card.available_bytes += ROOM; }
        wide.pool = cuteafd_loader_placement::placement::prepare_pool(smallest).map_err(invalid)?;
        let missing = |held: usize| {
            // The limit on a card's weights is a wish of the user, not memory that is missing.
            let solved = wide.admit(Request { onboard: Pin::Exact(held as u64), resident_weight_limit: None, ..request.clone() })?.solved;
            let mut missing = Vec::new();
            // The solved budgets, because the solver moves what was in use on a card from its budget to the plan's owners.
            for budget in &solved.budgets {
                let needed = solved.phases.iter().filter(|phase| phase.budget == budget.id).map(|phase| phase.owned + phase.opaque).max();
                let bytes = (needed.unwrap_or(0) + ROOM).saturating_sub(budget.available()?);
                if bytes > 0 { missing.push((budget.id.clone(), bytes)); }
            }
            Ok::<_, Refusal>(missing)
        };
        let all = self.routed.len();
        let held = match request.onboard {
            Pin::Exact(held) => held as usize,
            _ if self.sparks == 0 => all,
            _ => {
                // Each layer more takes room on the cards: find the last one that they have it for.
                let (mut fits, mut full) = (0, all);
                while full - fits > 1 {
                    let middle = (fits + full) / 2;
                    if missing(middle)?.iter().any(|(budget, _)| budget.starts_with("rtx")) { full = middle } else { fits = middle }
                }
                fits
            }
        };
        let missing = missing(held)?;
        Ok((!missing.is_empty()).then(|| Shortfall { pool_tokens: self.pool.floor(), held, missing }))
    }

    fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = vec![self.mode(); self.cfg.layers];
        if solved.decisions.attention != modes || solved.decisions.prefill != self.prefill() || solved.decisions.lanes != LANES {
            return Err(invalid("the solved launch is not the prepared one"));
        }
        let local = solved.decisions.onboard_layers.iter().flatten().copied().collect::<std::collections::BTreeSet<_>>();
        let count = local.len();
        if local != self.routed[..count].iter().copied().collect() {
            return Err(invalid("the layers on the cards are not the first ones of the order"));
        }
        let pair = self.gpus() == 2;
        let peak = |gpu: usize| {
            if let Some(pc) = self.partial_expert_cache.as_ref().filter(|_| gpu == 0) {
                return pc.arena_layout.as_ref().map_or(0, |a| a.bytes() as u64)
                    + pc.card_workspace.iter().sum::<u64>();
            }
            match count {
                0 => 0,
                _ => self.card_experts.arenas[gpu][count - 1].bytes() as u64 + self.card_experts.workspace.iter().sum::<u64>(),
            }
        };
        let first = local.first().copied().unwrap_or(0);
        let spec = self.hop_spec();
        let attention = if pair { AttentionPlacement::Context } else { AttentionPlacement::Heads };
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![(AttentionClass::Mla, attention)],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode, experts: match () {
                _ if !self.cfg.is_moe(layer) => ExpertHome::Dense,
                _ if !local.contains(&layer) => ExpertHome::Spark,
                _ if pair => ExpertHome::RtxTp2,
                _ => ExpertHome::RtxWhole { gpu: 0 },
            } }).collect(),
            movables: Vec::new(),
            expert_ranges: (0..self.gpus()).map(|gpu| if pair { ExpertRange { first: 0, layers: 0, peak_bytes: 0 } }
                else { ExpertRange { first, layers: count, peak_bytes: peak(gpu) } }).collect(),
            residual: residual_homes(&modes, &spec).map_err(invalid)?,
            hops: plan_hops(&modes, &spec).map_err(invalid)?,
            tp2: (pair && count > 0).then(|| Tp2Range { first, layers: count, peak_bytes: [peak(0), peak(1)] }),
            draft_experts: None,
            items: (0..self.gpus()).map(|gpu| solved.items(Location::coordinator(gpu as u8))).collect::<Result<_, _>>()?,
        };
        GLM54.check(&placement).map_err(invalid)?;
        Ok(placement)
    }

    /// What card `gpu` allocates whatever the solver decides, and its pinned host memory.
    fn card(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let rows = self.shape.most_rows();
        let mut out = Vec::new();
        let mut add = |id: String, location: Location, bytes: usize, category: Category, group: &str|
            out.extend(buffer(id, location, bytes as u64, Lifetime::TARGET, category, group, maximum));

        // Dense weights are resident and added below; here is what running them takes.
        let card = &self.dense.cards[gpu];
        if let Some(scratch) = &card.scratch {
            add(format!("glm54.dense.{gpu}.scratch"), location, scratch.packed_bytes().map_err(refusal)?, Category::Workspace,
                "scratch of the encoded dense matrices");
        }
        add(format!("glm54.dense.{gpu}.plain8_rot64_scratch"), location, card.plain8_rot64_scratch, Category::Workspace,
            "scratch of native plain8 rot_out=64 dense matrices");
        if let Some(scratch) = &card.head_scratch {
            for (name, bytes) in scratch.storage().map_err(refusal)?.owners {
                add(format!("glm54.head.{gpu}.scratch.{}", name.replace(' ', "_")), location, bytes, Category::Workspace, "scratch of the encoded LM head");
            }
        }
        add(format!("glm54.dense.{gpu}.joined"), location, card.joined_bytes, Category::Workspace, "gate and up of one INT8 launch");
        add(format!("glm54.scratch.{gpu}"), location, self.program_scratch as usize, Category::Workspace,
            "scratch of the attention, indexer and loop programs");

        if let Some(scratch) = self.record_scratch() {
            add(RecordScratchPlan::id(gpu), location, scratch.raw, Category::Workspace,
                "Spark KV compact staging and loop-retained scatter banks");
        }

        // Snapshots of the window.
        let mark = MarkLayout::new(&self.cfg, self.gpus()).bytes().map_err(refusal)?;
        add(format!("glm54.cache.{gpu}.marks"), location, mark.checked_mul(self.mark_slots).ok_or(Refusal::Overflow("GLM-5.4 marks"))?,
            Category::Prefix, "snapshots of the second cycle's window");
        if self.cfg.kv_cache.is_bms() {
            let units = (self.shape.prefill_rows * self.shape.waves) as u64;
            let charges = BmsCharges::new(bms_banks(&self.cfg) as u64, self.shape.sequences as u64,
                self.shape.decode_rows as u64, units).map_err(invalid)?;
            // Both slot tables are one buffer of the card, with a pinned copy each.
            for (table, rows) in ["decode", "prefill"].into_iter().zip(charges.slot_rows) {
                add(format!("glm54.bms.{gpu}.slots.{table}.upload"), Location::PINNED, rows * 4, Category::Staging,
                    cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER);
            }
            for (group, bytes) in charges.owners().map_err(invalid)? {
                if group == cuteafd_core::KV_BMS_SEAL_LIST_OWNER {
                    // History and window pages have ids of their own.
                    for list in ["history", "window"] {
                        add(format!("glm54.bms.{gpu}.seal.{list}"), location, bytes as usize, Category::Kv, group);
                        add(format!("glm54.bms.{gpu}.seal.{list}.upload"), Location::PINNED, bytes as usize, Category::Staging, group);
                    }
                    continue;
                }
                add(format!("glm54.bms.{gpu}.{}", group.replace(' ', "_")), location, bytes as usize, Category::Kv, group);
            }
        }
        if self.gpus() == 2 {
            // Either turn can receive an encoded O partial, including at full prefill capacity.
            let peer = PeerStorageLayout::new(2, rows * self.cfg.hidden * card.partial_bytes(), peer_wait_diagnostics()).map_err(refusal)?;
            for (name, bytes) in [("recv.0", peer.receive_bytes), ("recv.1", peer.receive_bytes), ("control", peer.control_bytes),
                ("progress", peer.progress_bytes), ("abort", 256)] {
                add(format!("glm54.peer.{gpu}.{name}"), location, bytes, Category::Transport, "exchange of the two cards' halves");
            }
            let context = &self.contexts[gpu];
            add(format!("glm54.context_exchange.{gpu}"), location, context.exchange_bytes, Category::Transport,
                "queries, candidates and partials of the two cards");
            out.extend(arena(&context.staging, location, Category::Workspace, "a unit's history gathered from two cards", maximum));
            out.extend(arena(&context.workspace, location, Category::Workspace, "partials and copy tables of the two cards", maximum));
            out.extend(pinned(pinned_tables(&context.uploads), "uploaded copy tables", maximum));
        }

        let steps = &self.steps[gpu];
        out.extend(arena(&steps.step, location, Category::Workspace, "buffers of one layer", maximum));
        for (_, wave) in &steps.waves { out.extend(arena(wave, location, Category::Workspace, "buffers of a step or unit in flight", maximum)); }
        for (_, wave) in &steps.uploads { out.extend(pinned(pinned_tables(wave), "uploaded step tables", maximum)); }
        out.extend(weight_arena_components(&card.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::Weights)?);
        out.extend(self.pool_owners(gpu, maximum)?);
        if let Some(native) = &self.mtp {
            if gpu == 0 {
                out.extend(buffer("glm54.mtp.0.pending", location, native.pending_bytes as u64, Lifetime::TARGET,
                    MemoryKind::DrafterKv.category(), "native MTP pending hidden rows", maximum));
                if let Some(open) = native.open {
                    let bytes = open.bytes().map_err(|error| refusal(anyhow::anyhow!("{error:?}")))?;
                    out.extend(buffer("glm54.mtp.0.open", location, bytes, Lifetime::TARGET,
                        Category::Kv, cuteafd_core::KV_BMS_STAGING_OWNER, maximum));
                }
            }
            // Each execution backing is one driver request. fixed_request_tails prices it individually.
            for (name, bytes) in native.expert_allocations() {
                out.extend(buffer(format!("glm54.mtp.{gpu}.{name}"), location, bytes, Lifetime::TARGET,
                    Category::Workspace, "native MTP expert execution", maximum));
            }
            // One draft bank of each kind, indexed by the same page ids, including the padding page.
            let one = self.cache(1).map_err(refusal)?;
            for (name, page) in [("kv", one.page_bytes), ("index", one.index_page_bytes)] {
                let first = (1 + super::cache::PADDING_PAGES) as u64 * page as u64;
                let owner = Allocation::buffer(format!("glm54.mtp.{gpu}.{name}"), location, first, Lifetime::TARGET,
                    MemoryKind::DrafterKv.category(), "native MTP history");
                out.push(Component::allocation(owner, ByteCurve::linear_rounded(first, page as u64, maximum,
                    SM120_ALLOCATION_GRANULARITY_BYTES), false, maximum));
            }
        }

        out.extend(allowance(location, self.graph_reserve[gpu].bytes, Lifetime { first: Phase::Warmup, last: Phase::Growth },
            graph_reserve::source(&format!("glm54.graphs.{gpu}")), true, maximum));
        out.extend(physical_allowance(location, self.code[gpu], "GLM-5.4 program code".into(), true, maximum));
        out.extend(physical_allowance(location, late_driver_bytes(self.gpus()), format!("glm54/driver-after-sample/gpu{gpu}"), true, maximum));
        let streams = 2
            + cuteafd_loader_placement::push_load::COPY_STREAMS as u64
            + u64::from(gpu == 0 && self.partial_expert_cache.as_ref().is_some_and(|pc| pc.online.is_some()));
        out.extend(physical_allowance(location, cuda_stream_slab_bytes(streams)?,
            format!("glm54/driver-stream-slabs/gpu{gpu} ({streams} streams)"), false, maximum));
        Ok(out)
    }

    /// The two allocations that grow with the pool: the latent banks, each looped one with its window, and the index.
    fn pool_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let one = self.cache(1).map_err(refusal)?;
        let bytes = |bytes: anyhow::Result<usize>| bytes.map(|bytes| bytes as u64).map_err(refusal);
        let dmabuf_pad = if self.dmabuf_kv {
            cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
        } else {
            0
        };
        Ok([("kv", bytes(one.bytes())?, one.page_stride(), "latent records: 78 histories and 28 windows"),
            ("index", bytes(one.index_bytes())?, one.index_page_stride(), "indexer keys: 21 histories")]
            .into_iter().map(|(name, first, page, group)| Component::allocation(
                Allocation::buffer(format!("glm54.cache.{gpu}.{name}"), Location::coordinator(gpu as u8), first + dmabuf_pad, Lifetime::TARGET,
                    Category::Kv, group),
                ByteCurve::linear_rounded(first + dmabuf_pad, page as u64, maximum, SM120_ALLOCATION_GRANULARITY_BYTES), false, maximum))
            .collect())
    }

    /// Card expert execution workspace (`scratch`, `output`, request tail, and TP2 routes),
    /// charged whenever `held > 0` OR `static_expert_cache`/`partial_expert_cache` holds `S > 0` experts (`#1520` §2.1).
    fn card_expert_workspace(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        self.card_expert_workspace_for(held, self.card_experts.workspace, &self.card_experts.scratch, maximum)
    }

    fn card_expert_workspace_for(
        &self,
        held: usize,
        workspace: [u64; 2],
        scratch: &[u64],
        maximum: u64,
    ) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for gpu in 0..self.card_experts.arenas.len() {
            let location = Location::coordinator(gpu as u8);
            for (name, bytes) in ["scratch", "output"].into_iter().zip(workspace) {
                out.extend(buffer(format!("glm54.experts.{gpu}.{name}.{held}"), location, bytes, Lifetime::RESIDENT,
                    Category::Workspace, "expert programs on the card", maximum));
            }
            out.extend(request_list_tail(&format!("glm54.experts.{gpu}.scratch.{held}"), location, Lifetime::RESIDENT,
                scratch.to_vec(), maximum)?);
        }
        if self.gpus() == 2 {
            // Card 0 routes and sends its choice. Units take the two slots of a wave in turn.
            let (rows, waves) = (self.shape.most_rows(), self.shape.waves);
            let routes = PackedRoutes::new(rows, self.cfg.topk);
            let peer = PeerStorageLayout::new(2 * waves, routes.bytes, peer_wait_diagnostics()).map_err(refusal)?;
            for gpu in 0..2 {
                let names = (0..2 * waves).map(|slot| (format!("recv.{slot}"), peer.receive_bytes))
                    .chain([("control".into(), peer.control_bytes), ("progress".into(), peer.progress_bytes), ("abort".into(), 256)]);
                for (name, bytes) in names {
                    out.extend(buffer(format!("glm54.routes.{gpu}.{name}.{held}"), Location::coordinator(gpu), bytes as u64,
                        Lifetime::TARGET, Category::Transport, "routes sent to the second card", maximum));
                }
            }
        }
        Ok(out)
    }

    /// What the cards allocate when they hold the first `held` layers of the order.
    fn held_on_cards(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (gpu, arenas) in self.card_experts.arenas.iter().enumerate() {
            let location = Location::coordinator(gpu as u8);
            out.extend(weight_arena_components(&arenas[held - 1], location, Lifetime::RESIDENT, maximum, MemoryKind::Experts)?);
        }
        out.extend(self.card_expert_workspace(held, maximum)?);
        Ok(out)
    }

    fn held_on_sparks(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (rank, charge) in self.spark_experts[held].iter().enumerate() {
            let location = spark_location(rank);
            for (name, group, bytes, category) in [
                ("experts", "routed experts", charge.experts, Category::Experts),
                ("owners", "Spark rank I/O and execution owners", charge.owners, Category::Workspace),
                ("startup", cuteafd_core::memory_layout::spark_runtime_reserve_group(), charge.runtime, Category::Runtime),
            ] {
                out.extend(buffer(format!("glm54.spark.{rank}.{name}.{held}"), location, bytes, Lifetime::RESIDENT, category, group, maximum));
            }
            // The worker retires the reader or push receiver before opening the serving owners.
            if let Ok(load) = charge.load {
                out.extend(buffer(format!("glm54.spark.{rank}.load.{held}"), location, load.saturating_sub(charge.owners),
                    Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging,
                    "what loading takes beyond the serving owners", maximum));
            }
            out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(charge.experts, maximum),
                kind: ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm121Arena, location,
                    lifetime: Lifetime::RESIDENT, backing: format!("glm54.spark.{rank}.experts.{held}") } });
        }
        for link in &self.links { out.extend(link.components(maximum)?); }
        Ok(out)
    }

    fn check(&self, request: &Request) -> Result<(), Refusal> {
        self.check_record_scratch().map_err(refusal)?;
        let (gpus, counts) = (self.gpus(), self.routed.len() + 1);
        let by_card = [self.dense.cards.len(), self.steps.len(), self.code.len(), self.graph_reserve.len(), self.card_experts.arenas.len()];
        if !matches!(gpus, 1 | 2) || by_card.iter().any(|&len| len != gpus) || self.contexts.len() != if gpus == 2 { 2 } else { 0 }
            || self.card_experts.arenas.iter().any(|arenas| arenas.len() + 1 != counts)
            || self.spark_experts.len() != counts || self.spark_experts.iter().any(|ranks| ranks.len() != self.sparks)
            || self.links.is_empty() != (self.sparks == 0)
            || request.context.maximum != self.context.maximum || self.context.maximum != self.shape.context as u64
            || !(1..=self.shape.decode_rows).contains(&self.shape.sequences) || self.maximum_pages() == 0 {
            return Err(invalid("the facts of the launch do not belong together"));
        }
        if self.draft.as_ref().is_some_and(|draft| draft.drafter.home == DraftHome::Gpu1) && gpus == 1 {
            return Err(invalid("the drafter is on a second card, and there is one"));
        }
        if self.static_expert_cache.is_some() && self.partial_expert_cache.is_some() {
            return Err(invalid("static_expert_cache and partial_expert_cache are mutually exclusive"));
        }
        if let Some(pc) = &self.partial_expert_cache {
            if gpus != 1 {
                return Err(invalid(format!(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires 1 coordinator GPU, not {gpus}"
                )));
            }
            if self.sparks == 0 {
                return Err(invalid(
                    "EXPERT_SWAP_BOUNDARY partial expert cache requires active Sparks",
                ));
            }
            if pc.pinned_layers >= self.routed.len() {
                return Err(invalid(format!(
                    "partial expert cache pins {} layers, leaving no Spark-backed remote layers out of {}",
                    pc.pinned_layers,
                    self.routed.len()
                )));
            }
            if pc.workspace_rows == 0 || pc.workspace_rows > self.shape.most_rows() {
                return Err(invalid(format!(
                    "partial expert cache workspace_rows {} outside 1..={}",
                    pc.workspace_rows,
                    self.shape.most_rows()
                )));
            }
        }
        if let Some(cache) = self
            .static_expert_cache
            .as_ref()
            .filter(|cache| cache.plan.has_cached_experts())
        {
            let pinned = cache.plan.pinned_layer_count;
            if pinned > self.routed.len() {
                return Err(invalid(format!(
                    "static expert cache pins {pinned} layers, exceeding {} routed layers",
                    self.routed.len()
                )));
            }
            if self.sparks == 0 && pinned != self.routed.len() {
                return Err(invalid(
                    "static expert cache leaves layers unpinned but there are no Sparks to hold them",
                ));
            }
            let expected_pinned: BTreeSet<usize> = self.routed[..pinned].iter().copied().collect();
            let actual_pinned: BTreeSet<usize> = cache
                .plan
                .layers
                .iter()
                .filter(|layer| layer.pinned_whole)
                .map(|layer| layer.layer_id)
                .collect();
            if actual_pinned != expected_pinned {
                return Err(invalid(format!(
                    "static expert cache pinned layers {actual_pinned:?} do not match onboard order prefix {expected_pinned:?}"
                )));
            }
        }
        Ok(())
    }
}

impl Recipe for Glm54Inputs {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        self.check(request)?;
        let maximum = self.maximum_pages();
        let mut components = Vec::new();
        for gpu in 0..self.gpus() { components.extend(self.card(gpu, maximum)?); }
        if let Some(draft) = &self.draft { components.extend(draft.components(self.gpus(), maximum)?); }
        if let Some(ranks) = self.mtp() {
            if self.draft.is_some() || ranks.len() != self.gpus() { return Err(invalid("MTP launch mismatch")); }
            for (gpu, rank) in ranks.iter().enumerate() {
                components.extend(weight_arena_components(&rank.arena, Location::coordinator(gpu as u8),
                    Lifetime::RESIDENT, maximum, MemoryKind::DrafterWeights)?);
            }
            let peak = ranks.iter().map(|rank| rank.host_bytes).max().unwrap_or(0);
            components.extend(allowance(Location::HOST, peak, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad },
                "GLM-5.4 native MTP staging".into(), false, maximum));
        }
        if let Some(geometry) = &self.expert_usage {
            components.extend(cuteafd_loader_placement::placement::expert_usage::components(geometry, &[0], maximum)?);
        }
        components.extend(self.weight_load.iter().cloned().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            Component::allocation(owner, bytes, false, maximum)
        }));
        components.extend(serving::ServingOwners {
            selector: serving::SelectorOwners { location: Location::coordinator(0), capacity: self.shape.decode_rows,
                vocab: self.cfg.vocab_size, device_sampling: true },
            prefix: self.host_prefix,
        }.components_with_kv_tier(maximum, self.kv_tier_host.as_ref())?);

        let mode = self.mode();
        let modes = vec![mode; self.cfg.layers];
        let spec = self.hop_spec();
        let hops = plan_hops(&modes, &spec).map_err(invalid)?;
        let hops = cuteafd_loader_placement::placement::hop_buffer_bytes(&hops, &spec, self.gpus())
            .ok_or(Refusal::Overflow("GLM-5.4 residual hops"))?;
        for (gpu, &bytes) in hops.iter().enumerate() {
            components.extend(buffer(format!("glm54.hops.{gpu}"), Location::coordinator(gpu as u8), bytes, Lifetime::TARGET,
                Category::Transport, "the residual stream sent to the other card", maximum));
        }

        let mut variables: Vec<_> = (0..self.cfg.layers).map(|layer| Variable::Attention { layer, values: vec![mode] }).collect();
        variables.extend([Variable::Prefill(vec![self.prefill()]), Variable::Lanes(vec![LANES])]);
        let onboard = variables.len();
        variables.push(Variable::Onboard { layers: self.routed.clone(), destination: (0..self.gpus() as u8).collect(),
            counts: (0..=self.routed.len()).collect() });
        if self.sparks > 0 {
            variables.push(Variable::ExpertHome { layers: self.routed.clone(), rank_sets: vec![(0..self.sparks as u8).collect()] });
        }
        let active_static_cache = self
            .static_expert_cache
            .as_ref()
            .filter(|cache| cache.plan.has_cached_experts());
        let active_partial_cache = self.partial_expert_cache.as_ref();
        let mut requires = Vec::new();
        for held in 0..=self.routed.len() {
            // Sparks hold what the cards don't. With every layer on the cards there must be no Sparks in the launch.
            // When a static/partial expert cache is active, lock `onboard` to `pinned_layer_count` so `Onboard::Auto`
            // cannot silently choose a different `held` that omits the staged cache arena.
            if (held == self.routed.len()) != (self.sparks == 0)
                || self.spark_experts[held].iter().any(|rank| rank.load.is_err())
                || active_static_cache.is_some_and(|cache| cache.plan.pinned_layer_count != held)
                || active_partial_cache.is_some_and(|pc| pc.pinned_layers != held)
            {
                requires.push(Requires { when: Choice { variable: onboard, option: held }, any_of: vec![] });
                continue;
            }
            let activation = Activation::choice(onboard, held);
            if let Some(pc) = active_partial_cache.filter(|pc| pc.pinned_layers == held) {
                if let Some(arena) = &pc.arena_layout {
                    components.extend(when(
                        weight_arena_components(arena, Location::coordinator(0), Lifetime::RESIDENT, maximum, MemoryKind::Experts)?,
                        &activation,
                    ));
                }
                components.extend(when(
                    self.card_expert_workspace_for(held, pc.card_workspace, &pc.card_scratch, maximum)?,
                    &activation,
                ));
                components.extend(when(
                    cuteafd_loader_placement::placement::expert_cache::fitq2_partial_cache_components(
                        "glm54",
                        0,
                        &pc.split,
                        pc.online.as_ref(),
                        maximum,
                    )?,
                    &activation,
                ));
                if self.sparks > 0 {
                    components.extend(when(self.held_on_sparks(held, maximum)?, &activation));
                    if let Some(online) = &pc.online {
                        components.extend(when(
                            online.spark_export_components("glm54", self.sparks, held, maximum),
                            &activation,
                        ));
                    }
                }
                continue;
            }
            let static_cache_for_held = active_static_cache
                .filter(|cache| cache.plan.pinned_layer_count == held);
            if held > 0 {
                components.extend(when(self.held_on_cards(held, maximum)?, &activation));
            } else if static_cache_for_held.is_some() {
                // #1520 §2.1: P == 0 && S > 0 still runs card expert programs -> charge workspace cleanly!
                components.extend(when(self.card_expert_workspace(0, maximum)?, &activation));
            }
            if let Some(cache) = static_cache_for_held {
                for gpu in 0..self.gpus() {
                    let cache_comps = cuteafd_loader_placement::placement::expert_cache::static_cache_components_without_exec_workspace(
                        "glm54",
                        gpu as u8,
                        &cache.plan.ledger,
                        maximum,
                    )?;
                    components.extend(when(cache_comps, &activation));
                }
            }
            if self.sparks > 0 { components.extend(when(self.held_on_sparks(held, maximum)?, &activation)); }
        }
        if self.gpus() == 2 {
            // A looped layer has two calls.
            components.extend(serving::RouteCheckOwners { family: "glm54", rows: self.shape.most_rows(), topk: self.cfg.topk, waves: self.shape.waves }
                .components(&self.routed, |layer| super::routed::calls(&self.plan, layer), onboard, maximum));
        }
        let mut rtx_blas = Vec::new();
        // Ordinary target rows use native vocab_head_rows or the encoded head.
        // DFlash with a BF16 head retains a GEMM handle on card 0 even when
        // the drafter body is on card 1 (RemoteDflash's target bridge).
        if self.draft.is_some() && self.dense.cards[0].head_scratch.is_none() {
            rtx_blas.push(serving::BlasOwners {
                name: "GLM-5.4 DFlash vocabulary".into(), process: "coordinator".into(),
                thread: "shared/blas/vocabulary".into(), location: Location::coordinator(0),
                gemm: true, lt: false, lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth },
                activation: Activation::always(),
            });
        }
        if let Some(vision) = &self.vision {
            let variable = variables.len();
            vision.extend(&mut variables, &mut components, maximum)?;
            vision.require_spark_worker(&variables, &mut requires);
            // Spark SM121 media cuBLAS owners are emitted by StillEncoder::extend
            // (process glm54-media-worker-{rank}); only charge RTX here.
            for (option, home) in vision.candidates.iter().enumerate() {
                if let EncoderKind::Rtx { gpu } = home.kind {
                    rtx_blas.push(vision_blas(
                        Location::coordinator(gpu as u8),
                        option,
                        Activation::choice(variable, option),
                    ));
                }
            }
        }
        components.extend(serving::blas_components("sm_120", &rtx_blas, maximum, PhaseOrder::TARGET_THEN_DRAFT)?);
        fixed_request_tails(&mut components, maximum, &[])?;
        components.extend(pooled_small_request_selections(&components, &variables, PhaseOrder::TARGET_THEN_DRAFT, maximum)?);
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.sparks > 0).then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            resident_weight_limit: request.resident_weight_limit,
            page_rows: self.page_rows(),
            pool_page_multiple: 1,
            maximum_pages: maximum,
            gpus: self.gpus(),
            variables,
            requires,
            components,
        };
        contract.add_driver_page_tables();
        Ok(contract)
    }
}

/// The share of the host's memory, with `quota` for the prefix cache.
pub fn host_ledger(solved: &ResolvedPlan, quota: u64) -> Result<HostLayout, Refusal> {
    serving::host_ledger(solved, quota, "GLM-5.4")
}

impl Glm54Inputs {
    /// Effective coordinator host prefix bytes charged in admission and `cuteafd plan`:
    /// exact byte-based `KvTierHostVaultPlan::total_pinned_bytes` when `KV_TIER` is enabled,
    /// or legacy `host_prefix.quota_bytes` when `KV_TIER=off`.
    pub fn effective_host_budget_bytes(&self) -> u64 {
        self.kv_tier_host
            .map_or(self.host_prefix.quota_bytes, |plan| plan.total_pinned_bytes)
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
}

#[cfg(test)]
pub(crate) mod tests;
