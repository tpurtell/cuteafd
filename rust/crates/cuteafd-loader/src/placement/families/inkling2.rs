//! Inkling 2 Small physical owners for the shared contract planner (#1930).
//!
//! A family supplies facts, never a private solver. Both edges, `cuteafd plan
//! --layout` and serving startup, prepare one [`InklingInputs`] and submit it
//! to [`planner::solve`](crate::placement::planner::solve). They differ only
//! in the coordinator [`Baseline`] (planned context forecast vs one measured
//! sample). Every owner is named once:
//!
//! - target arena per coordinator rank (globals and each owned layer's
//!   attention, convolutions, norms, router and residual queries), one backing
//!   plus one tail;
//! - RTX expert arena per onboarding count (whole on one RTX, TP2 halves on a
//!   pair) with the installed package's executor workspace;
//! - Spark experts per rank per onboarding count, with their I/O, typed
//!   execution owners, runtime residual and SM121 arena page tables;
//! - KV pool pages for the eight global layers only, charged by the layer's
//!   attention mode (heads: half the KV heads per rank; context: page parity,
//!   plus the shared context exchange; layers: the whole owner); the forty
//!   sliding-window layers keep per-sequence append rings, and every layer
//!   keeps its short-conv lag rows, both in the prefix-mark arena that scales
//!   with concurrency, not context, and split or replicated the same way;
//! - per-sequence page tables, decode lane and per-slot prefill unit owners
//!   (projections, relative logits, attention, residual stack, router, expert
//!   activation staging), TP2 expert exchange and the boundary hop on a pair,
//!   head rows, selector;
//! - one canonical graph reserve per device, loaded code, stream slabs, BLAS;
//! - host: prefix quota, upload staging, mount source, transport;
//! - optional: bundled dSpark drafter arena (own arena, `DraftHome` domain)
//!   and the bundled vision tower (own arena, `Encoder` domain).
//!
//! No figure here is a margin: unmeasured owners say so in their source.
use super::super::planner::*;
use super::super::{
    plan_hops, residual_homes, AttentionClass, AttentionPlacement, ExecutorModes, ExpertHome, ExpertRange,
    FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, MovableId, Placement, PoolLimits,
    ResidentWeights, TerminalHome, Tp2Range,
};
use crate::families::inkling2::{experts::LayerExperts, weight_layout::CoordinatorWeights, Inkling2Config};
use crate::serving_capacity::WeightArenaLayout;
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;

/// KV page quantum of the global layers (64-token pages).
pub const PAGE_ROWS: u64 = 64;
/// Prefill transport endpoints: one shared link (LaneSupport::One).
pub const LANES: u64 = 1;
/// Default decode/verify rows per step (`DECODE_ROWS=auto`).
pub const DECODE_ROWS: u32 = 64;
/// Maximum decode/verify rows per step supported by exported Inkling 2 decode programs.
pub const MAX_DECODE_ROWS: u32 = 128;
const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

/// What the Inkling 2 executor runs, on the shared attention-placement
/// mechanism (`ATTENTION_PLACEMENT`): every layer is GQA 48/8, so all three
/// placements partition it.
/// - `heads` (auto on a pair): 24 query and 4 KV heads per GPU; KV pages,
///   SWA rings and conv lag rows split by head with no replication; the
///   relative logits, sinks and output gate are per-head and split with them;
///   the residual is replicated (one all-reduce per layer, no boundary hop).
/// - `context`: head-split projections with page-parity KV on the eight
///   global layers (the forty window layers keep head-split rings), plus the
///   shared context exchange per lane.
/// - `layers`: contiguous whole owners (24/24, one boundary hop), routed
///   experts as TP2 halves; nothing replicated.
/// Plan admits all three; serve runs the ones with a qualified executor
/// (stage 4) and names the rest as refusals.
pub const INKLING2: ExecutorModes = ExecutorModes { family: "inkling2",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE, LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner }],
    draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };

/// Per-layer modes for a resolved placement: one GPU runs whole layers;
/// `heads` splits every layer; `context` page-splits the global layers and
/// head-splits the window layers (a bounded ring gains nothing from parity);
/// `layers` cuts contiguous whole owners in the middle, head on GPU1.
pub fn layer_modes(cfg: &Inkling2Config, gpus: usize, placement: AttentionPlacement) -> Vec<LayerMode> {
    if gpus == 1 { return vec![WHOLE; cfg.layers]; }
    let cut = cfg.layers.div_ceil(2);
    (0..cfg.layers).map(|layer| match placement {
        AttentionPlacement::Heads => LayerMode::HeadSplit,
        AttentionPlacement::Context => if cfg.local[layer] { LayerMode::HeadSplit } else { LayerMode::ContextSplit },
        AttentionPlacement::Layers => LayerMode::Whole { gpu: u8::from(layer >= cut), ffn: FfnMode::Owner },
    }).collect()
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("Inkling 2 component contract: {detail}"))
}

fn refusal(error: anyhow::Error) -> Refusal { invalid(format!("{error:#}")) }

/// The installed coordinator expert package for the checkpoint's storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalPackage {
    /// One weight arena and distinct workspace requests per homogeneous backend,
    /// for every admitted onboarding prefix, in logical coordinator-rank order.
    Installed { backings: Vec<Vec<LocalBacking>> },
    /// No package beside the manifest: onboarding counts above zero are refused.
    Missing(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBacking {
    pub gpu: usize,
    pub layers: Vec<usize>,
    pub arena: WeightArenaLayout,
    /// Named physical requests, never an aggregate CUDA allocation.
    pub workspace: Vec<(String, u64)>,
    pub tp2_rows: Option<crate::serving_capacity::OwnerTp2Rows>,
}

/// One Spark rank's charges at one onboarding count (layers `count..` remote).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkCharge {
    pub experts: u64,
    /// Endpoint I/O plus typed execution owners (prefill + decode lane).
    pub owners: u64,
    pub runtime: u64,
}

/// Header-native per-rank drafter owners; pool-dependent caches stay curves.
#[derive(Debug, Clone)]
pub struct Drafter {
    pub layout: crate::families::inkling2::draft::DraftLayout,
}

/// Bundled PE-Lang ViT and merge projector: own arena plus scratch.
pub type Vision = crate::placement::still_encoder::StillEncoder;

/// Everything both edges know before one solve.
#[derive(Debug, Clone)]
pub struct InklingInputs {
    pub cfg: Inkling2Config,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    pub swa_format: cuteafd_core::GqaRowServingLayout,
    pub gpus: usize,
    pub spark_ranks: usize,
    pub context: Context,
    /// The resolved pool policy used for both curve preparation and admission.
    pub pool: crate::placement::PoolPolicy,
    pub prefill: PrefillShape,
    /// Admitted per-lane decode/verify row budget (`DECODE_ROWS`, 1..=128).
    pub decode_rows: u32,
    /// Boot concurrency C: per-sequence rings, conv lags, page tables, selector.
    pub sequences: u64,
    pub prefix_entries: u64,
    pub prefix_mark_budget: u64,
    /// One combined-budget count, consumed by target and optional draft banks.
    pub prefix_mark_slots: usize,
    /// Per-rank target arenas (one per coordinator GPU).
    pub targets: Vec<CoordinatorWeights>,
    pub target_fp8_scratch: Vec<usize>,
    /// The resolved attention placement and every layer's mode under it.
    pub placement: AttentionPlacement,
    pub modes: Vec<LayerMode>,
    /// Routed layer order (the onboarding prefix is `routed[..count]`).
    pub routed: Vec<usize>,
    pub experts: Vec<LayerExperts>,
    pub local: LocalPackage,
    /// Remote charges per onboarding count, per rank (`spark[count][rank]`).
    pub spark: Vec<Vec<SparkCharge>>,
    pub links: Vec<crate::placement::PreparedSparkLink>,
    pub spark_reply_formats: SparkReplyFormats,
    pub drafter: Option<Drafter>,
    pub vision: Option<Vision>,
    /// Coordinator budgets (one per GPU) plus one Spark budget per rank and the host.
    pub budgets: Vec<Budget>,
    /// Per-rank planned code allowance (zero on the measured edge).
    pub code: Vec<u64>,
    /// Per-rank graph reserve (the canonical `graph reserve` owner).
    pub graph_reserve: Vec<u64>,
    pub head: serving::BlasHead,
    pub host_prefix: serving::HostPrefixOwners,
    pub device_sampling: bool,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Mount source per rank (Load only), header-bounded.
    pub mount: Vec<crate::shared::dense_read::MountLoad>,
    /// Shared push rings and validation scratch per onboarding prefix. None
    /// denotes a genuine mount checkpoint, never a required-push fallback.
    pub push_required: bool,
}

/// The admitted answer. Plan and runtime read the same fields.
#[derive(Debug, Clone)]
pub struct AdmittedInkling {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    pub onboard: usize,
    pub draft_home: Option<u8>,
    pub encoder: Option<usize>,
}

/// The one request both edges submit.
pub fn request(context: Context, pool: Option<u64>, onboard: crate::placement::Onboard, prefill: PrefillShape,
    operation: Operation, resident_weight_limit: Option<ResidentWeights>, replies: SparkReplyFormats) -> Request {
    Request { context,
        pool: crate::placement::PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard { crate::placement::Onboard::Auto => Pin::Auto,
            crate::placement::Onboard::Layers(count) => Pin::Exact(count as u64) },
        prefill: Pin::Exact(prefill), operation, resident_weight_limit, spark_reply_formats: replies }
}

/// Installed backend input contract: native MXFP8 and shared EXL3 workers
/// consume FP8 K32 transport rows; dynamic NVFP4 quantizes BF16 on the Spark.
/// EXL3 weight payloads remain native trellis throughout.
pub fn ingress(storage: Option<crate::plan::families::inkling2::ExpertStorage>) -> cuteafd_core::SparkIngress {
    match storage {
        Some(crate::plan::families::inkling2::ExpertStorage::Mxfp8
            | crate::plan::families::inkling2::ExpertStorage::Exl3 { .. }) => cuteafd_core::SparkIngress::Fp8K32,
        _ => cuteafd_core::SparkIngress::Bf16,
    }
}

/// One Spark endpoint at the admitted unit. A mixed checkpoint (native NVFP4
/// layers 0-39, MXFP8 40-47) uses the per-layer native ingress.
pub fn spark_link(gpu: u8, ranks: usize, prefill: PrefillShape, replies: SparkReplyFormats,
    ingress: cuteafd_core::SparkIngress) -> Result<Vec<crate::placement::PreparedSparkLink>, Refusal> {
    use crate::placement::{PreparedSparkLink, SparkEndpointOwners, SparkIntakeCandidates};
    if ranks == 0 { return Ok(Vec::new()); }
    let rings = crate::plan::layout::spark_ring_geometry(LANES as usize);
    Ok(vec![PreparedSparkLink::endpoint("inkling2.spark", gpu, SparkEndpointOwners { ranks,
        geometry: cuteafd_core::ExpertGeometry::INKLING2,
        endpoint: cuteafd_core::SparkEndpoint { ring_depth: None,
            capacity: u32::try_from(prefill.rows).map_err(|_| Refusal::Overflow("Inkling 2 transport rows"))?,
            ingress, partial_reply_bytes: None },
        rings: cuteafd_core::SparkRings { max_frame_bytes: rings.max_frame_bytes, depth: rings.depth,
            slot_bytes: rings.slot_bytes, alignment: rings.alignment } },
        usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Inkling 2 transport waves"))?,
        true, true, SparkIntakeCandidates::Probed, replies.prefill(false), Lifetime::TARGET)?])
}

/// Typed Spark owners at the admitted unit (one prefill + one decode lane).
pub fn spark_executions(prefill: PrefillShape, exl3: bool) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    spark_executions_for_rows(prefill, exl3, DECODE_ROWS)
}

/// Typed Spark owners at the admitted unit and explicit `decode_rows` budget.
pub fn spark_executions_for_rows(prefill: PrefillShape, exl3: bool, decode_rows: u32)
    -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let backend = if exl3 {
        crate::plan::spark_executions::SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::for_geometry(
            cuteafd_core::ExpertGeometry::INKLING2))
    } else { crate::plan::spark_executions::SparkBackend::Fp8 };
    crate::plan::spark_executions::admit_family("inkling2", &backend.exports(), Some(decode_rows), prefill.rows, prefill.waves)
}

/// Per-sequence sliding-window ring and conv-lag bytes of one layer, the
/// prefix-mark region a whole owner keeps beside its global-layer pages.
pub struct SequenceState {
    /// `window + 64` rows of K and V per local layer, page aligned (`AppendRing`).
    pub ring_bytes: u64,
    /// `(kernel - 1)` lag rows of the K, V, attention-output and MLP-output
    /// convolution inputs; dynamic global taps are recomputed per token.
    pub lag_bytes: u64,
    /// The K and V part of `lag_bytes` (split by head; the rest replicates).
    pub kv_lag_bytes: u64,
}

impl SequenceState {
    pub fn new(cfg: &Inkling2Config, local: bool) -> Result<Self, Refusal> {
        Self::with_swa(cfg, local, 1, crate::families::inkling2::execution::RING_LAYOUT)
    }
    pub fn with_swa(cfg: &Inkling2Config, local: bool, parts: usize,
        format: cuteafd_core::GqaRowServingLayout) -> Result<Self, Refusal> {
        let layout = crate::families::inkling2::execution::SequenceLayout::with_swa(cfg, local, parts, format)
            .map_err(|error| invalid(error.to_string()))?;
        let ring = layout.fields["ring"].len();
        let kv_lags = layout.fields["k_conv_history"].len() + layout.fields["v_conv_history"].len();
        Ok(Self { ring_bytes: ring as u64, lag_bytes: (layout.bytes - ring) as u64,
            kv_lag_bytes: kv_lags as u64 })
    }
}

/// One allocation; zero bytes charge nothing.
fn buffer(id: impl Into<String>, location: Location, bytes: u64, lifetime: Lifetime, category: Category,
    group: &str, maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component::allocation(Allocation::buffer(id, location, bytes, lifetime, category, group),
        ByteCurve::fixed(bytes, maximum), false, maximum))
}

fn allowance(location: Location, bytes: u64, lifetime: Lifetime, source: String, assumed: bool, maximum: u64)
    -> Option<Component> {
    (bytes > 0).then(|| Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::Allowance(Allowance { location, bytes, lifetime, source, assumed }) })
}

fn with(mut components: Vec<Component>, activation: &Activation) -> Vec<Component> {
    for component in &mut components { component.activation = activation.clone(); }
    components
}

/// Family-local single-use recipe. Capture precisely the raw physical contract
/// prepared with the solver's normalized request, before sampled baseline
/// accounting adds named occupancy. No reprepare or format substitution occurs
/// at the later owner reconciliation boundary.
#[cfg(any(test, feature = "dev-inkling-fp8-swa-qual"))]
pub(super) struct CapturedSwaRecipe<F> {
    prepare: F,
    contract: std::cell::OnceCell<Contract>,
}
#[cfg(any(test, feature = "dev-inkling-fp8-swa-qual"))]
impl<F> CapturedSwaRecipe<F> {
    pub(super) fn new(prepare: F) -> Self {
        Self { prepare, contract: std::cell::OnceCell::new() }
    }
    pub(super) fn into_contract(self) -> Result<Contract, Refusal> {
        self.contract.into_inner().ok_or_else(|| invalid("private FP8 SWA contract was not prepared"))
    }
}
#[cfg(any(test, feature = "dev-inkling-fp8-swa-qual"))]
impl<F: Fn(&Request) -> Result<Contract, Refusal>> Recipe for CapturedSwaRecipe<F> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        let contract = (self.prepare)(request)?;
        self.contract.set(contract.clone()).map_err(|_| invalid("private FP8 SWA contract prepared more than once"))?;
        Ok(contract)
    }
}

/// Test the exact raw curves captured for late physical reconciliation, using
/// real planner fixture inputs and the solved request's owner inventory.
#[cfg(test)]
pub(crate) fn assert_captured_swa_curves(contract: &Contract, plan: &ResolvedPlan, family: &str) -> anyhow::Result<()> {
    let pages = plan.pool_tokens.div_ceil(plan.pool_page_rows);
    let prefixes = ["cache.", "kv.", "decode.", "unit.", "attention.", "target.", "head."];
    let mut count = 0;
    for owner in plan.facts.allocations.iter().filter(|a| a.view.is_none()) {
        let Some(name) = owner.id.strip_prefix(family).and_then(|s| s.strip_prefix('.')) else { continue; };
        if !prefixes.iter().any(|prefix| name.starts_with(prefix)) { continue; }
        let curves = contract.components.iter().filter(|c| matches!(&c.kind,
            ComponentKind::Allocation { template, .. } if template.id == owner.id))
            .map(|c| &c.bytes).collect::<Vec<_>>();
        let curve = curves.first().expect("captured request owner curve");
        assert!(curves.iter().all(|other| *other == *curve), "{}", owner.id);
        assert_eq!(curve.at(pages)?, owner.bytes, "{}", owner.id);
        let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&pages)).expect("admitted pool curve");
        assert_eq!(piece.backings, 1, "{}", owner.id);
        count += 1;
    }
    assert!(count > 0, "no fixture-generated request owners");
    Ok(())
}

impl InklingInputs {
    pub fn maximum_pages(&self) -> u64 { self.pool.maximum_tokens().div_ceil(self.page_rows()) }

    fn mark_bytes(&self) -> Result<u64, Refusal> {
        (0..self.cfg.layers).try_fold(0u64, |bytes, layer| {
            let state = SequenceState::with_swa(&self.cfg, self.cfg.local[layer], 1, self.swa_format)?;
            bytes.checked_add(state.ring_bytes + state.lag_bytes).ok_or(Refusal::Overflow("Inkling mark bytes"))
        })
    }

    fn modes(&self) -> Vec<LayerMode> { self.modes.clone() }

    pub(crate) fn head_rank(gpus: usize, modes: &[LayerMode]) -> usize {
        if modes.iter().all(|mode| *mode == LayerMode::HeadSplit) { 0 } else { gpus - 1 }
    }
    fn head_gpu(&self) -> u8 { Self::head_rank(self.gpus, &self.modes) as u8 }

    /// Context pages are parity-interleaved over the pair: twice the rows per page.
    pub fn page_rows(&self) -> u64 {
        if self.modes.iter().any(|mode| *mode == LayerMode::ContextSplit) { 2 * PAGE_ROWS } else { PAGE_ROWS }
    }

    /// Shared context exchange geometry for the global layers under `context`:
    /// one 64-token K+V page per staging unit, BF16 query rows and this
    /// rank's 24-head partials as the dimension-generic exchange writes them
    /// (#1955: `heads x (D*2 + 4)`, BF16 partial plus F32 LSE), two parity
    /// slots per lane.
    fn context_buffers(&self) -> crate::placement::ContextBuffers {
        let cfg = &self.cfg;
        let record_bytes = self.kv_format.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;
        let heads = (cfg.heads / 2) as u64;
        crate::placement::ContextBuffers {
            staging_unit_bytes: PAGE_ROWS * record_bytes, staging_unit_rows: PAGE_ROWS,
            query_row_bytes: heads * cfg.head_dim as u64 * 2,
            partial_row_bytes: heads * (cfg.head_dim as u64 * 2 + 4),
            candidate_row_bytes: 0, compiled_extent: self.prefill.rows.max(u64::from(self.decode_rows)),
            decode_rows: u64::from(self.decode_rows), lanes: LANES, workspace_bytes: 0 }
    }

    fn hop_spec(&self) -> HopSpec {
        // The hop carries the partial residual block and the completed blocks
        // the next owner mixes: at most (blocks + 1) hidden rows per token.
        let rows = self.cfg.residual_blocks() as u64 + 1;
        // Whole owners hand the residual to the last owner; split layers keep
        // a replicated residual on both ranks (no hop).
        let terminal = if self.modes.iter().all(|mode| matches!(mode, LayerMode::Whole { .. })) {
            TerminalHome::AttentionOwner } else { TerminalHome::Head };
        HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: rows * self.cfg.hidden as u64 * 4,
            rows: self.prefill.rows.max(u64::from(self.decode_rows)), lanes: LANES, entry_gpu: 0,
            head_gpu: self.head_gpu(), terminal }
    }

    /// The available onboarding counts: an ordered prefix of the routed layers.
    pub fn counts(&self) -> Vec<usize> { (0..=self.routed.len()).collect() }

    pub fn admit(&self, request: Request) -> Result<AdmittedInkling, Refusal> {
        self.admit_with_recipe(request, self)
    }

    /// Diagnostic golden only. The public Recipe continues to refuse FP8 SWA.
    /// Require the selected raw + attached native role before using the same
    /// physical recipe/solver with only the candidate-format gate relaxed.
    #[cfg(feature = "dev-inkling-fp8-swa-qual")]
    pub fn admit_fp8_swa_candidate(&self, request: Request, manifest: &serde_json::Value,
        programs: &cuteafd_ffi::programs::Programs<'_>) -> Result<(AdmittedInkling, Contract), Refusal> {
        if self.swa_format != cuteafd_core::GqaRowServingLayout::Fp8 || self.kv_format.bms_layout().is_some() {
            return Err(invalid("private FP8 SWA candidate requires FP8 rings and non-BMS global pages"));
        }
        if self.placement != crate::placement::AttentionPlacement::Heads || !(1..=2).contains(&self.gpus) {
            return Err(invalid("private FP8 SWA requires whole/head-split Small ranks"));
        }
        let parts = self.gpus;
        crate::families::inkling2::require_fp8_swa_linked_programs(manifest,programs,false,parts,self.decode_rows as usize)
            .map_err(invalid)?;
        self.admit_fp8_swa_contract(request)
    }

    /// Capture the exact raw contract the guarded recipe returned to the
    /// sampled-baseline solver. Late physical reconciliation must not
    /// reconstruct it through the ordinary public recipe.
    #[cfg(any(test, feature = "dev-inkling-fp8-swa-qual"))]
    fn admit_fp8_swa_contract(&self, request: Request) -> Result<(AdmittedInkling, Contract), Refusal> {
        let recipe = CapturedSwaRecipe::new(|request: &Request| self.prepare_target_impl(request, None, true));
        let admitted = self.admit_with_recipe(request, &recipe)?;
        Ok((admitted, recipe.into_contract()?))
    }

    #[cfg(test)]
    pub(crate) fn admit_fp8_swa_fixture(&self, request: Request, manifest: &serde_json::Value)
        -> Result<(AdmittedInkling, Contract), Refusal> {
        // A CPU fixture exercises the real private solver/contract capture;
        // production alone must additionally prove the attached native table.
        crate::families::inkling2::validate_fp8_swa_target_records(Some(manifest), false, self.gpus, self.decode_rows as usize)
            .map_err(invalid)?;
        self.admit_fp8_swa_contract(request)
    }

    fn admit_with_recipe(&self, request: Request, recipe: &impl Recipe) -> Result<AdmittedInkling, Refusal> {
        let solved = crate::placement::sampled_baseline::solve_prepared(request, self.budgets.clone(), recipe,
            &self.pool, "Inkling 2")?;
        let placement = self.execution(&solved)?;
        let onboard = placement.onboard_layers;
        Ok(AdmittedInkling { placement, onboard, draft_home: solved.decisions.draft_home,
            encoder: solved.decisions.encoder, solved })
    }

    /// Mechanical executor output from the solved decisions; never a re-solve.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = self.modes();
        if solved.decisions.attention != modes || solved.decisions.prefill != self.prefill
            || solved.decisions.lanes != LANES {
            return Err(invalid("resolved execution differs from the prepared facts"));
        }
        let local = solved.decisions.onboard_layers.iter().flatten().copied()
            .collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let count = local.len();
        if local != self.routed[..count] {
            return Err(invalid("resolved onboarding is not the declared ordered prefix"));
        }
        let pair = self.gpus == 2;
        let peaks = self.arena_bytes(count)?;
        let layers = modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode,
            experts: if local.contains(&layer) { if pair { ExpertHome::RtxTp2 } else { ExpertHome::RtxWhole { gpu: 0 } } }
                else { ExpertHome::Spark } }).collect();
        let tp2 = (pair && count > 0).then(|| Tp2Range { first: local[0], layers: count, peak_bytes: peaks });
        let expert_ranges = (0..self.gpus).map(|gpu| if pair || count == 0 {
            ExpertRange { first: 0, layers: 0, peak_bytes: 0 }
        } else { ExpertRange { first: local[0], layers: count, peak_bytes: peaks[gpu] } }).collect();
        let spec = self.hop_spec();
        let residual = residual_homes(&modes, &spec).map_err(|error| invalid(error))?;
        let hops = plan_hops(&modes, &spec).map_err(|error| invalid(error))?;
        let attention = if pair { self.placement } else { AttentionPlacement::Heads };
        let context = modes.iter().any(|mode| *mode == LayerMode::ContextSplit);
        let buffers = self.context_buffers();
        let placement = Placement { pool_tokens: solved.pool_tokens, pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            // Window layers never page-split: under `context` they stay head-split.
            attention_by_kind: vec![(AttentionClass::Swa, if context { AttentionPlacement::Heads } else { attention }),
                (AttentionClass::Gqa, attention)],
            peer_row_bytes: if context { (buffers.query_row_bytes + buffers.partial_row_bytes)
                * modes.iter().filter(|m| **m == LayerMode::ContextSplit).count() as u64 } else { 0 },
            onboard_layers: count, max_pool_tokens_no_onboard: None, layers,
            movables: solved.decisions.draft_home.map(|gpu| (MovableId::Drafter, gpu)).into_iter().collect(),
            expert_ranges, residual, hops, tp2, draft_experts: None,
            items: (0..self.gpus).map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<_, _>>()? };
        INKLING2.check(&placement).map_err(|error| invalid(error))?;
        Ok(placement)
    }

    /// Per-GPU expert arena backing at `count` onboarded layers, including
    /// the executor workspace (charged only when a layer is onboarded).
    fn arena_bytes(&self, count: usize) -> Result<[u64; 2], Refusal> {
        let mut out = [0u64; 2];
        if count == 0 { return Ok(out); }
        let LocalPackage::Installed { backings } = &self.local else {
            return Err(invalid("onboarded layers need an installed Inkling 2 RTX expert package"));
        };
        for backing in backings.get(count).ok_or_else(|| invalid("missing onboarding owner prefix"))? {
            if backing.gpu >= self.gpus { return Err(invalid("local backend rank outside placement")); }
            let workspace = backing.workspace.iter().try_fold(0u64, |sum, (_, bytes)| sum.checked_add(*bytes))
                .ok_or(Refusal::Overflow("Inkling expert workspace"))?;
            out[backing.gpu] = out[backing.gpu].checked_add(backing.arena.bytes() as u64)
                .and_then(|bytes| bytes.checked_add(workspace)).ok_or(Refusal::Overflow("Inkling local backend"))?;
        }
        Ok(out)
    }

    /// Owners of one in-flight row set (a decode step or one prefill unit
    /// slot): projections, relative logits, attention output, the residual
    /// block stack, router scores and expert activation staging. Named per
    /// plane so the ledger reconciles them one by one.
    fn unit_owners(&self, prefix: &str, gpu: usize, rows: u32, decode: bool, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let context = usize::try_from(self.context.maximum).map_err(|_| Refusal::Overflow("Inkling context"))?;
        let parts = if self.modes.iter().all(|mode| *mode == LayerMode::HeadSplit) { 2 } else { 1 };
        use crate::families::inkling2::execution::UnitLayout;
        let layout = if decode { UnitLayout::serving_decode_formats(&self.cfg, rows as usize, context, self.kv_format, self.swa_format, self.sequences as usize, parts) }
            else { UnitLayout::serving_formats(&self.cfg, rows as usize, context, self.kv_format, self.swa_format, self.sequences as usize, parts) }
            .map_err(refusal)?;
        let mut out = Vec::new();
        let uploads = layout.upload_shape(&self.cfg, usize::try_from(self.sequences).map_err(|_| Refusal::Overflow("Inkling upload members"))?
            .min(rows as usize)).map_err(refusal)?;
        out.extend(buffer(format!("{prefix}.uploads"), Location::PINNED,
            uploads.capacity_bytes().map_err(refusal)? as u64, Lifetime::TARGET, Category::Staging,
            "shared completion-held metadata and token sources", maximum));
        for (name, bytes) in layout.buffers {
            out.extend(buffer(format!("{prefix}.{name}"), location, bytes as u64, Lifetime::TARGET, Category::Workspace,
                "Inkling native forward UnitLayout owner", maximum));
        }
        Ok(out)
    }

    /// Fixed owners of one coordinator rank that do not depend on any domain.
    fn rank_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let cfg = &self.cfg;
        let rows = u32::try_from(self.prefill.rows).map_err(|_| Refusal::Overflow("Inkling 2 unit rows"))?;
        let context = u32::try_from(self.context.maximum).map_err(|_| Refusal::Overflow("Inkling 2 context"))?;
        let sequences = self.sequences;
        let mut out = Vec::new();
        let target = self.targets.get(gpu).ok_or_else(|| invalid("missing target arena"))?;
        out.extend(target.weight_components(maximum)?);
        let draft_trellis = self.drafter.as_ref().and_then(|draft| draft.layout.weights.get(gpu))
            .is_some_and(|draft| !draft.core.is_empty());
        if !target.core.is_empty() || draft_trellis {
            // The grouped receive reuses one GPU transform buffer for both arenas.
            out.push(crate::shared::dense_read::trellis_device_staging(gpu as u8, maximum));
        }
        if let Some(scratch) = target.trellis_scratch(rows.max(self.decode_rows) as usize, self.decode_rows.min(64) as usize).map_err(refusal)? {
            out.extend(buffer(format!("inkling2.target.{gpu}.trellis"), location, scratch.packed_bytes().map_err(refusal)? as u64,
                Lifetime::TARGET, Category::Workspace, "serialized target trellis projection", maximum));
        }
        if let Some(&bytes) = self.target_fp8_scratch.get(gpu) {
            out.extend(buffer(format!("inkling2.target.{gpu}.fp8"), location, bytes as u64,
                Lifetime::TARGET, Category::Workspace, "serialized target FP8 projection", maximum));
        }
        // One interleaved K/V record backing per owned global layer. Local layers
        // keep no pool pages: their window lives in the per-sequence ring.
        let page_rows = self.page_rows();
        let mut rings = 0u64;
        let mut conv = 0u64;
        for (layer, &mode) in self.modes.iter().enumerate() {
            // This rank's share of the layer's KV heads: all of a whole layer it
            // owns, half of a split layer, none of a layer another GPU owns.
            let share = match mode {
                LayerMode::Whole { gpu: owner, .. } if usize::from(owner) == gpu => Some((1u64, 1u64)),
                LayerMode::Whole { .. } => None,
                LayerMode::HeadSplit | LayerMode::ContextSplit => Some((1, 2)),
            };
            let Some((_num, den)) = share else { continue };
            if !cfg.local[layer] {
                // One page of records on this rank: heads split the row; context
                // parity interleaves whole pages (page_rows doubles, half land here).
                let stride = crate::families::inkling2::admission::global_page_bytes(
                    cfg, self.kv_format, mode, page_rows, gpu);
                out.push(Component::allocation(Allocation::buffer(format!("inkling2.kv.{layer}.{gpu}.records"), location,
                    stride, Lifetime::TARGET, Category::Kv, "global-layer native KV records and scales"),
                    ByteCurve::linear_rounded(stride, stride, maximum, SM120_ALLOCATION_GRANULARITY_BYTES),
                    false, maximum));
            }
            let state = SequenceState::with_swa(cfg, cfg.local[layer], den as usize, self.swa_format)?;
            // Size each rank's actual aligned rows. Hidden-stream conv lags
            // replicate; K/V lags split through the same SequenceLayout.
            let ring = state.ring_bytes;
            let lags = state.lag_bytes;
            rings = rings.checked_add(ring.checked_mul(sequences)
                .ok_or(Refusal::Overflow("Inkling ring state"))?).ok_or(Refusal::Overflow("Inkling ring state"))?;
            conv = conv.checked_add(lags.checked_mul(sequences)
                .ok_or(Refusal::Overflow("Inkling convolution state"))?).ok_or(Refusal::Overflow("Inkling convolution state"))?;
        }
        if self.modes.iter().any(|mode| *mode == LayerMode::ContextSplit) {
            for demand in self.context_buffers().demands().map_err(|error| invalid(error))?
                .into_iter().filter(|d| usize::from(d.gpu) == gpu) {
                out.extend(buffer(format!("inkling2.context.{gpu}.{}", demand.group.replace(' ', "_")), location,
                    demand.bytes, Lifetime::TARGET, demand.category, &demand.group, maximum));
            }
        }
        // Sliding-window rings and short-conv lag rows for every admitted
        // sequence: the prefix-mark arena a snapshot copies (byte-identical
        // restores), sized by concurrency, not context.
        out.extend(buffer(format!("inkling2.cache.{gpu}.active"), location, rings, Lifetime::TARGET, Category::Kv,
            "active SWA rings", maximum));
        out.extend(buffer(format!("inkling2.cache.{gpu}.conv"), location, conv, Lifetime::TARGET, Category::Kv,
            "contiguous FP32 convolution lag backing", maximum));
        let per_sequence = rings.checked_add(conv).ok_or(Refusal::Overflow("Inkling complete sequence state"))? / sequences;
        let slots = self.prefix_mark_slots as u64;
        let retained = per_sequence.checked_mul(slots).ok_or(Refusal::Overflow("Inkling prefix marks"))?;
        out.extend(buffer(format!("inkling2.cache.{gpu}.marks"), location, retained, Lifetime::TARGET, Category::Prefix,
            "exact retained SWA and FP32 convolution marks", maximum));
        // One decode lane on every rank (its layers' work), then one owner set
        // per in-flight prefill slot (PrefillHooks unit slots).
        out.extend(self.unit_owners(&format!("inkling2.decode.{gpu}"), gpu, self.decode_rows, true, maximum)?);
        for slot in 0..self.prefill.waves {
            out.extend(self.unit_owners(&format!("inkling2.unit.{gpu}.{slot}"), gpu, rows, false, maximum)?);
        }
        if self.modes.iter().all(|mode| *mode == LayerMode::HeadSplit) {
            let bytes = self.prefill.rows.max(u64::from(self.decode_rows)) * cfg.hidden as u64 * 4;
            let peer = crate::serving_capacity::PeerStorageLayout::new(1, usize::try_from(bytes)
                .map_err(|_| Refusal::Overflow("Inkling head exchange"))?,
                crate::serving_capacity::peer_wait_diagnostics()).map_err(refusal)?;
            for (name, bytes) in [("recv.0", peer.receive_bytes), ("control", peer.control_bytes),
                ("progress", peer.progress_bytes), ("abort", 256)] {
                out.extend(buffer(format!("inkling2.attention.{gpu}.peer.{name}"), location, bytes as u64,
                    Lifetime::TARGET, Category::Transport, "head-parallel F32 attention exchange", maximum));
            }
        }
        out.extend(allowance(location, self.graph_reserve[gpu], Lifetime { first: Phase::Warmup, last: Phase::Growth },
            crate::placement::graph_reserve::source(&format!("inkling2.graphs.{gpu}")), true, maximum));
        out.extend(allowance(location, self.code[gpu], Lifetime::RESIDENT,
            "Inkling 2 selected-program loaded code (estimated module residency)".into(), true, maximum));
        let peak = 1 + crate::push_load::COPY_STREAMS as u64 + 1;
        out.extend(allowance(location, cuda_stream_slab_bytes(peak)?, Lifetime::RESIDENT,
            format!("inkling2/driver-stream-slabs/gpu{gpu} ({peak} peak live streams: model + push copies + conv)"),
            false, maximum));
        if !self.push_required {
            for owner in self.mount.get(gpu).copied().unwrap_or_default().allocations(&format!("inkling2.mount.{gpu}")) {
                let bytes = ByteCurve::fixed(owner.bytes, maximum);
                out.push(Component::allocation(owner, bytes, false, maximum));
            }
        }
        Ok(out)
    }

    /// Head-rank owners: bounded F32 logits over the stored vocabulary (trim
    /// and softcap run in place), tokens and the normalized input rows.
    fn head_owners(&self, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let head = self.head_gpu();
        let cfg = &self.cfg;
        let rows = u64::from(self.decode_rows);
        let head_workspace = match self.targets[head as usize].stored_head() {
            Some(stored) => ("compact_logits", rows.min(64) * stored as u64 * 4),
            None => ("workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64),
        };
        let mut buffers = vec![("tokens", rows * 4, head), ("normalized", rows * cfg.hidden as u64 * 2, head),
            ("logits", rows * cfg.unpadded_vocab_size as u64 * 4, head), (head_workspace.0, head_workspace.1, head)];
        if self.gpus == 2 {
            let left = crate::shared::vocabulary::shard(cfg.vocab_size, 128, 0)
                .map_err(|_| invalid("invalid vocabulary shard"))?.len();
            let right = cfg.unpadded_vocab_size.checked_sub(left).filter(|&n| n != 0)
                .ok_or_else(|| invalid("invalid vocabulary shard"))?;
            let pitch = self.targets[1].stored_head().unwrap_or(right);
            buffers.extend([("local_logits", rows*left as u64*4, 0), ("peer_input", rows*cfg.hidden as u64*2, 1),
                ("peer_logits", rows*pitch as u64*4, 1)]);
            if self.drafter.is_some() && self.targets[1].stored_head().is_some() {
                buffers.push(("peer_draft_output", rows*pitch as u64*2, 1));
            }
            if self.targets[1].stored_head().is_none() {
                buffers.push(("peer_workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64, 1));
            }
        }
        let mut out = Vec::new();
        for (name, bytes, gpu) in buffers {
            out.extend(buffer(format!("inkling2.head.{name}"), Location::coordinator(gpu), bytes, Lifetime::TARGET,
                Category::Workspace, "Inkling 2 bounded vocabulary head rows", maximum));
        }
        Ok(out)
    }
}

impl Recipe for InklingInputs {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        self.prepare_target(request, None)
    }
}

impl InklingInputs {
    pub(crate) fn prepare_target(&self, request: &Request,
        candidate: Option<&crate::families::inkling2::bms_admission::CandidateAdmission>) -> Result<Contract, Refusal> {
        self.prepare_target_impl(request, candidate, false)
    }

    fn prepare_target_impl(&self, request: &Request,
        candidate: Option<&crate::families::inkling2::bms_admission::CandidateAdmission>,
        private_fp8_swa: bool) -> Result<Contract, Refusal> {
        let swa_gate = if private_fp8_swa {
            if candidate.is_some() || self.swa_format != cuteafd_core::GqaRowServingLayout::Fp8 || self.kv_format.bms_layout().is_some() {
                return Err(invalid("private FP8 SWA recipe is independent of the BMS candidate"));
            }
            cuteafd_core::GqaRowServingLayout::I8
        } else { self.swa_format };
        // The validation substitution never affects the physical selected
        // format used below for all cache, prefix and scratch owners.
        cuteafd_core::require_p3d_row_serving("inkling2", self.kv_format, Some(swa_gate)).map_err(invalid)?;
        let cfg = &self.cfg;
        let maximum = self.maximum_pages();
        if !(1..=2).contains(&self.gpus) || self.spark_ranks > 8 || maximum == 0 || maximum == u64::MAX
            || request.context.maximum != self.context.maximum || self.targets.len() != self.gpus
            || self.modes.len() != cfg.layers || self.graph_reserve.len() != self.gpus
            || self.code.len() != self.gpus || self.experts.len() != self.routed.len()
            || self.spark.len() != self.routed.len() + 1
            || self.prefill.rows == 0 || self.prefill.waves == 0
            || !(1..=MAX_DECODE_ROWS).contains(&self.decode_rows)
            || self.sequences == 0 {
            return Err(invalid("invalid extent or empty domain"));
        }
        if self.modes.iter().any(|mode| match mode {
            LayerMode::Whole { gpu, .. } => usize::from(*gpu) >= self.gpus,
            LayerMode::HeadSplit | LayerMode::ContextSplit => self.gpus != 2 }) {
            return Err(invalid("attention mode outside the coordinator ranks"));
        }
        if self.modes != layer_modes(cfg, self.gpus, self.placement) {
            return Err(invalid("layer modes differ from the resolved attention placement"));
        }
        let pair = self.gpus == 2;
        let head = self.head_gpu();
        let mut components = Vec::new();
        for gpu in 0..self.gpus { components.extend(self.rank_owners(gpu, maximum)?); }
        components.extend(self.head_owners(maximum)?);
        components.extend(serving::ServingOwners {
            selector: serving::SelectorOwners { location: Location::coordinator(head),
                capacity: usize::try_from(self.sequences).map_err(|_| Refusal::Overflow("Inkling 2 selector"))?
                    .max(self.decode_rows as usize), vocab: cfg.unpadded_vocab_size, device_sampling: self.device_sampling },
            prefix: self.host_prefix }.components(maximum)?);
        if let Some(geometry) = &self.expert_usage {
            let devices = (0..self.gpus.min(geometry.routed_layers.len())).map(|gpu| gpu as u8).collect::<Vec<_>>();
            components.extend(crate::placement::expert_usage::components(geometry, &devices, maximum)?);
        }
        let mut contract_variables = Vec::new();
        let modes = self.modes();
        for (layer, &mode) in modes.iter().enumerate() {
            contract_variables.push(Variable::Attention { layer, values: vec![mode] });
        }
        contract_variables.push(Variable::Prefill(vec![self.prefill]));
        contract_variables.push(Variable::Lanes(vec![LANES]));
        // Residual hop receive slots implied by the fixed owners.
        let spec = self.hop_spec();
        let hops = plan_hops(&modes, &spec).map_err(|error| invalid(error))?;
        let hop_bytes = crate::placement::hop_buffer_bytes(&hops, &spec, self.gpus)
            .ok_or(Refusal::Overflow("Inkling 2 residual hop buffers"))?;
        for (gpu, &bytes) in hop_bytes.iter().enumerate() {
            components.extend(buffer(format!("inkling2.hops.{gpu}"), Location::coordinator(gpu as u8), bytes,
                Lifetime::TARGET, Category::Transport, "residual hops", maximum));
        }
        if pair && self.placement == AttentionPlacement::Layers {
            let layout = crate::placement::HopLinkLayout::new(&hops, &spec)
                .ok_or(Refusal::Overflow("Inkling 2 hop control"))?;
            components.extend(layout.control_components("inkling2.hops", Lifetime::TARGET, maximum));
        }
        // Onboarding: one ordered count profile; destination both GPUs (TP2) or GPU0.
        let counts = self.counts();
        let onboard = contract_variables.len();
        contract_variables.push(Variable::Onboard { layers: self.routed.clone(),
            destination: if pair { vec![0, 1] } else { vec![0] }, counts: counts.clone() });
        if self.spark_ranks > 0 {
            contract_variables.push(Variable::ExpertHome { layers: self.routed.clone(),
                rank_sets: vec![(0..self.spark_ranks as u8).collect()] });
        }
        let mut requires = Vec::new();
        for (option, &count) in counts.iter().enumerate() {
            let activation = Activation::choice(onboard, option);
            let local = count == 0 || matches!(self.local, LocalPackage::Installed { .. });
            let remote = count == self.routed.len() || self.spark_ranks > 0;
            // A linked executor needs at least one remote layer; all-local is a separate qualification.
            let linked = self.spark_ranks == 0 || count < self.routed.len();
            if !local || !remote || !linked {
                requires.push(Requires { when: Choice { variable: onboard, option }, any_of: vec![] });
                continue;
            }
            if count > 0 {
                let LocalPackage::Installed { backings } = &self.local else { unreachable!() };
                for (group, backing) in backings.get(count).ok_or_else(|| invalid("missing onboarding owner prefix"))?.iter().enumerate() {
                    let location = Location::coordinator(backing.gpu as u8);
                    components.extend(with(weight_arena_components(&backing.arena, location, Lifetime::RESIDENT,
                        maximum, MemoryKind::Experts)?, &activation));
                    if let Some(rows) = backing.tp2_rows {
                        let peer = crate::serving_capacity::PeerStorageLayout::new(2, usize::try_from(rows.exchange_slot_bytes)
                            .map_err(|_| Refusal::Overflow("Inkling expert peer slot"))?,
                            crate::serving_capacity::peer_wait_diagnostics()).map_err(refusal)?;
                        for (name, bytes) in [("send", rows.bytes), ("reduced", rows.reduction_bytes),
                            ("peer.recv.0", peer.receive_bytes as u64), ("peer.recv.1", peer.receive_bytes as u64),
                            ("peer.control", peer.control_bytes as u64), ("peer.progress", peer.progress_bytes as u64),
                            ("peer.abort", 256)] {
                            components.extend(with(buffer(format!("inkling2.tp2.{group}.{name}"), location, bytes,
                                Lifetime::TARGET, Category::Transport, "shared resident expert exchange", maximum)
                                .into_iter().collect(), &activation));
                        }
                    }
                    for (name, bytes) in &backing.workspace {
                        components.extend(with(buffer(format!("inkling2.expert_workspace.{}.{}.{}.{}", backing.gpu, count, group, name),
                            location, *bytes, Lifetime::RESIDENT, Category::Workspace,
                            "installed homogeneous expert backend request", maximum).into_iter().collect(), &activation));
                    }
                }
            }
            if count < self.routed.len() {
                for (rank, charge) in self.spark[count].iter().enumerate() {
                    let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                    for (kind, group, bytes, category) in [
                        ("experts", "routed experts (header-exact intermediate slices)", charge.experts, Category::Experts),
                        ("owners", "Spark rank I/O and execution owners", charge.owners, Category::Workspace),
                        ("startup", cuteafd_core::memory_layout::spark_runtime_reserve_group(), charge.runtime, Category::Runtime),
                    ] {
                        components.extend(buffer(format!("inkling2.spark.{rank}.{kind}.{count}"), location, bytes,
                            Lifetime::RESIDENT, category, group, maximum).map(|mut c| { c.activation = activation.clone(); c }));
                    }
                    if charge.experts > 0 {
                        components.push(Component { activation: activation.clone(),
                            bytes: ByteCurve::fixed(charge.experts, maximum),
                            kind: ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm121Arena, location,
                                lifetime: Lifetime::RESIDENT, backing: format!("inkling2.spark.{rank}.experts.{count}") } });
                    }
                }
                for link in &self.links {
                    components.extend(with(link.components(maximum)?, &activation));
                }
            }
        }
        if let Some(draft) = &self.drafter {
            contract_variables.push(Variable::DraftHome(vec![head]));
            let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
            if draft.layout.weights.len()!=self.gpus || draft.layout.runtime.len()!=self.gpus {
                return Err(invalid("drafter rank inventory differs from target"));
            }
            for (rank,(weights,work)) in draft.layout.weights.iter().zip(&draft.layout.runtime).enumerate() {
                let location=Location::coordinator(rank as u8);
                components.extend(weight_arena_components(&weights.arena,location,lifetime,maximum,MemoryKind::DrafterWeights)?);
                for (name,bytes) in &work.buffers {
                    let full=draft.layout.config.context.iter().enumerate().any(|(layer,policy)|
                        matches!(policy,crate::formats::block_dspark::recurrent::ContextPolicy::Full)
                            && name.starts_with(&format!("cache.layer.{layer}.")));
                    let id=format!("inkling2.draft.{rank}.{name}");
                    if full {
                        let stride=PAGE_ROWS*work.cache.record_bytes as u64/2;
                        components.push(Component::allocation(Allocation::buffer(id,location,stride,lifetime,
                            Category::Drafter,"recurrent full-context KV plane"),ByteCurve::linear(stride,stride,maximum),false,maximum));
                    } else {
                        components.extend(buffer(id,location,*bytes as u64,lifetime,Category::Drafter,"recurrent fixed owner",maximum));
                    }
                }
                if self.prefix_mark_slots>0 {
                    let bytes=work.window_mark_bytes.checked_mul(self.prefix_mark_slots).ok_or(Refusal::Overflow("draft marks"))? as u64;
                    components.extend(buffer(format!("inkling2.draft.{rank}.marks"),location,bytes,lifetime,Category::Drafter,
                        "exact drafter window and last-feature marks",maximum));
                }
            }
            for (name,bytes) in &draft.layout.peer {
                components.extend(buffer(format!("inkling2.draft.peer.{name}"),Location::coordinator(1),*bytes as u64,lifetime,
                    Category::Drafter,"peer exact accepted-prefix FIR owner",maximum));
            }
            for rank in 0..self.gpus {
                for (name,bytes) in &draft.layout.exchange {
                    components.extend(buffer(format!("inkling2.draft.{rank}.{name}"),Location::coordinator(rank as u8),
                        *bytes as u64,lifetime,Category::Drafter,"recurrent head exchange and reduction",maximum));
                }
            }
            for (name,bytes) in &draft.layout.target {
                components.extend(buffer(format!("inkling2.draft.target.{name}"),Location::coordinator(0),*bytes as u64,lifetime,
                    Category::Drafter,"target tap and accepted-prefix FIR owner",maximum));
            }
        }
        if let Some(vision) = &self.vision {
            vision.extend(&mut contract_variables, &mut components, maximum)?;
            vision.require_spark_worker(&contract_variables, &mut requires);
        }
        // BLAS: the BF16 vocabulary head borrows one serving-thread pool.
        for gpu in 0..self.gpus as u8 {
            if self.targets[gpu as usize].stored_head().is_some() || !self.head.bf16() { continue; }
            components.extend(serving::blas_components("sm_120", &[serving::BlasOwners { name: "Inkling 2 target head".into(),
                process: "coordinator".into(), thread: "inkling2/blas/serve".into(), location: Location::coordinator(gpu),
                gemm: self.head.gemm(), lt: self.head.lt(), lifetime: Lifetime::TARGET, activation: Activation::always() }],
                maximum, PhaseOrder::TARGET_THEN_DRAFT)?);
        }
        if !self.push_required {
            components.extend(allowance(Location::PINNED, 64 << 20, Lifetime::RESIDENT,
                "Inkling 2 reusable H2D staging (estimated: library-wide sync-h2d backing, cold golden reconciles)".into(),
                true, maximum));
        }
        if let Some(candidate) = candidate {
            candidate.apply_to_components(&mut components, maximum).map_err(refusal)?;
        }
        fixed_request_tails(&mut components, maximum, &[])?;
        let mut contract = Contract { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.spark_ranks > 0).then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()) }),
            resident_weight_limit: request.resident_weight_limit, page_rows: self.page_rows(), pool_page_multiple: 1,
            maximum_pages: maximum, gpus: self.gpus, variables: contract_variables, requires, components };
        // Context uses parity-doubled pages; every global layer has one record backing.
        contract.add_driver_page_tables();
        Ok(contract)
    }
}

/// Coordinator budgets: physical card identity and an independent cap; the
/// named reserve stays free inside it. `context` is the planned CUDA context.
pub fn planned_budget(gpu: u8, physical: u64, logical: u64, context: u64) -> Budget {
    Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu)], physical_bytes: physical,
        logical_bytes: logical, headroom: crate::placement::reserve::gpu("inkling2"),
        baseline: Baseline::Forecast { occupied: context, source: "CUDA context and modules on the coordinator GPU".into(),
            assumed: false } }
}

/// The measured edge: one CUDA sample before weights.
pub fn measured_budget(gpu: u8, physical: u64, logical: u64, free: u64) -> Budget {
    Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu)], physical_bytes: physical,
        logical_bytes: logical, headroom: crate::placement::reserve::gpu("inkling2"),
        baseline: Baseline::Sampled { free, phase: Phase::Load, source: "Inkling 2 pre-weight CUDA sample".into() } }
}

pub fn spark_budget(rank: u8, bytes: u64) -> Budget {
    Budget { id: format!("spark{rank}"), locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
        physical_bytes: bytes, logical_bytes: bytes, headroom: 0,
        baseline: Baseline::Forecast { occupied: 0, source: "Spark worker arena owned by the serving process".into(),
            assumed: false } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executor_admits_every_shared_attention_placement() {
        assert!(INKLING2.runs(WHOLE) && INKLING2.runs(LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner }));
        assert!(INKLING2.runs(LayerMode::HeadSplit) && INKLING2.runs(LayerMode::ContextSplit));
        assert!(!INKLING2.runs(LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }));
        assert_eq!(INKLING2.attention_default(), AttentionPlacement::Heads);
        for placement in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
            assert_eq!(INKLING2.check_attention(Some(placement), 2, true).unwrap(), placement);
        }
        assert_eq!(INKLING2.check_attention(None, 1, false).unwrap(), AttentionPlacement::Heads);
        let cfg = Inkling2Config::from_hf(&crate::families::inkling2::config::tests::release_config()).unwrap();
        assert_eq!(layer_modes(&cfg, 1, AttentionPlacement::Context), vec![WHOLE; 48]);
        assert!(layer_modes(&cfg, 2, AttentionPlacement::Heads).iter().all(|m| *m == LayerMode::HeadSplit));
        let context = layer_modes(&cfg, 2, AttentionPlacement::Context);
        assert_eq!(context.iter().filter(|m| **m == LayerMode::ContextSplit).count(), 8);
        assert!(cfg.global_layers().iter().all(|&layer| context[layer] == LayerMode::ContextSplit));
        let layers = layer_modes(&cfg, 2, AttentionPlacement::Layers);
        assert_eq!(layers.iter().filter(|m| matches!(m, LayerMode::Whole { gpu: 0, .. })).count(), 24);
        assert!(matches!(layers[47], LayerMode::Whole { gpu: 1, .. }));
    }

    #[test]
    fn ingress_matches_shared_exl3_and_native_package_inputs() {
        use crate::plan::families::inkling2::ExpertStorage;
        assert_eq!(ingress(Some(ExpertStorage::Mxfp8)), cuteafd_core::SparkIngress::Fp8K32);
        assert_eq!(ingress(Some(ExpertStorage::Exl3 { bits: 4 })), cuteafd_core::SparkIngress::Fp8K32);
        assert_eq!(ingress(Some(ExpertStorage::Nvfp4)), cuteafd_core::SparkIngress::Bf16);
    }

    #[test]
    fn spark_owners_cover_one_prefill_and_one_decode_lane() {
        for exl3 in [false, true] {
            let executions = spark_executions(PrefillShape { rows: 2752, waves: 3 }, exl3).unwrap();
            assert_eq!(executions.decode.len(), 1);
            assert_eq!(executions.prefill.unit_rows, 2752);
            assert_eq!(executions.prefill.buffered_units, 3);
        }
    }

    #[test]
    fn sequence_state_keeps_the_window_plus_one_step_and_three_lag_rows() {
        let cfg = Inkling2Config::from_hf(&crate::families::inkling2::config::tests::release_config()).unwrap();
        let local = SequenceState::new(&cfg, true).unwrap();
        // 1024 + 64 rows of K and V at 8 x 128 BF16 each.
        assert_eq!(local.ring_bytes, 1088 * 2 * 2048);
        // Histories preserve F32 convolution inputs, not the BF16 KV records.
        assert_eq!(local.lag_bytes, 3 * (2 * 4096 + 2 * 18432));
        let global = SequenceState::new(&cfg, false).unwrap();
        assert_eq!(global.ring_bytes, 0);
        assert_eq!(global.lag_bytes, local.lag_bytes);
        assert_eq!(local.kv_lag_bytes, 3 * 2 * 4096);
        for local_layer in [false, true] {
            let whole = SequenceState::new(&cfg, local_layer).unwrap();
            let split = crate::families::inkling2::execution::SequenceLayout::new(&cfg, local_layer, 2).unwrap();
            assert_eq!(split.bytes as u64, whole.ring_bytes / 2 + whole.kv_lag_bytes / 2
                + whole.lag_bytes - whole.kv_lag_bytes);
        }
    }
}
