//! Every byte a Ling-3.3-flash launch allocates, as named owners for the shared contract planner
//! (`loader/placement/solve.rs` verbatim).
//!
//! Zero `"other"` scope and zero arbitrary margins: every buffer comes directly from [`CacheLayout`],
//! [`StateLayout`], [`StepLayout`], [`DenseCore`], [`Launch`], and [`Ling33Vision`].
use super::{
    cache::{mla_owner, CacheLayout, KdaState, MlaOwners, StateLayout, PAGE_ROWS},
    catalog::{vision_arena_and_scratch_for_view, VISION_MAX_MERGED_ROWS},
    dense::DenseCore,
    draft::{DraftHome, Ling33Drafter},
    launch::{CardExperts, SparkCharge},
    routed::GEOMETRY,
    step::{pinned_tables, StepLayout, StepShape},
    Ling33Attention, Ling33Config,
};
use cuteafd_core::memory_layout::{Category, HostLayout, MemoryKind};
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::placement::executor_modes::LING33;
use cuteafd_loader_placement::placement::planner::*;
use serving::{allowance, arena, buffer, physical_allowance, pinned, when};
use cuteafd_loader_placement::placement::{
    bms::BmsCharges, graph_reserve, plan_hops, residual_homes, AttentionClass, AttentionPlacement,
    ExpertHome, ExpertRange, FfnMode, HopSpec, HopStorage, LayerAssignment, LayerMode, Onboard,
    Placement, PoolFacts, PoolLimits, PoolPolicy, PreparedSparkLink, ResidentWeights,
    SparkEndpointOwners, SparkIntakeCandidates, TerminalHome, Tp2Range,
};
use cuteafd_loader_placement::serving_capacity::{
    peer_wait_diagnostics, PackedRoutes, PeerStorageLayout, WeightArenaLayout,
};
use cuteafd_loader_plan::{
    formats::dflash::{MlaDraftDomain, WINDOW_MARK_HEADER},
    placement::draft::remote_dflash_bridge_owners,
    placement::still_encoder::require_spark_worker_for,
    plan::{
        encoder::{
            self, EncoderGpuBudget, EncoderHardware, EncoderKind, EncoderPlacement, EncoderRequest,
            EncoderSparkBudget,
        },
        MediaMode,
    },
};
use std::collections::BTreeMap;

/// Ling-3.3-flash decodes on one lane.
pub const LANES: u64 = 1;

/// What the driver takes on each card after the sample: the largest measured value plus the measured spread. A start whose cards
/// use more than the plan is refused. Measured at Ready in the 137 starts of 26 to 29 December 2026 that can be used (#1396),
/// as what a card uses beyond every other charge, with the cuBLAS handles it has: 0 to 8 MiB on one card (58 starts without
/// graphs), -4 to 22 MiB on two (53 without graphs) and 16 to 24 MiB on two with graphs (26). It changes with the layout by that
/// much, and by 2 MiB between equal starts. One card with `graphs` was not measured and takes what two do.
fn late_driver_bytes(gpus: usize, graphs: bool) -> u64 { if gpus == 1 && !graphs { 16 << 20 } else { 52 << 20 } }

/// The card of the target's head. The drafter's vocabulary step makes a cuBLAS handle there, wherever the drafter itself is,
/// for a head in BF16. An encoded head has programs of its own.
const HEAD_CARD: usize = 0;

/// A cuBLAS handle beside another one on its card, as measured for [`serving::blas_components`]. Every thread has its own.
const NEXT_CUBLAS_HANDLE: u64 = 64 << 20;

/// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`) for
/// Ling-3.3-flash per-GPU [`CacheLayout`]s, matching `PrefixFamilyPageMapper::from_family_with_devices`
/// 1:1 on both 1-GPU (`Whole`) and 2-GPU (`Layers` Uniform, including asymmetric `MlaOwners`)
/// launches, for both non-BMS and BMS (`I4m`, `I4mRopeI8`) KV formats.
///
/// Each native prefix unit is `UNIT_ROWS = INDEX_RATIO * PAGE_ROWS = 256` rows: per owned MLA layer,
/// 4 contiguous record pages (`4 * page_bytes`) + 1 CSA index page (`index_page_bytes = 8448`).
pub fn spark_kv_components_for_caches(
    caches: &[CacheLayout],
) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
    let ratio = super::cache::INDEX_RATIO;
    let unit_rows = PAGE_ROWS
        .checked_mul(ratio)
        .ok_or_else(|| anyhow::anyhow!("Ling-3.3 unit_rows overflow"))?;
    let mut groups: Vec<(usize, cuteafd_core::remote_arena::KvBankPage, u32)> = Vec::new();
    let mut push_group = |gpu: usize,
                          page: cuteafd_core::remote_arena::KvBankPage,
                          banks: usize|
     -> anyhow::Result<()> {
        if banks == 0 {
            return Ok(());
        }
        let banks_u32 = u32::try_from(banks)?;
        if let Some((_, _, existing)) = groups
            .iter_mut()
            .find(|(g, p, _)| *g == gpu && p.page_bytes == page.page_bytes)
        {
            *existing = existing
                .checked_add(banks_u32)
                .ok_or_else(|| anyhow::anyhow!("Ling-3.3 Spark KV bank count overflow"))?;
        } else {
            groups.push((gpu, page, banks_u32));
        }
        Ok(())
    };
    for (gpu, layout) in caches.iter().enumerate() {
        if layout.banks == 0 {
            continue;
        }
        let kv_unit_bytes = layout
            .page_bytes
            .checked_mul(ratio)
            .ok_or_else(|| anyhow::anyhow!("Ling-3.3 KV unit bytes overflow"))?;
        anyhow::ensure!(
            kv_unit_bytes > 0 && kv_unit_bytes % unit_rows == 0,
            "invalid Ling-3.3 KV unit page bytes ({kv_unit_bytes}) for {unit_rows} rows"
        );
        anyhow::ensure!(
            layout.index_page_bytes > 0 && layout.index_page_bytes % unit_rows == 0,
            "invalid Ling-3.3 CSA index page bytes ({}) for {unit_rows} rows",
            layout.index_page_bytes
        );
        let kv_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: kv_unit_bytes as u64,
            records_per_page: unit_rows as u64,
            record_bytes: (kv_unit_bytes / unit_rows) as u64,
            format_version: 1,
            bms: None,
        };
        let idx_page = cuteafd_core::remote_arena::KvBankPage {
            page_bytes: layout.index_page_bytes as u64,
            records_per_page: unit_rows as u64,
            record_bytes: (layout.index_page_bytes / unit_rows) as u64,
            format_version: 1,
            bms: None,
        };
        push_group(gpu, kv_page, layout.banks)?;
        push_group(gpu, idx_page, layout.banks)?;
    }
    anyhow::ensure!(!groups.is_empty(), "Ling-3.3 Spark KV layout has no MLA banks");
    Ok(groups
        .into_iter()
        .map(|(_, page, banks)| (banks, page))
        .collect())
}

/// Bundled `qwen3_moe_vit` + `linear_proj` still/video vision tower for the joint solver
/// (Spark-first under `VISION=auto`, RTX fallback, or Off).
#[derive(Debug, Clone)]
pub struct Ling33Vision {
    pub weights: WeightArenaLayout,
    pub scratch: WeightArenaLayout,
    pub candidates: Vec<EncoderPlacement>,
    pub media_cache: u64,
    /// Peak host decoding bytes across the 111 stock `fq6` vision matrices (`Bf16Rows::host_bytes`).
    pub decoded_host_bytes: u64,
}

impl Ling33Vision {
    pub fn planned(
        mode: MediaMode,
        replicas: usize,
        budgets: &[Budget],
        media_cache: u64,
        decoded_host_bytes: u64,
    ) -> anyhow::Result<Option<Self>> {
        Self::planned_for_view(None, mode, replicas, budgets, media_cache, decoded_host_bytes)
    }

    pub fn planned_for_view(
        view: Option<&cuteafd_loader_placement::plan::checkpoint::CheckpointView>,
        mode: MediaMode,
        replicas: usize,
        budgets: &[Budget],
        media_cache: u64,
        decoded_host_bytes: u64,
    ) -> anyhow::Result<Option<Self>> {
        if mode == MediaMode::Off {
            return Ok(None);
        }
        let (weights, scratch) = vision_arena_and_scratch_for_view(view, VISION_MAX_MERGED_ROWS)?;
        let mut hardware = EncoderHardware { v41: false, gpus: Vec::new(), sparks: Vec::new() };
        for budget in budgets {
            for location in &budget.locations {
                match *location {
                    Location { device: Device::Coordinator(rank), domain: Domain::Device } => {
                        anyhow::ensure!(
                            usize::from(rank) == hardware.gpus.len(),
                            "Ling-3.3 vision coordinator budgets are not rank ordered"
                        );
                        hardware.gpus.push(EncoderGpuBudget {
                            free_bytes: budget.available()?,
                            kv_target_bytes: 0,
                        });
                    }
                    Location { device: Device::Spark(rank), domain: Domain::Managed } => {
                        hardware.sparks.push(EncoderSparkBudget {
                            rank: usize::from(rank),
                            host: format!("spark{rank}"),
                            idle: false,
                            expert_bytes: 0,
                            free_bytes: budget.available()?,
                        });
                    }
                    _ => {}
                }
            }
        }
        let request = EncoderRequest {
            mode,
            weights: weights.bytes() as u64,
            scratch: scratch.bytes() as u64,
            copies: replicas,
        };
        let candidates = encoder::candidates_or_off(&request, &hardware);
        anyhow::ensure!(!candidates.is_empty(), "Ling-3.3 vision tower has no candidate device");
        Ok(Some(Self { weights, scratch, candidates, media_cache, decoded_host_bytes }))
    }

    /// `decodes_on_host`: a tower on a card reads the mount and decodes in the host's memory. A tower on a Spark always
    /// decodes in that Spark's.
    pub fn extend(
        &self,
        variables: &mut Vec<Variable>,
        components: &mut Vec<Component>,
        maximum: u64,
        decodes_on_host: bool,
    ) -> Result<(), Refusal> {
        let variable = variables.len();
        variables.push(Variable::Encoder(encoder::solver_options(
            self.candidates.iter().map(|tower| [tower]),
        )));
        let mut spark_blas = Vec::new();
        for (option, placement) in self.candidates.iter().enumerate() {
            let locations = match placement.kind {
                EncoderKind::Off => Vec::new(),
                EncoderKind::Rtx { gpu } => vec![Location::coordinator(
                    u8::try_from(gpu).map_err(|_| Refusal::Overflow("encoder GPU rank"))?,
                )],
                EncoderKind::Spark { .. } => placement
                    .spark_ranks()
                    .into_iter()
                    .map(|rank| {
                        u8::try_from(rank)
                            .map(|rank| Location { device: Device::Spark(rank), domain: Domain::Managed })
                            .map_err(|_| Refusal::Overflow("encoder Spark rank"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                EncoderKind::SparkIdle { .. } => {
                    return Err(Refusal::InvalidFact(
                        "idle external Ling-3.3 vision encoder has no admitted budget".into(),
                    ))
                }
            };
            let mut owners = Vec::new();
            for (copy, location) in locations.into_iter().enumerate() {
                let backing = format!("{}.candidate{option}.copy{copy}", self.weights.id());
                let bytes = self.weights.bytes() as u64;
                let root = Allocation::buffer(
                    &backing,
                    location,
                    bytes,
                    Lifetime::RESIDENT,
                    Category::Weights,
                    cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(),
                );
                owners.push(Component::allocation(
                    root.clone(),
                    ByteCurve::fixed(bytes, maximum),
                    false,
                    maximum,
                ));
                for (name, view) in self.weights.views() {
                    let mut alias = Allocation::buffer(
                        format!("{backing}.{name}"),
                        location,
                        view.bytes() as u64,
                        Lifetime::RESIDENT,
                        Category::Weights,
                        "vision tensor view",
                    );
                    alias.view = Some(View { backing: backing.clone(), offset: view.offset() as u64 });
                    owners.push(Component::allocation(
                        alias,
                        ByteCurve::fixed(view.bytes() as u64, maximum),
                        false,
                        maximum,
                    ));
                }
                if matches!(location.device, Device::Coordinator(_)) {
                    owners.push(Component::resident_weight(
                        ResidentWeight::from_allocation(&root, ResidentWeights(bytes)),
                        ByteCurve::fixed(bytes, maximum),
                    ));
                    if let Some(tail) = exact_owner_tail(
                        format!("{backing}.tail"),
                        backing.clone(),
                        location,
                        Lifetime::RESIDENT,
                        vec![bytes],
                        maximum,
                    )? {
                        owners.push(tail);
                    }
                } else if matches!(location.device, Device::Spark(_)) && bytes > 0 {
                    owners.push(Component {
                        activation: Activation::always(),
                        bytes: ByteCurve::fixed(bytes, maximum),
                        kind: ComponentKind::DriverPageTables {
                            model: DriverPageTableModel::Sm121Arena,
                            location,
                            lifetime: Lifetime::RESIDENT,
                            backing: backing.clone(),
                        },
                    });
                }
                let scratch_bytes = self.scratch.bytes() as u64;
                let scratch_id = format!("{backing}.scratch");
                let scratch = Allocation::buffer(
                    scratch_id.clone(),
                    location,
                    scratch_bytes,
                    Lifetime::RESIDENT,
                    Category::Workspace,
                    "vision scratch",
                );
                owners.push(Component::allocation(
                    scratch,
                    ByteCurve::fixed(scratch_bytes, maximum),
                    false,
                    maximum,
                ));
                if matches!(location.device, Device::Coordinator(_)) {
                    if let Some(tail) = exact_owner_tail(
                        format!("{backing}.scratch.tail"),
                        scratch_id,
                        location,
                        Lifetime::RESIDENT,
                        vec![scratch_bytes],
                        maximum,
                    )? {
                        owners.push(tail);
                    }
                } else if let Device::Spark(rank) = location.device {
                    if scratch_bytes > 0 {
                        owners.push(Component {
                            activation: Activation::always(),
                            bytes: ByteCurve::fixed(scratch_bytes, maximum),
                            kind: ComponentKind::DriverPageTables {
                                model: DriverPageTableModel::Sm121Arena,
                                location,
                                lifetime: Lifetime::RESIDENT,
                                backing: scratch_id,
                            },
                        });
                    }
                    // `vision_runtime.cu` borrows the media cuBLAS GEMM handle for
                    // `LING_STILL` (including `patch_embed` on FITQ 2.0 `fq6`).
                    spark_blas.push(serving::BlasOwners {
                        name: format!("Ling-3.3 vision {option}/worker{rank}"),
                        process: format!("ling33-media-worker-{rank}"),
                        thread: "shared/blas/media".into(),
                        location,
                        gemm: true,
                        lt: false,
                        lifetime: Lifetime::RESIDENT,
                        activation: Activation::choice(variable, option),
                    });
                }
                if matches!(location.device, Device::Spark(_)) && self.decoded_host_bytes > 0 {
                    // Remote Spark vision workers run `TowerSpec::from_snapshot` and decode `fq6`
                    // weights on that Spark's unified memory, not on the coordinator host (#45770).
                    owners.push(Component::allocation(
                        Allocation::buffer(
                            format!("{backing}.decode"),
                            location,
                            self.decoded_host_bytes,
                            Lifetime { first: Phase::Load, last: Phase::Load },
                            Category::Staging,
                            "vision Bf16Rows host decode",
                        ),
                        ByteCurve::fixed(self.decoded_host_bytes, maximum),
                        false,
                        maximum,
                    ));
                }
            }
            if placement.kind != EncoderKind::Off {
                let rgb = cuteafd_loader_io::media::LING33_VIDEO_RGB_BYTES as u64;
                owners.push(Component::allocation(
                    Allocation::buffer(
                        format!("{}.video-rgb.{option}", self.weights.id()),
                        Location::HOST,
                        rgb,
                        Lifetime::TARGET,
                        Category::Staging,
                        "media/ling33-video-rgb",
                    ),
                    ByteCurve::fixed(rgb, maximum),
                    false,
                    maximum,
                ));
                if self.media_cache > 0 {
                    owners.push(Component::allocation(
                        Allocation::buffer(
                            format!("{}.media.{option}", self.weights.id()),
                            Location::HOST,
                            self.media_cache,
                            Lifetime::TARGET,
                            Category::Embedding,
                            "media/embedding-cache",
                        ),
                        ByteCurve::fixed(self.media_cache, maximum),
                        false,
                        maximum,
                    ));
                }
                if decodes_on_host && matches!(placement.kind, EncoderKind::Rtx { .. }) && self.decoded_host_bytes > 0 {
                    owners.push(Component::allocation(
                        Allocation::buffer(
                            format!("{}.decode.{option}", self.weights.id()),
                            Location::HOST,
                            self.decoded_host_bytes,
                            Lifetime { first: Phase::Load, last: Phase::Load },
                            Category::Staging,
                            "vision Bf16Rows host decode",
                        ),
                        ByteCurve::fixed(self.decoded_host_bytes, maximum),
                        false,
                        maximum,
                    ));
                }
            }
            for mut owner in owners {
                owner.activation = Activation::choice(variable, option);
                components.push(owner);
            }
        }
        if !spark_blas.is_empty() {
            components.extend(serving::blas_components(
                "sm_121",
                &spark_blas,
                maximum,
                PhaseOrder::TARGET_THEN_DRAFT,
            )?);
        }
        Ok(())
    }

    pub fn require_spark_worker(&self, variables: &[Variable], requires: &mut Vec<Requires>) {
        require_spark_worker_for(&self.candidates, variables, requires);
    }

    pub fn admitted(&self, solved: &ResolvedPlan) -> Option<EncoderPlacement> {
        encoder::admitted(&self.candidates, solved)
    }
}

/// What a push takes on the coordinator with some placements only. A placement whose receivers aren't priced yet is charged
/// too little and never too much, so nothing that fits is ruled out by the receivers of another placement.
#[derive(Debug, Clone, Default)]
pub struct PushLoad {
    /// The receivers of the cards' experts, by the number of routed layers there.
    pub experts: BTreeMap<usize, Vec<Allocation>>,
    /// Host bytes that push the vision tower to a card, once priced. That group lands before the engine's, so only what it
    /// takes beyond the engine's is charged, and only with the tower on a card.
    pub tower: Option<u64>,
}

/// The drafter as the plan counts it: whole on its home card, before the experts are spread over what is left.
#[derive(Debug, Clone)]
pub struct Draft {
    pub drafter: Ling33Drafter,
    /// The one arena of its weights, `ling33/draft/{gpu}`.
    pub arena: WeightArenaLayout,
    /// Main memory of its push: a ring for each card and what the push stages. None: its snapshot is mounted.
    pub push: Option<u64>,
}

impl Draft {
    pub fn new(drafter: Ling33Drafter, push: Option<u64>) -> anyhow::Result<Self> {
        let arena = WeightArenaLayout::new(format!("ling33/draft/{}", drafter.home.gpu()), drafter.weights.iter().cloned())?;
        let weights: usize = drafter.layout.owners().iter().filter(|owner| drafter.layout.is_immutable_buffer(&owner.id))
            .map(|owner| owner.bytes).sum();
        anyhow::ensure!(weights == arena.payload_bytes(),
            "the drafter's weights take {weights} bytes, and its arena has {}", arena.payload_bytes());
        Ok(Self { drafter, arena, push })
    }

    fn location(&self) -> Location { Location::coordinator(self.drafter.home.gpu()) }

    /// Every owner of the drafter's layout under `ling33.draft.<name>`: the arena of its weights, its rings and
    /// workspace on its card, its pinned uploads and landing, the mount's staging while it loads, and on two cards
    /// the bridge. With `marks` prefix marks, its part of each of them: a snapshot keeps a request's rings.
    fn components(&self, maximum: u64, marks: usize) -> Result<Vec<Component>, Refusal> {
        let (location, layout) = (self.location(), &self.drafter.layout);
        let mut out = weight_arena_components(&self.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::DrafterWeights)?;
        let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        for owner in layout.owners().iter().filter(|owner| !owner.on_use && !layout.is_immutable_buffer(&owner.id)) {
            let (at, category) = match owner.domain {
                MlaDraftDomain::Device => (location, Category::Drafter),
                MlaDraftDomain::HostPinned => (Location::PINNED, Category::Staging),
            };
            // The library's bank is as large as the largest upload of the way the drafter is loaded.
            let bytes = match (owner.id.as_str(), self.push) {
                ("host.sync_h2d", Some(_)) => layout.ling33_upload_bytes(true).map_err(refusal)?,
                _ => owner.bytes,
            };
            out.extend(buffer(format!("ling33.draft.{}", owner.id), at, bytes as u64, lifetime, category,
                "the dSpark drafter", maximum));
        }
        // The drafter loads when the target's staging is gone, so its own is beside nothing of that.
        let (load, bytes, what) = match self.push {
            Some(bytes) => ("ling33.draft.load.push", bytes, "receive rings and staging of the drafter's push"),
            None => ("ling33.draft.load.mount", layout.mount_bank_bytes().map_err(refusal)? as u64, "staging of the drafter's mounted load"),
        };
        out.extend(buffer(load, Location::PINNED, bytes, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad },
            Category::Staging, what, maximum));
        if marks > 0 {
            let bytes = marks.checked_mul(self.drafter.mark_bytes().map_err(refusal)?).ok_or(Refusal::Overflow("the drafter's prefix marks"))?;
            out.extend(buffer(format!("ling33.r{}.draft_marks", self.drafter.home.gpu()), location, bytes as u64, Lifetime::TARGET,
                Category::Prefix, "retained prefix marks (the drafter's rings)", maximum));
            out.extend(buffer("ling33.host.draft_mark_header", Location::PINNED, WINDOW_MARK_HEADER as u64, Lifetime::TARGET,
                Category::Prefix, "header of the drafter's prefix mark on its way", maximum));
        }
        for owner in remote_dflash_bridge_owners(&self.drafter.bridge).map_err(refusal)? {
            out.extend(buffer(format!("ling33.draft.bridge.{}", owner.leaf), Location::coordinator(owner.gpu), owner.bytes,
                lifetime, owner.category, &owner.group, maximum));
        }
        Ok(out)
    }
}

/// Unified `#1570` partial/online expert cache contract override for `EXPERT_SWAP_BOUNDARY=static|on`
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
    /// [`super::routed::RoutedBank::further_code_bytes`] of the packages the cache binds.
    pub further_code: u64,
    pub split: cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing,
    pub online: Option<cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing>,
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
pub use cuteafd_loader_placement::placement::expert_cache::PartialCacheFallback;

/// Everything the shared placement solver needs for one Ling-3.3-flash launch.
#[derive(Debug, Clone)]
pub struct Ling33Inputs {
    pub cfg: Ling33Config,
    pub kv_cache: MlaKvLayout,
    pub kda_state: KdaState,
    pub shape: StepShape,
    pub context: Context,
    pub pool: PoolPolicy,
    pub pool_facts: PoolFacts,
    pub dense: DenseCore,
    /// Maximum scratch across all non-dense step programs (T2).
    pub program_scratch: u64,
    pub steps: Vec<StepLayout>,
    /// Per-card state layouts (KDA state/conv, CSA 1,680 B tails, KDA/CSA replay, marks).
    pub states: Vec<StateLayout>,
    pub mark_slots: usize,
    /// What one of them counts for against the mark budget.
    pub mark_bytes: u64,
    /// What loading the weights takes with every placement: the reader of a mount, or the receivers of a push's dense weights.
    pub weight_load: Vec<Allocation>,
    /// The rest of a push. `None` for a mounted checkpoint.
    pub push: Option<PushLoad>,
    pub vision: Option<Ling33Vision>,
    /// The dSpark drafter, if the launch drafts.
    pub draft: Option<Draft>,
    /// Physical routed layers (`4..72`) in onboarding order.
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
    /// Opt-in `#1570` unified partial/online expert cache contract (`None` by default when `EXPERT_SWAP_BOUNDARY=off`).
    pub partial_expert_cache: Option<PartialCacheContract>,
    /// When true (`KV_TIER=spark|spark-ddr5`), MLA KV and CSA index backings are allocated as
    /// 4 KiB-aligned dma-buf exportable allocations (`+ DMABUF_AFFINE_OVERALLOC_BYTES` before
    /// SM120 granularity rounding).
    pub dmabuf_kv: bool,
}

#[derive(Debug, Clone)]
pub struct Admitted {
    pub placement: Placement,
    pub solved: ResolvedPlan,
    /// Admitted `#1570` unified partial/online expert cache (`None` in `EXPERT_SWAP_BOUNDARY=off`
    /// or when fallback to whole-layer `off` occurs).
    pub partial_expert_cache: Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    /// Exact cause when an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off`
    /// (`partial_expert_cache.is_none()`), so `plan` notes attribute Spark export vs card VRAM
    /// shortfalls accurately.
    pub partial_cache_fallback: Option<PartialCacheFallback>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortfall {
    pub pool_tokens: u64,
    pub held: usize,
    pub missing: Vec<(String, u64)>,
}

impl std::fmt::Display for Shortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let missing = self.missing.iter().map(|(budget, bytes)| match *bytes as f64 / (1u64 << 20) as f64 {
            mib if mib < 1024.0 => format!("{budget} lacks {mib:.1} MiB"),
            mib => format!("{budget} lacks {:.1} GiB", mib / 1024.0),
        });
        write!(
            f,
            "with {} tokens of KV and {} expert layers on the cards, {}",
            self.pool_tokens,
            self.held,
            missing.collect::<Vec<_>>().join(" and ")
        )
    }
}

fn invalid(detail: impl std::fmt::Display) -> Refusal {
    Refusal::InvalidFact(format!("Ling-3.3-flash memory: {detail}"))
}

fn refusal(error: anyhow::Error) -> Refusal {
    invalid(format!("{error:#}"))
}

/// The routes that `gpu` keeps for the check of one call of a layer's experts.
pub fn route_check(gpu: usize, slot: usize, layer: usize, call: usize) -> String {
    serving::RouteCheckOwners::id("ling33", gpu, slot, layer, call)
}

pub use serving::spark_location;

/// What the Sparks and card 0 exchange.
pub fn spark_links(
    sparks: usize,
    shape: &StepShape,
    replies: SparkReplyFormats,
) -> Result<Vec<PreparedSparkLink>, Refusal> {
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
    if sparks == 0 {
        return Ok(Vec::new());
    }
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks).map_err(invalid)?;
    let endpoint = cuteafd_core::SparkEndpoint {
        ring_depth: None,
        capacity: shape.most_rows() as u32,
        ingress: cuteafd_core::SparkIngress::Fp8K32,
        partial_reply_bytes: None,
    };
    let owners = SparkEndpointOwners { ranks: sparks, geometry: GEOMETRY, endpoint, rings };
    let link = if masked_routes {
        PreparedSparkLink::endpoint_with_masks(
            "ling33.spark",
            0,
            owners,
            shape.waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            replies.prefill(false),
            Lifetime::TARGET,
        )?
    } else {
        PreparedSparkLink::endpoint(
            "ling33.spark",
            0,
            owners,
            shape.waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            replies.prefill(false),
            Lifetime::TARGET,
        )?
    };
    Ok(vec![link])
}

/// Per-layer execution modes: 1 GPU owns every layer whole; 2 GPUs split KDA heads, and each
/// Sparse MLA layer is whole on the card that `owners` names, with split dense/shared FFNs.
pub fn layer_modes(cfg: &Ling33Config, gpus: usize, owners: MlaOwners) -> Vec<LayerMode> {
    if gpus == 1 {
        return vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; cfg.layers];
    }
    (0..cfg.layers)
        .map(|layer| match cfg.attention[layer] {
            Ling33Attention::Kda => LayerMode::HeadSplit,
            Ling33Attention::SparseMla => LayerMode::Whole {
                gpu: mla_owner(cfg, layer, gpus, owners).expect("MLA owner") as u8,
                ffn: FfnMode::Split,
            },
        })
        .collect()
}

impl Ling33Inputs {
    fn gpus(&self) -> usize {
        self.shape.gpus
    }

    /// Logical tokens per pool page (`64` on both 1 and 2 GPUs: TP2 has whole MLA layers
    /// on either card with zero KV replication).
    pub const fn page_rows(&self) -> u64 {
        PAGE_ROWS as u64
    }

    pub fn prefill(&self) -> PrefillShape {
        PrefillShape { rows: self.shape.prefill_rows as u64, waves: self.shape.waves as u64 }
    }

    fn maximum_pages(&self) -> u64 {
        let multiple = super::cache::INDEX_RATIO as u64;
        self.pool
            .maximum_tokens()
            .div_ceil(self.page_rows())
            .max(multiple)
            .next_multiple_of(multiple)
    }

    /// Cache layout of card `gpu` for `pages` pool pages.
    pub fn cache(&self, gpu: usize, pages: usize) -> anyhow::Result<CacheLayout> {
        CacheLayout::new(&self.cfg, self.gpus(), self.shape.owners, gpu, self.kv_cache, pages, self.shape.sequences)
    }

    /// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`)
    /// matching `PrefixFamilyPageMapper::from_family_with_devices` 1:1.
    pub fn spark_kv_components(&self) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
        let caches: Vec<CacheLayout> = (0..self.gpus())
            .map(|gpu| self.cache(gpu, super::cache::INDEX_RATIO))
            .collect::<anyhow::Result<_>>()?;
        spark_kv_components_for_caches(&caches)
    }

    fn hop_spec(&self) -> HopSpec {
        HopSpec {
            storage: HopStorage::ReceiveSlots,
            row_bytes: (self.cfg.hidden * 2) as u64,
            rows: self.shape.most_rows() as u64,
            lanes: LANES,
            entry_gpu: 0,
            head_gpu: 0,
            terminal: TerminalHome::Head,
        }
    }

    pub fn request(&self, onboard: Onboard, replies: SparkReplyFormats) -> Request {
        Request {
            context: self.context,
            pool: self.pool.requested().map_or(Pin::Auto, Pin::Exact),
            onboard: match onboard {
                Onboard::Auto => Pin::Auto,
                Onboard::Layers(count) => Pin::Exact(count as u64),
            },
            prefill: Pin::Exact(self.prefill()),
            operation: Operation::Serving,
            resident_weight_limit: self.resident_weight_limit,
            spark_reply_formats: replies,
        }
    }

    pub fn admit(&self, request: Request) -> Result<Admitted, Refusal> {
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(
            request,
            self.budgets.clone(),
            self,
            &self.pool,
            "Ling-3.3-flash",
        )?;
        Ok(Admitted {
            placement: self.execution(&solved)?,
            solved,
            partial_expert_cache: None,
            partial_cache_fallback: None,
        })
    }

    pub fn shortfall(&self, request: Request) -> Result<Option<Shortfall>, Refusal> {
        const ROOM: u64 = 1 << 44;
        let mut wide = self.clone();
        for budget in &mut wide.budgets {
            budget.physical_bytes += ROOM;
            budget.logical_bytes += ROOM;
            if let Baseline::Sampled { free, .. } = &mut budget.baseline {
                *free += ROOM;
            }
        }
        wide.vision = wide
            .vision
            .filter(|vision| vision.candidates.iter().all(|home| home.kind != EncoderKind::Off));
        let mut smallest = PoolFacts { requested: Some(self.pool.floor()), ..self.pool_facts.clone() };
        for card in &mut smallest.memory {
            card.available_bytes += ROOM;
        }
        wide.pool = cuteafd_loader_placement::placement::prepare_pool(smallest).map_err(invalid)?;
        let missing = |held: usize, resident_weight_limit: Option<ResidentWeights>| {
            let solved = wide
                .admit(Request {
                    onboard: Pin::Exact(held as u64),
                    resident_weight_limit,
                    ..request.clone()
                })?
                .solved;
            let mut missing = Vec::new();
            for budget in &solved.budgets {
                let needed = solved
                    .phases
                    .iter()
                    .filter(|phase| phase.budget == budget.id)
                    .map(|phase| phase.owned + phase.opaque)
                    .max();
                let bytes = (needed.unwrap_or(0) + ROOM).saturating_sub(budget.available()?);
                if bytes > 0 {
                    missing.push((budget.id.clone(), bytes));
                }
            }
            Ok::<_, Refusal>(missing)
        };
        let all = self.routed.len();
        let held = match request.onboard {
            Pin::Exact(held) => held as usize,
            _ if self.sparks == 0 => all,
            _ => {
                let (mut fits, mut full) = (0, all);
                while full - fits > 1 {
                    let middle = (fits + full) / 2;
                    // Neither the cards' memory nor the limit of their weights may be passed.
                    let full_cards = match missing(middle, request.resident_weight_limit) {
                        Err(Refusal::ResidentWeightLimit { .. }) => true,
                        missing => missing?.iter().any(|(budget, _)| budget.starts_with("rtx")),
                    };
                    if full_cards {
                        full = middle;
                    } else {
                        fits = middle;
                    }
                }
                fits
            }
        };
        let missing = missing(held, None)?;
        Ok((!missing.is_empty()).then(|| Shortfall { pool_tokens: self.pool.floor(), held, missing }))
    }

    fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let modes = layer_modes(&self.cfg, self.gpus(), self.shape.owners);
        if solved.decisions.attention != modes
            || solved.decisions.prefill != self.prefill()
            || solved.decisions.lanes != LANES
        {
            return Err(invalid("the solved Ling-3.3-flash launch is not the prepared one"));
        }
        let local = solved
            .decisions
            .onboard_layers
            .iter()
            .flatten()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let count = local.len();
        if local != self.routed[..count].iter().copied().collect() {
            return Err(invalid("the layers on the cards are not a prefix of the onboarding order"));
        }
        let pair = self.gpus() == 2;
        let peak = |gpu: usize| {
            if let Some(pc) = self.partial_expert_cache.as_ref().filter(|_| gpu == 0) {
                return pc.arena_layout.as_ref().map_or(0, |a| a.bytes() as u64)
                    + pc.card_workspace.iter().sum::<u64>();
            }
            match count {
                0 => 0,
                _ => {
                    self.card_experts.arenas[gpu][count - 1].bytes() as u64
                        + self.card_experts.workspace[count - 1].iter().sum::<u64>()
                }
            }
        };
        let first = local.first().copied().unwrap_or(0);
        let spec = self.hop_spec();
        let attention = AttentionPlacement::Layers;
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: attention,
            attention_by_kind: vec![
                (AttentionClass::Kda, AttentionPlacement::Heads),
                (AttentionClass::Mla, AttentionPlacement::Layers),
            ],
            peer_row_bytes: 0,
            onboard_layers: count,
            max_pool_tokens_no_onboard: None,
            layers: modes
                .iter()
                .enumerate()
                .map(|(layer, &mode)| LayerAssignment {
                    mode,
                    experts: match () {
                        _ if !self.cfg.is_moe(layer) => ExpertHome::Dense,
                        _ if !local.contains(&layer) => ExpertHome::Spark,
                        _ if pair => ExpertHome::RtxTp2,
                        _ => ExpertHome::RtxWhole { gpu: 0 },
                    },
                })
                .collect(),
            movables: Vec::new(),
            expert_ranges: (0..self.gpus())
                .map(|gpu| {
                    if pair {
                        ExpertRange { first: 0, layers: 0, peak_bytes: 0 }
                    } else {
                        ExpertRange { first, layers: count, peak_bytes: peak(gpu) }
                    }
                })
                .collect(),
            residual: residual_homes(&modes, &spec).map_err(invalid)?,
            hops: plan_hops(&modes, &spec).map_err(invalid)?,
            tp2: (pair && count > 0).then(|| Tp2Range {
                first,
                layers: count,
                peak_bytes: [peak(0), peak(1)],
            }),
            draft_experts: None,
            items: (0..self.gpus())
                .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<_, _>>()?,
        };
        LING33.check(&placement).map_err(invalid)?;
        Ok(placement)
    }

    fn card(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(gpu as u8);
        let rows = self.shape.most_rows();
        let mut out = Vec::new();
        let mut add = |id: String, location: Location, bytes: usize, category: Category, group: &str| {
            out.extend(buffer(id, location, bytes as u64, Lifetime::TARGET, category, group, maximum));
        };

        let card = &self.dense.cards[gpu];
        if let Some(scratch) = &card.scratch {
            add(
                format!("ling33.dense.{gpu}.scratch"),
                location,
                scratch.packed_bytes().map_err(refusal)?,
                Category::Workspace,
                "scratch of the encoded dense matrices",
            );
        }
        add(
            format!("ling33.dense.{gpu}.fp8_scratch"),
            location,
            card.fp8_scratch,
            Category::Workspace,
            "scratch of the FP8 dense matrices",
        );
        add(
            format!("ling33.dense.{gpu}.plain8_rot64_scratch"),
            location,
            card.plain8_rot64_scratch,
            Category::Workspace,
            "scratch of native plain8 rot_out=64 dense matrices",
        );
        if let Some(scratch) = &card.head_scratch {
            for (name, bytes) in scratch.storage().map_err(refusal)?.owners {
                add(
                    format!("ling33.head.{gpu}.scratch.{}", name.replace(' ', "_")),
                    location,
                    bytes,
                    Category::Workspace,
                    "scratch of the encoded LM head",
                );
            }
        }
        add(
            format!("ling33.dense.{gpu}.joined"),
            location,
            card.joined_bytes,
            Category::Workspace,
            "stacked dense INT8 decode outputs",
        );
        add(
            format!("ling33.scratch.{gpu}"),
            location,
            self.program_scratch as usize,
            Category::Workspace,
            "scratch of KDA, CSA indexer, sparse MLA and norm programs",
        );

        // KDA recurrent + conv state, CSA open tails (1,680 B/slot), verify replay, and prefix marks.
        let state = &self.states[gpu];
        add(
            format!("ling33.r{gpu}.kda.state"),
            location,
            state.kda_state_bytes().map_err(refusal)?,
            Category::Kv,
            "KDA recurrent state (CONCURRENCY slots)",
        );
        add(
            format!("ling33.r{gpu}.kda.conv"),
            location,
            state.kda_conv_bytes().map_err(refusal)?,
            Category::Kv,
            "KDA short-conv state (CONCURRENCY slots)",
        );
        add(
            format!("ling33.r{gpu}.csa.tails"),
            location,
            state.tails_bytes().map_err(refusal)?,
            Category::Kv,
            "CSA indexer open tails (1680 B/slot)",
        );
        add(
            format!("ling33.r{gpu}.kda.replay"),
            location,
            state.kda_replay_bytes().map_err(refusal)?,
            Category::Kv,
            "KDA verify replay records",
        );
        add(
            format!("ling33.r{gpu}.csa.replay"),
            location,
            state.index_replay_bytes().map_err(refusal)?,
            Category::Kv,
            "CSA index verify replay records (640 B/row)",
        );
        add(
            format!("ling33.r{gpu}.marks"),
            location,
            state.marks_bytes().map_err(refusal)?,
            Category::Prefix,
            "retained prefix marks (KDA state + CSA tails)",
        );

        if self.kv_cache.is_bms() && state.mla_layers > 0 {
            let units = (self.shape.prefill_rows * self.shape.waves) as u64;
            let charges = BmsCharges::new(
                state.mla_layers as u64,
                self.shape.sequences as u64,
                self.shape.decode_rows as u64,
                units,
            )
            .map_err(invalid)?;
            for (table, slot_rows) in ["decode", "prefill"].into_iter().zip(charges.slot_rows) {
                add(
                    format!("ling33.bms.{gpu}.slots.{table}.upload"),
                    Location::PINNED,
                    slot_rows * 4,
                    Category::Staging,
                    cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
                );
            }
            for (group, bytes) in charges.owners().map_err(invalid)? {
                if group == cuteafd_core::KV_BMS_SEAL_LIST_OWNER {
                    add(format!("ling33.bms.{gpu}.seal.history"), location, bytes as usize, Category::Kv, group);
                    add(
                        format!("ling33.bms.{gpu}.seal.history.upload"),
                        Location::PINNED,
                        bytes as usize,
                        Category::Staging,
                        group,
                    );
                    continue;
                }
                add(
                    format!("ling33.bms.{gpu}.{}", group.replace(' ', "_")),
                    location,
                    bytes as usize,
                    Category::Kv,
                    group,
                );
            }
        }

        if self.gpus() == 2 {
            // TP2 KDA `o_proj` and FFN `down_proj` partial exchange (2 alternating receive slots): BF16 halves of a FITQ
            // package, F32 halves of the FP8 checkpoint.
            let value = if card.fp8.is_empty() { 2 } else { 4 };
            let peer = PeerStorageLayout::new(2, rows * self.cfg.hidden * value, peer_wait_diagnostics())
                .map_err(refusal)?;
            for (name, bytes) in [
                ("recv.0", peer.receive_bytes),
                ("recv.1", peer.receive_bytes),
                ("control", peer.control_bytes),
                ("progress", peer.progress_bytes),
                ("abort", 256),
            ] {
                add(
                    format!("ling33.peer.{gpu}.{name}"),
                    location,
                    bytes,
                    Category::Transport,
                    "TP2 peer exchange",
                );
            }
        }

        let steps = &self.steps[gpu];
        out.extend(arena(&steps.step, location, Category::Workspace, "buffers of one layer", maximum));
        for (_, wave) in &steps.waves {
            out.extend(arena(
                wave,
                location,
                Category::Workspace,
                "buffers of a step or unit in flight",
                maximum,
            ));
        }
        for (_, wave) in &steps.uploads {
            out.extend(pinned(pinned_tables(wave), "uploaded step tables", maximum));
        }
        out.extend(weight_arena_components(
            &card.arena,
            location,
            Lifetime::RESIDENT,
            maximum,
            MemoryKind::Weights,
        )?);
        out.extend(self.pool_owners(gpu, maximum)?);

        out.extend(allowance(
            location,
            self.graph_reserve[gpu].bytes,
            Lifetime { first: Phase::Warmup, last: Phase::Growth },
            graph_reserve::source(&format!("ling33.graphs.{gpu}")),
            true,
            maximum,
        ));
        out.extend(physical_allowance(
            location,
            self.code[gpu],
            "Ling-3.3-flash program code".into(),
            true,
            maximum,
        ));
        out.extend(physical_allowance(
            location,
            late_driver_bytes(self.gpus(), self.graph_reserve[gpu].bytes > 0),
            format!("ling33/driver-after-sample/gpu{gpu}"),
            true,
            maximum,
        ));
        // The online expert cache repacks on a stream of its own (`experts/cache`).
        let streams = 3 + u64::from(self.gpus() == 2) + cuteafd_loader_placement::push_load::COPY_STREAMS as u64
            + u64::from(gpu == 0 && self.partial_expert_cache.as_ref().is_some_and(|pc| pc.online.is_some()));
        out.extend(physical_allowance(
            location,
            cuda_stream_slab_bytes(streams)?,
            format!("ling33/driver-stream-slabs/gpu{gpu} ({streams} streams)"),
            false,
            maximum,
        ));
        Ok(out)
    }

    /// Pool-growing allocations on card `gpu`: MLA KV banks, CSA index banks (`8,448 B/page`),
    /// and the card-wide `index_pages` (`pool_logical`: `(index_history_pages + 1) * 4` bytes)
    /// plus its pinned host upload copy `index_pages.upload`.
    ///
    /// Curves are derived directly from [`CacheLayout`] at `4` and `8` KV pages (`INDEX_RATIO = 4`,
    /// enforced by `Contract::pool_page_multiple = 4`) so planned and allocated sizes agree to the
    /// exact byte at every legal pool size (`#45725`).
    fn pool_owners(&self, gpu: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let ratio = super::cache::INDEX_RATIO;
        let four = self.cache(gpu, ratio).map_err(refusal)?;
        if four.banks == 0 {
            return Ok(Vec::new());
        }
        let eight = self.cache(gpu, 2 * ratio).map_err(refusal)?;
        let span = (ratio - 1) as u64;

        let dmabuf_pad = if self.dmabuf_kv {
            cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
        } else {
            0
        };
        let kv_4 = four.bytes().map_err(refusal)? as u64;
        let kv_8 = eight.bytes().map_err(refusal)? as u64;
        let kv_step = (kv_8 - kv_4) / ratio as u64;
        let kv_first = kv_4
            .checked_sub(kv_step * span)
            .and_then(|v| v.checked_add(dmabuf_pad))
            .ok_or_else(|| invalid("MLA KV curve intercept"))?;

        let idx_4 = four.index_bytes().map_err(refusal)? as u64;
        let idx_8 = eight.index_bytes().map_err(refusal)? as u64;
        let idx_step = (idx_8 - idx_4) / ratio as u64;
        let idx_first = idx_4
            .checked_sub(idx_step * span)
            .and_then(|v| v.checked_add(dmabuf_pad))
            .ok_or_else(|| invalid("CSA index curve intercept"))?;

        let map_4 = four.pool_logical_bytes().map_err(refusal)? as u64;
        let map_8 = eight.pool_logical_bytes().map_err(refusal)? as u64;
        let map_step = (map_8 - map_4) / ratio as u64;
        let map_first = map_4.checked_sub(map_step * span).ok_or_else(|| invalid("CSA index_pages curve intercept"))?;

        let dev = Location::coordinator(gpu as u8);
        let mut out: Vec<Component> = [
            ("kv", kv_first, kv_step, "MLA latent KV records"),
            ("index", idx_first, idx_step, "CSA indexer keys (8448 B/page)"),
            ("index_pages", map_first, map_step, "CSA index pool logical map"),
        ]
        .into_iter()
        .map(|(name, first, step, group)| {
            Component::allocation(
                Allocation::buffer(
                    format!("ling33.cache.{gpu}.{name}"),
                    dev,
                    first,
                    Lifetime::TARGET,
                    Category::Kv,
                    group,
                ),
                ByteCurve::linear_rounded(first, step, maximum, SM120_ALLOCATION_GRANULARITY_BYTES),
                false,
                maximum,
            )
        })
        .collect();
        out.push(Component::allocation(
            Allocation::buffer(
                format!("ling33.cache.{gpu}.index_pages.upload"),
                Location::PINNED,
                map_first,
                Lifetime::TARGET,
                Category::Staging,
                "CSA index pool logical map upload",
            ),
            ByteCurve::linear(map_first, map_step, maximum),
            false,
            maximum,
        ));
        Ok(out)
    }

    fn card_expert_workspace_for(
        &self,
        held: usize,
        workspace: [u64; 2],
        scratch: &[u64],
        maximum: u64,
    ) -> Result<Vec<Component>, Refusal> {
        let location = Location::coordinator(0);
        let mut out = Vec::new();
        for (name, bytes) in ["scratch", "output"].into_iter().zip(workspace) {
            out.extend(buffer(
                format!("ling33.experts.0.{name}.{held}"),
                location,
                bytes,
                Lifetime::RESIDENT,
                Category::Workspace,
                "expert programs on the card",
                maximum,
            ));
        }
        out.extend(request_list_tail(
            &format!("ling33.experts.0.scratch.{held}"),
            location,
            Lifetime::RESIDENT,
            scratch.to_vec(),
            maximum,
        )?);
        Ok(out)
    }

    fn held_on_cards(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (gpu, arenas) in self.card_experts.arenas.iter().enumerate() {
            let location = Location::coordinator(gpu as u8);
            out.extend(weight_arena_components(
                &arenas[held - 1],
                location,
                Lifetime::RESIDENT,
                maximum,
                MemoryKind::Experts,
            )?);
            for (name, bytes) in ["scratch", "output"].into_iter().zip(self.card_experts.workspace[held - 1]) {
                out.extend(buffer(
                    format!("ling33.experts.{gpu}.{name}.{held}"),
                    location,
                    bytes,
                    Lifetime::RESIDENT,
                    Category::Workspace,
                    "expert programs on the card",
                    maximum,
                ));
            }
            out.extend(request_list_tail(
                &format!("ling33.experts.{gpu}.scratch.{held}"),
                location,
                Lifetime::RESIDENT,
                self.card_experts.scratch[held - 1].clone(),
                maximum,
            )?);
        }
        if self.gpus() == 2 {
            let (rows, waves) = (self.shape.most_rows(), self.shape.waves);
            let routes = PackedRoutes::new(rows, self.cfg.topk);
            let peer = PeerStorageLayout::new(2 * waves, routes.bytes, peer_wait_diagnostics())
                .map_err(refusal)?;
            for gpu in 0..2 {
                let names = (0..2 * waves)
                    .map(|slot| (format!("recv.{slot}"), peer.receive_bytes))
                    .chain([
                        ("control".into(), peer.control_bytes),
                        ("progress".into(), peer.progress_bytes),
                        ("abort".into(), 256),
                    ]);
                for (name, bytes) in names {
                    out.extend(buffer(
                        format!("ling33.routes.{gpu}.{name}.{held}"),
                        Location::coordinator(gpu),
                        bytes as u64,
                        Lifetime::TARGET,
                        Category::Transport,
                        "routes sent to the second card",
                        maximum,
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Without what reads a mounted checkpoint, for a launch whose weights are pushed.
    pub fn without_reader(&self) -> Self {
        let mut inputs = Self { weight_load: Vec::new(), push: Some(PushLoad::default()), ..self.clone() };
        for charge in inputs.spark_experts.iter_mut().flatten() {
            charge.load = 0;
        }
        inputs
    }

    /// The receivers of the cards' experts, and what the tower's push takes beyond the engine's.
    fn push_load(&self, push: &PushLoad, onboard: usize, encoder: Option<usize>, maximum: u64) -> Vec<Component> {
        let component = |owner: Allocation, activation: Activation| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            Component { activation, ..Component::allocation(owner, bytes, false, maximum) }
        };
        let mut out = Vec::new();
        for (&held, receivers) in &push.experts {
            out.extend(receivers.iter().cloned().map(|mut owner| {
                owner.id = format!("{}.{held}", owner.id);
                component(owner, Activation::choice(onboard, held))
            }));
        }
        let (Some(tower), Some(encoder), Some(vision)) = (push.tower, encoder, &self.vision) else { return out };
        let on_cards = vision.candidates.iter().enumerate()
            .filter(|(_, home)| matches!(home.kind, EncoderKind::Rtx { .. }))
            .map(|(option, _)| Choice { variable: encoder, option })
            .collect::<Vec<_>>();
        for held in 0..=self.routed.len() {
            let engine = self.weight_load.iter().chain(push.experts.get(&held).into_iter().flatten())
                .filter(|owner| [Location::HOST, Location::PINNED].contains(&owner.location))
                .map(|owner| owner.bytes)
                .sum::<u64>();
            if tower <= engine || on_cards.is_empty() {
                continue;
            }
            let owner = Allocation::buffer(
                format!("ling33.push.tower.{held}"),
                Location::PINNED,
                tower - engine,
                Lifetime { first: Phase::Load, last: Phase::Load },
                Category::Staging,
                "what the vision tower's push takes beyond the engine's",
            );
            let held = Choice { variable: onboard, option: held };
            out.push(component(owner, Activation { clauses: on_cards.iter().map(|&home| vec![held, home]).collect() }));
        }
        out
    }

    fn held_on_sparks(&self, held: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let mut out = Vec::new();
        for (rank, charge) in self.spark_experts[held].iter().enumerate() {
            let location = spark_location(rank);
            for (name, group, bytes, category) in [
                ("experts", "routed experts", charge.experts, Category::Experts),
                ("owners", "Spark rank I/O and execution owners", charge.owners, Category::Workspace),
                (
                    "startup",
                    cuteafd_core::memory_layout::spark_runtime_reserve_group(),
                    charge.runtime,
                    Category::Runtime,
                ),
            ] {
                out.extend(buffer(
                    format!("ling33.spark.{rank}.{name}.{held}"),
                    location,
                    bytes,
                    Lifetime::RESIDENT,
                    category,
                    group,
                    maximum,
                ));
            }
            out.extend(buffer(
                format!("ling33.spark.{rank}.load.{held}"),
                location,
                charge.load.saturating_sub(charge.owners),
                Lifetime { first: Phase::Load, last: Phase::Load },
                Category::Staging,
                "what loading takes beyond the serving owners",
                maximum,
            ));
            out.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(charge.experts, maximum),
                kind: ComponentKind::DriverPageTables {
                    model: DriverPageTableModel::Sm121Arena,
                    location,
                    lifetime: Lifetime::RESIDENT,
                    backing: format!("ling33.spark.{rank}.experts.{held}"),
                },
            });
        }
        for link in &self.links {
            out.extend(link.components(maximum)?);
        }
        Ok(out)
    }

    fn check(&self, request: &Request) -> Result<(), Refusal> {
        self.shape.check().map_err(refusal)?;
        let (gpus, counts) = (self.gpus(), self.routed.len() + 1);
        let by_card = [
            self.dense.cards.len(),
            self.steps.len(),
            self.states.len(),
            self.code.len(),
            self.graph_reserve.len(),
            self.card_experts.arenas.len(),
        ];
        if !matches!(gpus, 1 | 2)
            || by_card.iter().any(|&len| len != gpus)
            || self.card_experts.arenas.iter().any(|arenas| arenas.len() + 1 != counts)
            || self.card_experts.workspace.len() + 1 != counts
            || self.card_experts.scratch.len() + 1 != counts
            || self.spark_experts.len() != counts
            || self.spark_experts.iter().any(|ranks| ranks.len() != self.sparks)
            || self.links.is_empty() != (self.sparks == 0)
            || request.context.maximum != self.context.maximum
            || self.context.maximum != self.shape.context as u64
            || self.maximum_pages() == 0
        {
            return Err(invalid("the facts of the Ling-3.3-flash launch do not belong together"));
        }
        if self.draft.as_ref().is_some_and(|draft| draft.drafter.home != DraftHome::of(gpus)) {
            return Err(invalid("the drafter is whole on the first card of one and on the second of two"));
        }
        // The launch decided the owners before the drafter's facts were read.
        if self.shape.owners != MlaOwners::of(gpus, self.sparks, self.draft.is_some())
            || self.states.iter().any(|states| states.owners != self.shape.owners)
        {
            return Err(invalid("the MLA layers are not on the cards that this launch gives them"));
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
                    "partial expert cache pinned_layers {} must be < routed layers {}",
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
        Ok(())
    }
}

impl Recipe for Ling33Inputs {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        self.check(request)?;
        let maximum = self.maximum_pages();
        let mut components = Vec::new();
        for gpu in 0..self.gpus() {
            components.extend(self.card(gpu, maximum)?);
        }
        if let Some(geometry) = &self.expert_usage {
            components.extend(cuteafd_loader_placement::placement::expert_usage::components(
                geometry,
                &[0],
                maximum,
            )?);
        }
        components.extend(self.weight_load.iter().cloned().map(|owner| {
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            Component::allocation(owner, bytes, false, maximum)
        }));
        components.extend(
            serving::ServingOwners {
                selector: serving::SelectorOwners {
                    location: Location::coordinator(0),
                    capacity: self.shape.decode_rows,
                    vocab: self.cfg.vocab,
                    device_sampling: true,
                },
                prefix: self.host_prefix,
            }
            .components_with_kv_tier(maximum, self.kv_tier_host.as_ref())?,
        );

        let modes = layer_modes(&self.cfg, self.gpus(), self.shape.owners);
        // Engine copies residual slices straight via peer `push_to` (no dedicated `ling33.hops.{gpu}` buffers).

        let mut variables: Vec<_> = modes
            .iter()
            .enumerate()
            .map(|(layer, &mode)| Variable::Attention { layer, values: vec![mode] })
            .collect();
        variables.extend([Variable::Prefill(vec![self.prefill()]), Variable::Lanes(vec![LANES])]);
        let onboard = variables.len();
        variables.push(Variable::Onboard {
            layers: self.routed.clone(),
            destination: (0..self.gpus() as u8).collect(),
            counts: (0..=self.routed.len()).collect(),
        });
        if self.sparks > 0 {
            variables.push(Variable::ExpertHome {
                layers: self.routed.clone(),
                rank_sets: vec![(0..self.sparks as u8).collect()],
            });
        }
        let active_partial_cache = self.partial_expert_cache.as_ref();
        let mut requires = Vec::new();
        for held in 0..=self.routed.len() {
            if (held == self.routed.len()) != (self.sparks == 0)
                || active_partial_cache.is_some_and(|pc| pc.pinned_layers != held)
            {
                requires.push(Requires {
                    when: Choice { variable: onboard, option: held },
                    any_of: vec![],
                });
                continue;
            }
            let activation = Activation::choice(onboard, held);
            if let Some(pc) = active_partial_cache.filter(|pc| pc.pinned_layers == held) {
                if let Some(arena) = &pc.arena_layout {
                    components.extend(when(
                        weight_arena_components(
                            arena,
                            Location::coordinator(0),
                            Lifetime::RESIDENT,
                            maximum,
                            MemoryKind::Experts,
                        )?,
                        &activation,
                    ));
                }
                components.extend(when(
                    self.card_expert_workspace_for(
                        held,
                        pc.card_workspace,
                        &pc.card_scratch,
                        maximum,
                    )?,
                    &activation,
                ));
                components.extend(when(
                    physical_allowance(
                        Location::coordinator(0),
                        pc.further_code,
                        "ling33/further-expert-package-code/gpu0".into(),
                        true,
                        maximum,
                    ),
                    &activation,
                ));
                components.extend(when(
                    cuteafd_loader_placement::placement::expert_cache::fitq2_partial_cache_components(
                        "ling33",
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
                            online.spark_export_components("ling33", self.sparks, held, maximum),
                            &activation,
                        ));
                    }
                }
                continue;
            }
            if held > 0 {
                components.extend(when(self.held_on_cards(held, maximum)?, &activation));
            }
            if self.sparks > 0 {
                components.extend(when(self.held_on_sparks(held, maximum)?, &activation));
            }
        }
        if self.gpus() == 2 {
            let checks = serving::RouteCheckOwners {
                family: "ling33",
                rows: self.shape.most_rows(),
                topk: self.cfg.topk,
                waves: self.shape.waves,
            };
            components.extend(checks.components(&self.routed, |_| 1, onboard, maximum));
        }
        if let Some(draft) = &self.draft {
            components.extend(draft.components(maximum, self.mark_slots)?);
        }
        let mut encoder = None;
        if let Some(vision) = &self.vision {
            encoder = Some(variables.len());
            vision.extend(&mut variables, &mut components, maximum, self.push.is_none())?;
            vision.require_spark_worker(&variables, &mut requires);
            // The code of every card has one handle in it, for the drafter's thread or for the tower's. With both on a card
            // there are two (#1396).
            let drafts_with_blas = self.draft.is_some() && self.dense.cards[HEAD_CARD].head_scratch.is_none();
            for (option, home) in vision.candidates.iter().enumerate() {
                if drafts_with_blas && home.kind == (EncoderKind::Rtx { gpu: HEAD_CARD }) {
                    components.extend(when(physical_allowance(Location::coordinator(HEAD_CARD as u8), NEXT_CUBLAS_HANDLE,
                        format!("ling33/second-cublas-handle/gpu{HEAD_CARD}"), false, maximum), &Activation::choice(variables.len() - 1, option)));
                }
            }
        }
        if let Some(push) = &self.push {
            components.extend(self.push_load(push, onboard, encoder, maximum));
        }
        fixed_request_tails(&mut components, maximum, &[])?;
        components.extend(pooled_small_request_selections(
            &components,
            &variables,
            PhaseOrder::TARGET_THEN_DRAFT,
            maximum,
        )?);
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.sparks > 0).then(|| SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            resident_weight_limit: request.resident_weight_limit,
            page_rows: self.page_rows(),
            pool_page_multiple: super::cache::INDEX_RATIO as u64,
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

/// Share of host memory for `PlanReport::host_ledger`.
pub fn host_ledger(solved: &ResolvedPlan, quota: u64) -> Result<HostLayout, Refusal> {
    serving::host_ledger(solved, quota, "Ling-3.3-flash")
}

impl Ling33Inputs {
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
