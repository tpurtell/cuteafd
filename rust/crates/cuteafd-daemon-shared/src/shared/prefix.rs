//! The prefix cache's serving knobs and host tier setup, shared by every generic family
//! (`cuteafd_engine::prefix` does the work; each family implements `PrefixFamily`).
use anyhow::Result;
use cuteafd_engine::prefix::{plan_shared_points, FamilyLayout, MarkStore, PointPlan, PointPolicy};
use cuteafd_ffi::CuteafdDeviceBuffer;

#[path = "prefix/budget.rs"]
pub mod budget;
/// Ledger owner of the shared host tier's pinned chunks.
pub(crate) const HOST_CHUNK_OWNER: &str = "shared/prefix-host";
pub use budget::HostBudget;
pub mod cuda_copy;
pub mod copy_stream;
pub mod host_copy;
pub mod remote_copy;
pub use copy_stream::{PrefixCopies, Reader};
pub use cuda_copy::CudaCopyEngine;
pub use host_copy::{HostCopyEngine, HostTier, SparkKvAttachOutcome, SparkKvTierSlot, SparkKvTierSpec};

/// The prefix cache's knobs.
#[derive(Debug, Clone, clap::Args)]
pub struct PrefixArgs {
    /// Whether prefix marks hold the DFlash2 drafter's context, so that a request that goes on from a snapshot drafts
    /// with it at once. auto: with a host tier. off: the drafter starts empty at the restored row.
    #[arg(long, env = "CUTEAFD_PREFIX_DRAFT", value_name = "auto|on|off", default_value_t)]
    pub prefix_draft: cuteafd_core::prefix::PrefixDraft,
    #[arg(skip)]
    pub scoring_host_bytes: u64,
    /// Device snapshots per bank; the host tier is limited only by --host-cache-bytes.
    #[arg(long, env = "CUTEAFD_PREFIX_CACHE_ENTRIES", default_value_t = cuteafd_core::concurrency::AUTO_ENTRIES)]
    pub prefix_cache_entries: usize,
    /// Whether [`Self::resolve_entries`] chose the number, so that the table may keep more ([`Self::table_entries`]).
    #[arg(skip)]
    pub entries_auto: bool,
    /// Device mark budget in MiB. With host retention, explicit `local`/`spark` and `auto -> local`
    /// reserve two device staging marks; on DeepSeek V4.1 `auto -> spark`, admission reserves the
    /// full host-off mark count (at least two) so a live Spark KV attach fallback to `off` retains
    /// full GPU prefix snapshots. Host-off retains the legacy entry/budget count with two per
    /// decoding sequence plus two.
    #[arg(long, env = "CUTEAFD_PREFIX_CACHE_MARK_MIB", default_value_t = 2048)]
    pub prefix_cache_mark_mib: usize,
    /// Shortest prompt or turn worth a snapshot.
    #[arg(long, default_value_t = 64)]
    pub prefix_cache_min_tokens: usize,
    /// Pinned retained-prefix memory: auto sizes full-context KV for concurrency + 4,
    /// capped at min(32GiB, 25% of host RAM);
    /// a byte count fixes the quota (e.g. 64GiB), and 0 disables the host tier.
    #[arg(long, default_value_t = HostBudget::DEFAULT)]
    pub host_cache_bytes: HostBudget,
    /// Retained-prefix host tier placement (`auto`, `local`, or `spark`).
    /// `auto` and `local` are accepted on every family. On DeepSeek V4.1, `auto` prefers
    /// coordinator-local pinned RAM whenever host admission fits the quota and promotes to Spark
    /// `remote-arena/kv` when host admission cannot fit the quota locally, Spark attic fits
    /// without starving `ENGRAM_PLACEMENT=auto`, and RDMA + `GpuLandingProbe` checks pass (emitting
    /// `[UNQUALIFIED_WORK]` on promotion, reserving the full host-off device mark slot count (at
    /// least two) so live Spark setup/attach failure before commit or after confirmed Spark cleanup
    /// falls back cleanly to `off` with full GPU prefix retention). `spark` attaches 2 MiB-striped
    /// Spark `remote-arena/kv` arenas via GPUDirect RDMA and is supported for DeepSeek V4.1 only
    /// (rejected fail-closed elsewhere).
    #[arg(long, env = "CUTEAFD_HOST_CACHE_PLACEMENT", value_enum, default_value_t = HostCachePlacementArg::Auto)]
    pub host_cache_placement: HostCachePlacementArg,
    /// Opt-in `#1521` Landing 1 exclusive whole-page KV tiering (`off`, `spark`, `spark-ddr5`,
    /// or `host-ddr5`/`ddr5`; default `off` keeps v10 placement plans, memory owners, and CUDA
    /// graphs 100% unchanged).
    #[arg(long, env = "CUTEAFD_KV_TIER", value_enum, default_value_t = KvTierModeArg::Off)]
    pub kv_tier: KvTierModeArg,
    /// KV tokens to keep free after host pressure eviction (0 disables batching).
    #[arg(long, default_value_t = cuteafd_core::prefix::DEFAULT_HOST_CACHE_EVICT_TOKENS)]
    pub host_cache_evict_tokens: u64,
    /// RAM kept outside an automatic pinned prefix pool, at least 10% of total RAM.
    #[arg(long, default_value_t = cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR, value_parser = parse_bytes)]
    pub host_cache_headroom_bytes: u64,
    /// Shortest snapshot the host tier keeps. Families with positional marks clamp it to
    /// --prefix-cache-min-tokens: with the host tier on, their marks are staged and live on the host.
    #[arg(long, default_value_t = cuteafd_core::prefix::DEFAULT_HOST_CACHE_MIN_TOKENS)]
    pub host_cache_min_tokens: u32,
    /// Intermediate snapshot points (off by default; agentic sessions hit prompt-end and
    /// turn-end snapshots): one every N prefilled tokens at a chunk end (0 = none, e.g. 8192).
    #[arg(long, env = "CUTEAFD_PREFIX_POINT_GAP", default_value_t = 0)]
    pub prefix_point_gap: usize,
    /// Intermediate snapshot points at the last N message boundaries of the rendered prompt
    /// (before the generation prompt, before the last message, ...; unset = none, e.g. 2).
    /// The start of the first user message (the end of tools and system prompt, from 1024 tokens
    /// on) is a point too, if the family names its user header: with N or `auto`, and unset where
    /// it is the family's default. Without N the family says how many boundaries it adds, most
    /// none. 0 turns both off.
    #[arg(long, env = "CUTEAFD_PREFIX_POINT_BOUNDARIES", value_name = "auto|N", value_parser = parse_boundaries)]
    pub prefix_point_boundaries: Option<PointBoundaries>,
    /// Most intermediate points per prompt: the shared start, then the deepest (0 = none).
    #[arg(long, env = "CUTEAFD_PREFIX_POINTS_PER_REQUEST", default_value_t = 4)]
    pub prefix_points_per_request: usize,
    /// Partial reuse: MiMo replays the SWA window before the aligned common prefix
    /// (approximate); GLM 5.3 resumes at the last common page (exact: its pages are its whole
    /// state). Off: exact snapshot frontiers only. GLM 5.3 Flash has none (recurrent state).
    #[arg(long, env = "CUTEAFD_PREFIX_PARTIAL", value_enum, default_value_t = Toggle::Off)]
    pub prefix_partial: Toggle,
    /// Output limit and KV decode reservation (`--max-output-tokens`, `--kv-*`).
    #[command(flatten)]
    pub reserve: crate::shared::kv_reserve::ReserveArgs,
}

/// Declarative per-family prefix and KV-vault placement capabilities (R2.1 §5).
///
/// Replaces hardcoded `"only supported for DeepSeek V4.1"` checks with an explicit capability
/// declaration so opted-in families support Spark `remote-arena/kv` vaults and `#1521` exclusive
/// whole-page KV tiering cleanly while non-opted-in families remain fail-closed on explicit
/// `spark` / `KV_TIER` and preserve `Auto -> Local` + `KV_TIER=off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FamilyPrefixCapabilities {
    /// Whether this family declares support for Spark `remote-arena/kv` retained-prefix backing
    /// (`HOST_CACHE_PLACEMENT=spark`, currently DeepSeek V4.1 only).
    pub supports_spark_kv_vault: bool,
    /// Whether this family wires the shared `#1521` `KvTierCoordinator` serving runtime
    /// (`KV_TIER=host-ddr5`/`ddr5` requires positive `HOST_CACHE_BYTES`).
    pub supports_kv_tier_serving: bool,
    /// Whether this family wires `#1521` exclusive Spark `#1519` RDMA vault serving
    /// (`KV_TIER=spark` and `KV_TIER=spark-ddr5`, distinct from `HOST_CACHE_PLACEMENT=spark`).
    pub supports_kv_tier_spark: bool,
    /// Whether this family carries positional marks requiring a positive `HOST_CACHE_BYTES`
    /// allowance even under pure `KV_TIER=spark` (vaulted positional-mark side-payloads).
    pub requires_host_mark_budget: bool,
}

impl FamilyPrefixCapabilities {
    /// Default local-only family (`Auto -> Local`, explicit `Spark` and `KV_TIER` fail closed).
    pub const LOCAL_ONLY: Self = Self {
        supports_spark_kv_vault: false,
        supports_kv_tier_serving: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: false,
    };

    /// Family declaring Spark `remote-arena/kv` prefix tier support (V4.1: active KV tiering off).
    pub const SPARK_KV_VAULT: Self = Self {
        supports_spark_kv_vault: true,
        supports_kv_tier_serving: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
    };

    /// Family wiring `#1521` exclusive KV tiering over Host DDR5 (`KV_TIER=host-ddr5`/`ddr5`).
    pub const KV_TIER_HOST_DDR5: Self = Self {
        supports_spark_kv_vault: false,
        supports_kv_tier_serving: true,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: false,
    };

    /// Family wiring `#1521` exclusive KV tiering over Spark `#1519` vaults (`KV_TIER=spark` /
    /// `spark-ddr5`) and Host DDR5 (`KV_TIER=host-ddr5`/`ddr5`), while keeping
    /// `HOST_CACHE_PLACEMENT=spark` V4.1-only.
    pub const KV_TIER_SPARK: Self = Self {
        supports_spark_kv_vault: false,
        supports_kv_tier_serving: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: false,
    };

    /// Mark-bearing family wiring `#1521` exclusive KV tiering over Host DDR5 only
    /// (`KV_TIER=host-ddr5`/`ddr5`, no Spark peers) with vaulted positional marks bounded strictly
    /// within `HOST_CACHE_BYTES`.
    pub const KV_TIER_HOST_DDR5_WITH_MARKS: Self = Self {
        supports_spark_kv_vault: false,
        supports_kv_tier_serving: true,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
    };

    /// Mark-bearing family wiring `#1521` exclusive KV tiering over Spark `#1519` vaults and
    /// Host DDR5 with vaulted positional marks bounded strictly within `HOST_CACHE_BYTES`.
    pub const KV_TIER_SPARK_WITH_MARKS: Self = Self {
        supports_spark_kv_vault: false,
        supports_kv_tier_serving: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
    };

    /// Declarative capability lookup derived from the exhaustive 23-family
    /// [`cuteafd_core::prefix::ALL_FAMILY_KV_TIER_DESCRIPTORS`] catalog. Unlisted/unknown family
    /// IDs fail closed as [`Self::LOCAL_ONLY`].
    pub fn for_family(family: &str) -> Self {
        let Some(desc) = cuteafd_core::prefix::family_kv_tier_descriptor(family) else {
            return Self::LOCAL_ONLY;
        };
        Self {
            supports_spark_kv_vault: desc.supports_spark_kv_vault,
            supports_kv_tier_serving: desc.supports_kv_tier_host_ddr5 || desc.supports_kv_tier_spark,
            supports_kv_tier_spark: desc.supports_kv_tier_spark,
            requires_host_mark_budget: desc.requires_host_mark_budget,
        }
    }
}

/// CLI selector for `#1521` Landing 1 exclusive whole-page KV tiering (`--kv-tier` / `CUTEAFD_KV_TIER`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum KvTierModeArg {
    #[default]
    Off,
    Spark,
    #[value(alias = "spark_ddr5")]
    SparkDdr5,
    #[value(alias = "host_ddr5", alias = "ddr5")]
    HostDdr5,
}

impl KvTierModeArg {
    pub const fn into_mode(self) -> crate::shared::kv_paging::KvTierMode {
        match self {
            Self::Off => crate::shared::kv_paging::KvTierMode::Off,
            Self::Spark => crate::shared::kv_paging::KvTierMode::Spark,
            Self::SparkDdr5 => crate::shared::kv_paging::KvTierMode::SparkDdr5,
            Self::HostDdr5 => crate::shared::kv_paging::KvTierMode::HostDdr5,
        }
    }

    pub const fn into_plan_mode(self) -> cuteafd_core::prefix::KvTierPlanMode {
        self.into_mode().into_plan_mode()
    }
}

impl From<KvTierModeArg> for crate::shared::kv_paging::KvTierMode {
    fn from(arg: KvTierModeArg) -> Self {
        arg.into_mode()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum HostCachePlacementArg {
    #[default]
    Auto,
    Local,
    Spark,
}

impl HostCachePlacementArg {
    pub const fn into_mode(self) -> cuteafd_core::remote_arena::HostCachePlacementMode {
        match self {
            Self::Auto => cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            Self::Local => cuteafd_core::remote_arena::HostCachePlacementMode::Local,
            Self::Spark => cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Toggle {
    On,
    Off,
}

/// `--prefix-point-boundaries`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointBoundaries {
    /// The start of the first user message, and the family's own number of message boundaries.
    Auto,
    /// That start and the last N message boundaries; 0 is neither.
    Last(usize),
}

fn parse_boundaries(text: &str) -> std::result::Result<PointBoundaries, String> {
    if text == "auto" { return Ok(PointBoundaries::Auto); }
    text.parse().map(PointBoundaries::Last).map_err(|_| format!("{text:?} is neither auto nor a number"))
}

/// The device mark arena's knobs for `lanes` decoding sequences ([`PrefixArgs::mark_rule`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkRule {
    pub lanes: usize,
    pub entries: usize,
    /// `--prefix-cache-mark-mib`, in bytes.
    pub budget_bytes: u64,
    pub host: bool,
}

impl MarkRule {
    /// Slots of the arena for marks of `mark_bytes` (every rank's part): what the runtime
    /// allocates (`MarkArena::slots_for`) and what its planner reserves
    /// ([`cuteafd_core::prefix::mark_slots_with_host`]). The budget holds whole marks, so the count
    /// depends on the exact mark bytes: size both sides from the same mark.
    pub fn slots(self, mark_bytes: usize) -> usize {
        cuteafd_core::prefix::mark_slots_with_host(self.lanes as u64, self.entries as u64, mark_bytes as u64,
            self.budget_bytes, self.host) as usize
    }
}

impl PrefixArgs {
    /// Device-only prefix cache configuration for an in-process sidecar (zero
    /// pinned host-RAM cache so it never competes with the primary model's host tier).
    pub fn sidecar_device_only(lanes: usize) -> Self {
        Self {
            prefix_draft: cuteafd_core::prefix::PrefixDraft::Off,
            scoring_host_bytes: 0,
            prefix_cache_entries: cuteafd_core::concurrency::prefix_entries(lanes as u64) as usize,
            entries_auto: false,
            prefix_cache_mark_mib: 2048,
            prefix_cache_min_tokens: 64,
            host_cache_bytes: HostBudget::Bytes(0),
            host_cache_placement: HostCachePlacementArg::Local,
            kv_tier: KvTierModeArg::Off,
            host_cache_evict_tokens: cuteafd_core::prefix::DEFAULT_HOST_CACHE_EVICT_TOKENS,
            host_cache_headroom_bytes: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
            host_cache_min_tokens: cuteafd_core::prefix::DEFAULT_HOST_CACHE_MIN_TOKENS,
            prefix_point_gap: 0,
            prefix_point_boundaries: Some(PointBoundaries::Last(0)),
            prefix_points_per_request: 4,
            prefix_partial: Toggle::Off,
            reserve: crate::shared::kv_reserve::ReserveArgs::default(),
        }
    }

    /// Whether this launch's marks hold the drafter's context, for a family that can, given
    /// whether that family vaults its drafter context rings inside its KV-tier positional mark
    /// (`vaults_draft_rings`).
    ///
    /// Under `KV_TIER != off`:
    /// - Families whose drafter rings are vaulted inside the positional mark (e.g. LFM3 once
    ///   `#1583` lands) keep `PREFIX_DRAFT=auto` enabled (`true`).
    /// - Families whose drafter rings are not vaulted (e.g. Qwen4 MoE) resolve `PREFIX_DRAFT=auto`
    ///   to `false` (cold DFlash2), while explicit `PREFIX_DRAFT=on` stays `true` so startup
    ///   validation fails closed.
    pub fn keeps_draft_with_kv_tier(&self, vaults_draft_rings: bool) -> bool {
        self.prefix_cache_entries > 0
            && self.prefix_draft.keeps_with_kv_tier(
                self.host_cache_bytes.enabled(),
                self.kv_tier.into_mode().is_enabled(),
                vaults_draft_rings,
            )
    }

    /// Per-family wrapper over [`Self::keeps_draft_with_kv_tier`] consulting
    /// [`cuteafd_core::prefix::family_kv_tier_vaults_draft_rings`].
    pub fn keeps_draft_for(&self, family: &str) -> bool {
        self.keeps_draft_with_kv_tier(cuteafd_core::prefix::family_kv_tier_vaults_draft_rings(family))
    }

    /// Whether this launch's marks hold the drafter's context for a family whose drafter rings are
    /// not vaulted under `KV_TIER` (`vaults_draft_rings = false`).
    pub fn keeps_draft(&self) -> bool {
        self.keeps_draft_with_kv_tier(false)
    }

    pub fn resolve_entries(&mut self, concurrency: usize) {
        if self.prefix_cache_entries == cuteafd_core::concurrency::AUTO_ENTRIES {
            self.prefix_cache_entries = cuteafd_core::concurrency::prefix_entries(concurrency as u64) as usize;
            self.entries_auto = true;
        }
        if !crate::shared::console::is_sidecar_scope() {
            cuteafd_bench::context::set_resolved("prefix-cache-entries", &self.prefix_cache_entries.to_string());
        }
    }

    /// Snapshots per bank for the cache over `layout`, once its pool and its `mark_slots` are sized: the number as set. An
    /// automatic one is raised to the marks there are, so that no mark stays unused, or without marks to what the pool can hold
    /// ([`cuteafd_core::concurrency::table_entries`]). Marks, plans and pools stay sized for
    /// [`Self::prefix_cache_entries`], and so do the vaults of `KV_TIER`. DeepSeek V4.1 does not ask: its plan
    /// reserves card memory per entry.
    pub fn table_entries(&self, layout: &FamilyLayout, mark_slots: usize) -> usize {
        let entries = self.prefix_cache_entries;
        if !self.entries_auto || entries == 0 { return entries; }
        let kept = if layout.mark_bytes == 0 {
            cuteafd_core::concurrency::table_entries(entries as u64, layout.pages as u64 * layout.page_rows as u64) as usize
        } else if layout.mark_store == MarkStore::Arena && !self.kv_tier.into_mode().is_enabled() {
            entries.max(mark_slots)
        } else { entries };
        if kept > entries {
            tracing::info!(entries = kept, sized_for = entries, "automatic prefix cache entries per bank follow the marks or the KV pool");
        }
        kept
    }

    pub fn with_scoring(&self, rows: usize, lane_rows: usize, vocab: usize) -> Result<Self> {
        let mut args = self.clone();
        args.scoring_host_bytes = cuteafd_core::memory_layout::host_logits_bytes(rows as u64, lane_rows as u64, vocab as u64)
            .ok_or_else(|| anyhow::anyhow!("host logits reservation overflow"))?;
        Ok(args)
    }

    /// The device mark arena's knobs for `lanes` decoding sequences with an explicit host-tier flag.
    pub fn mark_rule_with_host(&self, lanes: usize, host: bool) -> MarkRule {
        // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots hold live device marks
        // until KvTierRuntime evicts them to Spark/DDR5; keep full device MarkArena slots instead
        // of shrinking to 2 HostStore staging slots.
        let host_stages_marks = host && !self.kv_tier.into_mode().is_enabled();
        MarkRule {
            lanes,
            entries: if self.prefix_cache_entries == cuteafd_core::concurrency::AUTO_ENTRIES {
                cuteafd_core::concurrency::prefix_entries(lanes as u64) as usize
            } else {
                self.prefix_cache_entries
            },
            budget_bytes: (self.prefix_cache_mark_mib as u64).saturating_mul(1 << 20),
            host: host_stages_marks,
        }
    }

    /// Whether the host prefix tier is active for `geometry` on a host with `host_total` bytes of
    /// RAM (`HostBudget::Auto` disables cleanly when the automatic RAM cap falls below `min_bytes`).
    pub fn host_tier_active(&self, geometry: cuteafd_core::prefix::HostCacheGeometry, host_total: u64) -> bool {
        let explicit = match self.host_cache_bytes {
            HostBudget::Auto => None,
            HostBudget::Bytes(bytes) => Some(bytes),
        };
        geometry.host_tier_active(explicit, host_total, geometry.chunk_bytes())
    }

    /// [`Self::mark_rule`] using the resolved host tier state for `geometry` and `host_total`.
    pub fn mark_rule_for_host(
        &self,
        lanes: usize,
        geometry: cuteafd_core::prefix::HostCacheGeometry,
        host_total: u64,
    ) -> MarkRule {
        self.mark_rule_with_host(lanes, self.host_tier_active(geometry, host_total))
    }

    /// The device mark arena's knobs for `lanes` decoding sequences.
    pub fn mark_rule(&self, lanes: usize) -> MarkRule {
        self.mark_rule_with_host(lanes, self.host_cache_bytes.enabled())
    }

    /// The points the options ask for. Without a number there, [`Self::plan`] takes the family's.
    pub fn points(&self) -> PointPolicy {
        let boundaries = match self.prefix_point_boundaries { Some(PointBoundaries::Last(n)) => n, _ => 0 };
        PointPolicy { gap: self.prefix_point_gap, boundaries, per_request: self.prefix_points_per_request }
    }

    /// Where the first user message starts, if `--prefix-point-boundaries` or, unset, the family's
    /// default asks for a snapshot there.
    pub fn shared_start(&self, tokens: &[u32], starts: &MessageStarts) -> Option<usize> {
        let on = self.prefix_point_boundaries.map_or(starts.shared_by_default, |points| points != PointBoundaries::Last(0));
        if !on { return None; }
        cuteafd_engine::prefix::first_header(tokens, &starts.user)
    }

    /// The prefill chunks of a prompt that goes on at `resume`, and the snapshots to take on the
    /// way. `reach` is the family's `capture_reach`, or `None` with the prefix cache off: then
    /// only the cut at the shared start stays. The other points and their cuts (dense Qwen's in
    /// front of the answer) need the cache, so results can differ.
    /// `rows` gives the most rows per chunk for a stretch of that many rows.
    pub fn plan(&self, starts: &MessageStarts, tokens: &[u32], resume: usize, rows: impl Fn(usize) -> usize,
        reach: Option<usize>, media: &[cuteafd_core::MediaSpan]) -> PointPlan {
        let shared = self.shared_start(tokens, starts);
        let mut points = self.points();
        if !matches!(self.prefix_point_boundaries, Some(PointBoundaries::Last(_))) { points.boundaries = starts.boundaries_by_default; }
        let plan = |boundaries: &[usize], reach, policy| plan_shared_points(resume, tokens.len(), &rows, boundaries,
            shared, reach, self.prefix_cache_min_tokens, policy, media);
        match reach {
            Some(reach) => {
                let mut bounds = boundaries(tokens, &starts.any);
                if !starts.unstable_tail.is_empty()
                    && tokens.ends_with(&starts.unstable_tail)
                    && self.prefix_point_boundaries != Some(PointBoundaries::Last(0))
                {
                    let multi_turn = bounds.len() >= 2;
                    bounds.push(tokens.len() - starts.unstable_tail.len());
                    if matches!(self.prefix_point_boundaries, Some(PointBoundaries::Last(_))) {
                        points.boundaries = points.boundaries.saturating_add(1);
                    } else {
                        points.boundaries = points.boundaries.max(1 + usize::from(multi_turn));
                    }
                }
                plan(&bounds, reach, points)
            }
            None => PointPlan { points: Vec::new(),
                ..plan(&[], 0, PointPolicy { gap: 0, boundaries: 0, ..points }) },
        }
    }

    /// Carve embedding-cache bytes in addition to the usual host-prefix headroom.
    pub fn with_media_headroom(&self, requested: Option<u64>) -> Result<(Self, usize)> {
        self.media_headroom(requested, budget::host_memory()?)
    }

    pub fn media_headroom(&self, requested: Option<u64>, memory: budget::HostMemory) -> Result<(Self, usize)> {
        let bytes = requested.unwrap_or((8u64 << 30).min(memory.total / 20));
        let base = cuteafd_loader_placement::placement::reserve::host(memory.total, self.host_cache_headroom_bytes);
        let headroom = base.checked_add(bytes).ok_or_else(|| anyhow::anyhow!("media host headroom overflow"))?;
        let fixed = match self.host_cache_bytes { HostBudget::Bytes(bytes) => bytes, HostBudget::Auto => 0 };
        anyhow::ensure!(memory.available >= headroom.checked_add(fixed).ok_or_else(|| anyhow::anyhow!("media and prefix host quota overflow"))?,
            "host RAM cannot admit embedding cache {bytes} bytes plus prefix quota {fixed} and headroom {base}");
        let mut prefix = self.clone();
        prefix.host_cache_headroom_bytes = headroom;
        Ok((prefix, usize::try_from(bytes)?))
    }

    /// Resolve and admit a host quota when no other future host consumers need
    /// joint admission. Call only when this family's copy engine restores every
    /// rank exactly; these bytes are not active device KV capacity.
    pub fn host_config(&self, layout: FamilyLayout, max_context: usize, concurrency: usize)
        -> Result<Option<cuteafd_hostcache::config::Config>> {
        let config = self.resolve_host_config(layout, max_context, concurrency)?;
        if let Some(config) = &config {
            budget::admit(config.bytes, self.scoring_host_bytes, self.host_cache_headroom_bytes)?;
        }
        Ok(config)
    }

    /// Resolve and validate the host quota without admission or allocation.
    /// Pass the returned quota alongside every future table to one complete
    /// `memory::budget::admit_host_memory` call, then retain this exact config.
    pub fn resolve_host_config(&self, layout: FamilyLayout, max_context: usize, concurrency: usize)
        -> Result<Option<cuteafd_hostcache::config::Config>> {
        self.resolve_host_config_with(layout, max_context, concurrency, budget::host_memory)
    }

    /// Fail closed when `--host-cache-placement spark` / `CUTEAFD_HOST_CACHE_PLACEMENT=spark` is
    /// passed to a family whose [`FamilyPrefixCapabilities`] does not opt into Spark KV vault
    /// support. `auto` and `local` remain accepted unchanged (`Auto -> Local` for local-only
    /// families).
    pub fn check_spark_placement(
        &self,
        capabilities: FamilyPrefixCapabilities,
        context: &str,
    ) -> Result<()> {
        anyhow::ensure!(
            self.host_cache_placement != HostCachePlacementArg::Spark
                || capabilities.supports_spark_kv_vault,
            "HOST_CACHE_PLACEMENT=spark (--host-cache-placement spark) requires Spark KV vault \
             support ({context} does not declare supports_spark_kv_vault; supports auto or local only)"
        );
        Ok(())
    }

    /// Refuses `--prefix-draft on` for a family that does not take the option.
    pub fn check_prefix_draft(&self, family: &str) -> Result<()> {
        anyhow::ensure!(self.prefix_draft != cuteafd_core::prefix::PrefixDraft::On
            || matches!(family, "glm5_flash" | "mimo_v2" | "qwen4" | "lfm3"),
            "PREFIX_DRAFT=on (--prefix-draft on) is for glm5_flash, mimo_v2, qwen4 and lfm3 only; family {family} does not take it: \
             use auto or leave it out");
        Ok(())
    }

    /// Fail closed when `--kv-tier spark|spark-ddr5|host-ddr5|ddr5` (`CUTEAFD_KV_TIER`) is
    /// requested on a family whose [`FamilyPrefixCapabilities`] does not opt into shared KV
    /// tiering, or when `KV_TIER=host_ddr5|spark_ddr5` is paired with `HOST_CACHE_BYTES=0`.
    pub fn check_kv_tier(
        &self,
        capabilities: FamilyPrefixCapabilities,
        family: &str,
        context: &str,
    ) -> Result<()> {
        let family_hint = cuteafd_core::prefix::family_kv_tier_descriptor(family)
            .map(|d| format!("; detail: {}", d.summary_reason))
            .unwrap_or_default();
        match self.kv_tier.into_mode() {
            crate::shared::kv_paging::KvTierMode::Off => Ok(()),
            crate::shared::kv_paging::KvTierMode::Spark => {
                anyhow::ensure!(
                    capabilities.supports_kv_tier_serving && capabilities.supports_kv_tier_spark,
                    "KV_TIER=spark (--kv-tier spark) requires shared KV tiering and Spark #1519 \
                     KV vault support ({context} does not declare supports_kv_tier_serving + \
                     supports_kv_tier_spark; use --kv-tier off{family_hint})"
                );
                if capabilities.requires_host_mark_budget {
                    anyhow::ensure!(
                        self.host_cache_bytes.enabled(),
                        "KV_TIER=spark (--kv-tier spark) on mark-bearing {context} requires a \
                         positive HOST_CACHE_BYTES allowance to retain vaulted positional marks \
                         (got --host-cache-bytes 0; pass --host-cache-bytes auto or a byte size; #1521)"
                    );
                }
                Ok(())
            }
            crate::shared::kv_paging::KvTierMode::SparkDdr5 => {
                anyhow::ensure!(
                    capabilities.supports_kv_tier_serving && capabilities.supports_kv_tier_spark,
                    "KV_TIER=spark_ddr5 (--kv-tier spark-ddr5) requires shared KV tiering and \
                     Spark #1519 KV vault support ({context} does not declare \
                     supports_kv_tier_serving + supports_kv_tier_spark; use --kv-tier off{family_hint})"
                );
                anyhow::ensure!(
                    self.host_cache_bytes.enabled(),
                    "KV_TIER=spark_ddr5 (--kv-tier spark-ddr5) requires a positive \
                     HOST_CACHE_BYTES allowance for Host DDR5 fallback (got --host-cache-bytes 0 \
                     for {context})"
                );
                Ok(())
            }
            crate::shared::kv_paging::KvTierMode::HostDdr5 => {
                anyhow::ensure!(
                    capabilities.supports_kv_tier_serving,
                    "KV_TIER=host_ddr5 (--kv-tier host-ddr5) requires shared KV tiering support \
                     ({context} does not declare supports_kv_tier_serving; use --kv-tier off{family_hint})"
                );
                anyhow::ensure!(
                    self.host_cache_bytes.enabled(),
                    "KV_TIER=host_ddr5 (--kv-tier host-ddr5) requires a positive HOST_CACHE_BYTES \
                     allowance (got --host-cache-bytes 0 for {context})"
                );
                Ok(())
            }
        }
    }

    /// Fail closed when `--host-cache-placement spark` / `CUTEAFD_HOST_CACHE_PLACEMENT=spark` is
    /// passed to a local-only family or helper (equivalent to
    /// `check_spark_placement(FamilyPrefixCapabilities::LOCAL_ONLY, context)`).
    pub fn reject_spark_placement(&self, context: &str) -> Result<()> {
        self.check_spark_placement(FamilyPrefixCapabilities::LOCAL_ONLY, context)
    }

    /// [`Self::resolve_host_config`] over the host inventory `memory` reports (sampled only
    /// for an automatic quota); tests pass a fixed one.
    pub fn resolve_host_config_with(&self, layout: FamilyLayout, max_context: usize, concurrency: usize,
        memory: impl FnOnce() -> Result<budget::HostMemory>) -> Result<Option<cuteafd_hostcache::config::Config>> {
        self.reject_spark_placement("local-only retained-prefix host tier")?;
        if self.prefix_cache_entries == 0 || !self.host_cache_bytes.enabled() {
            return Ok(None);
        }
        let chunk = Self::host_chunk_bytes(layout);
        let bytes = match self.host_cache_bytes {
            HostBudget::Bytes(bytes) => {
                layout.host_geometry().validate_quota(bytes, chunk)?;
                bytes
            }
            HostBudget::Auto => {
                let memory = memory()?;
                let required = budget::retained_bytes(layout, concurrency, max_context, chunk)?;
                let bytes = budget::resolve_bytes(layout, None, concurrency, max_context, chunk, memory)?;
                if bytes == 0 {
                    let min_bytes = layout.host_geometry().min_bytes(chunk).unwrap_or(0);
                    tracing::warn!(
                        required_bytes = required,
                        available_bytes = memory.available,
                        total_bytes = memory.total,
                        min_bytes,
                        "automatic retained-prefix host cap is below minimum usable size; disabling host tier and retaining prefixes on device"
                    );
                    return Ok(None);
                }
                tracing::info!(required_bytes = required, resolved_bytes = bytes, available_bytes = memory.available,
                    total_bytes = memory.total, headroom_bytes = self.host_cache_headroom_bytes,
                    "automatic retained-prefix host budget (does not add active KV capacity)");
                bytes
            }
        };
        let config = self.host_config_for(layout, max_context, bytes)?;
        let geometry = layout.host_geometry();
        let conversations_max_context = geometry.conversations(bytes, max_context as u64, config.chunk_bytes);
        let conversations_50k = geometry.conversations(bytes, 50_000, config.chunk_bytes);
        tracing::info!(mark_bytes = layout.mark_bytes, host_bytes = bytes, conversations_max_context,
            conversations_50k, "retained-prefix conversation capacity (two marks per conversation)");
        if conversations_50k < concurrency as u64 + 4 {
            tracing::warn!(conversations_50k, desired = concurrency + 4,
                "host prefix quota holds fewer 50K conversations than concurrency plus four");
        }
        Ok(Some(config))
    }

    /// The host tier's configuration for a quota of `bytes` another admission already resolved
    /// for a local-only family (rejects `--host-cache-placement spark` fail-closed).
    pub fn host_config_for(&self, layout: FamilyLayout, max_context: usize, bytes: u64)
        -> Result<cuteafd_hostcache::config::Config> {
        self.host_config_for_placement(layout, max_context, bytes, false)
    }

    /// The host tier's configuration for a quota of `bytes` another admission already resolved
    /// for a family declaring `capabilities`.
    pub fn host_config_for_capabilities(
        &self,
        layout: FamilyLayout,
        max_context: usize,
        bytes: u64,
        capabilities: FamilyPrefixCapabilities,
    ) -> Result<cuteafd_hostcache::config::Config> {
        self.check_spark_placement(capabilities, "retained-prefix host tier")?;
        anyhow::ensure!(bytes > 0,
            "host prefix quota resolves to zero; provide a positive quota or disable it explicitly for device retention");
        let chunk = Self::host_chunk_bytes(layout);
        layout.host_geometry().validate_quota(bytes, chunk)?;
        let config = cuteafd_hostcache::config::Config {
            bytes,
            eviction_headroom: budget::eviction_headroom(layout, self.host_cache_evict_tokens)?,
            chunk_bytes: chunk.min(bytes),
            min_tokens: self.host_cache_min_tokens,
            max_tokens: u32::try_from(max_context)?,
            ..Default::default()
        };
        config.validate()?;
        Ok(config)
    }

    /// The host tier's configuration for a quota of `bytes` another admission already resolved
    /// (Spark-capable families pass `allow_spark = true` when sizing `HOST_CACHE_PLACEMENT=spark`
    /// jointly with their other owners): these flags' limits and the layout's chunk and eviction
    /// geometry.
    pub fn host_config_for_placement(
        &self,
        layout: FamilyLayout,
        max_context: usize,
        bytes: u64,
        allow_spark: bool,
    ) -> Result<cuteafd_hostcache::config::Config> {
        self.host_config_for_capabilities(
            layout,
            max_context,
            bytes,
            FamilyPrefixCapabilities {
                supports_spark_kv_vault: allow_spark,
                supports_kv_tier_serving: false,
                supports_kv_tier_spark: false,
                requires_host_mark_budget: false,
            },
        )
    }

    /// The host tier's pinned allocation granularity for `layout`.
    pub fn host_chunk_bytes(layout: FamilyLayout) -> u64 {
        layout.host_geometry().chunk_bytes()
    }
}

/// Token ids that start messages in the prompts a checkpoint's chat template renders.
pub struct MessageStarts {
    /// Control tokens that start a message, whatever its role.
    any: Vec<u32>,
    /// How a user message opens ([`header_ids`]); empty for a family that doesn't name it.
    user: Vec<u32>,
    /// Whether the first user message gets a snapshot without `--prefix-point-boundaries`: only
    /// for families where it has run on hardware.
    shared_by_default: bool,
    /// Message boundaries that get one if `--prefix-point-boundaries` gives no number.
    boundaries_by_default: usize,
    /// Control-token suffix appended only when thinking is disabled (for example Mistral
    /// `[THINK][/THINK]`) that earlier turns do not repeat in history. Prompts ending with this
    /// suffix place a snapshot right before it (and, on multi-turn prompts, right before the last
    /// message boundary too so retained prewarms and branched follow-ups reuse the prior reply).
    unstable_tail: Vec<u32>,
}

impl MessageStarts {
    pub fn load(snapshot: &std::path::Path, any: &[&str], user: Option<(&str, &str)>, shared_by_default: bool) -> Result<Self> {
        Ok(Self { any: marker_ids(snapshot, any)?,
            user: user.map(|header| header_ids(snapshot, header)).transpose()?.unwrap_or_default(), shared_by_default,
            boundaries_by_default: 0, unstable_tail: Vec::new() })
    }

    pub fn with_boundaries_by_default(self, boundaries_by_default: usize) -> Self { Self { boundaries_by_default, ..self } }

    /// Resolve a thinking-off control-token suffix that history turns do not repeat.
    pub fn with_unstable_tail(self, snapshot: &std::path::Path, tail: &[&str]) -> Result<Self> {
        if tail.is_empty() { return Ok(self); }
        let ids = marker_ids(snapshot, tail)?;
        anyhow::ensure!(ids.len() == tail.len(),
            "unstable prefix tail {tail:?} is missing control tokens in this checkpoint");
        Ok(Self { unstable_tail: ids, ..self })
    }
}

/// Explicit added-token message boundaries from the checkpoint's native tokenizer.
pub fn marker_ids(snapshot: &std::path::Path, markers: &[&str]) -> Result<Vec<u32>> {
    Ok(cuteafd_loader_io::cached_tokenizer(snapshot)?.added_token_ids(markers))
}

/// Message-start and thinking-off tail control tokens for Mistral / Tekken v15 chat templates.
pub const MISTRAL_MESSAGE_STARTS: [&str; 1] = ["[INST]"];
pub const MISTRAL_THINK_OFF_TAIL: [&str; 2] = ["[THINK]", "[/THINK]"];

/// How the checkpoints' chat templates open a user message: control token and role name, in the
/// order they are written (GLM has a control token per role).
pub const CHATML_USER: (&str, &str) = ("<|im_start|>", "user");
pub const HY4_USER: (&str, &str) = ("<｜hy_start:opensource｜>", "user");
pub const LING_USER: (&str, &str) = ("<role>", "HUMAN</role>");
/// Without the closing quote, so that a message with a name attribute matches as well.
pub const KIMI_USER: (&str, &str) = ("<|open|>", "message role=\"user");
pub const MUSE_USER: (&str, &str) = ("<|start|>", "user");
pub const MISTRAL_USER: (&str, &str) = ("[INST]", "");
pub const INKLING_USER: (&str, &str) = ("<|message_user|>", "");
pub const ERNIE_USER: (&str, &str) = ("<|ernie:im_start|>", "user");
pub const MINIMAX_USER: (&str, &str) = ("]~b]", "user");
pub const DEEPSEEK_USER: (&str, &str) = ("<｜User｜>", "");
pub const ERGO_USER: (&str, &str) = ("User", "<ctrl0>");
pub const GLM_USER: (&str, &str) = ("<|user|>", "");

/// Token ids that open a message: the chat template's control token and the role's name, if any, in
/// the order the template writes them. Request text can spell the control token but never encodes to
/// its id, so these ids only match headers the template wrote. The control token is the first or the
/// last of them; elsewhere, the tokenizer added something to the header.
pub fn header_ids(snapshot: &std::path::Path, (first, second): (&str, &str)) -> Result<Vec<u32>> {
    let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot)?;
    let ids = tokenizer.encode_ids(&format!("{first}{second}"))?;
    let control = tokenizer.added_token_ids(&[first, second]);
    anyhow::ensure!(control.len() == 1 && [ids.first(), ids.last()].contains(&control.first())
        && ids.len() > usize::from(!second.is_empty()),
        "{first:?} {second:?} is not a control token of this checkpoint and a role name");
    Ok(ids)
}

/// Positions of any of `markers` in `tokens` (message boundaries, in order).
pub fn boundaries(tokens: &[u32], markers: &[u32]) -> Vec<usize> {
    tokens.iter().enumerate().filter(|(_, t)| markers.contains(t)).map(|(i, _)| i).collect()
}

/// `123`, `512MiB`, `64GiB`, `1.5GB`.
pub fn parse_bytes(text: &str) -> std::result::Result<u64, String> {
    let text = text.trim();
    let split = text.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let scale: f64 = match unit {
        "" | "B" => 1.0,
        "KB" => 1e3,
        "MB" => 1e6,
        "GB" => 1e9,
        "KiB" => 1024.0,
        "MiB" => 1024.0 * 1024.0,
        "GiB" => 1024.0 * 1024.0 * 1024.0,
        other => return Err(format!("unknown byte unit {other:?}")),
    };
    let value: f64 = number.parse().map_err(|e| format!("{text:?}: {e}"))?;
    if !value.is_finite() || value < 0.0 || value * scale >= u64::MAX as f64 {
        return Err(format!("{text:?} is not a finite nonnegative byte count that fits u64"));
    }
    Ok((value * scale) as u64)
}

/// A byte range inside `buffer` (bounds-checked; pointer arithmetic only).
pub fn view(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    anyhow::ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "view {offset}+{bytes} past a {}-byte buffer", buffer.bytes);
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

#[cfg(test)]
mod user_start_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        prefix: PrefixArgs,
    }

    #[test]
    fn a_header_starts_or_ends_with_its_control_token() -> Result<()> {
        let load = |normalized: bool| -> Result<tempfile::TempDir> {
            let snapshot = tempfile::tempdir()?;
            let mut file = serde_json::json!({"version": "1.0",
                "added_tokens": [{"id": 4, "content": "<c>", "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": normalized, "special": true}],
                "model": {"type": "WordLevel", "vocab": {"unknown": 0, "user": 1, "User": 2, "x": 3}, "unk_token": "unknown"}});
            if normalized {
                file["normalizer"] = serde_json::json!({"type": "Replace", "pattern": {"String": "<c>user"}, "content": "x<c>user"});
            }
            std::fs::write(snapshot.path().join("tokenizer.json"), file.to_string())?;
            Ok(snapshot)
        };
        let snapshot = load(false)?;
        let ids = |header| header_ids(snapshot.path(), header);
        assert_eq!(ids(("<c>", "user"))?, [4, 1]);
        assert_eq!(ids(("User", "<c>"))?, [2, 4]);
        assert_eq!(ids(("<c>", ""))?, [4]);
        for wrong in [("User", "user"), ("User", ""), ("<c>", "<c>"), ("<c", "user")] { assert!(ids(wrong).is_err(), "{wrong:?}"); }
        // This tokenizer writes an x in front of the header: x, control token, role.
        let snapshot = load(true)?;
        assert_eq!(cuteafd_loader_io::cached_tokenizer(snapshot.path())?.encode_ids("<c>user")?, [3, 4, 1]);
        assert!(header_ids(snapshot.path(), ("<c>", "user")).is_err());
        Ok(())
    }

    /// With the cache on or off, and wherever a prompt goes on, it is cut at the shared start.
    #[test]
    fn every_plan_cuts_at_the_first_user_message() {
        let mut tokens = vec![1; 9000];
        for (at, message) in [(0, [7, 5]), (3000, [7, 3]), (8000, [7, 5]), (8990, [7, 4])] { tokens[at..at + 2].copy_from_slice(&message); }
        let starts = |user: &[u32]| MessageStarts { any: vec![7], user: user.to_vec(), shared_by_default: true,
            boundaries_by_default: 0, unstable_tail: Vec::new() };
        let plan = |args: &[&str], user: &[u32], resume, reach| {
            let plan = Cli::parse_from(["serve"].iter().chain(args)).prefix.plan(&starts(user), &tokens, resume, |_| 4096, reach, &[]);
            (plan.chunks, plan.points)
        };
        let two = ["--prefix-point-boundaries", "2"];
        assert_eq!(plan(&[], &[7, 3], 0, Some(0)), (vec![3000, 7096, 9000], vec![(0, 3000)]));
        assert_eq!(plan(&[], &[7, 3], 0, None), (vec![3000, 7096, 9000], vec![]));
        assert_eq!(plan(&two, &[7, 3], 0, None), (vec![3000, 7096, 9000], vec![]));
        assert_eq!(plan(&two, &[7, 3], 0, Some(0)), (vec![3000, 7096, 8000, 8990, 9000], vec![(0, 3000), (2, 8000), (3, 8990)]));
        assert_eq!(plan(&[], &[7, 3], 3000, Some(0)), (vec![7096, 9000], vec![]));
        // Not named, or turned off.
        for (args, user) in [(&[][..], &[][..]), (&["--prefix-point-boundaries", "0"], &[7, 3])] {
            for reach in [None, Some(0)] { assert_eq!(plan(args, user, 0, reach), (vec![4096, 8192, 9000], vec![])); }
        }
        // A family's own number counts where the option gives none.
        let one = starts(&[7, 3]).with_boundaries_by_default(1);
        for (option, points) in [(None, &[3000, 8990][..]), (Some("auto"), &[3000, 8990]), (Some("0"), &[]), (Some("1"), &[3000, 8990]),
            (Some("2"), &[3000, 8000, 8990])] {
            let args = option.map(|value| ["--prefix-point-boundaries", value]);
            let prefix = Cli::parse_from(["serve"].into_iter().chain(args.into_iter().flatten())).prefix;
            let plan = prefix.plan(&one, &tokens, 0, |_| 4096, Some(0), &[]);
            assert_eq!(plan.points.iter().map(|&(_, point)| point).collect::<Vec<_>>(), points, "{option:?}");
        }
    }

    #[test]
    fn unstable_tail_cuts_only_prompts_ending_in_the_empty_think_block() {
        const INST: u32 = 3;
        const THINK_OPEN: u32 = 34;
        const THINK_CLOSE: u32 = 35;
        let base = MessageStarts {
            any: vec![INST],
            user: vec![INST],
            shared_by_default: true,
            boundaries_by_default: 0,
            unstable_tail: Vec::new(),
        };
        let with_tail = MessageStarts {
            unstable_tail: vec![THINK_OPEN, THINK_CLOSE],
            ..MessageStarts {
                any: base.any.clone(),
                user: base.user.clone(),
                shared_by_default: base.shared_by_default,
                boundaries_by_default: base.boundaries_by_default,
                unstable_tail: Vec::new(),
            }
        };
        let default_prefix = Cli::parse_from(["serve"]).prefix;

        // Thinking-on single-turn and multi-turn prompts (including an earlier [THINK][/THINK]
        // in history) do not end in the tail and keep their exact original chunks and points.
        let mut on_single = vec![100u32; 5000];
        on_single[3000] = INST;
        assert_eq!(
            default_prefix.plan(&with_tail, &on_single, 0, |_| 4096, Some(0), &[]),
            default_prefix.plan(&base, &on_single, 0, |_| 4096, Some(0), &[]),
        );
        let mut on_multi = vec![100u32; 6000];
        on_multi[3000] = INST;
        on_multi[4200] = THINK_OPEN;
        on_multi[4201] = THINK_CLOSE;
        on_multi[4500] = INST;
        assert_eq!(
            default_prefix.plan(&with_tail, &on_multi, 0, |_| 4096, Some(0), &[]),
            default_prefix.plan(&base, &on_multi, 0, |_| 4096, Some(0), &[]),
        );

        // Single-turn thinking-off prompt with long system prompt cuts at shared_start and len - 2.
        let mut off_single = on_single.clone();
        off_single.extend_from_slice(&[THINK_OPEN, THINK_CLOSE]);
        let p = default_prefix.plan(&with_tail, &off_single, 0, |_| 4096, Some(0), &[]);
        assert_eq!(p.chunks, vec![3000, 5000, 5002]);
        assert_eq!(p.points, vec![(0, 3000), (1, 5000)]);

        // Single-turn thinking-off prompt with short system prompt (< 1024) cuts only at len - 2.
        let mut off_short_sys = vec![100u32; 500];
        off_short_sys[200] = INST;
        off_short_sys.extend_from_slice(&[THINK_OPEN, THINK_CLOSE]);
        let p = default_prefix.plan(&with_tail, &off_short_sys, 0, |_| 4096, Some(0), &[]);
        assert_eq!(p.chunks, vec![500, 502]);
        assert_eq!(p.points, vec![(0, 500)]);

        // Multi-turn thinking-off prompt resuming from Turn 1's len - 2 (5000) cuts at both the
        // last [INST] (after Turn 1's answer) and len - 2 (before Turn 2's [THINK][/THINK]).
        let mut off_multi = vec![100u32; 5300];
        off_multi[3000] = INST;
        off_multi[5200] = INST;
        off_multi.extend_from_slice(&[THINK_OPEN, THINK_CLOSE]);
        let p = default_prefix.plan(&with_tail, &off_multi, 5000, |_| 4096, Some(0), &[]);
        assert_eq!(p.chunks, vec![5200, 5300, 5302]);
        assert_eq!(p.points, vec![(0, 5200), (1, 5300)]);

        // Explicit --prefix-point-boundaries 0 disables both shared_start and tail cuts.
        let off = Cli::parse_from(["serve", "--prefix-point-boundaries", "0"]).prefix;
        let p = off.plan(&with_tail, &off_multi, 0, |_| 4096, Some(0), &[]);
        assert_eq!(p.chunks, vec![4096, 5302]);
        assert!(p.points.is_empty());

        // With prefix cache disabled (reach = None), only shared_start stays.
        let p = default_prefix.plan(&with_tail, &off_single, 0, |_| 4096, None, &[]);
        assert_eq!(p.chunks, vec![3000, 5002]);
        assert!(p.points.is_empty());

        // Explicit --prefix-point-boundaries 1 keeps both the requested boundary and tail_cut.
        let one = Cli::parse_from(["serve", "--prefix-point-boundaries", "1"]).prefix;
        let p = one.plan(&with_tail, &off_multi, 5000, |_| 4096, Some(0), &[]);
        assert_eq!(p.chunks, vec![5200, 5300, 5302]);
        assert_eq!(p.points, vec![(0, 5200), (1, 5300)]);
    }

    #[test]
    fn runtime_mark_rule_matches_shared_planner_and_arena_with_or_without_host() {
        for host in ["0", "auto", "32GiB"] {
            for entries in [0, 1, 20] {
                let cli = Cli::parse_from(["serve", "--host-cache-bytes", host,
                    "--prefix-cache-entries", &entries.to_string()]);
                for lanes in [1, 16, 64] {
                    // Paged MLA (no positional mark), dense/recurrent state, and SWA marks.
                    for bytes in [0, 37_500_000, 147_619_840, 256 << 20] {
                        let rule = cli.prefix.mark_rule(lanes);
                        let planned = cuteafd_core::prefix::mark_slots_with_host(lanes as u64, entries,
                            bytes as u64, rule.budget_bytes, host != "0") as usize;
                        let arena = cuteafd_engine::prefix::MarkArena::slots_for(lanes, entries as usize, bytes,
                            rule.budget_bytes as usize, host != "0");
                        assert_eq!((rule.slots(bytes), arena), (planned, planned));
                    }
                }
            }
        }
    }

    /// A KV tier keeps the marks of its card snapshots on the card, so a planned budget (#1633) holds as many as without
    /// one, here NemoChonk's 66 marks of 3726 MiB. Only a host tier without it stages two.
    #[test]
    fn a_planned_mark_budget_holds_its_marks_with_and_without_a_kv_tier() {
        const MARK: usize = 59_187_200;
        for (mib, slots) in [("2048", 36), ("3726", 66)] {
            for (tier, host, expected) in [("off", "0", slots), ("off", "32GiB", 2), ("spark", "32GiB", slots),
                ("spark-ddr5", "32GiB", slots), ("host-ddr5", "32GiB", slots)] {
                let prefix = Cli::parse_from(["serve", "--prefix-cache-mark-mib", mib, "--kv-tier", tier,
                    "--host-cache-bytes", host]).prefix;
                assert_eq!(prefix.mark_rule(32).slots(MARK), expected, "{mib} MiB, KV tier {tier}, host {host}");
            }
        }
    }

    #[test]
    fn media_quota_is_carved_before_auto_prefix_sizing() {
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "auto"]).prefix;
        let memory = budget::HostMemory { total: 100 << 30, available: 80 << 30 };
        let (carved, bytes) = prefix.media_headroom(None, memory).unwrap();
        assert_eq!(bytes, 5usize << 30);
        assert_eq!(carved.host_cache_headroom_bytes, 15 << 30);
        assert_eq!(prefix.host_cache_headroom_bytes, 8 << 30);
        assert_eq!(carved.host_cache_bytes, HostBudget::Auto);
        let fixed = Cli::parse_from(["serve", "--host-cache-bytes", "64GiB"]).prefix;
        assert!(fixed.media_headroom(Some(8 << 30), memory).is_err());
        let (carved, _) = prefix.media_headroom(Some(8 << 30), memory).unwrap();
        assert_eq!(carved.host_cache_headroom_bytes, 18 << 30);
        assert!(prefix.media_headroom(Some(u64::MAX), memory).is_err());
    }


    #[test]
    fn prefix_knobs_default_on_with_the_automatic_host_tier() {
        let mut cli = Cli::parse_from(["serve"]);
        cli.prefix.resolve_entries(16);
        assert_eq!((cli.prefix.prefix_cache_entries, cli.prefix.host_cache_bytes), (20, HostBudget::Auto));
        assert_eq!(cli.prefix.host_cache_evict_tokens, 16 * 1024);
        assert_eq!(Cli::parse_from(["serve", "--host-cache-evict-tokens", "0"]).prefix.host_cache_evict_tokens, 0);
        assert_eq!(cli.prefix.prefix_partial, Toggle::Off);
        assert_eq!(cli.prefix.points(), PointPolicy { gap: 0, boundaries: 0, per_request: 4 });
        // Unset, the shared start is the family's default; the option wins over it both ways.
        let tokens = [7, 5, 1, 7, 3, 2];
        let starts = |user: &[u32], shared_by_default| MessageStarts { any: vec![7], user: user.to_vec(), shared_by_default,
            boundaries_by_default: 0, unstable_tail: Vec::new() };
        for (option, by_default, start, last) in [(None, true, Some(3), 0), (None, false, None, 0), (Some("auto"), true, Some(3), 0),
            (Some("auto"), false, Some(3), 0), (Some("0"), true, None, 0), (Some("0"), false, None, 0),
            (Some("1"), true, Some(3), 1), (Some("1"), false, Some(3), 1)] {
            let args = option.map(|value| ["--prefix-point-boundaries", value]);
            let prefix = Cli::parse_from(["serve"].into_iter().chain(args.into_iter().flatten())).prefix;
            assert_eq!(prefix.shared_start(&tokens, &starts(&[7, 3], by_default)), start, "{option:?} {by_default}");
            assert_eq!(prefix.shared_start(&tokens, &starts(&[], by_default)), None);
            assert_eq!(prefix.points().boundaries, last);
        }
        for wrong in ["on", "-1", ""] { assert!(Cli::try_parse_from(["serve", &format!("--prefix-point-boundaries={wrong}")]).is_err()); }
        let cli = Cli::parse_from(["serve", "--prefix-partial", "on", "--prefix-point-gap", "8192",
            "--prefix-point-boundaries", "2"]);
        assert_eq!(cli.prefix.points(), PointPolicy { gap: 8192, boundaries: 2, per_request: 4 });
        assert_eq!(cli.prefix.prefix_partial, Toggle::On);
        let cli = Cli::parse_from(["serve", "--prefix-cache-entries", "0", "--host-cache-bytes", "64GiB"]);
        assert_eq!((cli.prefix.prefix_cache_entries, cli.prefix.host_cache_bytes), (0, HostBudget::Bytes(64 << 30)));
        assert_eq!(parse_bytes("512MiB"), Ok(512 << 20));
        assert_eq!(parse_bytes("1.5GB"), Ok(1_500_000_000));
        assert_eq!(parse_bytes("123"), Ok(123));
        assert!(parse_bytes("12 parsecs").is_err() && parse_bytes("-1").is_err());
        assert!(parse_bytes("NaN").is_err() && parse_bytes("inf").is_err());
    }

    #[test]
    fn only_an_automatic_count_follows_the_marks_or_the_pool() {
        let layout = |mark_bytes| FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 43_654,
            page_bytes: 65536, mark_bytes, draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let resolved = |args: &[&str]| {
            let mut prefix = Cli::parse_from(["serve"].iter().chain(args)).prefix;
            prefix.resolve_entries(32);
            prefix
        };
        let auto = resolved(&[]);
        assert_eq!((auto.table_entries(&layout(0), 0), auto.table_entries(&layout(4096), 82)), (170, 82));
        assert_eq!(auto.table_entries(&layout(4096), 2), 40, "two staging marks beside a host tier say nothing");
        let pooled = FamilyLayout { mark_store: MarkStore::Pool { pages: 2, reserved: 2 }, ..layout(4096) };
        assert_eq!(auto.table_entries(&pooled, 82), 40, "marks in pool pages have no slots");
        assert_eq!(resolved(&["--kv-tier", "host-ddr5"]).table_entries(&layout(4096), 82), 40, "a KV tier sizes its vault by it");
        assert_eq!(auto.prefix_cache_entries, 40, "marks and plans keep their number");
        assert_eq!(auto.clone().table_entries(&layout(0), 0), 170, "a family's copy of the options is still automatic");
        for set in [0, 12, 40, 300] {
            let set_to = resolved(&["--prefix-cache-entries", &set.to_string()]);
            assert_eq!((set_to.table_entries(&layout(0), 0), set_to.table_entries(&layout(4096), 602)), (set, set));
        }
    }

    #[test]
    fn resolve_host_config_defers_admission_but_still_validates_geometry() {
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "512MiB"]).prefix;
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let mut impossible = prefix.clone();
        impossible.scoring_host_bytes = u64::MAX;
        let config = impossible.resolve_host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!((config.bytes, config.max_tokens), (512 << 20, 32768));
        assert!(impossible.host_config(layout, 32768, 1).is_err());
        let admitted = prefix.host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!(config, admitted);
        assert!(impossible.resolve_host_config(layout, 0, 1).is_err());
        impossible.prefix_cache_entries = 0;
        assert!(impossible.resolve_host_config(layout, 0, 1).unwrap().is_none());
    }

    #[test]
    fn auto_parses_and_disabled_retention_does_not_resolve_or_allocate() {
        let cli = Cli::try_parse_from(["serve", "--host-cache-bytes", "auto", "--prefix-cache-entries", "0"])
            .unwrap();
        assert_eq!(cli.prefix.host_cache_bytes, HostBudget::Auto);
        let invalid = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 0, pages: 0, page_bytes: 0, mark_bytes: 0,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        assert!(cli.prefix.host_config(invalid, 0, 1).unwrap().is_none());
        let cli = Cli::parse_from(["serve", "--host-cache-bytes", "512MiB", "--host-cache-headroom-bytes", "0"]);
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let config = cli.prefix.host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!((config.bytes, config.max_tokens), (512 << 20, 32768));
    }

    #[test]
    fn undersized_host_cache_refuses_in_resolve_and_host_config_for() {
        let two_class = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let three_class = FamilyLayout { draft_page_bytes: 32768, ..two_class };
        for (raw, expected_label) in [("1", "1 B"), ("1KiB", "1 KiB"), ("1MiB", "1 MiB"), ("511MiB", "511 MiB")] {
            let cli = Cli::parse_from(["serve", "--host-cache-bytes", raw]);
            let err = cli.prefix.resolve_host_config(two_class, 32768, 1).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_label) && msg.contains("HOST_CACHE_BYTES to at least 512 MiB")
                && msg.contains("or to 0 to turn it off"), "{raw}: {msg}");
            let bytes = cli.prefix.host_cache_bytes.explicit_bytes();
            let err2 = cli.prefix.host_config_for(two_class, 32768, bytes).unwrap_err();
            assert_eq!(format!("{err2:#}"), msg);
            let err3 = cli.prefix.host_config_for_placement(two_class, 32768, bytes, true).unwrap_err();
            assert_eq!(format!("{err3:#}"), msg);
        }
        // 512 MiB works for 2-class, but is too small for 3-class (needs 768 MiB).
        let cli512 = Cli::parse_from(["serve", "--host-cache-bytes", "512MiB"]);
        assert_eq!(cli512.prefix.resolve_host_config(two_class, 32768, 1).unwrap().unwrap().bytes, 512 << 20);
        let err = cli512.prefix.resolve_host_config(three_class, 32768, 1).unwrap_err();
        assert!(format!("{err:#}").contains("HOST_CACHE_BYTES to at least 768 MiB"), "{err:#}");
        let cli768 = Cli::parse_from(["serve", "--host-cache-bytes", "768MiB"]);
        assert_eq!(cli768.prefix.resolve_host_config(three_class, 32768, 1).unwrap().unwrap().bytes, 768 << 20);
        // 0 still disables the host tier cleanly.
        let cli0 = Cli::parse_from(["serve", "--host-cache-bytes", "0"]);
        assert!(cli0.prefix.resolve_host_config(two_class, 32768, 1).unwrap().is_none());
        assert!(cli0.prefix.resolve_host_config(three_class, 32768, 1).unwrap().is_none());
    }

    #[test]
    fn auto_host_cache_disables_cleanly_on_small_host_while_explicit_still_refuses() {
        let two_class = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let three_class = FamilyLayout { draft_page_bytes: 32768, ..two_class };
        let cli_auto = Cli::parse_from(["serve"]);
        let mem_1g = budget::HostMemory { total: 1 << 30, available: 900 << 20 };
        let mem_2g = budget::HostMemory { total: 2 << 30, available: 1800 << 20 };
        let mem_3g = budget::HostMemory { total: 3 << 30, available: 2700 << 20 };

        // 1 GiB host -> 25% cap is 256 MiB < 512 MiB min -> Auto disables host tier cleanly and
        // `mark_rule_for_host` falls back to device-budgeted marks (matching HOST_CACHE_BYTES=0).
        assert!(cli_auto.prefix.resolve_host_config_with(two_class, 32768, 4, || Ok(mem_1g)).unwrap().is_none());
        let cli_off = Cli::parse_from(["serve", "--host-cache-bytes", "0"]);
        assert_eq!(
            cli_auto.prefix.mark_rule_for_host(4, two_class.host_geometry(), mem_1g.total),
            cli_off.prefix.mark_rule(4)
        );
        assert!(
            cli_auto.prefix.mark_rule_for_host(4, two_class.host_geometry(), mem_1g.total).slots(two_class.mark_bytes)
                > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize
        );
        // 2 GiB host -> 25% cap is 512 MiB == min for 2-class, but < 768 MiB min for 3-class.
        assert_eq!(
            cli_auto.prefix.resolve_host_config_with(two_class, 32768, 4, || Ok(mem_2g)).unwrap().unwrap().bytes,
            512 << 20
        );
        assert_eq!(
            cli_auto.prefix.mark_rule_for_host(4, two_class.host_geometry(), mem_2g.total).slots(two_class.mark_bytes),
            cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize
        );
        assert!(cli_auto.prefix.resolve_host_config_with(three_class, 32768, 4, || Ok(mem_2g)).unwrap().is_none());
        assert_eq!(
            cli_auto.prefix.mark_rule_for_host(4, three_class.host_geometry(), mem_2g.total),
            cli_off.prefix.mark_rule(4)
        );
        assert_eq!(
            cli_auto.prefix.resolve_host_config_with(three_class, 32768, 4, || Ok(mem_3g)).unwrap().unwrap().bytes,
            768 << 20
        );
        // Explicit undersized quota still fails closed on small hosts.
        let cli_256 = Cli::parse_from(["serve", "--host-cache-bytes", "256MiB"]);
        let err = cli_256.prefix.resolve_host_config_with(two_class, 32768, 4, || Ok(mem_1g)).unwrap_err();
        assert!(format!("{err:#}").contains("HOST_CACHE_BYTES to at least 512 MiB"), "{err:#}");
    }

    /// Review #1298 I4: `--host-cache-placement spark` MUST fail closed in local-only `PrefixArgs`
    /// helpers (`resolve_host_config`, `host_config`, `host_config_for`) — even when
    /// `host_cache_bytes=0` or `prefix_cache_entries=0` — while `host_config_for_placement(..., true)`
    /// (V4.1) accepts it cleanly.
    #[test]
    fn spark_host_cache_placement_fails_closed_for_local_only_helpers() {
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: 64,
            pages: 1024,
            page_bytes: 65536,
            mark_bytes: 4096,
            draft_bytes: 0,
            rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(),
            page_owners: Default::default(),
            draft_page_bytes: 0,
        };
        for argv in [
            vec!["serve", "--host-cache-placement", "spark", "--host-cache-bytes", "512MiB"],
            vec!["serve", "--host-cache-placement", "spark", "--host-cache-bytes", "0"],
            vec!["serve", "--host-cache-placement", "spark", "--prefix-cache-entries", "0"],
        ] {
            let cli = Cli::parse_from(argv);
            let err = cli.prefix.resolve_host_config(layout, 32768, 1).unwrap_err();
            assert!(err.to_string().contains("supports_spark_kv_vault"), "{err:#}");
            let err = cli.prefix.host_config(layout, 32768, 1).unwrap_err();
            assert!(err.to_string().contains("supports_spark_kv_vault"), "{err:#}");
            let err = cli.prefix.host_config_for(layout, 32768, 512 << 20).unwrap_err();
            assert!(err.to_string().contains("supports_spark_kv_vault"), "{err:#}");
            // Declarative opt-in family succeeds!
            assert!(cli
                .prefix
                .check_spark_placement(FamilyPrefixCapabilities::SPARK_KV_VAULT, "glm54")
                .is_ok());
            assert!(cli
                .prefix
                .check_spark_placement(FamilyPrefixCapabilities::LOCAL_ONLY, "glm5")
                .is_err());
            let ok = cli
                .prefix
                .host_config_for_capabilities(
                    layout,
                    32768,
                    512 << 20,
                    FamilyPrefixCapabilities::SPARK_KV_VAULT,
                )
                .unwrap();
            assert_eq!(ok.bytes, 512 << 20);
            let ok2 = cli
                .prefix
                .host_config_for_placement(layout, 32768, 512 << 20, true)
                .unwrap();
            assert_eq!(ok2.bytes, 512 << 20);
        }
        assert!(FamilyPrefixCapabilities::for_family("deepseek_v41").supports_spark_kv_vault);
        assert!(!FamilyPrefixCapabilities::for_family("glm5").supports_spark_kv_vault);
        assert!(!FamilyPrefixCapabilities::for_family("glm54").supports_spark_kv_vault);
        assert!(!FamilyPrefixCapabilities::for_family("glm5_flash").supports_spark_kv_vault);
        for mode in ["auto", "local"] {
            let cli = Cli::parse_from([
                "serve",
                "--host-cache-placement",
                mode,
                "--host-cache-bytes",
                "512MiB",
            ]);
            assert!(cli.prefix.resolve_host_config(layout, 32768, 1).unwrap().is_some());
            assert!(cli.prefix.host_config_for(layout, 32768, 512 << 20).is_ok());
        }
    }

    #[test]
    fn kv_tier_cli_defaults_off_and_validates_capabilities_and_host_budget() {
        let default_cli = Cli::parse_from(["serve"]);
        assert_eq!(default_cli.prefix.kv_tier, KvTierModeArg::Off);
        assert_eq!(
            default_cli.prefix.kv_tier.into_mode(),
            crate::shared::kv_paging::KvTierMode::Off
        );
        assert!(default_cli
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::LOCAL_ONLY, "glm54", "family glm54")
            .is_ok());

        let spark_cli = Cli::parse_from(["serve", "--kv-tier", "spark"]);
        assert_eq!(
            spark_cli.prefix.kv_tier.into_mode(),
            crate::shared::kv_paging::KvTierMode::Spark
        );
        let spark_err = spark_cli
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::LOCAL_ONLY, "glm54", "daemon startup")
            .unwrap_err();
        assert!(
            spark_err.to_string().contains("detail:") && spark_err.to_string().contains("glm54"),
            "explicit family parameter must supply detail hint regardless of free-form context: {spark_err:#}"
        );
        assert!(spark_cli
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::SPARK_KV_VAULT, "deepseek_v41", "family deepseek_v41")
            .is_err());
        assert!(spark_cli
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_HOST_DDR5, "glm54", "family glm54")
            .is_err());
        assert!(spark_cli
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_SPARK, "glm54", "family glm54")
            .is_ok());

        for spelling in ["spark-ddr5", "spark_ddr5"] {
            let sd_cli = Cli::parse_from(["serve", "--kv-tier", spelling]);
            assert_eq!(
                sd_cli.prefix.kv_tier.into_mode(),
                crate::shared::kv_paging::KvTierMode::SparkDdr5
            );
            assert!(sd_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::LOCAL_ONLY, "glm54", "family glm54")
                .is_err());
            assert!(sd_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_HOST_DDR5, "glm54", "family glm54")
                .is_err());
            assert!(sd_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_SPARK, "hy4", "family hy4")
                .is_ok());
            let sd_zero = Cli::parse_from([
                "serve", "--kv-tier", spelling, "--host-cache-bytes", "0",
            ]);
            let err = sd_zero
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_SPARK, "hy4", "family hy4")
                .unwrap_err();
            assert!(err.to_string().contains("HOST_CACHE_BYTES"), "{err:#}");
        }

        for spelling in ["host-ddr5", "host_ddr5", "ddr5"] {
            let ddr5_cli = Cli::parse_from(["serve", "--kv-tier", spelling]);
            assert_eq!(
                ddr5_cli.prefix.kv_tier.into_mode(),
                crate::shared::kv_paging::KvTierMode::HostDdr5
            );
            assert!(ddr5_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::LOCAL_ONLY, "glm54", "family glm54")
                .is_err());
            assert!(ddr5_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_HOST_DDR5, "glm54", "family glm54")
                .is_ok());
            assert!(ddr5_cli
                .prefix
                .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_SPARK, "glm54", "family glm54")
                .is_ok());
        }

        // HOST_CACHE_BYTES=0 must fail closed under --kv-tier host-ddr5 even on capable families!
        let ddr5_zero =
            Cli::parse_from(["serve", "--kv-tier", "host-ddr5", "--host-cache-bytes", "0"]);
        let err = ddr5_zero
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_HOST_DDR5, "glm54", "family glm54")
            .unwrap_err();
        assert!(err.to_string().contains("HOST_CACHE_BYTES"), "{err:#}");

        // Pure `--kv-tier spark` succeeds with `--host-cache-bytes 0` on Spark-capable families.
        let spark_zero =
            Cli::parse_from(["serve", "--kv-tier", "spark", "--host-cache-bytes", "0"]);
        assert!(spark_zero
            .prefix
            .check_kv_tier(FamilyPrefixCapabilities::KV_TIER_SPARK, "hy4", "family hy4")
            .is_ok());

        // Declarative 23-family capability lookup matches catalog exactly.
        assert_eq!(
            FamilyPrefixCapabilities::for_family("deepseek_v41"),
            FamilyPrefixCapabilities::SPARK_KV_VAULT
        );
        for spark_fam in ["hy4", "minimax_m3"] {
            assert_eq!(
                FamilyPrefixCapabilities::for_family(spark_fam),
                FamilyPrefixCapabilities::KV_TIER_SPARK,
                "{spark_fam}"
            );
            assert!(
                !FamilyPrefixCapabilities::for_family(spark_fam).supports_spark_kv_vault,
                "{spark_fam} must keep HOST_CACHE_PLACEMENT=spark V4.1-only"
            );
        }
        for marks_fam in ["glm54", "hy4_flash", "ling33", "nemochonk", "qwen4", "qwen4_moe"] {
            assert_eq!(
                FamilyPrefixCapabilities::for_family(marks_fam),
                FamilyPrefixCapabilities::KV_TIER_SPARK_WITH_MARKS,
                "{marks_fam}"
            );
            assert!(
                !FamilyPrefixCapabilities::for_family(marks_fam).supports_spark_kv_vault,
                "{marks_fam} must keep HOST_CACHE_PLACEMENT=spark V4.1-only"
            );
        }
        assert_eq!(
            FamilyPrefixCapabilities::for_family("lfm3"),
            FamilyPrefixCapabilities::KV_TIER_HOST_DDR5_WITH_MARKS,
            "lfm3 must declare Host DDR5 mark-bearing KV tiering without Spark vaults"
        );
        assert!(
            !FamilyPrefixCapabilities::for_family("lfm3").supports_spark_kv_vault,
            "lfm3 must keep HOST_CACHE_PLACEMENT=spark V4.1-only"
        );
        for local_fam in ["glm5", "glm5_flash", "step5", "unknown"] {
            let caps = FamilyPrefixCapabilities::for_family(local_fam);
            assert!(
                !caps.supports_spark_kv_vault
                    && !caps.supports_kv_tier_serving
                    && !caps.supports_kv_tier_spark,
                "{local_fam}: {caps:?}"
            );
        }
    }

    #[test]
    fn prefix_draft_auto_follows_per_family_kv_tier_ring_vaulting_policy() {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            prefix: PrefixArgs,
        }
        // Default `KV_TIER=off` + `HOST_CACHE_BYTES=auto` + `PREFIX_DRAFT=auto` keeps draft rings.
        let off_auto = Cli::parse_from(["serve"]);
        assert!(off_auto.prefix.keeps_draft());
        assert!(off_auto.prefix.keeps_draft_for("qwen4_moe"));
        assert!(off_auto.prefix.keeps_draft_for("lfm3"));

        // Enabled `KV_TIER`:
        // - Qwen4 (draft rings NOT vaulted) resolves `PREFIX_DRAFT=auto` to `false` (cold DFlash2)
        //   while explicit `on` stays `true` so startup validation fails closed.
        // - LFM3 (draft rings ARE part of the vaulted mark after `#1583`) keeps `PREFIX_DRAFT=auto`
        //   enabled (`true`) while `HOST_CACHE_BYTES != 0`, and resolves `false` on `HOST_CACHE_BYTES=0`
        //   or explicit `PREFIX_DRAFT=off`.
        for mode in ["spark", "spark-ddr5", "host-ddr5"] {
            let auto_cli = Cli::parse_from(["serve", "--kv-tier", mode, "--prefix-draft", "auto"]);
            assert!(
                !auto_cli.prefix.keeps_draft(),
                "KV_TIER={mode} with PREFIX_DRAFT=auto must resolve keeps_draft() == false"
            );
            assert!(
                !auto_cli.prefix.keeps_draft_for("qwen4_moe"),
                "Qwen4 KV_TIER={mode} with PREFIX_DRAFT=auto must resolve false (cold DFlash2)"
            );
            assert!(
                auto_cli.prefix.keeps_draft_for("lfm3"),
                "LFM3 KV_TIER={mode} with PREFIX_DRAFT=auto must stay true (rings vaulted in mark)"
            );
            let host_zero = Cli::parse_from([
                "serve",
                "--kv-tier",
                mode,
                "--host-cache-bytes",
                "0",
                "--prefix-draft",
                "auto",
            ]);
            assert!(!host_zero.prefix.keeps_draft_for("lfm3"));

            let on_cli = Cli::parse_from(["serve", "--kv-tier", mode, "--prefix-draft", "on"]);
            assert!(
                on_cli.prefix.keeps_draft_for("qwen4_moe"),
                "KV_TIER={mode} with explicit PREFIX_DRAFT=on must keep keeps_draft_for(qwen4_moe) == true"
            );
            assert!(on_cli.prefix.keeps_draft_for("lfm3"));
            let off_cli = Cli::parse_from(["serve", "--kv-tier", mode, "--prefix-draft", "off"]);
            assert!(!off_cli.prefix.keeps_draft_for("qwen4_moe"));
            assert!(!off_cli.prefix.keeps_draft_for("lfm3"));
        }
    }
}
