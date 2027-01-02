//! Planner layout core: the options every family adapter reads and the
//! family-neutral pieces they share (step shape, runtime item, media towers,
//! Spark rank devices and their selected I/O). Each family lays itself out in
//! its own adapter under `layout/` (`FamilyModel::placement`), solving the
//! same placement request its runtime admits.
use super::{Component, ExpertPlacement, Owner, PlanReport, Status};
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};

pub mod spark_slots;

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;
// 2026-10-07 SM120/SM121 resident ledger at the fixed 4096-image-token capacity:
// native scratch_glm's aligned arenas, including its dedicated 4 MiB BLAS workspace.
pub const GLM_FLASH_ENCODER_SCRATCH_BYTES: u64 = 791_907_584;

/// `#1518` Spark export-ring reservation (`8 MiB`) + RDMA registration overhead (`4 KiB`)
/// deducted per Spark rank before `#1521` Spark KV-tier arena planning so `#1518` and `#1521`
/// never collide on Spark RAM.
pub const SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES: u64 = (8 << 20) + (4 << 10);

/// Plans exact, zero-slack `#1521` Spark `remote-arena/kv` + `remote-arena/registration`
/// reservations (`other_bytes == 0`) from post-admission Spark leftovers on `solved`.
///
/// Called identically by both `cuteafd plan --layout` and live family startup (`serve.rs` /
/// `startup.rs`) so planned Spark vault owners match live `RACT` reservations byte-for-byte.
pub fn plan_spark_kv_tier_for_solved(
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    ranks: usize,
    native_unit_rows: u16,
    components: &[(u32, cuteafd_core::remote_arena::KvBankPage)],
    target_vault_tokens: Option<u64>,
) -> anyhow::Result<cuteafd_core::remote_arena::SparkKvTierPlan> {
    use cuteafd_loader_placement::placement::planner::{Device, Domain, Location};
    anyhow::ensure!(
        ranks > 0,
        "KV_TIER=spark / spark-ddr5 requires at least one Spark rank (got 0)"
    );
    anyhow::ensure!(
        ranks <= cuteafd_core::MAX_SPARK_WORLD,
        "KV_TIER=spark / spark-ddr5 Spark rank count {ranks} exceeds MAX_SPARK_WORLD ({})",
        cuteafd_core::MAX_SPARK_WORLD
    );
    let mut leftovers = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let spark_rank = u8::try_from(rank)
            .map_err(|_| anyhow::anyhow!("Spark rank {rank} exceeds u8"))?;
        let location = Location {
            device: Device::Spark(spark_rank),
            domain: Domain::Managed,
        };
        let budget = solved
            .budgets
            .iter()
            .find(|b| b.locations.contains(&location))
            .ok_or_else(|| anyhow::anyhow!("missing Spark budget for spark{rank}"))?;
        let available = budget
            .available()
            .map_err(|e| anyhow::anyhow!("Spark rank {rank} budget unavailable: {e}"))?;
        let items = solved
            .items(location)
            .map_err(|e| anyhow::anyhow!("Spark rank {rank} admitted items error: {e}"))?;
        let used: u64 = items
            .iter()
            .try_fold(0u64, |acc, item| acc.checked_add(item.bytes))
            .ok_or_else(|| anyhow::anyhow!("Spark rank {rank} admitted byte sum overflow"))?;
        // Offline forecast budgets (`Baseline::Forecast`) with default `SPARK_RESERVE` (unset ->
        // `headroom == 0`) do not pre-deduct `SPARK_WORKER_PROCESS_RESIDENT_BYTES`; `family_layout`
        // appends that calibrated worker baseline via `charge_spark_runtime` whenever the Spark
        // rank carries resident experts. Deduct it here so offline Spark KV vaults match live
        // sampled workers and never overflow `device.capacity_bytes`.
        let forecast_worker_resident = if matches!(
            budget.baseline,
            cuteafd_loader_placement::placement::planner::Baseline::Forecast { .. }
        ) && cuteafd_core::memory_policy::MemoryPolicy::current()
            .spark_reserve
            .is_none()
            && items
                .iter()
                .any(|item| item.category == Category::Experts && item.bytes > 0)
            && !items.iter().any(|item| {
                item.group == cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_GROUP
            }) {
            cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES
        } else {
            0
        };
        let leftover = available
            .saturating_sub(used)
            .saturating_sub(forecast_worker_resident)
            .saturating_sub(SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
        leftovers.push(leftover);
    }
    let effective_target_tokens = target_vault_tokens
        .filter(|&t| t > 0)
        .or_else(|| {
            cuteafd_core::memory_policy::MemoryPolicy::current()
                .kv_target
                .filter(|&t| t > 0)
        });
    let target_units =
        effective_target_tokens.map(|t| t.div_ceil(u64::from(native_unit_rows.max(1))));
    cuteafd_core::remote_arena::plan_spark_kv_tier_vaults(
        &leftovers,
        target_units,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
        native_unit_rows,
        components,
    )
    .map_err(|e| anyhow::anyhow!("Spark KV-tier vault admission declined fail-closed: {e}"))
}

/// Attaches explicit `remote-arena/kv` (`Category::Prefix`) and `remote-arena/registration`
/// (`Category::Transport`) items from `plan` onto every Spark [`DeviceLayout`] (`other_bytes == 0`).
pub fn attach_spark_kv_tier_items(
    devices: &mut [DeviceLayout],
    plan: &cuteafd_core::remote_arena::SparkKvTierPlan,
) {
    for dev in devices.iter_mut().filter(|d| d.kind == DeviceKind::Spark) {
        if plan.per_rank_arena_bytes > 0 {
            dev.items.push(Item::new(
                Category::Prefix,
                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_KV,
                "Spark #1519 KV tier arena (2 MiB THP)",
                plan.per_rank_arena_bytes,
                Basis::Exact,
            ));
        }
        if plan.per_rank_registration_bytes > 0 {
            dev.items.push(Item::new(
                Category::Transport,
                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
                "Spark #1519 KV tier RDMA registration overhead",
                plan.per_rank_registration_bytes,
                Basis::Exact,
            ));
        }
    }
}

/// Sizes the exact `#1521`/`#1623` coordinator pinned host-DDR5 vault (KV pages + vaulted
/// positional marks) from exact solved `spark_vault_units` using the single authoritative
/// [`cuteafd_core::prefix::plan_kv_tier_host_vault`] function shared with runtime startup.
pub fn plan_kv_tier_host_vault_for_plan(
    mode: cuteafd_core::prefix::KvTierPlanMode,
    host_quota_bytes: u64,
    explicit_host_budget: bool,
    spark_vault_units: u64,
    geometry: cuteafd_core::prefix::HostCacheGeometry,
    prefix_entries: u64,
    min_tokens: Option<u64>,
) -> anyhow::Result<cuteafd_core::prefix::KvTierHostVaultPlan> {
    let unit_rows = u16::try_from(geometry.unit_rows)
        .map_err(|_| anyhow::anyhow!("KV-tier unit_rows {} overflows u16", geometry.unit_rows))?;
    cuteafd_core::prefix::plan_kv_tier_host_vault(cuteafd_core::prefix::KvTierHostVaultRequest {
        mode,
        host_quota_bytes,
        explicit_host_budget,
        spark_vault_units,
        native_unit_rows: unit_rows,
        min_tokens: min_tokens.unwrap_or(cuteafd_core::prefix::DEFAULT_KV_TIER_MIN_TOKENS),
        page_bytes: geometry.page_bytes,
        mark_bytes: geometry.mark_bytes,
        cache_max_entries: prefix_entries,
    })
    .map_err(|e| anyhow::anyhow!("KV_TIER={} host vault sizing failed: {e}", mode.label()))
}

/// Pre-solve coordinator host-DDR5 vault sizing using the monotonic Spark unit upper bound
/// ([`cuteafd_core::prefix::upper_spark_vault_units`]) for Pass 1 placement before
/// [`plan_spark_kv_tier_for_solved`] yields the exact post-admission Spark unit count.
/// For `HostDdr5` (`spark_vault_units == 0`) this is already final on Pass 1.
pub fn plan_kv_tier_host_vault_presolve(
    mode: cuteafd_core::prefix::KvTierPlanMode,
    host_quota_bytes: u64,
    explicit_host_budget: bool,
    spark_capacities: &[u64],
    target_pool_tokens: Option<u64>,
    geometry: cuteafd_core::prefix::HostCacheGeometry,
    prefix_entries: u64,
    min_tokens: Option<u64>,
) -> anyhow::Result<cuteafd_core::prefix::KvTierHostVaultPlan> {
    let unit_rows = u16::try_from(geometry.unit_rows)
        .map_err(|_| anyhow::anyhow!("KV-tier unit_rows {} overflows u16", geometry.unit_rows))?;
    let spark_units = if mode.uses_spark() {
        cuteafd_core::prefix::upper_spark_vault_units(
            spark_capacities,
            geometry.page_bytes,
            unit_rows,
            target_pool_tokens,
        )
    } else {
        0
    };
    plan_kv_tier_host_vault_for_plan(
        mode,
        host_quota_bytes,
        explicit_host_budget,
        spark_units,
        geometry,
        prefix_entries,
        min_tokens,
    )
}

/// Concise human-readable summary of the planned `#1521`/`#1623` coordinator host-DDR5 vault
/// bytes for `cuteafd plan` notes.
pub fn format_kv_tier_host_vault_summary(
    plan: &cuteafd_core::prefix::KvTierHostVaultPlan,
) -> String {
    let gib = GIB as f64;
    if plan.kv_slots() > 0 && plan.mark_slots() > 0 {
        format!(
            "host DDR5 {:.2} GiB pinned ({} KV units {:.2} GiB + {} marks {:.2} GiB, quota {:.2} GiB, mode={}, other_bytes=0)",
            plan.total_pinned_bytes as f64 / gib,
            plan.kv_slots(),
            plan.kv_chunks.total_pinned_bytes as f64 / gib,
            plan.mark_slots(),
            plan.mark_chunks.total_pinned_bytes as f64 / gib,
            plan.host_quota_bytes as f64 / gib,
            plan.sizing_mode.label(),
        )
    } else if plan.mark_slots() > 0 {
        format!(
            "vaulted positional marks {:.2} GiB pinned ({} slots x {} B within HOST_CACHE_BYTES={:.2} GiB, mode={}, other_bytes=0)",
            plan.total_pinned_bytes as f64 / gib,
            plan.mark_slots(),
            plan.mark_chunks.slot_bytes,
            plan.host_quota_bytes as f64 / gib,
            plan.sizing_mode.label(),
        )
    } else if plan.kv_slots() > 0 {
        format!(
            "host DDR5 KV {:.2} GiB pinned ({} units within HOST_CACHE_BYTES={:.2} GiB, mode={}, other_bytes=0)",
            plan.total_pinned_bytes as f64 / gib,
            plan.kv_slots(),
            plan.host_quota_bytes as f64 / gib,
            plan.sizing_mode.label(),
        )
    } else {
        format!(
            "host DDR5 0.00 GiB pinned (mode={}, other_bytes=0)",
            plan.sizing_mode.label()
        )
    }
}

/// The hardware and serving shape to lay out.
#[derive(Debug, Clone)]
pub struct LayoutOptions {
    pub lfm3_kv: cuteafd_loader_placement::family_options::Lfm3KvFormats,
    /// Charge shared route telemetry on the canonical coordinator rank.
    pub expert_usage: bool,
    /// Qualified MiniMax split-wire selection; explicit None remains a typed refusal.
    pub minimax_split_wire: Option<cuteafd_loader_placement::family_options::MinimaxWirePrecision>,
    /// None sizes full-context KV for concurrency + 4, capped at min(32 GiB, 25% host RAM).
    /// Explicit bytes bypass both; Some(0) disables the host tier.
    pub host_cache_bytes: Option<u64>,
    /// Retained-prefix host tier placement (`--host-cache-placement`, `HOST_CACHE_PLACEMENT`).
    pub host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
    /// Opt-in `#1521` Landing 1 exclusive whole-page KV tiering (`--kv-tier`, `KV_TIER`; default
    /// `Off` preserves 100% unchanged v10 placement plans and memory owners).
    pub kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    /// V4.1 Engram table placement (`--engram-placement`, `ENGRAM_PLACEMENT`).
    pub engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
    /// V4.1 Engram background page-cache warm (`--engram-warm`, `ENGRAM_WARM`).
    pub engram_warm: bool,
    /// Mapped-table preload policy forwarded from `PlanOptions::mapped_scale_preload`.
    pub mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
    /// Optional host budget override forwarded from `PlanOptions::mapped_scale_host_budget_bytes`.
    pub mapped_scale_host_budget_bytes: Option<u64>,
    /// Shared requested reply policy. Omission preserves Muse NVFP4/combined BF16.
    pub spark_reply_formats: cuteafd_core::spark_reply::SparkReplyFormats,
    /// Shared requested reply transform (`SPARK_REPLY_TRANSFORM`), resolved per phase by Ergo.
    pub spark_reply_transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    /// None selects min(8 GiB, 5% host total) when a supported media tower is loaded.
    pub media_cache_bytes: Option<u64>,
    /// Deterministic host/cgroup sample for offline inventory tests.
    pub host_memory: Option<(u64, u64)>,
    /// A tensor-only inventory pass (no `--layout`): no host admission.
    pub inventory: bool,
    /// Usable bytes of each coordinator GPU (1 or 2).
    pub rtx_bytes: Vec<u64>,
    /// Earlier-start pre-weight coordinator card samples (`--card-memory-sample`).
    pub card_memory_samples: Option<super::card_memory::CardMemorySamples>,
    /// Number of Spark vision tower replicas (default one).
    pub vision_replicas: usize,
    /// One mapped pinned token embedding instead of a device allocation.
    pub host_embedding: bool,
    /// Reserve the Kimi device sampler at first use.
    pub kimi_device_sampling: bool,
    /// Explicit device placement disables the memory-constrained auto profile.
    pub force_gpu_embedding: bool,
    /// Explicit uniform Spark ceiling; zero selects per-host measured capacity.
    pub spark_bytes: u64,
    /// Idle MemAvailable (plus credited expert carveout when enabled) for each physical rank,
    /// in configured host order.
    pub spark_rank_bytes: Vec<u64>,
    /// Separate idle `(MemAvailable, carveout)` capacity parts per physical rank so Spark
    /// leftover calculations cap carveout credit to routed-expert residency and never double-credit
    /// explicit caps.
    pub spark_rank_parts: Vec<(u64, u64)>,
    /// Runtime allocation ceiling, distinct from unified physical memory.
    pub spark_allocation_budget_bytes: Option<u64>,
    /// Two coordinator GPUs split attention heads (generic families) rather
    /// than V4.1's layer ranges.
    pub head_split: bool,
    /// Prefill rows per step (workspace shape; GLM 5.3 Flash: per lane).
    pub prefill_rows: u64,
    /// Backend selected for BF16 target logits; native checkpoint heads override it.
    pub bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    /// Prefill lanes (GLM 5.3 Flash); 0 selects the family default.
    pub prefill_lanes: u64,
    /// Family-resolved rows per wave, independent of the admitted span.
    pub prefill_unit_rows: Option<u64>,
    /// Requested rows per continuous prefill call (units-span families).
    pub prefill_span_rows: Option<u64>,
    /// Continuous row-unit waves on one transport.
    pub prefill_waves: u64,
    /// The reserve the depth cuts (TJ's reserve rule: the planner's fit cap
    /// below the standard one); None is the standard.
    pub prefill_reserve_rows: Option<u64>,
    /// Family-resolved decode views; unrelated to prefill wave depth.
    pub decode_lanes: u8,
    /// Resolved per-lane verify-row budget (`DECODE_ROWS` / `--decode-rows`, default 64).
    pub decode_rows: u32,
    /// Loaded projection/head formats; defaults match the launcher.
    pub glmf_representation: cuteafd_loader_placement::family_options::GlmfRepresentation,
    /// Recurrent state precision, including active slots, prefix marks and program scratch.
    pub kda_state: cuteafd_loader_placement::family_options::KdaStateStorage,
    /// Int8 prefill of EXL3 checkpoints (`EXL3_PREFILL`): where it runs, the plan charges the A8 programs.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// Int8 decode of FITQ 2.0 checkpoints (`EXL3_DECODE`), likewise.
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    /// Expanded KDA head-split prefill; the launcher enables it.
    pub glmf_prefill_expanded: bool,
    /// GLM Flash index storage; a head split keeps the token keys, as serving does.
    pub glmf_index: cuteafd_loader_placement::serving_capacity::GlmfIndexCache,
    /// GLM 5.3 Flash's prefix marks in pool units (`--prefix-marks pool`): no mark arena, and
    /// `GLMF_POOL_MARK_RESERVED_UNITS` units allocated beside the pool and never handed out.
    pub glmf_pool_marks: bool,
    /// GLM 5.3 Flash's KDA replay records in the prefill lanes' scratch (`--replay-records shared`):
    /// out of the state, and the scratch holds at least them. Supported with one GPU and Spark
    /// experts, for either an automatic or an explicit pool.
    pub glmf_shared_replay: bool,
    /// Resolve GLM 5.3 Flash's replay records from the admitted expert world (`--replay-records auto`):
    /// `shared` on one GPU with an automatic pool and admitted Spark experts, else `own`.
    pub glmf_auto_replay: bool,

    /// Spark wave capacity in rows (`expertd --capacity`).
    pub spark_capacity_rows: u64,
    /// Explicit pool tokens; `None` or `Some(0)` sizes the pool from what is left.
    pub pool_tokens: Option<u64>,
    /// Upper bound for an automatically sized pool.
    pub target_pool_tokens: Option<u64>,
    /// Explicit checkpoint-resident drafter weights; no inferred runtime storage.
    pub drafter_bytes: u64,
    pub dense_qwen_drafter_snapshot: Option<std::path::PathBuf>,
    /// The LFM3 DFlash2 drafter (`SPECULATOR=dflash2`); `None` plans the target alone.
    pub lfm3_drafter_snapshot: Option<std::path::PathBuf>,
    /// `DRAFT_FP8` for it: FP8 at load unless it says no.
    pub lfm3_draft_fp8: Option<bool>,
    pub dense_qwen_mtp: bool,
    pub minimax_dspark: bool,
    pub inkling_dspark: bool,
    pub inkling_mini_dflash: Option<std::path::PathBuf>,
    pub hy4_dfly2: bool,
    /// Explicitly disable GLM Flash external speculation and its arenas.
    pub glmf_drafter_disabled: bool,
    /// GLM Flash external draft checkpoint; absent resolves the launcher default from HF_HOME.
    pub glmf_drafter_snapshot: Option<std::path::PathBuf>,
    /// Dense NVFP4 package manifest; otherwise discovered beside PROGRAMS.json.
    pub glmf_dense_manifest: Option<std::path::PathBuf>,
    /// GLM 5.3's external drafter; absent resolves its launcher default.
    pub glm5_drafter_snapshot: Option<std::path::PathBuf>,
    pub glm5_drafter_disabled: bool,
    pub glm5_draft_bf16: bool,
    pub glm5_attention_plan_rows: Option<usize>,
    /// Kimi MLA DFlash is opt-in and charged from its native checkpoint headers.
    pub kimi_drafter_snapshot: Option<std::path::PathBuf>,
    /// Muse Spark's DFlash2 drafter (opt-in), charged from its own config on the head GPU.
    pub muse_drafter_snapshot: Option<std::path::PathBuf>,
    pub glimmer_drafter_snapshot: Option<std::path::PathBuf>,
    /// Qwen4 MoE's external DFlash2 drafter (opt-in, one RTX, instead of native MTP), charged
    /// from its own config on the coordinator.
    pub qwen4_moe_drafter_snapshot: Option<std::path::PathBuf>,
    /// Muse Spark's lossless partial-reply cutoff (`--expert-partial-bf16-max-rows`).
    pub muse_partial_bf16_max_rows: usize,
    pub kimi_draft_fp8: bool,
    pub mla_kv: cuteafd_core::MlaKvLayout,
    /// ERNIE MLA-DSA record; independent of other MLA families (default i8).
    pub ernie_mla_kv: cuteafd_core::MlaKvLayout,
    /// Concurrent sequences; automatic active state slots equal concurrency.
    pub concurrency: u64,
    /// Exact diagnostic engine slots when they differ from active concurrency.
    pub state_slots: Option<u64>,
    /// Diagnostic active-lane override for GLM Flash's budget-limited prefix mark arena.
    pub glmf_mark_lanes: Option<u64>,
    /// Prefix mark arena slots; absent selects the family policy.
    pub prefix_slots: Option<u64>,
    /// Minimum retained-prefix token length (`--prefix-cache-min-tokens`,
    /// `PREFIX_CACHE_MIN_TOKENS`); `None` falls back to `DEFAULT_KV_TIER_MIN_TOKENS`.
    pub prefix_min_tokens: Option<u64>,
    /// MiMo's and GLM 5.3 Flash's retained snapshots per bank and device mark budget, matching
    /// serving.
    pub mimo_prefix_entries: u64,
    pub mimo_prefix_mark_bytes: u64,
    /// What the planner sized its marks with; see [`super::prefix_marks`].
    pub planned_marks: super::prefix_marks::PlannedMarks,
    pub prefix_draft: cuteafd_core::prefix::PrefixDraft,
    /// MiMo target rings (zero derives concurrency).
    pub mimo_rings: u64,
    /// Sliding/native-MTP ring storage, independent of the full-attention pool.
    pub mimo_swa_kv: cuteafd_core::MimoServingKvLayout,
    pub mimo_full_kv: cuteafd_core::MimoServingKvLayout,
    /// MiMo Spark activation format, matching serving's --expert-input.
    pub mimo_expert_input: cuteafd_loader_placement::family_options::MimoExpertInput,
    /// Drafter batch override; absent uses the family serving default.
    pub draft_sequences: Option<u64>,
    /// Drafter block-size override (1 anchor + `block - 1` masks run through all drafter layers);
    /// absent uses the family/checkpoint default.
    pub draft_block: Option<usize>,
    /// DeepSeek V4/V4.1 dSpark expert halves on both coordinator GPUs.
    pub tp2_dspark_experts: bool,
    /// External DFlash attention/FFN split over the two target ranks.
    pub tp2_dflash: bool,
    pub glmf_draft_representation: crate::draft_representation::GlmDraftRepresentation,
    pub glmf_draft_fp8_mode: u8,
    /// Shared GQA drafter rings (`glm5`, `glm5_flash`, `inkling2`, `inkling2_mini`, Kimi block
    /// dSpark, and `muse_spark` when `windowed_draft_kv` is `None`), independent of target KV and
    /// weight precision. Family-specific fields below (`mimo_draft_kv`, `dense_qwen_draft_kv`,
    /// `minimax_draft_kv`, `ml4_draft_kv`, `kimi_mla_draft_kv`) and explicit `windowed_draft_kv`
    /// override this generic field for their respective families.
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// ERNIE's single-head dSpark ring, independently resolved by the family.
    pub ernie_draft_kv: cuteafd_core::DsparkRingKvLayout,
    /// Explicit windowed drafter override (`mimo_v2`, `muse_spark`); takes precedence over
    /// `mimo_draft_kv` (for MiMo) and `draft_kv_cache` (for Muse).
    pub windowed_draft_kv: Option<cuteafd_core::WindowedPlaneKvLayout>,
    /// MiMo DFlash2 drafter KV format (shipping default `i8`); overrides `draft_kv_cache` for
    /// `mimo_v2` unless `windowed_draft_kv` is set.
    pub mimo_draft_kv: cuteafd_core::WindowedPlaneKvLayout,
    /// Dense Qwen (3.5/3.8) drafter KV override; `None` resolves via
    /// [`Self::dense_qwen_draft_kv_format`] (`bf16` when `dense_qwen_mtp` is true, `i8` for
    /// external dSpark). Overrides `draft_kv_cache` for `qwen3_5`.
    pub dense_qwen_draft_kv: Option<cuteafd_core::GqaPlaneKvLayout>,
    /// MiniMax M3 bundled dSpark drafter KV format (shipping default BF16).
    pub minimax_draft_kv: cuteafd_core::GqaPlaneKvLayout,
    /// Mistral Large 4 bundled mtp_dspark drafter KV format (shipping default FP8).
    pub ml4_draft_kv: cuteafd_core::MlaKvLayout,
    /// The rings of Ling-3.3's dSpark drafter (`fp8`, `bf16`, `i8`), whatever the target's records are.
    pub ling33_draft_kv: cuteafd_core::MlaKvLayout,
    /// Snapshot of Ling-3.3's dSpark drafter. None: the launch has no drafter.
    pub ling33_drafter_snapshot: Option<std::path::PathBuf>,
    /// The checkpoint a V4.1 FITQ 2.0 target takes its dSpark from. The target's checkpoint then owns no drafter, but
    /// `native_mtp_layers` keeps the stage count: the drafter runs as the bundled one does.
    pub v41_drafter_snapshot: Option<std::path::PathBuf>,
    /// Kimi MLA DFlash2 drafter ring records (`DRAFT_KV_CACHE`; its block dSpark takes
    /// `draft_kv_cache` planes), independent of the target's `mla_kv`.
    pub kimi_mla_draft_kv: cuteafd_core::MlaKvLayout,
    /// Hy4-flash DSA and SWA-512 ring records (`MLA_KV_CACHE` and `SWA_KV_CACHE`, default `i8`/`i8`).
    pub hy4_flash_kv: cuteafd_loader_placement::family_options::Hy4FlashKvFormats,
    pub draft_context_window: usize,
    /// Explicit MiMo DFlash context arena; does not widen its draft batch.
    pub draft_context_slots: Option<u64>,
    /// Coordinator decode/verify CUDA graphs (`--decode-graphs`, `DECODE_GRAPHS`;
    /// engine default on for every family). Off charges no graph reserve.
    pub decode_graphs: bool,
    /// Requested zero-waste decode-graph bucket mode (`--decode-graph-buckets`,
    /// `DECODE_GRAPH_BUCKETS`; default `auto`). V4.1 and GLM 5.3 / Mistral Large 4
    /// charge the graph working set of the mode their engines resolve this to.
    pub decode_graph_buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    /// Physical SM count for scratch when simulating a smaller memory budget.
    pub physical_sms: Option<u32>,
    /// MiMo bundled drafter representation; launch cards select single-copy FP8.
    pub mimo_draft_bf16: bool,
    /// Only DFlash2 owns the bundled external drafter; off/native MTP do not.
    pub mimo_drafter_disabled: bool,
    /// Native local expert package manifest, required to qualify its scratch.
    pub mimo_expert_manifest: Option<std::path::PathBuf>,
    /// Compiled context extent (RoPE and index workspaces).
    pub context_tokens: u64,
    /// KV tokens a request reserves past its prompt at admission and per top-up
    /// (`--kv-decode-reserve-chunk`, `KV_DECODE_RESERVE_CHUNK`; default `16_384`).
    pub kv_decode_reserve_chunk: u64,
    /// Resident native drafter stages (zero disables optional native MTP).
    pub native_mtp_layers: usize,
    /// Qwen full-attention record format; index keys remain BF16.
    pub minimax_kv: cuteafd_ffi::minimax_m3::KvLayout,
    pub dense_qwen_kv: cuteafd_core::GqaRowServingLayout,
    pub qwen_kv: cuteafd_core::GqaRowServingLayout,
    pub step5_kv: cuteafd_loader_placement::family_options::Step5KvFormats,
    pub nemochonk_kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats,
    pub muse_kv: cuteafd_loader_placement::family_options::MuseKvFormats,
    pub glimmer_kv: cuteafd_loader_placement::family_options::MuseKvFormats,
    pub ergo_kv: cuteafd_loader_placement::family_options::ErgoKvFormats,
    /// Ergo's dSpark drafter (`SPECULATOR=dspark`), charged on the head rank.
    pub ergo_drafter_snapshot: Option<std::path::PathBuf>,
    pub ergo_draft_kv: cuteafd_core::GqaPlaneKvLayout,
    /// `SPECULATOR_FP8=on`: FP8 drafter body projections.
    pub ergo_draft_fp8: bool,
    pub inkling_swa_kv: cuteafd_core::GqaRowServingLayout,
    pub inkling_kv: cuteafd_core::GqaRowServingLayout,
    /// Plan the same Qwen prefill arithmetic that serving uses.
    pub qwen_exact_packing: bool,
    /// Selected Qwen projection/head residency, matching serve-qwen4.
    pub qwen_representation: cuteafd_loader_placement::family_options::Qwen4Representation,
    /// Qwen immutable attention scratch override.
    pub qwen_attention_plan_rows: Option<usize>,
    /// Families on the shared solver (V4): the `--rtx-expert-layers`
    /// spelling (`auto|all|N`), resolved against the checkpoint's routed-expert
    /// layer count by each family. A fixed onboard makes the KV pool the
    /// output. `None` takes the family default.
    pub onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>,
    /// V4: force FP32 FFN exchange payloads for prefill as well as TP2 decode.
    pub exchange_f32: bool,
    /// GLM Flash KDA partials and their peer payloads use FP32.
    pub glmf_kda_fp32_partials: bool,
    /// Matching image's PROGRAMS.json for exact V4 workspace geometry.
    pub workspace_manifest: Option<std::path::PathBuf>,
    /// Per-GPU budget for resident weights (`--coordinator-weight-budget-gib`).
    pub weight_budget_bytes: u64,
    /// Opt-in `#1520` expert residency boundary (`EXPERT_SWAP_BOUNDARY=off|static`, default `off`).
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Whether the card computes its experts of partially cached layers in prefill (`EXPERT_PREFILL_ON_CARD`).
    pub expert_prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard,
    /// The server's folder with its saved expert use, which ranks the experts of partial layers.
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
}

impl LayoutOptions {
    pub fn windowed_draft_format(&self) -> cuteafd_core::WindowedPlaneKvLayout {
        self.windowed_draft_kv.unwrap_or_else(|| self.draft_kv_cache.into())
    }

    pub fn mimo_draft_format(&self) -> cuteafd_core::WindowedPlaneKvLayout {
        self.windowed_draft_kv.unwrap_or(self.mimo_draft_kv)
    }

    pub fn dense_qwen_draft_kv_format(&self) -> cuteafd_core::GqaPlaneKvLayout {
        self.dense_qwen_draft_kv.unwrap_or(if self.dense_qwen_mtp {
            cuteafd_core::GqaPlaneKvLayout::Bf16
        } else {
            cuteafd_core::GqaPlaneKvLayout::I8
        })
    }

    /// Offline coordinator class for this rank, unless the caller supplied a
    /// physical SM count (e.g. when capping the memory of a larger card).
    pub fn coordinator_sms(&self, rank: usize) -> u32 {
        self.physical_sms
            .or_else(|| self.card_memory_samples.as_ref().and_then(|s| s.gpus.get(rank)?.sms))
            .unwrap_or_else(|| {
                cuteafd_loader_placement::placement::ArchContext::coordinator(self.rtx_bytes[rank], None).sms
            })
    }

    pub fn measured_cards(&self, family: &str)
        -> Result<Option<Vec<super::card_memory::ResolvedCardSample>>, super::card_memory::CardMemorySampleError> {
        self.card_memory_samples.as_ref()
            .map(|samples| super::card_memory::resolve_for_family(samples, family, &self.rtx_bytes))
            .transpose()
    }

    pub fn spark_capacity(&self, rank: usize) -> u64 {
        if let Some(bytes) = self.spark_allocation_budget_bytes { bytes }
        else if self.spark_bytes > 0 { self.spark_bytes }
        else { self.spark_rank_bytes.get(rank).copied().unwrap_or(0) }
    }

    pub fn spark_capacities(&self, ranks: usize) -> Vec<u64> {
        (0..ranks).map(|rank| self.spark_capacity(rank)).collect()
    }

    /// Separate `(MemAvailable, carveout)` capacity for `rank`: explicit `SPARK_MEMORY_CAP` /
    /// `spark_allocation_budget_bytes` / `spark_bytes` always yields `carveout = 0` (zero double
    /// credit). Falls back to `(total, 0)` when a caller overrides `spark_rank_bytes` without
    /// matching `spark_rank_parts`.
    pub fn spark_capacity_part(&self, rank: usize) -> (u64, u64) {
        if let Some(bytes) = self.spark_allocation_budget_bytes {
            return (bytes, 0);
        }
        if self.spark_bytes > 0 {
            return (self.spark_bytes, 0);
        }
        let total = self.spark_rank_bytes.get(rank).copied().unwrap_or(0);
        if let Some(&(available, carveout)) = self.spark_rank_parts.get(rank) {
            if available.saturating_add(carveout) == total {
                return (available, carveout);
            }
        }
        (total, 0)
    }

    pub fn spark_capacity_parts(&self, ranks: usize) -> Vec<(u64, u64)> {
        (0..ranks).map(|rank| self.spark_capacity_part(rank)).collect()
    }

    pub fn apply_spark_capacities(&self, budgets: &mut [cuteafd_loader_placement::placement::planner::Budget]) {
        use cuteafd_loader_placement::placement::planner::Device;
        for budget in budgets {
            if let Some(rank) = budget.locations.iter().find_map(|location| match location.device {
                Device::Spark(rank) => Some(usize::from(rank)), _ => None,
            }) {
                let bytes = self.spark_capacity(rank);
                budget.physical_bytes = bytes;
                budget.logical_bytes = bytes;
            }
        }
    }

    pub fn resolved_spark_reply_format(&self, partial: bool) -> cuteafd_core::SparkReplyFormat {
        self.spark_reply_formats.prefill(partial)
    }

    pub fn resolved_concurrency(&self, family: &str) -> u64 {
        if self.concurrency > 0 { return self.concurrency; }
        match family {
            "qwen3_5" => 4,
            "muse_glimmer" => 16,
            _ => cuteafd_core::serving_capacity::default_concurrency(self.rtx_bytes.first().copied().unwrap_or(0)),
        }
    }

    pub fn resolved_state_slots(&self, family: &str) -> u64 {
        self.state_slots.unwrap_or_else(|| cuteafd_core::concurrency::state_slots(self.resolved_concurrency(family)))
    }

    pub fn mimo_rings(&self) -> u64 {
        cuteafd_core::concurrency::request_slots(self.resolved_concurrency("mimo_v2"), self.mimo_rings)
    }

    pub fn prefix_entries(&self, family: &str) -> u64 {
        if self.mimo_prefix_entries == u64::MAX {
            cuteafd_core::concurrency::prefix_entries(self.resolved_concurrency(family))
        } else { self.mimo_prefix_entries }
    }

    /// The marks a planner reserves on the cards: [`Self::prefix_slots`], or what the budget holds. `host` says that a
    /// host tier keeps the marks and the cards only stage them.
    pub fn prefix_mark_slots(&self, lanes: u64, entries: u64, mark_bytes: u64, host: bool) -> u64 {
        if let Some(slots) = self.prefix_slots { return slots; }
        let slots = cuteafd_core::prefix::mark_slots_with_host(lanes, entries, mark_bytes, self.mimo_prefix_mark_bytes, host);
        self.record_marks(lanes, entries, mark_bytes, slots, host);
        slots
    }

    /// Notes what a planner sized its marks with where the count comes from the family's own admission.
    pub fn record_marks(&self, lanes: u64, entries: u64, mark_bytes: u64, slots: u64, host: bool) {
        let open = !host && entries > 0 && mark_bytes > 0 && self.prefix_slots.is_none() && !self.kv_tier.is_enabled();
        self.planned_marks.set(open.then_some(cuteafd_core::prefix::PrefixMarks { lanes, entries, mark_bytes, slots }));
    }

    /// Whether `family`'s prefix marks hold the drafter's context, if it can keep it.
    ///
    /// Under `KV_TIER != off`, consults [`cuteafd_core::prefix::family_kv_tier_vaults_draft_rings`]:
    /// families whose drafter rings are vaulted inside the positional mark (such as LFM3) keep
    /// `PREFIX_DRAFT=auto` enabled, while families whose drafter rings are not vaulted (such as
    /// Qwen4 MoE) resolve `PREFIX_DRAFT=auto` to off (cold DFlash2) while preserving explicit
    /// `PREFIX_DRAFT=on` as `true` so plan validation fails closed.
    pub fn keeps_draft(&self, family: &str) -> bool {
        self.prefix_entries(family) > 0
            && self.prefix_draft.keeps_with_kv_tier(
                self.host_cache_bytes != Some(0),
                self.kv_tier.is_enabled(),
                cuteafd_core::prefix::family_kv_tier_vaults_draft_rings(family),
            )
    }

    pub fn glm_draft_sequences(&self) -> u64 {
        self.draft_sequences.unwrap_or(crate::draft_representation::DEFAULT_DRAFT_SEQUENCES as u64)
    }

    pub fn mimo_draft_sequences(&self) -> u64 {
        self.draft_sequences.unwrap_or(cuteafd_loader_placement::family_options::MIMO_DEFAULT_DRAFT_SEQUENCES as u64)
    }

    /// The requested onboard resolved against the target's routed-expert
    /// layer count (`all` becomes exactly that count); `None` leaves the
    /// family default in charge.
    pub fn resolve_onboard(&self, routed: usize) -> Option<cuteafd_loader_placement::placement::Onboard> {
        self.onboard.map(|setting| setting.resolve(routed))
    }
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            lfm3_kv: Default::default(),
            expert_usage: false,
            minimax_split_wire: Some(cuteafd_loader_placement::family_options::MinimaxWirePrecision::DEFAULT),
            host_cache_bytes: None,
            host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            kv_tier: cuteafd_core::prefix::KvTierPlanMode::Off,
            engram_placement: cuteafd_core::remote_arena::EngramPlacementMode::Auto,
            engram_warm: false,
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
            mapped_scale_host_budget_bytes: None,
            spark_reply_formats: cuteafd_core::spark_reply::requested(),
            spark_reply_transform: cuteafd_core::spark_reply::requested_transform(),
            media_cache_bytes: None,
            #[cfg(test)]
            host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
            #[cfg(not(test))]
            host_memory: None,
            inventory: false,
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            card_memory_samples: None,
            vision_replicas: 1,
            host_embedding: false,
            kimi_device_sampling: true,
            force_gpu_embedding: false,
            spark_bytes: 0,
            spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes(),
            spark_rank_parts: cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts(),
            spark_allocation_budget_bytes: None,
            head_split: true,
            prefill_rows: 0,
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            prefill_lanes: 0,
            prefill_unit_rows: None,
            prefill_span_rows: None,
            prefill_waves: 1,
            prefill_reserve_rows: None,
            decode_lanes: 1,
            decode_rows: super::decode_rows::DEFAULT_DECODE_ROWS,
            glmf_representation: Default::default(),
            kda_state: Default::default(),
            fitq_prefill: Default::default(),
            fitq_decode: Default::default(),
            glmf_prefill_expanded: true,
            glmf_index: cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys,
            glmf_pool_marks: false,
            glmf_shared_replay: false,
            glmf_auto_replay: false,

            spark_capacity_rows: 4096,
            pool_tokens: None,
            target_pool_tokens: None,
            drafter_bytes: 0,
            dense_qwen_drafter_snapshot: None,
            lfm3_drafter_snapshot: None,
            lfm3_draft_fp8: None,
            dense_qwen_mtp: false,
            minimax_dspark: false,
            inkling_dspark: false,
            inkling_mini_dflash: None,
            hy4_dfly2: false,
            glmf_drafter_disabled: false,
            glmf_drafter_snapshot: None,
            glmf_dense_manifest: None,
            glm5_drafter_snapshot: None,
            glm5_drafter_disabled: false,
            glm5_draft_bf16: false,
            glm5_attention_plan_rows: None,
            kimi_drafter_snapshot: None,
            muse_drafter_snapshot: None,
            glimmer_drafter_snapshot: None,
            qwen4_moe_drafter_snapshot: None,
            muse_partial_bf16_max_rows: cuteafd_loader_placement::family_options::MUSE_DEFAULT_BF16_MAX_ROWS,
            kimi_draft_fp8: false,
            mla_kv: cuteafd_core::MlaKvLayout::Fp8,
            ernie_mla_kv: cuteafd_loader_placement::family_options::ErnieKvFormats::DEFAULT.mla,
            concurrency: 0,
            state_slots: None,
            glmf_mark_lanes: None,
            prefix_slots: None,
            prefix_min_tokens: None,
            mimo_prefix_entries: u64::MAX,
            mimo_prefix_mark_bytes: cuteafd_core::prefix::DEFAULT_MARK_BUDGET_BYTES,
            planned_marks: Default::default(),
            prefix_draft: Default::default(),
            mimo_rings: 0,
            mimo_swa_kv: cuteafd_loader_placement::family_options::MimoKvFormats::default().sliding,
            mimo_full_kv: cuteafd_core::MimoKvLayout::I8.into(),
            mimo_expert_input: Default::default(),
            draft_sequences: None,
            draft_block: None,
            tp2_dspark_experts: false,
            tp2_dflash: false,
            glmf_draft_representation: crate::draft_representation::GlmDraftRepresentation::Fp8Only,
            glmf_draft_fp8_mode: 0,
            windowed_draft_kv: None,
            draft_kv_cache: cuteafd_core::GqaPlaneKvLayout::Fp8,
            ernie_draft_kv: cuteafd_core::DsparkRingKvLayout::Fp8,
            mimo_draft_kv: cuteafd_core::WindowedPlaneKvLayout::I8,
            dense_qwen_draft_kv: None,
            minimax_draft_kv: cuteafd_core::GqaPlaneKvLayout::Bf16,
            ml4_draft_kv: cuteafd_core::MlaKvLayout::Fp8,
            ling33_draft_kv: cuteafd_core::MlaKvLayout::Fp8,
            ling33_drafter_snapshot: None,
            v41_drafter_snapshot: None,
            kimi_mla_draft_kv: cuteafd_core::MlaKvLayout::Fp8,
            hy4_flash_kv: cuteafd_loader_placement::family_options::HY4_FLASH_DEFAULT_KV,
            draft_context_window: 0,
            draft_context_slots: None,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            physical_sms: None,
            mimo_draft_bf16: false,
            mimo_drafter_disabled: false,
            mimo_expert_manifest: None,
            context_tokens: 0,
            kv_decode_reserve_chunk: cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
            native_mtp_layers: 3,
            minimax_kv: cuteafd_ffi::minimax_m3::KvLayout::Fp8,
            dense_qwen_kv: cuteafd_core::GqaRowServingLayout::I8,
            qwen_kv: cuteafd_core::GqaRowServingLayout::Fp8,
            step5_kv: cuteafd_loader_placement::family_options::STEP5_DEFAULT_KV.into(),
            nemochonk_kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            muse_kv: cuteafd_loader_placement::family_options::MuseKvFormats::DEFAULT,
            glimmer_kv: cuteafd_loader_placement::family_options::GLIMMER_DEFAULT_KV,
            ergo_kv: cuteafd_loader_placement::family_options::ErgoKvFormats::DEFAULT,
            ergo_drafter_snapshot: None,
            ergo_draft_kv: cuteafd_core::GqaPlaneKvLayout::Fp8,
            ergo_draft_fp8: false,
            inkling_swa_kv: cuteafd_loader_placement::family_options::INKLING_DEFAULT_SWA_KV,
            inkling_kv: cuteafd_loader_placement::family_options::INKLING_DEFAULT_KV,
            qwen_exact_packing: false,
            qwen_representation: cuteafd_loader_placement::family_options::Qwen4Representation {
                fp8_projections: false, fp8_head: false },
            qwen_attention_plan_rows: None,
            onboard: None,
            exchange_f32: false,
            glmf_kda_fp32_partials: false,
            workspace_manifest: None,
            weight_budget_bytes: u64::MAX,
            expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
            expert_prefill_on_card: Default::default(),
            saved_use: None,
        }
    }
}

#[cfg(test)]
mod scoring_workspace_tests {
    use super::*;

    #[test]
    fn migrated_runtime_item_excludes_blas_but_unmigrated_formula_keeps_it() {
        let manifest = serde_json::json!({"programs":[{"name":"qwen4_decode"}, {"name":"unmigrated_decode"}]});
        let arch = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", 96 << 30);
        let item = runtime_item(Some(&manifest), &["qwen4".into()], "unmeasured", false, 0, 96 << 30);
        assert_eq!(item.basis, Basis::Estimated);
        assert_eq!(item.bytes, arch.context_bytes + 34 * MIB);
        let fallback = runtime_item(None, &["qwen4".into()], "unmeasured", false, 0, 96 << 30);
        assert_eq!(fallback.bytes, item.bytes);
        let unmigrated = runtime_item(Some(&manifest), &["unmigrated".into()], "unmeasured", false, 0, 96 << 30);
        assert_eq!(unmigrated.basis, Basis::Formula);
        assert_eq!(unmigrated.bytes, arch.context_bytes + arch.cublas_bytes + 34 * MIB);
    }


}

/// Ring endpoints a family's coordinator opens to each selected Spark rank,
/// given its prefill lanes (V4.1: one per decode lane plus one prefill; V4:
/// two fixed; GLM 5.3 and MiMo: one decode plus one prefill endpoint,
/// including pinned one-wave layouts; Qwen and GLM Flash: one). The V4.1
/// count assumes two decode lanes; [`v41_spark_endpoints`] takes the resolved count.
pub fn spark_endpoints(family: &str, lanes: u64) -> usize {
    match family {
        // The two decode lanes' links and one prefill link (its waves share
        // that endpoint's rings).
        "deepseek_v41" => v41_spark_endpoints(2),
        "deepseek_v4" => 2,
        // The decode link and one prefill link (its waves share that endpoint's rings);
        // Mistral Large 4 runs the GLM 5.3 engine.
        "glm5" | "mistral_large4" => 2,
        "glm5_flash" => 1,
        "mimo_v2" => 2,
        "qwen4" => 1,
        // One persistent endpoint: decode, verify and the prefill waves share its QP.
        "muse_spark" | "ergo" => 1,
        _ => 0,
    }
}

/// V4.1 endpoints: each resolved decode lane's link plus the one prefill link.
pub fn v41_spark_endpoints(decode_lanes: u8) -> usize { usize::from(decode_lanes) + 1 }

/// Device bytes of one Spark execution slot (stream, scratch, inputs and
/// staging at the family's unit capacity), calibrated against the workers'
/// `experts/workspace*` ledger on the shipped cards (2026-10-24): MiMo Pro max
/// FP8 146 MiB, GLM 5.3 EXL3 max 1001 MiB, GLM Flash EXL3 569 MiB, V4.1 Flash
/// max 208 MiB; Kimi uses its retained-manifest census. Keep the compiled-capacity floor:
/// scratch cannot be linearly reduced with live rows. Native FP8-path workers
/// use the separate per-group census bound, including mixed/rotated groups.
pub fn spark_slot_bytes(family: &str, unit_rows: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    let at_4096 = match family {
        "mimo_v2" => 146 * MIB,
        "glm5" | "hy4" => 1001 * MIB,
        "glm5_flash" => 569 * MIB,
        "deepseek_v41" | "deepseek_v4" => 208 * MIB,
        "kimi_k3" => cuteafd_loader_placement::family_options::KIMI_SPARK_SLOT_BYTES,
        // Qwen K4.5 TP1: nine retained capacity manifests plus shared wire/routes,
        // 642,666,268 bytes; every TP2/3/4 rank is smaller (see census test).
        "qwen4" => 644 * MIB,
        // Step-5 EXL3 K4/K6 SM121/48, widest slice (TP2 width 768): nine
        // retained capacity manifests (including cooperative m128) with one
        // shared widest wire decode buffer plus 4096 rows of K32 wire/routes.
        // All TP3..6 and compact companions are smaller.
        "step5" => 537_927_240,
        _ => 0,
    };
    at_4096.saturating_mul(unit_rows.max(4096)).div_ceil(4096)
}

pub use cuteafd_loader_placement::serving_capacity::{configured_spark_rings, spark_rings_for_ranks};

/// The default ring geometry for `endpoints` coordinator endpoints per rank.
pub fn spark_ring_geometry(endpoints: usize) -> cuteafd_loader_placement::placement::SparkRingGeometry {
    worker_rings(cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS, endpoints)
}

pub fn worker_rings(rings: cuteafd_core::SparkRings, endpoints: usize) -> cuteafd_loader_placement::placement::SparkRingGeometry {
    cuteafd_loader_placement::placement::SparkRingGeometry { max_frame_bytes: rings.max_frame_bytes, depth: rings.depth,
        slot_bytes: rings.slot_bytes, alignment: rings.alignment, endpoints }
}

/// Split the old combined wave allowance into its non-I/O residual and the
/// selected rank's explicit allocations. BF16 replaces input bytes; it is not
/// a second wire buffer or an RTX/world-size side subtraction.
pub fn charge_spark_io(device: &mut DeviceLayout, working: &cuteafd_loader_placement::placement::SparkWorkingSet,
    geometry: cuteafd_core::ExpertGeometry, capacity: u32, bf16: bool,
    rings: cuteafd_loader_placement::placement::SparkRingGeometry, wave_allowance: u64)
    -> Result<(), cuteafd_loader_placement::placement::PlacementError> {
    let rank = device.index as usize;
    let io = working.rank_io(rank, geometry, capacity, bf16, rings)?;
    let legacy = working.rank_io(rank, geometry, capacity, false, rings)?;
    charge_spark_owners(device, bf16, io, legacy, wave_allowance)
}

/// Split links may have different widths or fixed depths. Sum their ring and
/// prefix owners while sharing the largest intake across the worker's links.
pub fn charge_spark_links(device: &mut DeviceLayout, working: &cuteafd_loader_placement::placement::SparkWorkingSet,
    geometry: cuteafd_core::ExpertGeometry, capacity: u32, endpoints: &[cuteafd_core::SparkEndpoint],
    rings: cuteafd_core::SparkRings, wave_allowance: u64) -> Result<(), cuteafd_loader_placement::placement::PlacementError> {
    let io = working.rank_endpoints_io(device.index as usize, geometry, endpoints, rings)?;
    let bf16 = endpoints.last().is_some_and(|e| e.ingress == cuteafd_core::SparkIngress::Bf16);
    let legacy = working.rank_io(device.index as usize, geometry, capacity, false, worker_rings(rings, 1))?;
    charge_spark_owners(device, bf16, io, legacy, wave_allowance)
}

fn charge_spark_owners(device: &mut DeviceLayout,
    bf16: bool, io: cuteafd_loader_placement::placement::SparkIoBytes, legacy: cuteafd_loader_placement::placement::SparkIoBytes, wave_allowance: u64)
    -> Result<(), cuteafd_loader_placement::placement::PlacementError> {
    let legacy_io = legacy.intake.checked_add(legacy.host_exchange)
        .and_then(|bytes| bytes.checked_add(legacy.row_indices))
        .ok_or(cuteafd_loader_placement::placement::PlacementError::Overflow("Spark legacy I/O"))?;
    record_spark_io(device, io, Some((bf16, wave_allowance.saturating_sub(legacy_io))));
    Ok(())
}

/// A typed execution census already owns intake. Only a legacy wave
/// allowance needs the explicit intake and the non-I/O residual.
pub fn charge_spark_transport(device: &mut DeviceLayout, io: cuteafd_loader_placement::placement::SparkIoBytes) {
    record_spark_io(device, io, None);
}

fn record_spark_io(device: &mut DeviceLayout, io: cuteafd_loader_placement::placement::SparkIoBytes, legacy: Option<(bool, u64)>) {
    device.items.retain(|item| !matches!(item.group.as_str(), "expert waves" | "expert intake"
        | "host expert exchange" | "expert row indices" | "endpoint response prefixes" | "rdma rings")
        && item.group != cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_GROUP);
    if io != cuteafd_loader_placement::placement::SparkIoBytes::default() {
        device.items.push(cuteafd_core::memory_layout::spark_worker_process_resident_item());
        if let Some((bf16, residual)) = legacy {
            device.items.push(Item::new(Category::Workspace, "expert waves", "non-I/O residual",
                residual, Basis::Calibrated));
            device.items.push(Item::new(Category::Workspace, "expert intake", if bf16 { "BF16" } else { "FP8 K32" },
                io.intake, Basis::Formula));
        }
        device.items.push(Item::new(Category::Workspace, "host expert exchange", "", io.host_exchange, Basis::Formula));
        device.items.push(Item::new(Category::Workspace, "expert row indices", "", io.row_indices, Basis::Formula));
        device.items.push(Item::new(Category::Transport, "endpoint response prefixes", "", io.endpoint_staging, Basis::Formula));
        device.items.push(Item::new(Category::Transport, "rdma rings", "", io.mapped_rings, Basis::Formula));
    }
}

/// The planner's typed Spark owners for `family` on this checkpoint: the
/// shared admission over the installed backend's export ladder at the resolved
/// prefill shape (the same call serve and golden make).
pub fn spark_executions(input: &super::PlanInput, family: &str, options: &LayoutOptions, world: usize)
    -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let catalog = input.expert_catalog()?;
    let backend = super::spark_executions::SparkBackend::for_catalog(catalog)?;
    // The same EXL3 ladder serves MUL1. Resolve FITQ defaults while the catalog is available.
    if family == "deepseek_v41" && catalog.fitq2().is_some() {
        let mut resolved = options.clone();
        resolved.fitq_decode = options.fitq_decode.v41_fitq2().into();
        return planned_spark_executions_for_world(family, backend, None, &resolved, world, false);
    }
    planned_spark_executions_for_world(family, backend, None, options, world, catalog.nvfp4().is_some())
}

/// The planner's admission for a known backend, at the layout's resolved
/// unit, wave count and decode lanes. Daemons call `admit_family_lanes` with
/// the same inputs; parity tests compare the two per family.
pub fn planned_spark_executions(family: &str, backend: super::spark_executions::SparkBackend,
    decode_rows: Option<u32>, options: &LayoutOptions) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    anyhow::ensure!(backend != super::spark_executions::SparkBackend::V41,
        "V4.1 Spark execution requires explicit world and NVFP4 format via planned_spark_executions_for_world");
    planned_spark_executions_for_world(family, backend, decode_rows, options, 4, false)
}

/// V4.1 uses a world-specific native export ladder. For other families the
/// world and NVFP4 selector are immaterial.
pub fn planned_spark_executions_for_world(family: &str, backend: super::spark_executions::SparkBackend,
    decode_rows: Option<u32>, options: &LayoutOptions, world: usize, nvfp4: bool) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let unit = options.prefill_unit_rows.unwrap_or(options.spark_capacity_rows);
    let decode_rows = decode_rows
        .or_else(|| {
            (options.decode_rows != super::decode_rows::DEFAULT_DECODE_ROWS).then_some(options.decode_rows)
        })
        .or_else(|| super::spark_executions::policy(family).ok().and_then(|p| p.spark_decode.map(|d| d.rows)));
    // FlashNext binds one shared link. Its prefill execution owner is
    // selected at the same width as the coordinator's request slot.
    let (unit, decode_rows) = if family == "qwen4" {
        let rows = super::spark_executions::flash_program_decode_rows(
            u64::from(decode_rows.unwrap_or(options.decode_rows))) as u32;
        (unit.max(u64::from(rows)), Some(rows))
    } else { (unit, decode_rows) };
    let decode_rows = decode_rows.map(|rows| backend.decode_handoff_rows(rows));
    let exports = if family == "deepseek_v41" && options.fitq_decode.opt_in().routed.routed()
        && matches!(backend, super::spark_executions::SparkBackend::Exl3(_)) {
        cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::v41_int8_exports()?
    } else {
        backend.exports_for_world(world, nvfp4, decode_rows.unwrap_or(options.decode_rows))?
    };
    super::spark_executions::admit_family_lanes(family, &exports, decode_rows, unit, options.prefill_waves, options.decode_lanes)
}

#[cfg(test)]
mod selected_spark_io_tests {
    use super::*;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_loader_placement::placement::SparkWorkingSet;

    #[test]
    fn v41_planned_spark_executions_refuses_implicit_world() {
        let options = LayoutOptions::default();
        let backend = crate::plan::spark_executions::SparkBackend::V41;
        let err = planned_spark_executions("deepseek_v41", backend, Some(128), &options).unwrap_err();
        assert!(err.to_string().contains("explicit world and NVFP4 format"));
        let wide = planned_spark_executions_for_world("deepseek_v41", backend, Some(128), &options, 6, false).unwrap();
        assert_eq!(wide.decode[0].compiled_capacity, 128);
        for (world, nvfp4) in [(2, false), (6, true)] {
            let legacy = planned_spark_executions_for_world("deepseek_v41", backend, Some(128), &options, world, nvfp4).unwrap();
            assert_eq!(legacy.decode[0].compiled_capacity, 256);
        }
    }

    #[test]
    fn selected_rank_rings_fix_legacy_undercharges_for_every_wire_format() {
        for (family, geometry, lanes, expected) in [
            ("deepseek_v4", ExpertGeometry::DEEPSEEK_V4_FLASH, 2, 821428224),
            ("deepseek_v4", ExpertGeometry::DEEPSEEK_V4_PRO, 2, 1431699456),
            // Decode link + one prefill link (formerly one endpoint per lane: 2459697152).
            ("glm5", ExpertGeometry::GLM5, 3, 1229848576),
        ] {
            let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
                prefill_lanes: lanes, ..Default::default() };
            let rings = spark_ring_geometry(spark_endpoints(family, lanes));
            let io = working.rank_io(0, geometry, 4096, false, rings).unwrap();
            assert_eq!(io.mapped_rings, expected);
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
            charge_spark_io(&mut device, &working, geometry, 4096, false, rings, GIB).unwrap();
            assert_eq!(device.items.iter().find(|item| item.group == "rdma rings").unwrap().bytes, expected);
            let residual = device.items.iter().find(|item|
                item.group == cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_GROUP).unwrap();
            assert_eq!(residual.bytes, cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
            assert_eq!(residual.basis, Basis::Calibrated);
            assert_eq!(residual.lifetime, cuteafd_core::memory_layout::ItemLifetime::ReadyResident);
            assert!(cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_SOURCE.contains("2026-11-07"));
        }
    }

    #[test]
    fn qwen_exl3_slot_bounds_all_retained_capacity_arenas() {
        use serde_json::json;
        // Installed exl3-qwen4-k45/tp1-rank0 m4096 allocation census (v3.0.1).
        // Maxima are shared, while each current capacity retains its LUT,
        // initialization workspace and BF16 wire decode allocation privately.
        let arenas = [("rotation_gate", 209_715_200), ("rotation_up", 209_715_200),
            ("fc1", 104_857_600), ("activated", 52_428_800), ("output", 20_971_520),
            ("packed_route_indices", 227_328), ("block_expert_ids", 7_104),
            ("packed_route_count", 16), ("expert_offsets", 2_052), ("expert_counts", 2_048),
            ("fc1_scratch", 6_291_456), ("fc2_scratch", 6_291_456)];
        let manifests = cuteafd_core::expert_geometry::EXL3_CAPACITIES.into_iter().map(|rows| {
            let mut buffers = serde_json::Map::new();
            for (name, bytes) in arenas {
                buffers.insert(name.into(), json!({"allocation": name, "bytes": bytes,
                    "dtype": "census", "zero_on_create": false}));
            }
            buffers.insert("workspace".into(), json!({"allocation": "workspace", "bytes": 776,
                "dtype": "i32", "zero_on_create": true}));
            json!({"capacity": rows, "hidden": 2560, "trellis_lut": {"bytes": 4096}, "buffers": buffers})
        }).collect::<Vec<_>>();
        let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let wire_routes = 4096 * (2560 + 2560 / 32 + 8 * 10);
        assert_eq!(retained + wire_routes, 642_666_268);
        for rows in [64, 2048, 2752, 4096] {
            assert!(spark_slot_bytes("qwen4", rows) >= retained + wire_routes);
        }
    }

    #[test]
    fn step5_exl3_slot_matches_sm121_retained_capacity_census() {
        use serde_json::json;
        // exl3-step5-k46/tp2-rank0, SM121/48 (m128 cooperative rotation_up=8,388,608).
        let arenas = [("rotation_gate", 268_435_456), ("rotation_up", 8_388_608),
            ("fc1", 100_663_296), ("activated", 50_331_648), ("output", 33_554_432),
            ("packed_route_indices", 219_776), ("block_expert_ids", 3_436),
            ("packed_route_count", 16), ("expert_offsets", 1_412), ("expert_counts", 1_408),
            ("fc1_scratch", 12_582_912), ("fc2_scratch", 12_582_912)];
        let manifests = cuteafd_core::EXL3_CAPACITIES.into_iter().map(|rows| {
            let mut buffers = serde_json::Map::new();
            for (name, bytes) in arenas {
                buffers.insert(name.into(), json!({"allocation": name, "bytes": bytes,
                    "dtype": "census", "zero_on_create": false}));
            }
            buffers.insert("workspace".into(), json!({"allocation": "workspace", "bytes": 776,
                "dtype": "i32", "zero_on_create": true}));
            json!({"capacity": rows, "hidden": 4096, "trellis_lut": {"bytes": 4096}, "buffers": buffers})
        }).collect::<Vec<_>>();
        let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        assert_eq!(retained, 520_363_592);
        let slot = retained + 4096 * (4096 + 4096 / 32 + 8 * 8);
        assert_eq!(slot, 537_927_240);
        for rows in [64, 2048, 2752, 4096] {
            assert_eq!(spark_slot_bytes("step5", rows), slot);
        }
    }

    #[test]
    fn planned_spark_executions_preserves_glm5_flash_128_decode_rows() {
        use crate::plan::spark_executions::SparkBackend;
        let options = LayoutOptions { decode_rows: 128, ..Default::default() };
        let fp8 = planned_spark_executions("glm5_flash", SparkBackend::Fp8, None, &options).unwrap();
        assert_eq!(fp8.decode, [cuteafd_core::DecodeExecution { capacity: 128, compiled_capacity: 128 }]);
        let exl3 = planned_spark_executions(
            "glm5_flash",
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::GlmFlashK64),
            None,
            &options,
        ).unwrap();
        assert_eq!(exl3.decode, [cuteafd_core::DecodeExecution { capacity: 128, compiled_capacity: 128 }]);
    }

    #[test]
    fn bf16_replaces_selected_rank_intake_and_empty_selection_has_no_io() {
        for (family, geometry, lanes) in [("deepseek_v41", ExpertGeometry::DEEPSEEK_V41, 1),
            ("glm5", ExpertGeometry::GLM5, 3), ("glm5_flash", ExpertGeometry::GLM5_FLASH, 2),
            ("qwen4", ExpertGeometry::QWEN4, 1)] {
            let mut working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 6,
                prefill_lanes: lanes, ..Default::default() };
            let rings = spark_ring_geometry(spark_endpoints(family, lanes));
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 5,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
            let wave = GIB;
            charge_spark_io(&mut device, &working, geometry, 4096, false, rings, wave).unwrap();
            let wire = device.items.iter().find(|item| item.group == "expert intake").unwrap().bytes;
            charge_spark_io(&mut device, &working, geometry, 4096, true, rings, wave).unwrap();
            let bf16 = device.items.iter().find(|item| item.group == "expert intake").unwrap().bytes;
            assert_eq!(bf16 - wire, 4096 * (geometry.hidden as u64 - geometry.hidden as u64 / 32));
            assert_eq!(device.items.iter().filter(|item| item.group == "rdma rings").count(), 1);
            working.spark_layers.clear();
            charge_spark_io(&mut device, &working, geometry, 4096, true, rings, wave).unwrap();
            assert!(device.items.is_empty());
        }
        assert_eq!(spark_endpoints("glm5", cuteafd_loader_placement::serving_capacity::prefill_waves::depth(4, Default::default())), 2);
        assert_eq!(spark_endpoints("glm5", 1), 2);
    }
}

pub const fn gib(hundredths: u64) -> u64 {
    hundredths * GIB / 100
}

/// [`crate::draft_representation::mimo_ring_bytes`] of the drafter of `config` on each of the `ranks` cards that it is on.
pub fn mimo_ring_bytes(config: &serde_json::Value, kv_cache: cuteafd_core::WindowedPlaneKvLayout, ranks: usize) -> Result<u64, String> {
    if !matches!(ranks, 1 | 2) { return Err("invalid DFlash rank count".into()); }
    let field = |name| config[name].as_u64().filter(|&n| n > 0).ok_or_else(|| format!("missing or zero {name}"));
    let heads = field("num_key_value_heads")?;
    if heads % ranks as u64 != 0 { return Err("DFlash KV heads do not divide ranks".into()); }
    crate::draft_representation::mimo_ring_bytes(field("num_hidden_layers")?, heads / ranks as u64, field("head_dim")?, kv_cache)
}

fn resolved_context(policy: ContextPolicy, requested: u64, checkpoint: u64, manifest: Option<&serde_json::Value>) -> u64 {
    if requested > 0 { return requested; }
    if policy == ContextPolicy::Checkpoint { return checkpoint; }
    manifest.and_then(|m| m["capacities"]["max_context"].as_u64()).filter(|&n| n > 0)
        .map_or(checkpoint, |limit| if checkpoint > 0 { limit.min(checkpoint) } else { limit })
}

#[cfg(test)]
mod draft_prefix_tests {
    use super::*;

    #[test]
    fn planner_host_defaults_and_sample_modes_use_the_same_fixture() {
        let fixture = crate::plan::testing::SimulatedHost::raptor();
        let options = LayoutOptions::default();
        assert_eq!(options.host_memory, Some(fixture.host_ram));
        assert_eq!(recipe_host_memory(&options).unwrap(), fixture.host_ram);
        assert_eq!(planner_host_memory(options.host_memory, HostMemorySample::Raw).unwrap(), fixture.host_ram);
        let customized = crate::plan::testing::SimulatedHost { host_ram: (20 << 30, 15 << 30), ..fixture };
        assert_eq!(recipe_host_memory(&customized.layout()).unwrap(), customized.host_ram);
    }

    #[test]
    #[should_panic(expected = "planner tests must inject LayoutOptions.host_memory")]
    fn planner_host_missing_fixture_never_falls_back_to_live_ram() {
        let _ = planner_host_memory(None, HostMemorySample::Raw);
    }

    #[test]
    fn shared_concurrency_matches_launcher_capacity_for_every_moe_family() {
        for family in ["glm5_flash", "glm5", "mistral_large4", "mimo_v2", "deepseek_v4",
            "deepseek_v41", "kimi_k3", "qwen4", "step5", "muse_spark"] {
            for bytes in [30 << 30, 32 << 30, 96 << 30] {
                let mut options = LayoutOptions { rtx_bytes: vec![bytes; 2], ..Default::default() };
                let boot = cuteafd_core::serving_capacity::default_concurrency(bytes);
                assert_eq!(options.resolved_concurrency(family), boot, "{family}");
                assert_eq!(options.resolved_state_slots(family), cuteafd_core::concurrency::state_slots(boot));
                assert_eq!(options.prefix_entries(family), cuteafd_core::concurrency::prefix_entries(boot));
                options.concurrency = 32;
                assert_eq!(options.resolved_concurrency(family), 32);
                assert_eq!(options.resolved_state_slots(family), 32);
            }
        }
    }

    #[test]
    fn dense_qwen_default_concurrency_and_active_state_stay_four() {
        for bytes in [32 << 30, 96 << 30] {
            let mut options = LayoutOptions { rtx_bytes: vec![bytes], ..Default::default() };
            assert_eq!(options.resolved_concurrency("qwen3_5"), 4);
            assert_eq!(options.resolved_state_slots("qwen3_5"), 4);
            options.concurrency = 32;
            assert_eq!(options.resolved_state_slots("qwen3_5"), 32);
        }
    }

    #[test]
    fn full_context_defaults_preserve_dynamic_families_and_bound_indexed_families() {
        let manifest = serde_json::json!({"capacities": {"max_context": 131072}});
        for policy in [ContextPolicy::Checkpoint, ContextPolicy::ManifestBounded] {
            let expected = if policy == ContextPolicy::Checkpoint { 1048576 } else { 131072 };
            assert_eq!(resolved_context(policy, 0, 1048576, Some(&manifest)), expected);
            assert_eq!(resolved_context(policy, 65536, 1048576, Some(&manifest)), 65536);
            assert_eq!(resolved_context(policy, 0, 1048576, None), 1048576);
        }
    }

    #[test]
    fn a_mimo_mark_holds_both_planes_of_every_draft_layer_on_each_card() {
        use cuteafd_core::GqaPlaneKvLayout::{Bf16, Fp8};
        let config = |heads| serde_json::json!({"num_hidden_layers": 5, "num_key_value_heads": heads, "head_dim": 128});
        assert_eq!(mimo_ring_bytes(&config(8), Bf16.into(), 1), Ok(20 * MIB));
        assert_eq!(mimo_ring_bytes(&config(8), Bf16.into(), 2), Ok(10 * MIB));
        assert_eq!(mimo_ring_bytes(&config(8), Fp8.into(), 1), Ok(5 * 1024 * 2 * 1056));
        // One head's record is padded to 16 bytes, so two halves can be more than the whole.
        assert_eq!(mimo_ring_bytes(&config(2), Fp8.into(), 2), Ok(5 * 1024 * 2 * 144));
        for (config, ranks) in [(config(8), 0), (config(8), 3), (config(3), 2), (serde_json::json!({}), 1)] {
            assert!(mimo_ring_bytes(&config, Bf16.into(), ranks).is_err());
        }
    }
}

/// Where a family's default serving context comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextPolicy {
    /// The checkpoint's own maximum (MiMo, V4.1: dynamic RoPE/cache extents).
    Checkpoint,
    /// The checkpoint's maximum, bounded by the program manifest's compiled extent.
    ManifestBounded,
}

pub fn unsupported_prefill(report: &mut PlanReport, error: anyhow::Error) -> MemoryLayout {
    report.refuse_placement(format!("prefill unsupported: {error:#}"),
        "Use a supported explicit prefill shape or add the missing executor/kernel capacity.");
    MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![error.to_string()] }
}

pub fn requested_prefill_waves(options: &LayoutOptions) -> Option<u64> {
    if options.prefill_lanes > 0 { Some(options.prefill_lanes) }
    else if options.prefill_waves > 1 { Some(options.prefill_waves) }
    else { None }
}

pub fn unsupported_prefill_for_onboard(report: &mut PlanReport, error: anyhow::Error,
    all_onboarded: bool, routed: usize) -> MemoryLayout {
    if all_onboarded && routed > 0
        && error.downcast_ref::<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillError>()
            .is_some_and(|err| matches!(err, cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillError::ExecutorCapacity { max_waves: 1, waves, .. } if *waves > 1))
    {
        let what = format!("prefill unsupported: {error:#}; all {routed} routed layers are onboarded onto coordinator GPUs (spark_expert_world == 0)");
        let how = format!("Lower RTX_EXPERT_LAYERS below {routed} to keep Spark experts for multi-wave prefill, or set PREFILL_WAVES=1.");
        report.refuse_placement(what.clone(), how);
        return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] };
    }
    unsupported_prefill(report, error)
}

/// Return true when an explicit `MemoryPolicy` Spark cap/reserve violates any
/// physical Spark capacity (which must fail closed rather than falling back to local).
pub fn has_invalid_spark_policy_caps(spark_capacities: &[u64]) -> bool {
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    spark_capacities.iter().copied().any(|physical| {
        let logical = match policy.spark_cap {
            Some(cap) if cap == 0 || cap > physical => return true,
            Some(cap) => cap,
            None => physical,
        };
        policy.spark_reserve.is_some_and(|reserve| reserve > logical)
    })
}

pub fn has_invalid_spark_policy(options: &LayoutOptions, physical_sparks: usize) -> bool {
    let caps = options.spark_capacities(physical_sparks);
    has_invalid_spark_policy_caps(&caps)
}

pub fn layout_pass_fits(report: &PlanReport, memory: &MemoryLayout) -> bool {
    report.placement_supported
        && report.solver_placement.is_some()
        && memory.devices.iter().all(|device| device.used_bytes() <= device.capacity_bytes)
}

pub fn append_fallback_refusal_hints(report: &mut PlanReport, local_report: &PlanReport) {
    for hint in &local_report.hints {
        if report.hints.iter().any(|existing| existing.what == hint.what) {
            continue;
        }
        report.hints.push(crate::plan::Hint {
            what: format!("local 1-wave fallback also failed: {}", hint.what),
            how: hint.how.clone(),
        });
    }
}

/// Return true when an admitted all-local 1-wave plan (`spark_expert_world == 0`)
/// should be preferred over an admitted remote multi-wave Spark plan.
///
/// Compares search-phase KV pool capacity (capped at the active pool target/pin,
/// matching `solve_prepared` before automatic post-layout pool growth). On KV-pool
/// ties, this preserves the existing solver's preference for 1-wave local (eliminating
/// Spark traffic; 1-wave local vs 3-wave Spark speed is not yet benchmarked head-to-head).
pub fn prefer_local_solved(
    local: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    remote: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> bool {
    let search_pool = |solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan| {
        let cap = solved
            .pool_policy
            .map(|policy| policy.requested().unwrap_or_else(|| policy.target()))
            .unwrap_or(u64::MAX);
        solved.pool_tokens.min(cap)
    };
    search_pool(local) >= search_pool(remote)
}

/// Prefer the all-local (`expert_world == 0`) solve over the Spark-backed remote
/// solve whenever local matches or exceeds remote's search-phase KV pool (capped
/// at the policy's target/requested pool, matching `solve_prepared`'s layout
/// selection before automatic post-layout pool growth) and, for families without
/// media-only Sparks, does not drop an admitted encoder.
///
/// On KV-pool ties, this preserves the existing solver's preference for 1-wave local
/// (eliminating Spark traffic; 1-wave local vs 3-wave Spark speed is not yet benchmarked
/// head-to-head).
pub fn prefer_local_over_remote(local: &PlanReport, remote: &PlanReport,
    require_encoder_parity: bool) -> bool {
    let local_ok = local.placement_supported && local.solver_placement.is_some();
    let remote_ok = remote.placement_supported && remote.solver_placement.is_some();
    if !local_ok { return false; }
    if !remote_ok { return true; }
    let search_pool = |report: &PlanReport| -> u64 {
        let pool = report.solver_placement.as_ref().map_or(0, |p| p.pool_tokens);
        match report.phase_ledger.as_ref().and_then(|ledger| ledger.pool_policy) {
            Some(policy) => pool.min(policy.requested().unwrap_or_else(|| policy.target())),
            None => pool,
        }
    };
    if search_pool(local) < search_pool(remote) { return false; }
    if require_encoder_parity {
        let has_encoder = |r: &PlanReport| r.encoder.as_ref()
            .is_some_and(|e| e.kind != super::encoder::EncoderKind::Off);
        if has_encoder(remote) && !has_encoder(local) { return false; }
    }
    true
}

/// Legacy planning inventories may omit the program list, but repeated names
/// cannot attach to the native table. Check before selecting record/precision,
/// where a duplicate unselected export could otherwise disappear.
pub fn validate_unique_program_names(manifest: &serde_json::Value) -> anyhow::Result<()> {
    let mut seen = std::collections::HashSet::new();
    for name in manifest["programs"].as_array().into_iter().flatten()
        .filter_map(|entry| entry["name"].as_str()) {
        anyhow::ensure!(seen.insert(name), "manifest lists repeated program {name}");
    }
    Ok(())
}

/// Resolve the shared topology policy before family memory admission. Resolved
/// fields are written back once and then consumed by workspace and transport
/// ledgers; the manifest's arena capacity is never an implicit row override.
pub fn resolve_prefill(input: &super::PlanInput, report: &mut PlanReport, options: &mut LayoutOptions,
    spark_ranks: usize, mut limits: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits)
    -> anyhow::Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let manifest_path = options.workspace_manifest.as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    if manifest_path.is_file() {
        let manifest = input.manifest(manifest_path)?;
        if let Some(rows) = manifest["capacities"]["prefill_rows"].as_u64() {
            limits.max_unit_rows = limits.max_unit_rows.min(rows);
        }
    }
    let waves = requested_prefill_waves(options);
    let unit_rows = (options.prefill_rows > 0).then_some(options.prefill_rows)
        .or(options.prefill_unit_rows);
    let shape = prefill_shape(spark_ranks, limits, PrefillOverrides {
        unit_rows, waves, span_rows: options.prefill_span_rows, reserve_rows: options.prefill_reserve_rows,
    })?;
    options.prefill_rows = shape.unit_rows;
    options.prefill_unit_rows = Some(shape.unit_rows);
    options.prefill_lanes = shape.waves;
    options.prefill_waves = shape.waves;
    options.spark_capacity_rows = shape.unit_rows;
    report.prefill_unit_rows = Some(shape.unit_rows);
    report.prefill_waves = Some(shape.waves);
    report.prefill_span_rows = Some(shape.span_rows);
    report.prefill_transports = Some(u64::from(spark_ranks > 0));
    Ok(shape)
}

/// How a family resolves the step shape from the options and its manifest.
#[derive(Debug, Clone, Copy)]
pub struct ShapePolicy {
    pub context: ContextPolicy,
    /// Prefill rows when the options leave them at 0: `None` takes the
    /// manifest's compiled capacity (else 4096).
    pub prefill_rows: Option<u64>,
    /// A drafter request keeps every discovered native stage (V4's dSpark)
    /// instead of `min(requested, discovered)`.
    pub all_native_stages: bool,
}

impl ShapePolicy {
    pub const fn manifest_bounded() -> Self {
        Self { context: ContextPolicy::ManifestBounded, prefill_rows: None, all_native_stages: false }
    }
}

/// The serving shape every family adapter starts from: the image's program
/// manifest, step rows, sequences and context, resolved once.
#[derive(Debug, Clone)]
pub struct Shape {
    /// The program manifest (`--workspace-manifest`, else the image's).
    pub manifest: Option<std::sync::Arc<serde_json::Value>>,
    pub prefill_rows: u64,
    pub decode_rows: u64,
    pub concurrency: u64,
    /// The checkpoint's own maximum context (0: undeclared).
    pub checkpoint_context: u64,
    pub context_tokens: u64,
    /// Native drafter stages kept resident.
    pub native_layers: usize,
}

impl Shape {
    pub fn resolve(input: &super::PlanInput, report: &mut PlanReport, model: &dyn super::FamilyModel, options: &mut LayoutOptions,
        policy: ShapePolicy) -> Self {
        let discovered = match model.spec().speculator.as_ref() {
            Some(super::spec::SpeculatorSpec::Dspark { stages, .. }) => *stages,
            Some(super::spec::SpeculatorSpec::NativeMtp { layers }) => *layers,
            // Dense bundled dSpark has its own admission, not native MTP cache stages.
            Some(super::spec::SpeculatorSpec::BundledDspark { .. } | super::spec::SpeculatorSpec::Dfly2 { .. }) => 0,
            None => 0,
        };
        let native_layers = if policy.all_native_stages && options.native_mtp_layers > 0 { discovered }
            else { options.native_mtp_layers.min(discovered) };
        let manifest = options.workspace_manifest.as_deref().or_else(|| {
            let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
            path.is_file().then_some(path)
        }).and_then(|path| input.manifest(path).ok());
        let prefill_rows = if options.prefill_rows > 0 { options.prefill_rows }
            else if let Some(rows) = policy.prefill_rows { rows }
            else { manifest.as_ref().and_then(|m| m["capacities"]["prefill_rows"].as_u64()).unwrap_or(4096) };
        // Legacy one-wave executors still publish a complete launch shape.
        // Shared-policy families resolve their units before this fallback.
        if options.prefill_waves == 1 && options.prefill_unit_rows.is_none() {
            options.prefill_unit_rows = Some(prefill_rows);
        }
        report.prefill_span_rows.get_or_insert(prefill_rows);
        let decode_rows = manifest.as_ref().and_then(|m| m["capacities"]["decode_rows"].as_u64()).unwrap_or(64);
        let concurrency = options.resolved_concurrency(report.family.as_deref().unwrap_or("unknown"));
        let checkpoint_context = report.cache_requirements.as_ref()
            .and_then(|r| r.checkpoint_max_context_tokens).unwrap_or(0);
        let context_tokens = resolved_context(policy.context, options.context_tokens, checkpoint_context,
            manifest.as_deref());
        Self { manifest, prefill_rows, decode_rows, concurrency, checkpoint_context, context_tokens, native_layers }
    }

    /// The old direct precision/record selection paths must reject duplicates
    /// before selecting an export can hide them, without changing other
    /// families' own manifest contracts.
    pub fn validate_unique_program_names(&self) -> anyhow::Result<()> {
        if let Some(manifest) = self.manifest.as_deref() {
            validate_unique_program_names(manifest)?;
        }
        Ok(())
    }

    /// Selects the manifest's card plans for the lead GPU's SM count; a
    /// manifest without one for this card leaves the placement unsupported.
    pub fn select_card_plans(&mut self, report: &mut PlanReport, options: &LayoutOptions, notes: &mut Vec<String>) {
        if let Some(manifest) = self.manifest.as_mut() {
            cuteafd_core::attention::select_sparse_mla_manifest(std::sync::Arc::make_mut(manifest),
                report.attention_precision.as_ref().map(|precision| precision.mode).unwrap_or_default());
            let sms = options.coordinator_sms(0);
            if let Err(error) = cuteafd_core::coordinator_programs::select_card_plans(std::sync::Arc::make_mut(manifest), sms) {
                report.placement_supported = false;
                notes.push(error.to_string());
            }
        }
    }
}

/// A coordinator GPU's context and selected-program code estimate. Migrated
/// families charge BLAS pools separately; other families retain the library
/// formula in `loaded_code_allowance`.
pub fn runtime_item(manifest: Option<&serde_json::Value>, programs: &[String], package: &str, split: bool,
    rank: usize, total_bytes: u64) -> Item {
    runtime_item_filtered(manifest, programs, package, split, rank, total_bytes, |_| true)
}

pub fn runtime_item_filtered(manifest: Option<&serde_json::Value>, programs: &[String], package: &str, split: bool,
    rank: usize, total_bytes: u64, enabled: impl Fn(&str) -> bool) -> Item {
    let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(total_bytes, None);
    let families = programs.iter().map(String::as_str).collect::<Vec<_>>();
    let set = manifest.map(|m| cuteafd_loader_placement::placement::ProgramSet::from_manifest_filtered(m, &families, enabled));
    let allowance = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(&programs[0], package,
        split, rank as u8, &arch, set.as_ref());
    Item::new(Category::Runtime, "context+modules", "", arch.context_bytes + allowance.bytes, allowance.basis)
}

/// Program families (manifest name prefixes) a coordinator GPU loads: `base`
/// and, under a split, its `base2` peer programs.
pub fn program_families(base: &str, split: bool) -> Vec<String> {
    std::iter::once(base.to_string()).chain(split.then(|| format!("{base}2"))).collect()
}

/// One pinned, mapped host copy of the untied token embedding in place of its
/// device allocations (`--embedding-placement host`), when the checkpoint has
/// exactly one embedding distinct from its LM head.
pub fn place_host_embedding(report: &PlanReport, checkpoint: &super::Checkpoint, devices: &mut [DeviceLayout],
    waste: &mut Vec<Waste>, notes: &mut Vec<String>) {
    let embedding = report.components.iter().find(|c| c.component == Component::Embedding);
    let names: Vec<_> = checkpoint.tensors.iter().filter(|t|
        t.meta.name == "embed.weight" || t.meta.name.ends_with("embed_tokens.weight")).collect();
    let Some(tensor) = names.first().filter(|_| names.len() == 1) else {
        notes.push("host embedding ineligible: no unique token embedding; GPU residency retained".into());
        return;
    };
    match checkpoint.require_untied_embedding(&tensor.meta.name) {
        Ok(()) => {
            let mut saved = 0;
            for device in devices.iter_mut() {
                device.items.retain(|item| {
                    if item.category == Category::Embedding { saved += item.bytes; false } else { true }
                });
            }
            waste.retain(|w| !w.what.starts_with("embedding"));
            notes.push(format!("embedding placement: host (single pinned mapped copy, {} bytes backing, {saved} device bytes freed)",
                embedding.map_or(tensor.meta.byte_length, |c| c.bytes)));
        }
        Err(error) => notes.push(format!("host embedding ineligible: {error:#}; GPU residency retained")),
    }
}

/// Exact resident weight groups `(group, format, bytes)` per coordinator rank,
/// each under the category `category` names for its group.
pub fn push_resident(devices: &mut [DeviceLayout], ranks: &[Vec<(String, String, u64)>],
    category: impl Fn(&str) -> Category) {
    for (device, rank) in devices.iter_mut().zip(ranks) {
        for (group, format, bytes) in rank {
            device.items.push(Item::new(category(group), group.clone(), format.clone(), *bytes, Basis::Exact));
        }
    }
}

/// The host-mapped table note (engram/PLE tables live on the host; the
/// device budget holds only their staging).
pub fn mapped_table_note(report: &PlanReport, notes: &mut Vec<String>) {
    let p = &report.mapped_placement;
    if p.mapped + p.preloaded > 0 {
        let what = if p.tables_preloaded() { "table" } else { "scale" };
        let cap = if p.auto_scale_preload {
            format!("auto ({} bytes)", p.cap_bytes)
        } else {
            format!("{} bytes", p.cap_bytes)
        };
        notes.push(format!("{}; {} host-resident {what} bytes charged against {} available bytes (cap {})",
            p.label(), p.preloaded_bytes, p.host_budget_bytes, cap));
    }
    let mapped: u64 = report.components.iter().filter(|c| c.component == Component::MappedTable).map(|c| c.bytes).sum::<u64>()
        .saturating_sub(p.preloaded_bytes);
    if mapped > 0 { notes.push(format!("host-mapped table backing: {:.2} GiB (device budget includes staging only)", mapped as f64 / GIB as f64)); }
}

/// What a family charges on each Spark rank beside its routed slices and the
/// selected rank I/O (`charge_spark_io`), until exact Spark admission (P11)
/// replaces these with the worker's own measurement.
#[derive(Debug, Clone, Copy)]
pub struct SparkCharges {
    /// Non-I/O wave residual at 4096 capacity rows.
    pub wave_bytes: u64,
    /// Basis of runtime charges.
    pub basis: Basis,
}

/// Initial source-byte projection. Header-derived native resident bytes replace
/// this projection when selected layers and rank ownership are known.
pub fn spark_slices(report: &PlanReport, model: &dyn super::FamilyModel, ranks: usize, routed: u64)
    -> (Vec<u64>, Option<Waste>) {
    let stored = (routed as f64 * report.spark_rank_share) as u64;
    let even = routed / ranks.max(1) as u64;
    let package = report.experts.as_ref().map_or("", |e| e.package.as_str());
    let intermediate = model.spec().moe.as_ref().map_or(0, |m| m.intermediate);
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(package, intermediate, ranks).ok();
    let exact = recipe.as_ref().filter(|recipe|
        matches!(recipe.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(_)));
    let bytes = (0..ranks).map(|rank| exact.map_or(stored, |recipe|
        (routed as f64 * recipe.stored_widths[rank] as f64 / intermediate as f64) as u64)).collect();
    let waste = (exact.is_none() && report.spark_rank_share * ranks as f64 > 1.001).then(|| Waste {
        device: format!("spark x{ranks}"), what: format!("routed slices padded to the widest \
            128-row slice ({:.1}% of the even share) on every rank", 100.0 * (stored - even) as f64 / even as f64),
        bytes: (stored - even) * ranks as u64 });
    (bytes, waste)
}

/// The routed experts' Spark geometry.
pub fn spark_geometry(model: &dyn super::FamilyModel) -> Option<cuteafd_core::ExpertGeometry> {
    model.spec().moe.as_ref().map(|moe| cuteafd_core::ExpertGeometry::from_wire_dims(
        model.spec().hidden as u32, moe.experts as u32,
        moe.top_k as u32, moe.intermediate as u32,
        model.spec().layers.len() as u32,
    ))
}

/// Worker links with uniform capacity or independently selected decode and prefill shapes.
#[derive(Clone, Copy)]
pub enum SparkLinks {
    Uniform(usize),
    Split([cuteafd_core::SparkEndpoint; 2]),
    DualDecode([cuteafd_core::SparkEndpoint; 3]),
}

impl From<usize> for SparkLinks {
    fn from(count: usize) -> Self { Self::Uniform(count) }
}

/// The Spark ranks of `report.placement`: host footprint, routed slices and
/// worker runtime, then the selected rank I/O for `working`.
#[allow(clippy::too_many_arguments)]
pub fn spark_devices(report: &mut PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
    options: &LayoutOptions, charges: SparkCharges, working: &cuteafd_loader_placement::placement::SparkWorkingSet, endpoints: impl Into<SparkLinks> + Copy,
    waste: &mut Vec<Waste>, notes: &mut Vec<String>) -> Vec<DeviceLayout> {
    let ExpertPlacement::Sparks { ranks } = report.placement else { return Vec::new() };
    let routed: u64 = report.components.iter().filter(|c| c.owner == Owner::SparkSliced
        && c.component != Component::SpeculatorExpert).map(|c| c.bytes).sum();
    let format = report.components.iter().find(|c| c.owner == Owner::SparkSliced)
        .map(|c| c.formats.keys().cloned().collect::<Vec<_>>().join("+")).unwrap_or_default();
    let (slices, padded) = spark_slices(report, model, ranks, routed);
    let mut devices = slices.into_iter().enumerate().map(|(rank, stored)| {
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: options.spark_capacity(rank), worker_budget_bytes: options.spark_capacity(rank),
            items: Vec::new(), kv_tokens: 0 };
        device.items.push(Item::new(Category::Experts, "routed_expert", format.clone(), stored, Basis::Exact));
        device
    }).collect::<Vec<_>>();
    for device in &mut devices {
        charge_spark_devices(report, model, input, options, charges, working, endpoints,
            std::slice::from_mut(device), notes, |device| format!("Spark rank {} I/O admission", device.index));
        // GLM expert ranks use the shared process census, including context.
        if report.family.as_deref() != Some("glm5") {
            device.items.push(Item::new(Category::Runtime, "context+modules", "", 512 * MIB, charges.basis));
        }
    }
    waste.extend(padded);
    devices
}

/// Keep media-only physical ranks in the ledger without inventing expert ownership.
pub fn ensure_tower_spark(devices: &mut Vec<DeviceLayout>, rank: usize, options: &LayoutOptions) {
    if devices.iter().any(|device| device.kind == DeviceKind::Spark && device.index as usize == rank) { return; }
    devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
        capacity_bytes: options.spark_capacity(rank), worker_budget_bytes: options.spark_capacity(rank),
        kv_tokens: 0, items: vec![Item::new(Category::Runtime, "context+modules", "tower only", 512 * MIB, Basis::Calibrated)] });
}

/// (Re)charges each Spark rank's selected I/O for `working`, after family
/// admission has selected its Spark layers and lanes.
#[allow(clippy::too_many_arguments)]
pub fn charge_spark_devices(report: &mut PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
    options: &LayoutOptions, charges: SparkCharges, working: &cuteafd_loader_placement::placement::SparkWorkingSet, endpoints: impl Into<SparkLinks> + Copy,
    devices: &mut [DeviceLayout], notes: &mut Vec<String>, what: impl Fn(&DeviceLayout) -> String) {
    let checkpoint = input.checkpoint();
    for device in devices {
        if !working.selected_ranks().contains(&(device.index as usize)) { continue; }
        match input.native_spark_resident(working, device.index as usize) {
            Ok(Some(bytes)) => {
                if let Some(item) = device.items.iter_mut().find(|item| item.group == "routed_expert") {
                    item.bytes = bytes;
                    item.basis = Basis::Formula;
                }
            }
            Ok(None) => {}
            Err(error) => {
                report.placement_supported = false;
                notes.push(format!("{} native resident admission: {error:#}", what(device)));
            }
        }
        let charge_split = |device: &mut DeviceLayout, links: &[cuteafd_core::SparkEndpoint]| -> anyhow::Result<()> {
            let geometry = spark_geometry(model).ok_or(cuteafd_loader_placement::placement::PlacementError::Inventory("Spark experts need routed geometry"))?;
            charge_spark_links(device, working, geometry, links[links.len() - 1].capacity, links,
                configured_spark_rings()?, charges.wave_bytes * options.spark_capacity_rows / 4096)?;
            Ok(())
        };
        let io = match endpoints.into() {
            SparkLinks::Split(links) => charge_split(device, &links),
            SparkLinks::DualDecode(links) => charge_split(device, &links),
            SparkLinks::Uniform(_) if report.family.as_deref() == Some("qwen4") => {
                (|| -> anyhow::Result<()> {
                    use anyhow::Context as _;
                    let unit = u32::try_from(options.spark_capacity_rows).context("Qwen Spark prefill capacity")?;
                    let endpoint = cuteafd_core::SparkEndpoint {
                        capacity: unit.max(options.decode_rows), ring_depth: None,
                        ingress: if checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 }
                            else { cuteafd_core::SparkIngress::Fp8K32 }, partial_reply_bytes: None };
                    charge_spark_links(device, working, cuteafd_core::ExpertGeometry::QWEN4, unit, &[endpoint],
                        configured_spark_rings()?, charges.wave_bytes * options.spark_capacity_rows / 4096)?;
                    Ok(())
                })()
            }
            SparkLinks::Uniform(endpoints) => {
                spark_geometry(model).ok_or(cuteafd_loader_placement::placement::PlacementError::Inventory("Spark experts need routed geometry"))
                    .and_then(|geometry| u32::try_from(options.spark_capacity_rows)
                        .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Overflow("Spark capacity"))
                        .and_then(|capacity| charge_spark_io(device, working, geometry, capacity,
                            checkpoint.spark_input_is_bf16(), spark_ring_geometry(endpoints),
                            charges.wave_bytes * options.spark_capacity_rows / 4096))).map_err(anyhow::Error::from)
            }
        };
        if let Err(error) = io {
            report.placement_supported = false;
            notes.push(format!("{}: {error}", what(device)));
        }
        let family = report.family.as_deref().unwrap_or_default();
        let charged = spark_executions(input, family, options, working.spark_ranks).and_then(|executions|
            spark_slots::charge_installed_executions(device, input, working, family, &executions, options));
        if let Err(error) = charged {
            report.placement_supported = false;
            let reason = format!("{}: {error:#}", what(device));
            notes.push(reason.clone());
            report.hints.push(super::Hint { what: reason, how: "Republish the named placement inputs before planning or serving.".into() });
        }
    }
}

/// The local expert package kind a coordinator GPU loads (code-inventory key): `exl3`, `fp8`
/// (fp8moe/NVFP4 packages) or `none` (Spark experts).
pub fn local_package(report: &PlanReport) -> &'static str {
    let package = report.experts.as_ref().map(|e| e.package.as_str()).unwrap_or("");
    if report.placement != ExpertPlacement::Local { "none" }
    else if package.contains("exl3") { "exl3" } else { "fp8" }
}

/// GLM 5.3 Flash's step workspaces on one GPU from its program manifest: the bytes its engine
/// allocates for the decode workspace of `decode_rows` rows and `lanes` prefill lanes of `rows` rows,
/// whose scratch also holds `shared_records` bytes of replay records (`--replay-records shared`)
/// Local EXL3 arenas from the same capacity manifests used by the loader.
/// An exported PROGRAMS.json can have its expert JSON tree alongside it;
/// in an image the standard tree lives in ../lib/exl3 instead.
pub fn expert_workspace(report: &PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
    manifest: Option<&std::path::Path>, rows: u64) -> Option<u64> {
    if !report.experts.as_ref()?.package.contains("exl3") { return None; }
    // Display labels name the checkpoint tier; the decoder can include an
    // adjacent tier too (Pro K2 uses its k23 package). Read the catalog contract.
    let catalog = input.expert_catalog().ok()?;
    let exl3 = catalog.exl3()?;
    let family = match report.family.as_deref()? {
        "qwen4" => "qwen4",
        "deepseek_v4" if model.spec().hidden == 4096 => "dsv4f",
        "deepseek_v4" => "dsv4p",
        _ => return None,
    };
    let parent = manifest.unwrap_or(std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json")).parent()?;
    let stem = exl3.package_name(family);
    let root = [parent.join("exl3").join(&stem), parent.join("../lib/exl3").join(&stem)]
        .into_iter().find(|p| p.join("rtx-tp1/m4096/v41_exl3.json").is_file())?;
    let maximum = if family.starts_with("dsv4") { rows.max(64) } else { rows.max(1) };
    if maximum > 4096 { return None; }
    let manifests = cuteafd_loader_placement::placement::inventory::exl3_capacities(maximum).into_iter()
        .map(|capacity| serde_json::from_slice::<serde_json::Value>(
            &std::fs::read(root.join(format!("rtx-tp1/m{capacity}/v41_exl3.json"))).ok()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let moe = model.spec().moe.as_ref()?;
    if manifests.iter().any(|m| exl3.codebook().check_aot_manifest(m).is_err()
        || m["hidden"].as_u64() != Some(model.spec().hidden as u64)
        || m["intermediate"].as_u64() != Some(moe.intermediate as u64)
        || m["experts"].as_u64() != Some(moe.experts as u64)) { return None; }
    cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).ok()?
        .checked_add(maximum * model.spec().hidden as u64 * 2)
}

// The host footprint belongs to physical capacity, not expertd's allocation
// budget. Neither the tower nor its admission guard may displace experts.
pub fn spark_encoder_headroom(device: &DeviceLayout, budget: Option<u64>) -> u64 {
    let physical = device.free_bytes().max(0) as u64;
    let allocated: u64 = device.items.iter().filter(|i| i.category != Category::Reserved)
        .map(|i| i.bytes).sum();
    budget.map_or(physical, |bytes| physical.min(bytes.saturating_sub(allocated)))
}

/// The bundled media towers a family runs, as the encoder placement charges them.
#[derive(Debug, Clone)]
pub struct Towers {
    /// The family name a refused tower's hint carries.
    pub name: &'static str,
    /// Vision tower resident weights and scratch, or why the checkpoint's tower
    /// cannot run (refused when vision is requested, else charged as nothing).
    pub vision: Result<(u64, u64), String>,
    /// A Spark-hosted tower also charges V4.1's measured SM121 CUDA overhead,
    /// and an automatic RTX tower prefers rtx0.
    pub v41: bool,
    /// The bundled audio tower (weights, scratch), or why none runs.
    pub audio: Result<(u64, u64), String>,
}

impl Towers {
    /// A tower charged at its checkpoint bytes with a 512 MiB scratch, no audio.
    pub fn checkpoint(report: &PlanReport) -> Self {
        Self { name: "", vision: Ok((vision_source_bytes(report), 512 * MIB)), v41: false, audio: no_audio() }
    }
}

/// The checkpoint bytes of the vision tower (0 when absent or disabled).
pub fn vision_source_bytes(report: &PlanReport) -> u64 {
    report.components.iter().find(|c| c.component == Component::Vision).map_or(0, |c| c.bytes)
}

pub fn no_audio() -> Result<(u64, u64), String> {
    Err("checkpoint family has no bundled audio runtime".into())
}

/// The bundled FP32 audio tower's weights and its scratch at the longest clip.
pub fn fp32_audio_tower(checkpoint: &super::Checkpoint) -> Result<(u64, u64), String> {
    let plan = cuteafd_loader_io::media::audio_tower::AudioTowerPlan::from_snapshot(&checkpoint.snapshot,
        cuteafd_loader_io::media::audio_tower::AudioStorage::Fp32).map_err(|e| e.to_string())?;
    plan.scratch_bytes(cuteafd_loader_io::media::audio::MAX_CLIP_SAMPLES)
        .map(|scratch| (plan.weight_bytes(), scratch)).map_err(|e| e.to_string())
}

/// Qwen's resident tower at its image-token capacity (`QWEN_MAX_IMAGE_TOKENS` = 1024 for both
/// families), priced at each family's merger output width (`2048` for `qwen4_moe`, `2560` for
/// `qwen4` FlashNext) via the single shared Qwen encoder pricing.
pub fn qwen_towers(report: &PlanReport) -> Towers {
    use cuteafd_loader_placement::{placement::shared_helpers::qwen_vision_scratch_bytes, placement::shared_helpers::qwen_vision_weight_bytes, placement::shared_helpers::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH, placement::shared_helpers::QWEN4_MOE_VISION_OUTPUT_WIDTH};
    let source = vision_source_bytes(report);
    let vision = if source == 0 {
        Ok((0, 512 * MIB))
    } else {
        let hidden = report.spec.as_ref().map(|spec| spec.hidden);
        match (report.family.as_deref(), hidden) {
            (Some("qwen4_moe"), Some(QWEN4_MOE_VISION_OUTPUT_WIDTH)) => Ok((
                qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
                qwen_vision_scratch_bytes(
                    cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
                    QWEN4_MOE_VISION_OUTPUT_WIDTH,
                ),
            )),
            (Some("qwen4") | None, Some(QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH) | None) => Ok((
                qwen_vision_weight_bytes(QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH),
                qwen_vision_scratch_bytes(
                    cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
                    QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH,
                ),
            )),
            (family, hidden) => Err(format!(
                "unsupported Qwen vision tower geometry (family={family:?}, hidden={hidden:?})"
            )),
        }
    };
    Towers { name: "Qwen", vision, v41: false, audio: no_audio() }
}

/// Places the media towers beside a layout's devices: `kv` is each GPU's KV
/// target the tower must leave room for.
#[allow(clippy::too_many_arguments)]
pub fn resolve_encoder(report: &mut PlanReport, towers: &Towers, rtx: &mut [DeviceLayout],
    sparks: &mut [DeviceLayout], kv: &[u64], options: &LayoutOptions, notes: &mut Vec<String>) {
    use super::encoder::*;
    let (weights, scratch) = match &towers.vision {
        Ok(bytes) => *bytes,
        Err(reason) if report.vision != super::MediaMode::Off => {
            report.placement_supported = false;
            report.hints.push(super::Hint {
                what: format!("{} vision tower unavailable: {reason}", towers.name),
                how: "Use the qualified official BF16 tower geometry or explicitly use --vision=off.".into(),
            });
            notes.push(format!("vision Off: {reason}; 0 bytes admitted"));
            report.encoder = Some(EncoderPlacement {
                kind: EncoderKind::Off, weights: 0, scratch: 0, replicas: Vec::new(), reason: reason.clone(), shortfall: 0,
            });
            return;
        }
        Err(_) => (0, 0),
    };
    let hardware = EncoderHardware { v41: towers.v41,
        gpus: rtx.iter().enumerate().map(|(i,d)| EncoderGpuBudget { free_bytes: d.free_bytes().max(0) as u64, kv_target_bytes: kv.get(i).copied().unwrap_or(0) }).collect(),
        sparks: sparks.iter().map(|d| EncoderSparkBudget { rank: d.index as usize, host: format!("spark{}",d.index), idle: false,
            expert_bytes: d.items.iter().filter(|i| i.category == Category::Experts).map(|i| i.bytes).sum(), free_bytes: spark_encoder_headroom(d, options.spark_allocation_budget_bytes) }).collect() };
    let mut placement = encoder_placement(report.vision, &hardware, weights, scratch, options.vision_replicas);
    // Launch starts a Spark worker only for an expert rank and attaches the
    // encoder to that worker. No expert package means no worker to host it.
    let vision_only_spark = matches!(&placement.kind, EncoderKind::Off)
        && matches!(report.vision, super::MediaMode::Spark(_))
        && sparks.is_empty()
        && placement.reason == "requested Spark encoder/replicas unavailable";
    if vision_only_spark {
        placement.reason = "vision-only Spark workers are not supported; set VISION=rtx or RTX_EXPERT_LAYERS".into();
        placement.shortfall = 0;
    }
    let add = |d: &mut DeviceLayout| {
        d.items.push(Item::new(Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "BF16 + FP32 vectors", placement.weights, Basis::Formula));
        let spark_overhead = if hardware.v41 && d.kind == DeviceKind::Spark {
            super::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES
        } else { 0 };
        d.items.push(Item::new(Category::Workspace, "vision scratch", "resident", placement.scratch.saturating_sub(spark_overhead), Basis::Formula));
        if spark_overhead > 0 {
            d.items.push(Item::new(Category::Runtime, "vision CUDA overhead", "SM121 measured delta + margin", spark_overhead, Basis::Formula));
        }
    };
    match placement.kind {
        EncoderKind::Rtx { gpu } => add(&mut rtx[gpu]),
        EncoderKind::Spark { rank } => {
            for d in sparks.iter_mut().filter(|d| d.index as usize == rank || placement.replicas.contains(&(d.index as usize))) { add(d); }
        }
        EncoderKind::Off if matches!(report.vision, super::MediaMode::Rtx(_) | super::MediaMode::Spark(_)) => {
            report.placement_supported = false;
            let (what, how) = if vision_only_spark {
                (placement.reason.clone(), "Place the tower on an RTX with VISION=rtx, or keep expert layers on Sparks with RTX_EXPERT_LAYERS.".into())
            } else {
                (format!("requested vision placement unavailable: {}", placement.reason),
                    format!("Select an available encoder device with tower/scratch/KV headroom (shortfall {} bytes), or explicitly use --vision=off.", placement.shortfall))
            };
            report.hints.push(super::Hint { what, how });
        }
        EncoderKind::Off => {
            if let Some(c) = report.components.iter_mut().find(|c| c.component == Component::Vision)
                .filter(|c| c.status != Status::Unused) {
                report.disabled_media_bytes += c.bytes;
                c.bytes = 0;
                c.status = Status::Disabled;
            }
        }
        EncoderKind::SparkIdle { .. } => {},
    }
    notes.push(format!("vision {:?}: {}; {} bytes admitted; shortfall {} bytes", placement.kind, placement.reason, placement.admitted_bytes(), placement.shortfall));
    report.encoder = Some(placement);
    if report.audio == super::MediaMode::Off { return; }
    let (weights, scratch) = match &towers.audio {
        Ok(bytes) => *bytes,
        Err(reason) => {
            report.placement_supported = false;
            report.hints.push(super::Hint { what: format!("audio tower unavailable: {reason}"),
                how: "Use --audio off or add the bundled tensors/exporter".into() });
            report.audio_encoder = Some(EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
                replicas: vec![], shortfall: 0, reason: reason.clone() });
            return;
        }
    };
    // Vision was admitted first: audio sees its reservation and may choose another Spark.
    let hardware = EncoderHardware { v41: false,
        gpus: rtx.iter().enumerate().map(|(i,d)| EncoderGpuBudget { free_bytes: d.free_bytes().max(0) as u64,
            kv_target_bytes: kv.get(i).copied().unwrap_or(0) }).collect(),
        sparks: sparks.iter().map(|d| EncoderSparkBudget { rank: d.index as usize, host: format!("spark{}", d.index),
            idle: false, expert_bytes: d.items.iter().filter(|i| i.category == Category::Experts).map(|i| i.bytes).sum(),
            free_bytes: spark_encoder_headroom(d, options.spark_allocation_budget_bytes) }).collect() };
    let placement = encoder_placement(report.audio, &hardware, weights, scratch, 1);
    let add = |d: &mut DeviceLayout| {
        d.items.push(Item::new(Category::Weights, "audio tower", "FP32 native", placement.weights, Basis::Formula));
        d.items.push(Item::new(Category::Workspace, "audio scratch", "resident BLAS/FFT included", placement.scratch, Basis::Formula));
    };
    match placement.kind {
        EncoderKind::Rtx { gpu } => add(&mut rtx[gpu]),
        EncoderKind::Spark { rank } => { if let Some(d) = sparks.iter_mut().find(|d| d.index as usize == rank) { add(d); } },
        EncoderKind::Off if report.audio == super::MediaMode::Auto => {
            report.audio = super::MediaMode::Off;
            if let Some(c) = report.components.iter_mut().find(|c| c.component == Component::Audio) {
                report.disabled_media_bytes += c.bytes;
                c.bytes = 0;
                c.status = Status::Disabled;
            }
        }
        _ => {
            report.placement_supported = false;
            report.hints.push(super::Hint { what: format!("audio placement unavailable: {}", placement.reason),
                how: "Select an encoder with tower + scratch + guard headroom, or --audio off".into() });
        }
    }
    notes.push(format!("audio {:?}: {}; {} bytes admitted; shortfall {} bytes", placement.kind,
        placement.reason, placement.admitted_bytes(), placement.shortfall));
    report.audio_encoder = Some(placement);
}

pub fn mimo_scratch_bytes(width: u64) -> u64 {
    let n = 4096 * 4;
    [n*1280*4,n*1280*4,n*1280*2,n*1536*2,n*2048*2,n*512*2,n*512*2,n*2048*2,4096*width*2,
     4096*3072*4,4096*1280*4,4096*2*4608*4,4096*4608*2,4096*5120*4,4096*5120*2,4096*width*4,
     n*16*16*3,3*256*4,n*2*4,n*2*4,4096*4,4096*4,4*MIB].into_iter().map(|b| b.div_ceil(256)*256).sum()
}

/// Mirrors scratch_mistral (native/shared/cuda/vision_mistral.cuh) at `merged`
/// [IMG] rows of capacity: four patches each, chunked 4096-row staging, the AOT
/// attention LSE at its 16K capacity and the BLAS workspace. The output holds
/// the whole LM span (one marker row per merged row, at most 55).
pub fn mistral_scratch_bytes(merged: u64) -> u64 {
    let n = merged * 4;
    let span = merged + 55;
    [n*2048*4, n*2048*4, n*2048*2, n*588*2, n*2048*2, n*2048*2, n*2048*2, n*2048*2, span*6144*2,
     4096*6144*4, 4096*2048*4, 4096*12288*4, 4096*6144*2, 4096*6144*4, 4096*6144*2, 4096*6144*4,
     n*588, 3*256*4, n*2*4, 16384*16*4, 2*4, 4*MIB]
        .into_iter().map(|b| b.div_ceil(256)*256).sum()
}

#[test]
fn mistral_scratch_is_the_qualifier_figure() {
    // python/tools/qualify/mistral_large4/qualify-vision.py planner_scratch_bytes(), which
    // the hardware screen also asserts against cuteafd_vision_required.
    assert_eq!(mistral_scratch_bytes(55 * 55), 1_148_123_648);
}

/// Mirrors scratch_qwen, including fixed staging, LSE and the BLAS workspace (FlashNext 2560 width).
pub fn qwen_scratch_bytes(tokens: u64) -> u64 {
    cuteafd_loader_placement::placement::shared_helpers::qwen_vision_scratch_bytes(
        tokens,
        cuteafd_loader_placement::placement::shared_helpers::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH,
    )
}

/// Resolve the serving representation, not the inventory's target-only defaults.
pub fn selected_host_geometry(report: &mut PlanReport, options: &LayoutOptions, checkpoint: &super::Checkpoint,
    model: &dyn super::FamilyModel, input: &super::PlanInput)
    -> anyhow::Result<(cuteafd_core::prefix::HostCacheGeometry, u64, u64)> {
    use anyhow::{Context, ensure};
    use cuteafd_loader_placement::serving_capacity::{CacheOptions, KvPlacement};
    let family = input.family().context("missing host cache family")?;
    let id = family.id();
    if let Some(override_geo) = family.host_cache_geometry(report, options, checkpoint) {
        return override_geo;
    }
    let policy = ShapePolicy {
        context: if matches!(id, "mimo_v2" | "deepseek_v41") { ContextPolicy::Checkpoint }
            else { ContextPolicy::ManifestBounded },
        prefill_rows: (id == "deepseek_v41").then_some(2048),
        all_native_stages: id == "deepseek_v4",
    };
    let admitted_rows = report.prefill_span_rows;
    let shape = Shape::resolve(input, report, model, &mut options.clone(), policy);
    report.prefill_span_rows = admitted_rows;
    let ranks = if id == "deepseek_v41" || options.head_split { options.rtx_bytes.len().clamp(1, 2) } else { 1 };
    let selected = CacheOptions { coordinator_ranks: ranks,
        attention_placement: Some(report.attention_placement),
        native_mtp_layers: if matches!(id, "deepseek_v4" | "qwen4" | "qwen4_moe") { shape.native_layers } else { 0 },
        mimo_kv: cuteafd_loader_placement::family_options::MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv },
        minimax_kv: options.minimax_kv, dense_qwen_kv: options.dense_qwen_kv, qwen_kv: options.qwen_kv, mla_kv: options.mla_kv,
        hy4_flash_kv: options.hy4_flash_kv, step5_kv: options.step5_kv, muse_kv: options.muse_kv, ergo_kv: options.ergo_kv,
        glimmer_kv: options.glimmer_kv,
        prefill_rows: report.prefill_unit_rows.unwrap_or(admitted_rows.unwrap_or(shape.prefill_rows)),
        prefill_span_rows: admitted_rows.unwrap_or(0),
        glmf_index: options.glmf_index, kda_state: options.kda_state,
        decode_rows: u64::from(options.decode_rows), ..Default::default() };
    // Qwen's dual-owner layout partitions whole layers. Its host snapshot
    // concatenates those owners, so its aggregate is the single-owner geometry.
    let cache = if let Some(placed) = family.placed_cache_geometry(checkpoint, options, report.attention_placement, ranks) {
        placed?
    } else {
        model.cache_geometry(if matches!(id, "qwen4" | "qwen4_moe") { CacheOptions { coordinator_ranks: 1, ..selected } }
            else { selected })?.context("host cache layout unavailable")?
    };
    ensure!(!cache.ranks.is_empty(), "host cache has no owners");
    let pages = if cache.placement == KvPlacement::Replicated { &cache.ranks[..1] } else { &cache.ranks[..] };
    let page_bytes = pages.iter().try_fold(0u64, |n, r| n.checked_add(r.persistent_unit_bytes))
        .context("host cache pages overflow")?;
    // V4 stores the lead's complete mark once, then publishes its backbone prefix
    // to the peer. Other families retain distinct per-owner positional state.
    let marks = if id == "deepseek_v4" { &cache.ranks[..1] } else { &cache.ranks[..] };
    let mut mark_bytes = marks.iter().try_fold(0u64, |n, r| n.checked_add(r.retained_mark_bytes))
        .context("host cache marks overflow")?;
    if id == "deepseek_v41" && shape.native_layers > 0 {
        ensure!(shape.native_layers == 3, "V4.1 dSpark retains all three stages");
        mark_bytes = mark_bytes.checked_add(3 * 128 * 528).context("dSpark mark overflow")?;
    }
    let mut context = if id == "kimi_k3" && options.context_tokens == 0 {
        shape.context_tokens.min(report.memory_layout.as_ref().map_or(shape.context_tokens, |memory| memory.pool_tokens))
    } else { shape.context_tokens };
    if id == "kimi_k3" {
        if let Some(snapshot) = &options.kimi_drafter_snapshot {
            let draft = crate::formats::dflash::MlaDflashConfig::read(snapshot)?;
            // Window marks retain the drafter's own records, not the target's.
            let windows = draft.paged_cache_layout(1, usize::try_from(context)?,
                usize::try_from(context)?, options.kimi_mla_draft_kv)?.window_bytes;
            mark_bytes = mark_bytes.checked_add(windows).context("Kimi draft mark overflow")?;
        }
    }
    let family_draft = family.host_draft_mark_bytes(checkpoint, options, context)?;
    if family_draft > 0 {
        mark_bytes = mark_bytes.checked_add(family_draft).context("family draft mark overflow")?;
    }
    if id == "deepseek_v4" && options.context_tokens == 0 {
        if let Some(memory) = &report.memory_layout {
            if memory.pool_tokens < context { context = memory.pool_tokens.saturating_sub(256); }
        }
    }
    Ok((cuteafd_core::prefix::HostCacheGeometry { unit_rows: cache.logical_unit_rows,
        page_bytes, mark_bytes, draft_bytes: 0, draft_page_bytes: 0 }, context, shape.concurrency))
}

/// Offline host owners are future allocations, unlike the runtime's live pinned
/// ledger. The OS sample excludes external consumers, not this unstarted server.
/// One V4.1 Engram row as the row cache stores it (weight then scale bytes),
/// from a validated FITQ 2.0 manifest when present, else from the checkpoint's
/// tensor headers (264 FP8/strided, 258 FITQ 2.0 int8row, 194 FITQ 2.0 fq6, 144 NVFP4).
pub fn engram_row_bytes(checkpoint: &super::Checkpoint) -> anyhow::Result<usize> {
    let headers: Vec<_> = checkpoint.tensors.iter().map(|tensor| &tensor.meta).collect();
    cuteafd_loader_placement::placement::shared_helpers::engram_row_bytes_for_checkpoint(
        &headers,
        checkpoint.view.as_ref().and_then(|view| view.fitq2()),
    )
}

#[derive(Clone, Copy)]
pub enum HostMemorySample { Raw, BeforeProcess }

/// One planner probe boundary. Keep legacy raw samples distinct from recipes
/// charging the whole process envelope; harmonizing that policy is #2178.
pub fn planner_host_memory(memory: Option<(u64, u64)>, sample: HostMemorySample) -> anyhow::Result<(u64, u64)> {
    let _ = sample;
    match memory {
        Some(memory) => Ok(memory),
        None => {
            #[cfg(test)]
            panic!("planner tests must inject LayoutOptions.host_memory");
            #[cfg(not(test))]
            match sample {
                HostMemorySample::Raw => cuteafd_loader_io::formats::mapped_preload::host_memory(),
                HostMemorySample::BeforeProcess => cuteafd_loader_io::formats::mapped_preload::host_memory_before_process(),
            }
        }
    }
}

/// Host capacity for a recipe that charges its whole-process envelope.
pub fn recipe_host_memory(options: &LayoutOptions) -> anyhow::Result<(u64, u64)> {
    planner_host_memory(options.host_memory, HostMemorySample::BeforeProcess)
}

/// Coordinator host Spark transport: registered rings, egress request slots
/// and the host-mode intake upper bound, for `ranks` Spark ranks.
pub fn spark_host_transport(report: &PlanReport, options: &LayoutOptions, input: &super::PlanInput,
    native: bool, unit_rows: u64, intake_rows: u64, lanes: u64) -> anyhow::Result<[u64; 3]> {
    use anyhow::Context;
    use cuteafd_core::ExpertGeometry;
    let checkpoint = input.checkpoint();
    let spec = report.spec.as_ref().context("Spark host transport without a model spec")?;
    let family = report.family.as_deref().unwrap_or("");
    let moe = spec.moe.as_ref().context("Spark layout without MoE geometry")?;
    let mut geometry = ExpertGeometry::from_wire_dims(u32::try_from(spec.hidden)?, u32::try_from(moe.experts)?,
        u32::try_from(moe.top_k)?, u32::try_from(moe.intermediate)?, u32::try_from(spec.layers.len())?);
    if family == "hy4" {
        geometry.activation = cuteafd_core::ExpertActivation::SiluClamp10;
    }
    let v4_decode = (family == "deepseek_v4").then(|| {
        let base = options.workspace_manifest.as_deref().or_else(|| {
            let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
            path.is_file().then_some(path)
        }).and_then(|path| input.manifest(path).ok())
            .and_then(|manifest| manifest["capacities"]["decode_rows"].as_u64()).unwrap_or(64);
        let requested = if options.decode_rows > 64 { 128 } else { base };
        input.expert_catalog().ok()
            .and_then(|catalog| super::spark_executions::SparkBackend::for_catalog(catalog).ok())
            .map_or(requested, |backend| u64::from(backend.decode_handoff_rows(requested as u32)))
    });
    let endpoints = if family == "deepseek_v41" { v41_spark_endpoints(options.decode_lanes) }
        else { spark_endpoints(family, lanes) };
    cuteafd_loader_placement::serving_capacity::spark_host_transport(geometry, endpoints, report.spark_ranks,
        native, if family == "qwen4" { !native && checkpoint.spark_input_is_bf16() } else { native },
        !native && checkpoint.spark_input_is_bf16(), unit_rows, intake_rows,
        options.prefill_waves, v4_decode)
}

pub fn charge_host(report: &mut PlanReport, options: &LayoutOptions, input: &super::PlanInput, native: bool) -> anyhow::Result<()> {
    let checkpoint = input.checkpoint();
    use anyhow::{Context, ensure};
    use cuteafd_core::memory_layout::{HostLayout, ItemLifetime, host_logits_bytes};
    let Some(spec) = report.spec.as_ref() else { return Ok(()) };
    let family = report.family.as_deref().unwrap_or("");
    let (total, available) = planner_host_memory(options.host_memory, HostMemorySample::Raw)?;
    // Native plans keep only coordinator devices in their memory layout.
    let ranks = report.spark_ranks;
    let rows = report.prefill_span_rows.unwrap_or(options.prefill_rows.max(4096));
    // Scoring retains the span; wire/router scratch serves one explicit unit.
    // The live return slots alone multiply by the number of waves.
    ensure!(ranks == 0 || options.prefill_unit_rows.is_some(),
        "{family} Spark host admission requires family-resolved prefill_unit_rows (span {rows}, waves {})",
        options.prefill_waves);
    let unit_rows = options.prefill_unit_rows.unwrap_or(rows);
    let intake_rows = if options.prefill_waves == 1 {
        ensure!(ranks == 0 || (1..=4096).contains(&unit_rows),
            "{family} Spark host admission needs prefill_unit_rows in 1..=4096, got {unit_rows}");
        unit_rows
    } else {
        cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows, waves: options.prefill_waves }.validate()?.slot_rows()
    };
    let lanes = match report.prefill_transports {
        Some(transports) => transports,
        None => match family {
            "glm5_flash" => u64::from(ranks > 0),
            "mimo_v2" => u64::from(ranks > 0),
            _ => 1,
        },
    };
    report.prefill_transports = Some(lanes);
    let hidden = spec.hidden as u64;
    let topk = spec.moe.as_ref().map_or(0, |m| m.top_k as u64);
    let mut items = Vec::new();
    let mut push = |category, group: &str, format: &str, bytes, basis| {
        items.push(Item::new(category, group, format, bytes, basis)
            .with_lifetime(ItemLifetime::PostReadyReserve));
    };
        if family == "ernie55_flash" {
            for (id, &bytes) in report.bytes_by_owner.iter().filter(|(id, _)| id.starts_with("ernie55_flash.spark.")) {
                push(Category::Transport, id, "pinned receive candidate", bytes, Basis::Exact);
            }
            for (id, &bytes) in report.bytes_by_owner.iter().filter(|(id, _)| id.starts_with("ernie55_flash.host.")) {
                let category = if id.starts_with("ernie55_flash.host.selector.next.sampler.") {
                    Category::Workspace
                } else { Category::Staging };
                push(category, id, "pinned", bytes, Basis::Exact);
            }
        } else if let Some(host) = (ranks > 0).then(|| input.family().and_then(|f| f.host_spark_transport(report, options, checkpoint, ranks))).flatten() {
            let host = host?;
            push(Category::Transport, "transport/rdma-rings", "registered", host[0], Basis::Exact);
            push(Category::Transport, "transport/egress", "registered request slots", host[1], Basis::Exact);
            push(Category::Transport, "spark-intake", "host-mode upper bound", host[2], Basis::Estimated);
        } else if ranks > 0 {
            let host = spark_host_transport(report, options, input, native, unit_rows, intake_rows, lanes)?;
            push(Category::Transport, "transport/rdma-rings", "registered", host[0], Basis::Formula);
            push(Category::Transport, "transport/egress", "registered request slots", host[1], Basis::Formula);
            // Host-mode intake is the upper bound; auto/GPU landing can use less.
            push(Category::Transport, "spark-intake", "host-mode upper bound", host[2], Basis::Estimated);
        }
        let work_rows = unit_rows.checked_mul(lanes).and_then(|n| n.checked_add(64)).context("host workspace rows overflow")?;
        if !matches!(family, "qwen4" | "muse_spark" | "ernie55_flash") {
            let router = work_rows.checked_mul(hidden.checked_mul(2).and_then(|n| n.checked_add(topk * 8))
                .context("host routing stride overflow")?).context("host routing workspace overflow")?;
            push(Category::Workspace, "workspace/router", "BF16 upper bound", router, Basis::Estimated);
        }
        let mut staging = work_rows.checked_mul(hidden).and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(2 << 20)).context("host staging overflow")?;
        if let Some(custom_staging) = input.family().and_then(|f| f.host_staging_bytes(report, options, checkpoint, unit_rows, ranks)) {
            staging = custom_staging?;
        }
        if !matches!(family, "muse_spark" | "ernie55_flash") {
            push(Category::Staging, "staging/tables-and-sync", "row metadata", staging,
                if family == "qwen4" { Basis::Formula } else { Basis::Estimated });
        }



    if family == "deepseek_v41" {
        let shape = cuteafd_loader_placement::families::deepseek_v41::engram_gather::EngramStagingShape::new(usize::try_from(unit_rows)?,
            usize::try_from(report.prefill_waves.unwrap_or(options.prefill_waves))?, options.decode_lanes)?;
        push(Category::Staging, "v41/engram-prefill", "pinned payload + pageable sort tuples",
            shape.host_resident_bytes() as u64, Basis::Formula);
        push(Category::Staging, "v41/engram-decode", "pinned payload + pageable sort tuples",
            shape.decode_host_resident_bytes() as u64, Basis::Formula);
        push(Category::Workspace, "v41/engram-prefill-worker", "preparer + two finishers",
            shape.host_workspace_bytes() as u64, Basis::Formula);
        push(Category::Workspace, "v41/engram-decode-worker", "preparer + two finishers",
            shape.decode_host_workspace_bytes() as u64, Basis::Formula);
        push(Category::Workspace, "v41/engram-row-cache", "two layers' bounded row caches",
            shape.cache_bytes(engram_row_bytes(checkpoint)?) as u64, Basis::Formula);
    }

    let score_rows = if family == "deepseek_v41" { rows.max(256) }
        else if family == "ernie55_flash" { u64::from(report.decode_rows) } else { 64 };
    // ERNIE streams selected rows through one physical head; the allocating
    // fit's stage extent covers at least this head capacity.
    let score_lane_rows = if family == "ernie55_flash" { rows.max(score_rows) } else { rows };
    let logits = host_logits_bytes(score_rows, score_lane_rows, spec.vocab as u64).context("host logits overflow")?;
    push(Category::Workspace, "scoring/full-logits", "FP32", logits, Basis::Formula);
    if family == "qwen4" {
        // Decode and prefill arenas coexist on each owner. A peer may need
        // fewer output rows; charge the all-owner upper bound.
        let pinned_rows = 64u64.checked_add(1)
            .and_then(|n| n.checked_mul(options.rtx_bytes.len() as u64))
            .context("Qwen pinned logits rows overflow")?;
        let pinned = host_logits_bytes(pinned_rows, pinned_rows, spec.vocab as u64)
            .context("Qwen pinned logits overflow")?;
        push(Category::Workspace, "workspace/logits-host", "FP32 all-owner upper bound", pinned, Basis::Estimated);
    }
    if options.host_embedding || report.memory_layout.as_ref().is_some_and(|m|
        m.notes.iter().any(|n| n.starts_with("embedding placement: host"))) {
        let bytes = report.components.iter().filter(|c| c.component == Component::Embedding)
            .try_fold(0u64, |n, c| n.checked_add(c.bytes)).context("host embedding overflow")?;
        push(Category::Embedding, "embedding", "checkpoint", bytes, Basis::Exact);
    }
    let reactor = cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(report.mapped_placement.mapped);
    if reactor > 0 {
        push(Category::Workspace, "workspace/table-read-reactor", "process-wide", reactor as u64, Basis::Formula);
    }
    push(Category::Tables, "mapped-tables/preloaded", "checkpoint", report.mapped_placement.preloaded_bytes, Basis::Exact);
    let media_cache_loaded = input.family()
        .is_some_and(|family| family.media_cache_headroom())
        && [&report.encoder, &report.audio_encoder].iter()
            .any(|encoder| encoder.as_ref().is_some_and(|encoder|
                encoder.kind != super::encoder::EncoderKind::Off));
    if media_cache_loaded {
        let media = options.media_cache_bytes.unwrap_or((8u64 << 30).min(total / 20));
        push(Category::Embedding, "media/embedding-cache", "host quota", media, Basis::Formula);
    }
    let tier_disabled = options.rtx_bytes.len() > 1 && family == "deepseek_v4"
        && report.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Heads;
    let family = family.to_owned();
    let cache = if options.mimo_prefix_entries == 0 || tier_disabled || options.host_cache_bytes == Some(0) { 0 } else {
        let resolved = input.family_model().map_err(anyhow::Error::from).and_then(|model|
            selected_host_geometry(report, options, checkpoint, model, input)).and_then(|(geometry, context, concurrency)| {
            let chunk = geometry.chunk_bytes();
            let bytes = geometry.resolve(options.host_cache_bytes, context, concurrency, total, chunk)
                .map_err(|error| match error {
                    cuteafd_core::prefix::HostCacheQuotaError::InvalidGeometry => anyhow::anyhow!(
                        "invalid host snapshot geometry {geometry:?}, context {context}, concurrency {concurrency}: {error}"
                    ),
                    other => anyhow::Error::new(other),
                })?;
            if bytes == 0 {
                return Ok::<_, anyhow::Error>(0);
            }
            if let Some(f) = input.family() {
                f.validate_host_quota(geometry, bytes, geometry.unit_rows.min(context))?;
            }
            let max = geometry.conversations(bytes, context, chunk.min(bytes));
            let short = geometry.conversations(bytes, 50_000, chunk.min(bytes));
            if let Some(memory) = &mut report.memory_layout {
                memory.notes.push(format!("host prefix: {} B per mark; {} conversations at max context, {} at 50K (two marks each)",
                    geometry.mark_bytes, max, short));
                if short < concurrency + 4 {
                    memory.notes.push(format!("WARNING: host prefix 50K capacity {short} is below concurrency+4 ({})", concurrency + 4));
                }
            }
            Ok::<_, anyhow::Error>(bytes)
        });
        match resolved {
            Ok(bytes) => bytes,
            Err(error) => {
                report.fits = false;
                report.placement_supported = false;
                let (what, how) = match error.chain().find_map(|cause| cause.downcast_ref::<cuteafd_core::prefix::HostCacheQuotaError>()) {
                    Some(cuteafd_core::prefix::HostCacheQuotaError::TooSmall { min_bytes, .. }) => (
                        format!("{family} host prefix cache refused: {error:#}"),
                        format!("Set HOST_CACHE_BYTES to at least {}, or to 0 to turn it off.",
                            cuteafd_core::prefix::format_host_cache_bytes(*min_bytes)),
                    ),
                    _ => (
                        format!("{family} host prefix cache unsupported (requested {}): {error:#}",
                            options.host_cache_bytes.map_or_else(|| "auto bytes".into(), |n| format!("{n} bytes"))),
                        "Add exact retained page and mark geometry and a host restore implementation for this family/shape, or disable the host tier with --host-cache-bytes 0.".into(),
                    ),
                };
                report.hints.push(super::Hint { what, how });
                options.host_cache_bytes.unwrap_or(0)
            }
        }
    };
    if let Some(f) = input.family() {
        f.host_extra_items(report, options, checkpoint, unit_rows, &mut items)?;
    }
    let host = HostLayout::new(total, available, cuteafd_loader_placement::placement::reserve::host(total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR), cache, items)
        .context("coordinator host total overflow")?;
    ensure!(host.total_bytes > 0, "coordinator host memory is zero");
    report.host_budget_bytes = cache;
    if host.shortfall_bytes > 0 {
        report.fits = false;
        report.hints.push(super::Hint { what: format!("{family} coordinator host memory shortfall {} bytes: prefix cache {}, other consumers {}, reserve {}, available {}",
            host.shortfall_bytes, cache, host.deferred_bytes, host.reserve_bytes, available),
            how: "Reduce --host-cache-bytes or the scoring/transport shape, or free host memory.".into() });
    }
    report.host_ledger = Some(host);
    Ok(())
}

#[cfg(test)]
mod spark_capacity_tests {
    use super::*;

    #[test]
    fn measured_rank_capacities_reach_solver_and_explicit_cap_wins() {
        use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::Location};
        let mut options = LayoutOptions::default();
        options.spark_rank_bytes = vec![121_300_648 * 1024, 121_171_588 * 1024];
        let mut budgets = (0..2).map(|rank| Budget { id: format!("spark{rank}"),
            locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
            physical_bytes: 1, logical_bytes: 1, headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false },
        }).collect::<Vec<_>>();
        options.apply_spark_capacities(&mut budgets);
        assert_eq!(budgets.iter().map(|budget| budget.physical_bytes).collect::<Vec<_>>(), options.spark_rank_bytes);
        assert_eq!(options.spark_capacity(2), 0, "unknown rank fails closed");
        options.spark_allocation_budget_bytes = Some(82 << 30);
        options.apply_spark_capacities(&mut budgets);
        assert!(budgets.iter().all(|budget| budget.physical_bytes == 82 << 30 && budget.logical_bytes == 82 << 30));
        assert_eq!(options.spark_capacity(7), 82 << 30);
    }

    #[test]
    fn plan_spark_kv_tier_rejects_ranks_above_max_spark_world() {
        use cuteafd_core::remote_arena::KvBankPage;
        use cuteafd_loader_placement::placement::planner::{
            Baseline, Budget, Context, Decisions, Device, Domain, Facts, Location, Operation,
            PhaseOrder, Pin, PrefillShape, Request, ResolvedPlan,
        };

        let budgets: Vec<Budget> = (0..cuteafd_core::MAX_SPARK_WORLD)
            .map(|rank| Budget {
                id: format!("spark{rank}"),
                locations: vec![Location {
                    device: Device::Spark(rank as u8),
                    domain: Domain::Managed,
                }],
                physical_bytes: 16 << 30,
                logical_bytes: 16 << 30,
                headroom: 0,
                baseline: Baseline::Forecast {
                    occupied: 0,
                    source: "test".into(),
                    assumed: false,
                },
            })
            .collect();
        let solved = ResolvedPlan {
            pool_policy: None,
            encoder_diagnostics: Vec::new(),
            request: Request {
                context: Context::automatic(8192),
                pool: Pin::Auto,
                onboard: Pin::Auto,
                prefill: Pin::Auto,
                operation: Operation::Serving,
                resident_weight_limit: None,
                spark_reply_formats: Default::default(),
            },
            decisions: Decisions {
                attention: Vec::new(),
                onboard_layers: Vec::new(),
                expert_homes: Default::default(),
                embedding: None,
                draft_home: None,
                draft_traffic_bytes_per_cycle: 0,
                head_home: None,
                intake_home: None,
                encoder: None,
                prefill: PrefillShape { rows: 2048, waves: 1 },
                lanes: 1,
                spark_reply_formats: None,
            },
            pool_tokens: 8192,
            pool_page_rows: 64,
            budgets,
            facts: Facts {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                resident_weights: Vec::new(),
                allocations: Vec::new(),
                deferred: Vec::new(),
                sequential: Vec::new(),
                reservations: Vec::new(),
                allowances: Vec::new(),
                driver_page_tables: Vec::new(),
                allocation_granularity: Vec::new(),
            },
            phases: Vec::new(),
        };
        let components = [(
            4u32,
            KvBankPage {
                page_bytes: 64 * 656,
                records_per_page: 64,
                record_bytes: 656,
                format_version: 1,
                bms: None,
            },
        )];

        assert!(
            plan_spark_kv_tier_for_solved(&solved, 0, 64, &components, Some(4096)).is_err(),
            "ranks == 0 must fail closed"
        );
        for bad_ranks in [cuteafd_core::MAX_SPARK_WORLD + 1, 256, 257] {
            let err = plan_spark_kv_tier_for_solved(
                &solved,
                bad_ranks,
                64,
                &components,
                Some(4096),
            )
            .expect_err("ranks > MAX_SPARK_WORLD must fail closed without u8 wraparound");
            assert!(
                format!("{err:#}").contains("MAX_SPARK_WORLD"),
                "unexpected error for ranks={bad_ranks}: {err:#}"
            );
        }

        let ok = plan_spark_kv_tier_for_solved(&solved, 2, 64, &components, Some(4096))
            .expect("valid Spark rank count must plan cleanly");
        assert!(ok.per_rank_arena_bytes > 0);
        assert_eq!(ok.spark_plan.per_rank_accounting.other_bytes(), 0);
    }

    #[test]
    fn layout_options_keeps_draft_auto_follows_per_family_kv_tier_policy() {
        use cuteafd_core::prefix::{KvTierPlanMode, PrefixDraft};
        let mut opts = LayoutOptions::default();
        opts.prefix_draft = PrefixDraft::Auto;
        opts.kv_tier = KvTierPlanMode::Off;
        assert!(opts.keeps_draft("qwen4_moe"));
        assert!(opts.keeps_draft("lfm3"));

        for mode in [
            KvTierPlanMode::Spark,
            KvTierPlanMode::SparkDdr5,
            KvTierPlanMode::HostDdr5,
        ] {
            opts.kv_tier = mode;
            opts.host_cache_bytes = None;
            opts.prefix_draft = PrefixDraft::Auto;
            assert!(
                !opts.keeps_draft("qwen4_moe"),
                "plan LayoutOptions::keeps_draft must treat Qwen4 PREFIX_DRAFT=auto as off under KV_TIER={mode:?}"
            );
            assert!(
                opts.keeps_draft("lfm3"),
                "plan LayoutOptions::keeps_draft must keep LFM3 PREFIX_DRAFT=auto enabled under KV_TIER={mode:?}"
            );
            opts.host_cache_bytes = Some(0);
            assert!(
                !opts.keeps_draft("lfm3"),
                "LFM3 PREFIX_DRAFT=auto must still resolve off when HOST_CACHE_BYTES=0"
            );
            opts.host_cache_bytes = None;
            opts.prefix_draft = PrefixDraft::On;
            assert!(
                opts.keeps_draft("qwen4_moe"),
                "explicit PREFIX_DRAFT=on must remain true so plan validation fails closed"
            );
            assert!(opts.keeps_draft("lfm3"));
            opts.prefix_draft = PrefixDraft::Off;
            assert!(!opts.keeps_draft("qwen4_moe"));
            assert!(!opts.keeps_draft("lfm3"));
        }
    }
}
