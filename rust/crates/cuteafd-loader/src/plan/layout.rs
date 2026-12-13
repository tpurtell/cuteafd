//! Planner layout core: the options every family adapter reads and the
//! family-neutral pieces they share (step shape, runtime item, media towers,
//! Spark rank devices and their selected I/O). Each family lays itself out in
//! its own adapter under `layout/` (`FamilyModel::placement`), solving the
//! same placement request its runtime admits.
use super::{Component, ExpertPlacement, Owner, PlanReport, Status};
use crate::serving_capacity::Exl3Epilogue;
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};

pub(crate) mod deepseek_v4;
pub(crate) mod glm5_flash;
pub(crate) mod v41;
pub(crate) mod mimo;
pub mod glm5;
pub(crate) mod qwen;
pub(crate) mod spark_slots;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
// 2026-10-07 SM120/SM121 resident ledger at the fixed 4096-image-token capacity:
// native scratch_glm's aligned arenas, including its dedicated 4 MiB BLAS workspace.
const GLM_FLASH_ENCODER_SCRATCH_BYTES: u64 = 791_907_584;

/// The hardware and serving shape to lay out.
#[derive(Debug, Clone)]
pub struct LayoutOptions {
    pub lfm3_kv: crate::families::lfm3::cache::KvFormats,
    /// Charge shared route telemetry on the canonical coordinator rank.
    pub expert_usage: bool,
    /// Qualified MiniMax split-wire selection; explicit None remains a typed refusal.
    pub minimax_split_wire: Option<crate::families::minimax_m3::execution::WirePrecision>,
    /// None sizes full-context KV for concurrency + 4, capped at min(32 GiB, 25% host RAM).
    /// Explicit bytes bypass both; Some(0) disables the host tier.
    pub host_cache_bytes: Option<u64>,
    /// Retained-prefix host tier placement (`--host-cache-placement`, `HOST_CACHE_PLACEMENT`).
    pub host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
    /// V4.1 Engram table placement (`--engram-placement`, `ENGRAM_PLACEMENT`).
    pub engram_placement: cuteafd_core::remote_arena::EngramPlacementMode,
    /// V4.1 Engram background page-cache warm (`--engram-warm`, `ENGRAM_WARM`).
    pub engram_warm: bool,
    /// Shared requested reply policy. Omission preserves Muse NVFP4/combined BF16.
    pub spark_reply_formats: cuteafd_core::spark_reply::SparkReplyFormats,
    /// None selects min(8 GiB, 5% host total) when a supported media tower is loaded.
    pub media_cache_bytes: Option<u64>,
    /// Deterministic host/cgroup sample for offline inventory tests.
    pub host_memory: Option<(u64, u64)>,
    /// A tensor-only inventory pass (no `--layout`): no host admission.
    pub inventory: bool,
    /// Usable bytes of each coordinator GPU (1 or 2).
    pub rtx_bytes: Vec<u64>,
    /// Number of Spark vision tower replicas (default one).
    pub vision_replicas: usize,
    /// One mapped pinned token embedding instead of a device allocation.
    pub host_embedding: bool,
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
    pub bf16_target_head: crate::placement::planner::serving::BlasHead,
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
    /// Native EXLR8 trellis prefill activations: A8 also charges every prefill lane's MX8 records.
    pub exlr8_prefill_activations: crate::plan::exlr8::PrefillActivations,
    /// Preserve explicit selection separately from the family's automatic rule.
    pub exlr8_prefill_pin: Option<crate::plan::exlr8::PrefillActivations>,
    /// Resolved per-lane verify-row budget (`DECODE_ROWS` / `--decode-rows`, default 64).
    pub decode_rows: u32,
    /// Loaded projection/head formats; defaults match the launcher.
    pub glmf_representation: crate::families::glm5_flash::resident::GlmfRepresentation,
    /// Recurrent state precision, including active slots, prefix marks and program scratch.
    pub glmf_kda_state: crate::serving_capacity::GlmfKdaState,
    /// FITQ dense prefill precision (`FITQ_PREFILL`): `int8` charges the A8 prefill scratch.
    pub fitq_prefill: crate::plan::fitq_prefill::Policy,
    /// Expanded KDA head-split prefill; the launcher enables it.
    pub glmf_prefill_expanded: bool,
    /// GLM Flash index storage; a head split keeps the token keys, as serving does.
    pub glmf_index: crate::serving_capacity::GlmfIndexCache,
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
    /// Qwen4 MoE's external DFlash2 drafter (opt-in, one RTX, instead of native MTP), charged
    /// from its own config on the coordinator.
    pub qwen4_moe_drafter_snapshot: Option<std::path::PathBuf>,
    /// Presence explicitly selects warm retained DFlash2 marks in a trusted HF cache.
    pub qwen4_moe_warm_hf_home: Option<std::path::PathBuf>,
    /// Resolved only by the QwenMoe recipe; reused by generic host reporting.
    pub qwen4_moe_warm_admission: Option<crate::families::qwen4::draft_prefix::WarmAdmission>,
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
    /// MiMo's and GLM 5.3 Flash's retained snapshots per bank and device mark budget, matching
    /// serving.
    pub mimo_prefix_entries: u64,
    pub mimo_prefix_mark_bytes: u64,
    /// Retain warm external MiMo drafter context with prefix marks (candidate opt-in).
    pub mimo_prefix_draft: bool,
    /// MiMo target rings (zero derives concurrency).
    pub mimo_rings: u64,
    /// Sliding/native-MTP ring storage, independent of the full-attention pool.
    pub mimo_swa_kv: cuteafd_core::MimoServingKvLayout,
    pub mimo_full_kv: cuteafd_core::MimoServingKvLayout,
    /// MiMo Spark activation format, matching serving's --expert-input.
    pub mimo_expert_input: crate::families::mimo_v2::MimoExpertInput,
    /// Drafter batch override; absent uses the family serving default.
    pub draft_sequences: Option<u64>,
    /// DeepSeek V4/V4.1 dSpark expert halves on both coordinator GPUs.
    pub tp2_dspark_experts: bool,
    /// External DFlash attention/FFN split over the two target ranks.
    pub tp2_dflash: bool,
    pub glmf_draft_representation: crate::families::glm5::draft_representation::GlmDraftRepresentation,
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
    /// Kimi MLA DFlash2 drafter ring records (`DRAFT_KV_CACHE`; its block dSpark takes
    /// `draft_kv_cache` planes), independent of the target's `mla_kv`.
    pub kimi_mla_draft_kv: cuteafd_core::MlaKvLayout,
    /// Hy4-flash DSA and SWA-512 ring records (`MLA_KV_CACHE` and `SWA_KV_CACHE`, default `i8`/`i8`).
    pub hy4_flash_kv: crate::families::hy4_flash::records::KvFormats,
    pub draft_context_window: usize,
    /// Explicit MiMo DFlash context arena; does not widen its draft batch.
    pub draft_context_slots: Option<u64>,
    /// Coordinator decode/verify CUDA graphs (`--decode-graphs`, `DECODE_GRAPHS`;
    /// engine default on for every family). Off charges no graph reserve.
    pub decode_graphs: bool,
    /// Requested zero-waste decode-graph bucket mode (`--decode-graph-buckets`,
    /// `DECODE_GRAPH_BUCKETS`; default `auto`). V4.1 and GLM 5.3 / Mistral Large 4
    /// charge the graph working set of the mode their engines resolve this to.
    pub decode_graph_buckets: crate::serving_capacity::decode_graph_buckets::BucketsMode,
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
    /// Resident native drafter stages (zero disables optional native MTP).
    pub native_mtp_layers: usize,
    /// Qwen full-attention record format; index keys remain BF16.
    pub minimax_kv: cuteafd_ffi::minimax_m3::KvLayout,
    pub dense_qwen_kv: cuteafd_core::GqaRowServingLayout,
    pub qwen_kv: cuteafd_core::GqaRowServingLayout,
    pub step5_kv: crate::serving_capacity::step5::Step5KvFormats,
    pub muse_kv: crate::families::muse_spark::cache::MuseKvFormats,
    pub ergo_kv: crate::families::ergo::cache::ErgoKvFormats,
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
    pub qwen_representation: crate::families::qwen4::resident::Qwen4Representation,
    /// Qwen immutable attention scratch override.
    pub qwen_attention_plan_rows: Option<usize>,
    /// Families on the shared solver (V4): the `--rtx-expert-layers`
    /// spelling (`auto|all|N`), resolved against the checkpoint's routed-expert
    /// layer count by each family. A fixed onboard makes the KV pool the
    /// output. `None` takes the family default.
    pub onboard: Option<crate::placement::OnboardSetting>,
    /// V4: force FP32 FFN exchange payloads for prefill as well as TP2 decode.
    pub exchange_f32: bool,
    /// GLM Flash KDA partials and their peer payloads use FP32.
    pub glmf_kda_fp32_partials: bool,
    /// Matching image's PROGRAMS.json for exact V4 workspace geometry.
    pub workspace_manifest: Option<std::path::PathBuf>,
    /// Per-GPU budget for resident weights (`--coordinator-weight-budget-gib`).
    pub weight_budget_bytes: u64,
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
        self.physical_sms.unwrap_or_else(|| {
            crate::placement::ArchContext::coordinator(self.rtx_bytes[rank], None).sms
        })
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

    pub fn apply_spark_capacities(&self, budgets: &mut [crate::placement::planner::Budget]) {
        use crate::placement::planner::Device;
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

    pub fn glm_draft_sequences(&self) -> u64 {
        self.draft_sequences.unwrap_or(crate::families::glm5::draft_representation::DEFAULT_DRAFT_SEQUENCES as u64)
    }

    pub fn mimo_draft_sequences(&self) -> u64 {
        self.draft_sequences.unwrap_or(crate::families::mimo_v2::draft_representation::DEFAULT_DRAFT_SEQUENCES as u64)
    }

    /// The requested onboard resolved against the target's routed-expert
    /// layer count (`all` becomes exactly that count); `None` leaves the
    /// family default in charge.
    pub fn resolve_onboard(&self, routed: usize) -> Option<crate::placement::Onboard> {
        self.onboard.map(|setting| setting.resolve(routed))
    }
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            lfm3_kv: Default::default(),
            expert_usage: false,
            minimax_split_wire: Some(crate::families::minimax_m3::execution::WirePrecision::DEFAULT),
            host_cache_bytes: None,
            host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            engram_placement: cuteafd_core::remote_arena::EngramPlacementMode::Auto,
            engram_warm: false,
            spark_reply_formats: cuteafd_core::spark_reply::requested(),
            media_cache_bytes: None,
            #[cfg(test)]
            host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
            #[cfg(not(test))]
            host_memory: None,
            inventory: false,
            rtx_bytes: vec![crate::placement::inventory::PRO_TOTAL_BYTES],
            vision_replicas: 1,
            host_embedding: false,
            force_gpu_embedding: false,
            spark_bytes: 0,
            spark_rank_bytes: crate::serving_capacity::spark_memory::serving_bytes(),
            spark_rank_parts: crate::serving_capacity::spark_memory::serving_parts(),
            spark_allocation_budget_bytes: None,
            head_split: true,
            prefill_rows: 0,
            bf16_target_head: crate::placement::planner::serving::BlasHead::TensorLt,
            prefill_lanes: 0,
            prefill_unit_rows: None,
            prefill_span_rows: None,
            prefill_waves: 1,
            prefill_reserve_rows: None,
            decode_lanes: 1,
            exlr8_prefill_activations: Default::default(),
            exlr8_prefill_pin: None,
            decode_rows: super::decode_rows::DEFAULT_DECODE_ROWS,
            glmf_representation: Default::default(),
            glmf_kda_state: Default::default(),
            fitq_prefill: Default::default(),
            glmf_prefill_expanded: true,
            glmf_index: crate::serving_capacity::GlmfIndexCache::Keys,
            glmf_pool_marks: false,
            glmf_shared_replay: false,
            glmf_auto_replay: false,

            spark_capacity_rows: 4096,
            pool_tokens: None,
            target_pool_tokens: None,
            drafter_bytes: 0,
            dense_qwen_drafter_snapshot: None,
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
            qwen4_moe_drafter_snapshot: None,
            qwen4_moe_warm_hf_home: None,
            qwen4_moe_warm_admission: None,
            muse_partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
            kimi_draft_fp8: false,
            mla_kv: cuteafd_core::MlaKvLayout::Fp8,
            ernie_mla_kv: crate::families::ernie55_flash::KvFormats::DEFAULT.mla,
            concurrency: 0,
            state_slots: None,
            glmf_mark_lanes: None,
            prefix_slots: None,
            mimo_prefix_entries: u64::MAX,
            mimo_prefix_mark_bytes: 2 * GIB,
            mimo_prefix_draft: false,
            mimo_rings: 0,
            mimo_swa_kv: crate::families::mimo_v2::MimoKvFormats::default().sliding,
            mimo_full_kv: cuteafd_core::MimoKvLayout::I8.into(),
            mimo_expert_input: Default::default(),
            draft_sequences: None,
            tp2_dspark_experts: false,
            tp2_dflash: false,
            glmf_draft_representation: crate::families::glm5::draft_representation::GlmDraftRepresentation::Fp8Only,
            glmf_draft_fp8_mode: 0,
            windowed_draft_kv: None,
            draft_kv_cache: cuteafd_core::GqaPlaneKvLayout::Fp8,
            ernie_draft_kv: cuteafd_core::DsparkRingKvLayout::Fp8,
            mimo_draft_kv: cuteafd_core::WindowedPlaneKvLayout::I8,
            dense_qwen_draft_kv: None,
            minimax_draft_kv: cuteafd_core::GqaPlaneKvLayout::Bf16,
            ml4_draft_kv: cuteafd_core::MlaKvLayout::Fp8,
            kimi_mla_draft_kv: cuteafd_core::MlaKvLayout::Fp8,
            hy4_flash_kv: crate::families::hy4_flash::records::DEFAULT_KV,
            draft_context_window: 0,
            draft_context_slots: None,
            decode_graphs: true,
            decode_graph_buckets: Default::default(),
            physical_sms: None,
            mimo_draft_bf16: false,
            mimo_drafter_disabled: false,
            mimo_expert_manifest: None,
            context_tokens: 0,
            native_mtp_layers: 3,
            minimax_kv: cuteafd_ffi::minimax_m3::KvLayout::Fp8,
            dense_qwen_kv: cuteafd_core::GqaRowServingLayout::I8,
            qwen_kv: cuteafd_core::GqaRowServingLayout::Fp8,
            step5_kv: crate::plan::families::step5::DEFAULT_KV.into(),
            muse_kv: crate::families::muse_spark::cache::MuseKvFormats::DEFAULT,
            ergo_kv: crate::families::ergo::cache::ErgoKvFormats::DEFAULT,
            ergo_drafter_snapshot: None,
            ergo_draft_kv: cuteafd_core::GqaPlaneKvLayout::Fp8,
            ergo_draft_fp8: false,
            inkling_swa_kv: crate::families::inkling2::DEFAULT_SWA_KV,
            inkling_kv: crate::families::inkling2::DEFAULT_KV,
            qwen_exact_packing: false,
            qwen_representation: crate::families::qwen4::resident::Qwen4Representation {
                fp8_projections: false, fp8_head: false },
            qwen_attention_plan_rows: None,
            onboard: None,
            exchange_f32: false,
            glmf_kda_fp32_partials: false,
            workspace_manifest: None,
            weight_budget_bytes: u64::MAX,
        }
    }
}

#[cfg(test)]
mod scoring_workspace_tests {
    use super::*;

    #[test]
    fn migrated_runtime_item_excludes_blas_but_unmigrated_formula_keeps_it() {
        let manifest = serde_json::json!({"programs":[{"name":"qwen4_decode"}, {"name":"unmigrated_decode"}]});
        let arch = crate::placement::ArchContext::for_device("sm_120", 96 << 30);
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
        "kimi_k3" => crate::families::kimi_k3::SPARK_SLOT_BYTES,
        // Qwen K4.5 TP1: nine retained capacity manifests plus wire/routes,
        // 674,947,868 bytes; every TP2/3/4 rank is smaller (see census test).
        "qwen4" => 644 * MIB,
        // Step-5 EXL3 K4/K6 SM121/48, widest slice (TP2 width 768): nine
        // retained capacity manifests (including cooperative m128) plus 4096
        // rows of K32 wire/routes. All TP3..6 and compact companions are smaller.
        "step5" => 589_577_800,
        _ => 0,
    };
    at_4096.saturating_mul(unit_rows.max(4096)).div_ceil(4096)
}

/// The selected ring geometry for `endpoints` coordinator endpoints per rank.
pub fn spark_ring_geometry(endpoints: usize) -> crate::placement::SparkRingGeometry {
    crate::placement::SparkRingGeometry { max_frame_bytes: 64 << 20, depth: 8,
        slot_bytes: 8 << 20, alignment: 4096, endpoints }
}

/// Split the old combined wave allowance into its non-I/O residual and the
/// selected rank's explicit allocations. BF16 replaces input bytes; it is not
/// a second wire buffer or an RTX/world-size side subtraction.
pub(crate) fn charge_spark_io(device: &mut DeviceLayout, working: &crate::placement::SparkWorkingSet,
    geometry: cuteafd_core::ExpertGeometry, capacity: u32, bf16: bool,
    rings: crate::placement::SparkRingGeometry, wave_allowance: u64)
    -> Result<(), crate::placement::PlacementError> {
    let rank = device.index as usize;
    let io = working.rank_io(rank, geometry, capacity, bf16, rings)?;
    let legacy = working.rank_io(rank, geometry, capacity, false, rings)?;
    let legacy_io = legacy.intake.checked_add(legacy.host_exchange)
        .and_then(|bytes| bytes.checked_add(legacy.row_indices))
        .ok_or(crate::placement::PlacementError::Overflow("Spark legacy I/O"))?;
    device.items.retain(|item| !matches!(item.group.as_str(), "expert waves" | "expert intake"
        | "host expert exchange" | "expert row indices" | "endpoint response prefixes" | "rdma rings")
        && item.group != cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_GROUP);
    if working.selected_ranks().contains(&rank) {
        device.items.push(cuteafd_core::memory_layout::spark_worker_process_resident_item());
        device.items.push(Item::new(Category::Workspace, "expert waves", "non-I/O residual",
            wave_allowance.saturating_sub(legacy_io), Basis::Calibrated));
        device.items.push(Item::new(Category::Workspace, "expert intake", if bf16 { "BF16" } else { "FP8 K32" },
            io.intake, Basis::Formula));
        device.items.push(Item::new(Category::Workspace, "host expert exchange", "", io.host_exchange, Basis::Formula));
        device.items.push(Item::new(Category::Workspace, "expert row indices", "", io.row_indices, Basis::Formula));
        device.items.push(Item::new(Category::Transport, "endpoint response prefixes", "", io.endpoint_staging, Basis::Formula));
        device.items.push(Item::new(Category::Transport, "rdma rings", "", io.mapped_rings, Basis::Formula));
    }
    Ok(())
}

/// The planner's typed Spark owners for `family` on this checkpoint: the
/// shared admission over the installed backend's export ladder at the resolved
/// prefill shape (the same call serve and golden make).
pub(crate) fn spark_executions(input: &super::PlanInput, family: &str, options: &LayoutOptions, world: usize)
    -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let catalog = input.expert_catalog()?;
    let backend = super::spark_executions::SparkBackend::for_catalog(catalog)?;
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
        .or_else(|| super::spark_executions::descriptor(family).ok().and_then(|f| f.spark_decode().map(|d| d.rows)));
    if backend == super::spark_executions::SparkBackend::Pmul1xF16K1p5 {
        anyhow::ensure!(family == "kimi_k3", "PMUL1x Spark execution requires Kimi");
        anyhow::ensure!(options.decode_lanes == 1, "Kimi PMUL1x Spark execution requires one decode lane");
        return crate::families::kimi_k3::spark::pmul_executions(options.prefill_waves, unit,
            u64::from(decode_rows.unwrap_or(options.decode_rows)));
    }
    let decode_rows = decode_rows.map(|rows| backend.decode_handoff_rows(rows));
    super::spark_executions::admit_family_lanes(family, &backend.exports_for_world(world, nvfp4, decode_rows.unwrap_or(options.decode_rows))?, decode_rows, unit, options.prefill_waves,
        options.decode_lanes)
}

#[cfg(test)]
mod selected_spark_io_tests {
    use super::*;
    use cuteafd_core::ExpertGeometry;
    use crate::placement::SparkWorkingSet;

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
        let retained = crate::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let wire_routes = 4096 * (2560 + 2560 / 32 + 8 * 10);
        assert_eq!(retained + wire_routes, 674_947_868);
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
        let retained = crate::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        assert_eq!(retained, 572_014_152);
        let slot = retained + 4096 * (4096 + 4096 / 32 + 8 * 8);
        assert_eq!(slot, 589_577_800);
        for rows in [64, 2048, 2752, 4096] {
            assert_eq!(spark_slot_bytes("step5", rows), slot);
        }
    }

    #[test]
    fn planned_spark_executions_bounds_glm5_flash_exlr8_decode_to_64_rows() {
        use crate::plan::spark_executions::SparkBackend;
        let options = LayoutOptions { decode_rows: 128, ..Default::default() };
        let exlr8 = planned_spark_executions("glm5_flash", SparkBackend::Exlr8, None, &options).unwrap();
        assert_eq!(exlr8.decode, [cuteafd_core::DecodeExecution { capacity: 64, compiled_capacity: 64 }]);
        let explicit = planned_spark_executions("glm5_flash", SparkBackend::Exlr8, Some(128), &options).unwrap();
        assert_eq!(explicit.decode, [cuteafd_core::DecodeExecution { capacity: 64, compiled_capacity: 64 }]);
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
    fn kimi_slot_and_admission_reserve_cover_retained_manifest_owners() {
        use serde_json::json;
        let arenas = [("rotation_gate", 469_762_048), ("rotation_up", 29_360_128),
            ("fc1", 134_217_728), ("activated", 67_108_864), ("output", 29_360_128),
            ("packed_route_indices", 487_936), ("block_expert_ids", 7_624),
            ("packed_route_count", 16), ("expert_offsets", 3_588), ("expert_counts", 3_584),
            ("fc1_scratch", 12_582_912), ("fc2_scratch", 12_582_912)];
        let capacities = cuteafd_core::Exl3RowPolicy::GlmFlashK64.capacities(4096).unwrap();
        assert_eq!(capacities, [1, 80, 128, 256, 1024, 2048, 2752, 4096]);
        let manifests = capacities.into_iter().map(|rows| {
            let mut buffers = serde_json::Map::new();
            for (name, bytes) in arenas {
                buffers.insert(name.into(), json!({"allocation": name, "bytes": bytes,
                    "dtype": "census", "zero_on_create": false}));
            }
            buffers.insert("workspace".into(), json!({"allocation": "workspace", "bytes": 776,
                "dtype": "i32", "zero_on_create": true}));
            json!({"capacity": rows, "hidden": 3584, "trellis_lut": {"bytes": 4096}, "buffers": buffers})
        }).collect::<Vec<_>>();
        let retained = crate::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let slot = retained + 4096 * (3584 + 3584 / 32 + 8 * 16);
        assert_eq!(slot, 845_619_228);
        for (unit, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4)] {
            assert_eq!(spark_slot_bytes("kimi_k3", unit), slot);
            let reserve = crate::families::kimi_k3::spark_reserve_bytes(waves, unit).unwrap();
            // The conservative census scratch plus selected-unit device I/O,
            // the m80 decode owner and per-unit route staging; never a slot per wave.
            let row_bytes = 3584 + 3584 / 32 + 8 * 16;
            let prefill = slot - (4096 - unit) * row_bytes;
            let decode = 51 * (1 << 20) + 64 * row_bytes + 64 * 16 * 8;
            assert_eq!(reserve, prefill + decode + unit * waves * 16 * 8
                + cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6,
                prefill_lanes: 1, ..Default::default() };
            let rings = spark_ring_geometry(1);
            let io = working.rank_io(0, ExpertGeometry::KIMI_K3, unit as u32, false, rings).unwrap();
            let expected = reserve + io.intake + io.host_exchange + io.row_indices
                + io.endpoint_staging + io.mapped_rings;
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
            for _ in 0..2 {
                charge_spark_io(&mut device, &working, ExpertGeometry::KIMI_K3, unit as u32,
                    false, rings, 0).unwrap();
                spark_slots::charge_owners(&mut device, &crate::families::kimi_k3::spark_executions(waves, unit).unwrap(),
                    crate::families::kimi_k3::spark_owner_bytes).unwrap();
                assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), expected,
                    "pre-solver Spark overhead and the final ledger must count each owner once");
            }
        }
    }

    #[test]
    fn mimo_decode_endpoint_has_one_small_ring_slot() {
        let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 6,
            prefill_lanes: 2, ..Default::default() };
        let endpoints = crate::families::mimo_v2::admission::spark_endpoints(4096,
            crate::families::mimo_v2::MimoExpertInput::Fp8, Default::default()).unwrap();
        let io = working.rank_endpoints_io(0, ExpertGeometry::MIMO_V26_PRO, &endpoints,
            cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
                slot_bytes: 8 << 20, alignment: 4096 }).unwrap();
        assert_eq!(io.mapped_rings, 614924288 + (16 << 20));
        assert_eq!(io.endpoint_staging, (4096 * 4 + 128) + (64 * 4 + 128));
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
        assert_eq!(spark_endpoints("glm5", crate::serving_capacity::prefill_waves::depth(4, Default::default())), 2);
        assert_eq!(spark_endpoints("glm5", 1), 2);
    }
}

const fn gib(hundredths: u64) -> u64 {
    hundredths * GIB / 100
}

fn mimo_draft_prefix_bytes(config: &serde_json::Value, marks: u64, rings: u64, kv_cache: cuteafd_core::GqaPlaneKvLayout) -> Result<(u64, u64), String> {
    mimo_draft_prefix_bytes_tp(config, marks, rings, kv_cache.into(), 1)
}

fn mimo_draft_prefix_bytes_tp(config: &serde_json::Value, marks: u64, rings: u64,
    kv_cache: cuteafd_core::WindowedPlaneKvLayout, ranks: usize) -> Result<(u64, u64), String> {
    if !matches!(ranks, 1 | 2) { return Err("invalid DFlash rank count".into()); }
    let field = |name| config[name].as_u64().filter(|&n| n > 0)
        .ok_or_else(|| format!("missing or zero {name}"));
    let heads = field("num_key_value_heads")?;
    if heads % ranks as u64 != 0 { return Err("DFlash KV heads do not divide ranks".into()); }
    let local = crate::families::mimo_v2::draft_representation::mimo_draft_mark_bytes(field("num_hidden_layers")?, heads / ranks as u64, field("head_dim")?, kv_cache)
        .map_err(|e| e.to_string())?;
    let mark = (local - 8).checked_mul(ranks as u64).and_then(|n| n.checked_add(8))
        .ok_or("DFlash aggregate marks overflow")?;
    Ok((mark.checked_mul(marks).ok_or("DFlash marks overflow")?,
        rings.checked_mul(8).ok_or("DFlash floors overflow")?))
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
    fn shared_shape_preserves_admitted_span_instead_of_unit_width() -> anyhow::Result<()> {
        use crate::plan::{empty_report, testing, Checkpoint, Family, PlanOptions};
        let checkpoint = Checkpoint { view: None, snapshot: std::path::PathBuf::new(),
            config: testing::glm5_flash_config(2), quantize_config: None,
            weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
        let model = crate::plan::families::glm::GLM5_FLASH.open(&checkpoint)?;
        let input = crate::plan::PlanInput::from_checkpoint(checkpoint);
        let mut report = empty_report(&input, &PlanOptions::default())?;
        let mut options = LayoutOptions { rtx_bytes: vec![crate::placement::inventory::PRO_TOTAL_BYTES], prefill_rows: 2752,
            prefill_unit_rows: Some(2752), prefill_waves: 3, ..Default::default() };
        report.prefill_span_rows = Some(8256);
        let shape = Shape::resolve(&input, &mut report, model.as_ref(), &mut options, ShapePolicy::manifest_bounded());
        assert_eq!(shape.prefill_rows, 2752);
        assert_eq!(report.prefill_span_rows, Some(8256));
        report.prefill_span_rows = None;
        options.prefill_rows = 4096;
        Shape::resolve(&input, &mut report, model.as_ref(), &mut options, ShapePolicy::manifest_bounded());
        assert_eq!(report.prefill_span_rows, Some(4096));
        Ok(())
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
    fn kimi_host_snapshots_use_serve_context_and_selected_draft_record() -> anyhow::Result<()> {
        use crate::plan::{testing, ExpertPlacement, PlanOptions};
        let target = tempfile::tempdir()?;
        testing::write_kimi_snapshot(target.path(), true);
        let input = super::super::PlanInput::open(target.path())?;
        let checkpoint = input.checkpoint();
        let model = input.family_model()?;
        let draft = tempfile::tempdir()?;
        let config = serde_json::json!({"architectures":["DFlash2DraftModel"], "hidden_size":7168,
            "intermediate_size":14336, "num_hidden_layers":5, "num_attention_heads":64,
            "num_key_value_heads":64, "q_lora_rank":1536, "kv_lora_rank":512,
            "qk_nope_head_dim":128, "qk_rope_head_dim":64, "v_head_dim":128,
            "rms_norm_eps":1e-5, "vocab_size":163840, "draft_vocab_size":163840,
            "max_position_embeddings":1048576, "num_target_layers":93,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                "sliding_attention","full_attention"], "sliding_window":4096,
            "use_sliding_window":true, "is_causal":false, "mla_use_output_gate":false,
            "attention_bias":false, "hidden_act":"silu", "fc_norm":false,
            "rope_parameters":{"rope_type":"yarn", "rope_theta":50000.0, "factor":32.0,
                "original_max_position_embeddings":32768, "beta_fast":32, "beta_slow":1,
                "mscale":1.0, "mscale_all_dim":1.0},
            "dflash_config":{"attention_mode":"mla", "block_size":8,
                "conv_kernel_size":2, "conv_group_size":16, "selector_rank":256,
                "selector_top_k":16, "target_layer_ids":[0,1], "mask_token_id":163592}});
        std::fs::write(draft.path().join("config.json"), config.to_string())?;
        // The drafter's window marks retain its own records, independent of the target's.
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8};
        for (format, draft_format) in [(Bf16, Bf16), (Fp8, Fp8), (Bf16, Fp8), (Fp8, Bf16), (Fp8, I8)] {
            let mut options = LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![crate::placement::inventory::PRO_TOTAL_BYTES; 2], concurrency: 2,
                mla_kv: format, kimi_mla_draft_kv: draft_format, prefix_slots: Some(2), host_cache_bytes: Some(0),
                onboard: Some(crate::placement::OnboardSetting::Layers(5)), ..Default::default() };
            let mut report = input.plan(&PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 6 }, layout: Some(options.clone()),
                // This record-geometry fixture does not require Context's native programs.
                attention_placement: Some(crate::placement::AttentionPlacement::Layers),
                ..Default::default()
            })?;
            assert!(report.fits && report.placement_supported, "{:?}", report.hints);
            assert!(report.memory_layout.as_ref().unwrap().pool_tokens > 0);
            let (base, context, concurrency) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
            assert_eq!(context, (crate::families::kimi_k3::COMPILED_CONTEXT as u64).min(report.memory_layout.as_ref().unwrap().pool_tokens));
            assert_eq!(concurrency, 2);
            assert_eq!(base.page_bytes, 24 * 64 * format.record_bytes() as u64);
            options.kimi_drafter_snapshot = Some(draft.path().to_path_buf());
            let (with_draft, _, _) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
            assert_eq!(with_draft.mark_bytes - base.mark_bytes, 4 * 4160 * draft_format.record_bytes() as u64);
            assert_eq!(with_draft.page_bytes, base.page_bytes);
            for context in [262_144, 524_288, 1_048_576] {
                options.context_tokens = context;
                let (_, selected, _) = selected_host_geometry(&mut report, &options, checkpoint, model, &input)?;
                assert_eq!(selected, context);
            }
        }
        Ok(())
    }

    #[test]
    fn tp2_draft_prefix_counts_rank_local_padding_and_one_floor() {
        use cuteafd_core::GqaPlaneKvLayout;
        let config = serde_json::json!({"num_hidden_layers": 5, "num_key_value_heads": 2, "head_dim": 128});
        for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8] {
            let local = crate::families::mimo_v2::draft_representation::mimo_draft_mark_bytes(
                5, 1, 128, format.into()).unwrap();
            let aggregate = (local - 8) * 2 + 8;
            assert_eq!(mimo_draft_prefix_bytes_tp(&config, 3, 18, format.into(), 2).unwrap(),
                (aggregate * 3, 144));
            let whole = mimo_draft_prefix_bytes(&config, 1, 18, format).unwrap().0;
            match format {
                GqaPlaneKvLayout::Bf16 => assert_eq!(aggregate, whole),
                GqaPlaneKvLayout::Fp8 | GqaPlaneKvLayout::I8 => assert!(aggregate > whole),
            }
            assert!(mimo_draft_prefix_bytes_tp(&config, u64::MAX, 18, format.into(), 2).is_err());
        }
        for ranks in [0, 3] {
            assert!(mimo_draft_prefix_bytes_tp(&config, 1, 1, GqaPlaneKvLayout::Bf16.into(), ranks).is_err());
        }
        let odd = serde_json::json!({"num_hidden_layers": 5, "num_key_value_heads": 3, "head_dim": 128});
        assert!(mimo_draft_prefix_bytes_tp(&odd, 1, 1, GqaPlaneKvLayout::Bf16.into(), 2).is_err());
    }

    #[test]
    fn draft_prefix_reserves_marks_and_all_ring_floors() {
        let config = serde_json::json!({"num_hidden_layers": 5, "num_key_value_heads": 8, "head_dim": 128});
        assert_eq!(mimo_draft_prefix_bytes(&config, 42, 18, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap(), ((20 * MIB + 8) * 42, 144));
        assert_eq!(mimo_draft_prefix_bytes(&config, 42, 18, cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap(),
            ((5 * 1024 * 2 * 1056 + 8) * 42, 144));
        assert!(mimo_draft_prefix_bytes(&config, u64::MAX, 18, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
        assert!(mimo_draft_prefix_bytes(&config, 42, u64::MAX, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
        assert!(mimo_draft_prefix_bytes(&serde_json::json!({}), 42, 18, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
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

pub(crate) fn unsupported_prefill(report: &mut PlanReport, error: anyhow::Error) -> MemoryLayout {
    report.refuse_placement(format!("prefill unsupported: {error:#}"),
        "Use a supported explicit prefill shape or add the missing executor/kernel capacity.");
    MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![error.to_string()] }
}

/// Legacy planning inventories may omit the program list, but repeated names
/// cannot attach to the native table. Check before selecting record/precision,
/// where a duplicate unselected export could otherwise disappear.
fn validate_unique_program_names(manifest: &serde_json::Value) -> anyhow::Result<()> {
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
    spark_ranks: usize, mut limits: crate::serving_capacity::prefill_waves::PrefillLimits)
    -> anyhow::Result<crate::serving_capacity::prefill_waves::PrefillPlan> {
    use crate::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides};
    let manifest_path = options.workspace_manifest.as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    if manifest_path.is_file() {
        let manifest = input.manifest(manifest_path)?;
        if let Some(rows) = manifest["capacities"]["prefill_rows"].as_u64() {
            limits.max_unit_rows = limits.max_unit_rows.min(rows);
        }
    }
    let waves = if options.prefill_lanes > 0 { Some(options.prefill_lanes) }
        else if options.prefill_waves > 1 { Some(options.prefill_waves) } else { None };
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
    fn validate_unique_program_names(&self) -> anyhow::Result<()> {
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

fn runtime_item_filtered(manifest: Option<&serde_json::Value>, programs: &[String], package: &str, split: bool,
    rank: usize, total_bytes: u64, enabled: impl Fn(&str) -> bool) -> Item {
    let arch = crate::placement::ArchContext::coordinator(total_bytes, None);
    let families = programs.iter().map(String::as_str).collect::<Vec<_>>();
    let set = manifest.map(|m| crate::placement::ProgramSet::from_manifest_filtered(m, &families, enabled));
    let allowance = crate::placement::inventory::loaded_code_allowance(&programs[0], package,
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
pub(crate) fn place_host_embedding(report: &PlanReport, checkpoint: &super::Checkpoint, devices: &mut [DeviceLayout],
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
pub(crate) fn push_resident(devices: &mut [DeviceLayout], ranks: &[Vec<(String, String, u64)>],
    category: impl Fn(&str) -> Category) {
    for (device, rank) in devices.iter_mut().zip(ranks) {
        for (group, format, bytes) in rank {
            device.items.push(Item::new(category(group), group.clone(), format.clone(), *bytes, Basis::Exact));
        }
    }
}

/// The host-mapped table note (engram/PLE tables live on the host; the
/// device budget holds only their staging).
pub(crate) fn mapped_table_note(report: &PlanReport, notes: &mut Vec<String>) {
    let p = &report.mapped_placement;
    if p.mapped + p.preloaded > 0 {
        let what = if p.tables_preloaded() { "table" } else { "scale" };
        notes.push(format!("{}; {} host-resident {what} bytes charged against {} available bytes (cap {} bytes)",
            p.label(), p.preloaded_bytes, p.host_budget_bytes, p.cap_bytes));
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
pub(crate) fn spark_slices(report: &PlanReport, model: &dyn super::FamilyModel, ranks: usize, routed: u64)
    -> (Vec<u64>, Option<Waste>) {
    let stored = (routed as f64 * report.spark_rank_share) as u64;
    let even = routed / ranks.max(1) as u64;
    let package = report.experts.as_ref().map_or("", |e| e.package.as_str());
    let intermediate = model.spec().moe.as_ref().map_or(0, |m| m.intermediate);
    let recipe = super::experts::spark_recipe(package, intermediate, ranks).ok();
    let exact = recipe.as_ref().filter(|recipe|
        matches!(recipe.slicing, crate::formats::fp8_experts::Slicing::Blocks(_)));
    let bytes = (0..ranks).map(|rank| exact.map_or(stored, |recipe|
        (routed as f64 * recipe.stored_widths[rank] as f64 / intermediate as f64) as u64)).collect();
    let waste = (exact.is_none() && report.spark_rank_share * ranks as f64 > 1.001).then(|| Waste {
        device: format!("spark x{ranks}"), what: format!("routed slices padded to the widest \
            128-row slice ({:.1}% of the even share) on every rank", 100.0 * (stored - even) as f64 / even as f64),
        bytes: (stored - even) * ranks as u64 });
    (bytes, waste)
}

/// The routed experts' Spark geometry.
pub(crate) fn spark_geometry(model: &dyn super::FamilyModel) -> Option<cuteafd_core::ExpertGeometry> {
    model.spec().moe.as_ref().map(|moe| cuteafd_core::ExpertGeometry::from_wire_dims(
        model.spec().hidden as u32, moe.experts as u32,
        moe.top_k as u32, moe.intermediate as u32,
        model.spec().layers.len() as u32,
    ))
}

/// The Spark ranks of `report.placement`: host footprint, routed slices and
/// worker runtime, then the selected rank I/O for `working`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spark_devices(report: &mut PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
    options: &LayoutOptions, charges: SparkCharges, working: &crate::placement::SparkWorkingSet, endpoints: usize,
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
        device.items.push(Item::new(Category::Runtime, "context+modules", "", 512 * MIB, charges.basis));
    }
    waste.extend(padded);
    devices
}

/// Keep media-only physical ranks in the ledger without inventing expert ownership.
pub(crate) fn ensure_tower_spark(devices: &mut Vec<DeviceLayout>, rank: usize, options: &LayoutOptions) {
    if devices.iter().any(|device| device.kind == DeviceKind::Spark && device.index as usize == rank) { return; }
    devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
        capacity_bytes: options.spark_capacity(rank), worker_budget_bytes: options.spark_capacity(rank),
        kv_tokens: 0, items: vec![Item::new(Category::Runtime, "context+modules", "tower only", 512 * MIB, Basis::Calibrated)] });
}

/// (Re)charges each Spark rank's selected I/O for `working`, after family
/// admission has selected its Spark layers and lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn charge_spark_devices(report: &mut PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
    options: &LayoutOptions, charges: SparkCharges, working: &crate::placement::SparkWorkingSet, endpoints: usize,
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
        let io = spark_geometry(model).ok_or(crate::placement::PlacementError::Inventory("Spark experts need routed geometry"))
            .and_then(|geometry| u32::try_from(options.spark_capacity_rows)
                .map_err(|_| crate::placement::PlacementError::Overflow("Spark capacity"))
                .and_then(|capacity| charge_spark_io(device, working, geometry, capacity,
                    checkpoint.spark_input_is_bf16(), spark_ring_geometry(endpoints),
                    charges.wave_bytes * options.spark_capacity_rows / 4096)));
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
pub(crate) fn local_package(report: &PlanReport) -> &'static str {
    let package = report.experts.as_ref().map(|e| e.package.as_str()).unwrap_or("");
    if report.placement != ExpertPlacement::Local { "none" }
    else if package.contains("exl3") { "exl3" } else { "fp8" }
}

/// GLM 5.3 Flash's step workspaces on one GPU from its program manifest: the bytes its engine
/// allocates for the decode workspace of `decode_rows` rows and `lanes` prefill lanes of `rows` rows,
/// whose scratch also holds `shared_records` bytes of replay records (`--replay-records shared`)
/// (`serving_capacity::glmf_*`, which the engine sizes its buffers from).
#[allow(clippy::too_many_arguments)]
fn glmf_step_workspace(manifest: &serde_json::Value, checkpoint: &super::Checkpoint, placement: &ExpertPlacement,
    lanes: u64, rows: u64, context: u64, decode_rows: u64, shared_records: u64, index_compact: bool, split: bool,
    repr: crate::families::glm5_flash::resident::GlmfRepresentation, expanded: bool, rtx_experts: bool, fp32_partials: bool,
    kda_state: crate::serving_capacity::GlmfKdaState,
    native: Option<crate::serving_capacity::GlmfCoreScratch>) -> Option<Vec<crate::placement::families::glm5_flash::GlmfBufferDemand>> {
    use crate::serving_capacity::{glmf_manifest_scratch, glmf_core_step_scratch, glmf_table_pages,
        GlmfScratchOptions, GlmfStepShape};
    let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(&checkpoint.config).ok()?;
    let lookup = glmf_manifest_scratch(manifest);
    // Requested precision must have its programs; never account for a silent BF16 fallback.
    let options = GlmfScratchOptions { index_compact, split, kda_fp32_partials: fp32_partials, kda_output_shard: split && repr.output_shard, kda_prefill_expanded: split && expanded,
        kda_w8: repr.kda_fp8, kda_state,
        ..Default::default() };
    let context = if context > 0 { context } else { manifest["capacities"]["max_context"].as_u64().unwrap_or(131_072) };
    let (table_pages, table_pool_pages) = glmf_table_pages(context);
    let spark = matches!(placement, ExpertPlacement::Sparks { .. });
    let shape = GlmfStepShape { lead: true, split, local_experts: !split && rtx_experts, tp2_experts: split && rtx_experts, spark, partial_bytes: if fp32_partials { 4 } else { 2 },
        output_shard: split && repr.output_shard, table_pages, table_pool_pages };
    let native = match native {
        Some(native) => native,
        None => crate::families::glm5_flash::core::CoreInventory::from_checkpoint(&cfg, checkpoint).ok()?.scratch_mask(&cfg, cfg.layers),
    };
    let decode = glmf_core_step_scratch(&lookup, &cfg, options, decode_rows, true, native).ok()?;
    let mut prefill = glmf_core_step_scratch(&lookup, &cfg, options, rows, false, native).ok()?;
    // Shared replay records live in the prefill scratch.
    prefill.programs = prefill.programs.max(shared_records);
    Some(crate::placement::families::glm5_flash::step_workspace_demands(&cfg,
        usize::try_from(lanes).ok()?, rows, decode_rows, shape, decode, prefill))
}

/// Local EXL3 arenas from the same capacity manifests used by the loader.
/// An exported PROGRAMS.json can have its expert JSON tree alongside it;
/// in an image the standard tree lives in ../lib/exl3 instead.
pub(crate) fn expert_workspace(report: &PlanReport, model: &dyn super::FamilyModel, input: &super::PlanInput,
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
    let manifests = crate::placement::inventory::exl3_capacities(maximum).into_iter()
        .map(|capacity| serde_json::from_slice::<serde_json::Value>(
            &std::fs::read(root.join(format!("rtx-tp1/m{capacity}/v41_exl3.json"))).ok()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let moe = model.spec().moe.as_ref()?;
    if manifests.iter().any(|m| exl3.codebook().check_aot_manifest(m).is_err()
        || m["hidden"].as_u64() != Some(model.spec().hidden as u64)
        || m["intermediate"].as_u64() != Some(moe.intermediate as u64)
        || m["experts"].as_u64() != Some(moe.experts as u64)) { return None; }
    crate::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).ok()?
        .checked_add(maximum * model.spec().hidden as u64 * 2)
}

// The host footprint belongs to physical capacity, not expertd's allocation
// budget. Neither the tower nor its admission guard may displace experts.
fn spark_encoder_headroom(device: &DeviceLayout, budget: Option<u64>) -> u64 {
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
    let plan = crate::media::audio_tower::AudioTowerPlan::from_snapshot(&checkpoint.snapshot,
        crate::media::audio_tower::AudioStorage::Fp32).map_err(|e| e.to_string())?;
    plan.scratch_bytes(crate::media::audio::MAX_CLIP_SAMPLES)
        .map(|scratch| (plan.weight_bytes(), scratch)).map_err(|e| e.to_string())
}

/// MiMo's bundled towers: FP32 vectors in the measured 4096-token native
/// ledger (fixed 4096-row GEMM staging and the 4 MiB BLAS workspace), and its
/// FP32 audio tower.
pub fn mimo_towers(report: &PlanReport, checkpoint: &super::Checkpoint, hidden: u64) -> Towers {
    let source = vision_source_bytes(report);
    Towers { name: "MiMo", vision: Ok(if source > 0 {
        (1_458_170_944 + hidden.saturating_sub(4096) * 5120 * 2, mimo_scratch_bytes(hidden))
    } else { (0, 512 * MIB) }), v41: false, audio: fp32_audio_tower(checkpoint) }
}

/// Qwen's resident tower at its image-token capacity (`QWEN_MAX_IMAGE_TOKENS` = 1024 for both
/// families), priced at each family's merger output width (`2048` for `qwen4_moe`, `2560` for
/// `qwen4` FlashNext) via the single shared Qwen encoder pricing.
pub fn qwen_towers(report: &PlanReport) -> Towers {
    use crate::placement::families::qwen4::encoder::{
        qwen_vision_scratch_bytes, qwen_vision_weight_bytes,
        QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH, QWEN4_MOE_VISION_OUTPUT_WIDTH,
    };
    let source = vision_source_bytes(report);
    let vision = if source == 0 {
        Ok((0, 512 * MIB))
    } else {
        let hidden = report.spec.as_ref().map(|spec| spec.hidden);
        match (report.family.as_deref(), hidden) {
            (Some("qwen4_moe"), Some(QWEN4_MOE_VISION_OUTPUT_WIDTH)) => Ok((
                qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
                qwen_vision_scratch_bytes(
                    crate::media::QWEN_MAX_IMAGE_TOKENS as u64,
                    QWEN4_MOE_VISION_OUTPUT_WIDTH,
                ),
            )),
            (Some("qwen4") | None, Some(QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH) | None) => Ok((
                qwen_vision_weight_bytes(QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH),
                qwen_vision_scratch_bytes(
                    crate::media::QWEN_MAX_IMAGE_TOKENS as u64,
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

/// GLM Flash's official BF16 tower (refused for any other geometry).
pub fn glm_flash_towers(report: &PlanReport, checkpoint: &super::Checkpoint) -> Towers {
    let vision = if vision_source_bytes(report) > 0 {
        super::families::glm::glm_flash_vision_resident_weights(checkpoint)
            .map(|weights| (weights, GLM_FLASH_ENCODER_SCRATCH_BYTES))
    } else { Ok((0, 512 * MIB)) };
    Towers { name: "GLM Flash", vision, v41: false, audio: no_audio() }
}

/// V4.1's tower: checkpoint weights, its exact 9216-patch scratch and the
/// SM121 CUDA overhead when Spark-hosted.
pub fn v41_towers(report: &PlanReport) -> Towers {
    let source = vision_source_bytes(report);
    Towers { name: "V4.1", vision: Ok((source, if source > 0 { v41::vision_scratch_bytes() } else { 512 * MIB })),
        v41: true, audio: no_audio() }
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
        d.items.push(Item::new(Category::Weights, crate::media::still_tower::vision_weight_arena_label(), "BF16 + FP32 vectors", placement.weights, Basis::Formula));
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

pub(crate) fn mimo_scratch_bytes(width: u64) -> u64 {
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

/// Mistral Large 4's bundled Pixtral tower at its 55 x 55 merged capacity.
pub fn mistral_large4_towers(report: &PlanReport, checkpoint: &super::Checkpoint) -> Towers {
    let vision = if vision_source_bytes(report) > 0 {
        super::families::mistral_large4::vision_resident_weights(checkpoint)
            .map(|weights| (weights, mistral_scratch_bytes(55 * 55)))
    } else { Ok((0, 512 * MIB)) };
    Towers { name: "Mistral Large 4", vision, v41: false, audio: no_audio() }
}

/// Mirrors scratch_qwen, including fixed staging, LSE and the BLAS workspace (FlashNext 2560 width).
pub(crate) fn qwen_scratch_bytes(tokens: u64) -> u64 {
    crate::placement::families::qwen4::encoder::qwen_vision_scratch_bytes(
        tokens,
        crate::placement::families::qwen4::encoder::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH,
    )
}

/// Resolve the serving representation, not the inventory's target-only defaults.
pub(crate) fn selected_host_geometry(report: &mut PlanReport, options: &LayoutOptions, checkpoint: &super::Checkpoint,
    model: &dyn super::FamilyModel, input: &super::PlanInput)
    -> anyhow::Result<(cuteafd_core::prefix::HostCacheGeometry, u64, u64)> {
    use anyhow::{Context, ensure};
    use crate::serving_capacity::{CacheOptions, KvPlacement};
    let family = super::family::detect(checkpoint).context("missing host cache family")?;
    let id = family.id();
    if id == "ernie55_flash" {
        // The coordinators retain one copy of each MLA/index record. HCA pages/marks are
        // retained on each rank, and dSpark's ring is a separate slab.
        // The generic head-split rank rule and folded marks are not valid.
        use crate::families::ernie55_flash::{Ernie55FlashConfig, KvFormats, execution::TargetCacheGeometry};
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        let pool = report.memory_layout.as_ref().context("ERNIE host snapshot needs a solved KV pool")?.pool_tokens;
        let context = crate::placement::planner::Context::resolve(cfg.max_position,
            (options.context_tokens > 0).then_some(options.context_tokens)).served(pool);
        ensure!(pool > 0 && context > 0 && context <= pool, "ERNIE host snapshot context exceeds its pool");
        ensure!(options.native_mtp_layers == 0 || options.native_mtp_layers == cfg.dspark_stages(),
            "ERNIE host snapshot requires all bundled draft rings");
        let ranks = options.rtx_bytes.len();
        let draft_world = if options.native_mtp_layers == 0 { 0 }
            else if ranks == 2 && options.tp2_dflash { 2 } else { 1 };
        let geometry = TargetCacheGeometry::host_geometry_with_draft_world(&cfg, ranks, draft_world,
            KvFormats { mla: options.ernie_mla_kv, draft: options.ernie_draft_kv })?;
        return Ok((geometry, context, options.resolved_concurrency("ernie55_flash")));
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
        mimo_kv: crate::families::mimo_v2::MimoKvFormats { full: options.mimo_full_kv, sliding: options.mimo_swa_kv },
        minimax_kv: options.minimax_kv, dense_qwen_kv: options.dense_qwen_kv, qwen_kv: options.qwen_kv, mla_kv: options.mla_kv,
        hy4_flash_kv: options.hy4_flash_kv, step5_kv: options.step5_kv, muse_kv: options.muse_kv, ergo_kv: options.ergo_kv,
        prefill_rows: report.prefill_unit_rows.unwrap_or(admitted_rows.unwrap_or(shape.prefill_rows)),
        prefill_span_rows: admitted_rows.unwrap_or(0),
        glmf_index: options.glmf_index, kda_state_bytes: options.glmf_kda_state.bytes(),
        decode_rows: u64::from(options.decode_rows), ..Default::default() };
    // Qwen's dual-owner layout partitions whole layers. Its host snapshot
    // concatenates those owners, so its aggregate is the single-owner geometry.
    let cache = if id == "glm5_flash" {
        use crate::placement::AttentionPlacement;
        let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(&checkpoint.config)?.with_kv_cache(options.mla_kv)?;
        let attention = report.attention_placement;
        let index = match attention {
            AttentionPlacement::Context => crate::serving_capacity::GlmfIndexCache::Compact,
            AttentionPlacement::Heads if ranks == 2 => crate::serving_capacity::GlmfIndexCache::Keys,
            _ => options.glmf_index,
        };
        let glmf_program_rows = if options.decode_rows > 64 { 128 } else { 64 };
        crate::serving_capacity::glm_flash_placed_cache_geometry_rows(&cfg, cfg.layers, ranks,
            index, options.glmf_kda_state.bytes(), glmf_program_rows, attention, 0)?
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
    if let Some(dir) = (id == "mimo_v2" && options.mimo_prefix_draft)
        .then(|| mimo::mimo_dflash_dir(checkpoint, options)).flatten() {
        let draft = if dir.join("dflash_draft_model.safetensors").is_file() {
            let cfg = crate::families::mimo_v2::draft_config::DflashConfig::read(&dir)?;
            cfg.mark_bytes(if options.tp2_dflash { 2 } else { 1 }, options.mimo_draft_format())?
        } else if dir.join("config.json").is_file() {
            let config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
            mimo_draft_prefix_bytes_tp(&config, 1, options.mimo_rings(), options.mimo_draft_format(), if options.tp2_dflash { 2 } else { 1 })
                .map_err(anyhow::Error::msg)?.0
        } else { 0 };
        mark_bytes = mark_bytes.checked_add(draft).context("MiMo draft mark overflow")?;
    }
    if id == "qwen4_moe" && options.qwen4_moe_warm_hf_home.is_some() {
        let warm = options.qwen4_moe_warm_admission.context("warm DFlash2 host geometry requires admitted witness")?;
        let combined = mark_bytes.checked_add(warm.layout().mark_bytes()).context("warm DFlash2 host mark overflow")?;
        ensure!(combined == warm.marks.mark_bytes, "warm DFlash2 host mark geometry differs from admitted witness");
        mark_bytes = combined;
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
/// from the first engram layer's tensor headers: strided rows carry both.
pub(crate) fn engram_row_bytes(checkpoint: &super::Checkpoint) -> anyhow::Result<usize> {
    use anyhow::Context;
    let mut layer = None;
    let mut bytes = 0;
    for tensor in &checkpoint.tensors {
        let Some((stem, suffix)) = tensor.meta.name.split_once(".engram.embed.") else { continue };
        if layer.is_some_and(|layer| layer != stem) || tensor.meta.shape.len() != 2 { continue; }
        layer = Some(stem);
        if suffix.starts_with("strided_") { return Ok(tensor.meta.shape[1]); }
        if suffix == "weight" || suffix == "scale" { bytes += tensor.meta.shape[1]; }
    }
    anyhow::ensure!(bytes > 0, "V4.1 checkpoint has no engram table headers");
    layer.context("V4.1 checkpoint has no engram layer")?;
    Ok(bytes)
}

#[derive(Clone, Copy)]
pub(crate) enum HostMemorySample { Raw, BeforeProcess }

/// One planner probe boundary. Keep legacy raw samples distinct from recipes
/// charging the whole process envelope; harmonizing that policy is #2178.
pub(crate) fn planner_host_memory(memory: Option<(u64, u64)>, sample: HostMemorySample) -> anyhow::Result<(u64, u64)> {
    let _ = sample;
    match memory {
        Some(memory) => Ok(memory),
        None => {
            #[cfg(test)]
            panic!("planner tests must inject LayoutOptions.host_memory");
            #[cfg(not(test))]
            match sample {
                HostMemorySample::Raw => crate::formats::mapped_preload::host_memory(),
                HostMemorySample::BeforeProcess => crate::formats::mapped_preload::host_memory_before_process(),
            }
        }
    }
}

/// Host capacity for a recipe that charges its whole-process envelope.
pub(crate) fn recipe_host_memory(options: &LayoutOptions) -> anyhow::Result<(u64, u64)> {
    planner_host_memory(options.host_memory, HostMemorySample::BeforeProcess)
}

/// Coordinator host Spark transport: registered rings, egress request slots
/// and the host-mode intake upper bound, for `ranks` Spark ranks.
pub(crate) fn spark_host_transport(report: &PlanReport, options: &LayoutOptions, input: &super::PlanInput,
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
    crate::serving_capacity::spark_host_transport(geometry, endpoints, report.spark_ranks,
        native, native || family == "qwen4", !native && checkpoint.spark_input_is_bf16(), unit_rows, intake_rows,
        options.prefill_waves, v4_decode)
}

pub(crate) fn charge_host(report: &mut PlanReport, options: &LayoutOptions, input: &super::PlanInput, native: bool) -> anyhow::Result<()> {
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
        crate::serving_capacity::PrefillShape { unit_rows, waves: options.prefill_waves }.validate()?.slot_rows()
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
        } else if ranks > 0 && family == "muse_spark" {
            // Muse's sealed endpoint (partial-reply frames, waves + 1 deep) and its
            // own wire width: the transport the link registers (`host_transport`).
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&checkpoint.config)?;
            let unit_rows = options.prefill_unit_rows.context("Muse host transport without a unit")?;
            let prefill = crate::serving_capacity::prefill_waves::PrefillPlan { unit_rows, waves: options.prefill_waves,
                span_rows: unit_rows * options.prefill_waves };
            let cutoff = crate::families::muse_spark::replies::Cutoff::with_formats(options.muse_partial_bf16_max_rows,
                crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS, options.spark_reply_formats)?;
            let sequences = usize::try_from(options.resolved_state_slots("muse_spark"))?;
            let host = crate::placement::families::muse_spark::host_transport(&cfg, prefill, cutoff, sequences, ranks)?;
            push(Category::Transport, "transport/rdma-rings", "registered", host.rings, Basis::Exact);
            push(Category::Transport, "transport/egress", "registered request slots", host.egress, Basis::Exact);
            push(Category::Transport, "spark-intake", "host-mode upper bound", host.intake, Basis::Estimated);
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
        if family == "qwen4" {
            use crate::families::qwen4::{Qwen4Config, upload_shape, mtp_upload_shape, VERIFY_ROWS};
            use crate::serving_capacity::qwen_graphs::{qwen_pool_pages, QWEN_UNIT_PAGES};
            let cfg = Qwen4Config::from_hf(&checkpoint.config)?;
            let pool = usize::try_from(report.memory_layout.as_ref().context("Qwen upload arena needs a KV layout")?.pool_tokens)?;
            let pages = qwen_pool_pages(pool).context("Qwen host page tables overflow")?.max(QWEN_UNIT_PAGES);
            let ple_ids = !cfg.ple_layers.first().is_some_and(|&layer| layer < spec.layers.len());
            let units = if ranks > 0 && options.prefill_waves > 1 { usize::try_from(options.prefill_waves)? } else { 0 };
            let mtp = cfg.mtp_layers > 0 && options.native_mtp_layers > 0;
            let prefill = upload_shape(usize::try_from(unit_rows)?, false, pages, pages / QWEN_UNIT_PAGES,
                cfg.ple_rows(), cfg.layers, units, ranks > 0, mtp, ple_ids, false)?;
            let decode = upload_shape(VERIFY_ROWS, true, pages, pages / QWEN_UNIT_PAGES,
                cfg.ple_rows(), cfg.layers, 0, ranks > 0, mtp, ple_ids, options.rtx_bytes.len() == 1)?;
            let separate_mtp = if units > 0 && mtp { mtp_upload_shape(usize::try_from(unit_rows)?,
                pages, pages / QWEN_UNIT_PAGES, units)?.capacity_bytes()? } else { 0 };
            staging = prefill.capacity_bytes()?.checked_add(decode.capacity_bytes()?).and_then(|n| n.checked_add(separate_mtp))
                .and_then(|n| n.checked_mul(options.rtx_bytes.len())).context("Qwen retained uploads overflow")? as u64;
        }
        if !matches!(family, "muse_spark" | "ernie55_flash") {
            push(Category::Staging, "staging/tables-and-sync", "row metadata", staging,
                if family == "qwen4" { Basis::Formula } else { Basis::Estimated });
        }



    if family == "deepseek_v41" {
        let shape = crate::EngramStagingShape::new(usize::try_from(unit_rows)?,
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

    if family == "qwen4" {
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&checkpoint.config)?;
        if cfg.ple_layers.first().is_some_and(|&layer| layer < spec.layers.len()) {
            let tensor = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
                .context("Qwen mapped PLE layer without table headers")?;
            ensure!(tensor.meta.shape.len() == 2 && tensor.meta.shape[0] > 0, "Qwen PLE table is not a nonempty matrix");
            let row_bytes = tensor.meta.byte_length / tensor.meta.shape[0] as u64;
            let ple_rows = cfg.ple_rows() as u64;
            let prefill = unit_rows.max(64).checked_mul(ple_rows).context("Qwen PLE prefill rows overflow")?;
            let decode = 64u64.checked_mul(ple_rows).context("Qwen PLE decode rows overflow")?;
            let staging = crate::formats::mapped_table::MappedStaging::new(usize::try_from(prefill)?,
                usize::try_from(report.prefill_waves.unwrap_or(options.prefill_waves))?,
                usize::try_from(decode)?, usize::try_from(row_bytes)?)?;
            push(Category::Staging, "staging/mapped-table", "PLE active/lookahead rows and worker workspace", staging.total_bytes as u64, Basis::Formula);
            let waves = usize::try_from(report.prefill_waves.unwrap_or(options.prefill_waves))?;
            let shares = crate::formats::mapped_table::token_table::TokenTable::shares(usize::try_from(unit_rows.max(64))?,
                waves, 64, cfg.ple_rows());
            push(Category::Workspace, "mapped-table/row-cache", "PLE bounded row cache (look-ahead window + decode)",
                crate::formats::mapped_table::token_table::TokenTable::cache_bytes(usize::try_from(row_bytes)?, shares) as u64,
                Basis::Formula);
        }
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
    let reactor = crate::formats::mapped_table::table_reactor_workspace_bytes(report.mapped_placement.mapped);
    if reactor > 0 {
        push(Category::Workspace, "workspace/table-read-reactor", "process-wide", reactor as u64, Basis::Formula);
    }
    push(Category::Tables, "mapped-tables/preloaded", "checkpoint", report.mapped_placement.preloaded_bytes, Basis::Exact);
    let media_cache_loaded = super::family::detect(checkpoint)
        .is_some_and(|family| family.media_cache_headroom())
        && [&report.encoder, &report.audio_encoder].iter()
            .any(|encoder| encoder.as_ref().is_some_and(|encoder|
                encoder.kind != super::encoder::EncoderKind::Off));
    if media_cache_loaded {
        let media = options.media_cache_bytes.unwrap_or((8u64 << 30).min(total / 20));
        push(Category::Embedding, "media/embedding-cache", "host quota", media, Basis::Formula);
    }
    let tier_disabled = options.rtx_bytes.len() > 1 && family == "deepseek_v4"
        && report.attention_placement == crate::placement::AttentionPlacement::Heads;
    let family = family.to_owned();
    let cache = if options.mimo_prefix_entries == 0 || tier_disabled || options.host_cache_bytes == Some(0) { 0 } else {
        let resolved = input.family_model().map_err(anyhow::Error::from).and_then(|model|
            selected_host_geometry(report, options, checkpoint, model, input)).and_then(|(geometry, context, concurrency)| {
            let chunk = geometry.chunk_bytes();
            let bytes = geometry.resolve(options.host_cache_bytes, context, concurrency, total, chunk)
                .with_context(|| format!("invalid host snapshot geometry {geometry:?}, context {context}, concurrency {concurrency}"))?;
            ensure!(bytes > 0, "host prefix quota resolves to zero; use a positive quota or explicitly disable host retention");
            if family == "ernie55_flash" {
                crate::families::ernie55_flash::execution::TargetCacheGeometry::validate_host_quota(
                    geometry, bytes, geometry.unit_rows.min(context))?;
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
                report.hints.push(super::Hint {
                    what: format!("{family} host prefix cache unsupported (requested {}): {error:#}",
                        options.host_cache_bytes.map_or_else(|| "auto bytes".into(), |n| format!("{n} bytes"))),
                    how: "Add exact retained page and mark geometry and a host restore implementation for this family/shape, or disable the host tier with --host-cache-bytes 0.".into(),
                });
                options.host_cache_bytes.unwrap_or(0)
            }
        }
    };
    let host = HostLayout::new(total, available, crate::placement::reserve::host(total, crate::placement::reserve::DEFAULT_HOST_FLOOR), cache, items)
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
        use crate::placement::planner::{Baseline, Budget, Device, Domain, Location};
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
}
