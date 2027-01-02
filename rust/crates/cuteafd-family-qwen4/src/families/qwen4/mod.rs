//! Qwen 3.8 Flash Next (qwen4_exp) on the generic engine: weights, the PLE
//! n-gram table, the coordinator programs' layer chain, and the golden
//! comparison command.
mod media;
mod bms;
mod graph_census;
#[cfg(test)]
mod head_split_pair_tests;
#[cfg(test)]
mod host_embedding_qualification;
#[cfg(test)]
mod fitq2_mtp_qualification;
#[cfg(test)]
mod expert_paging_tests;
mod graph_spanning;
pub mod elastic;
pub mod engine;
pub mod expert_cache;
mod admission;
mod engram;
pub mod fitq2_startup;
pub mod fitq2_weights;
mod hybrid;
mod programs;
pub use programs::validate_manifest_packing_inventory;
mod dual;
mod mtp_golden;
mod dflash;
pub mod ple;
pub mod prefix;
pub mod serve;
pub mod speculate;
pub mod weights;

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors;
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::Qwen4Config};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

fn parse_expert_swap_boundary(
    text: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    text.parse()
        .map_err(|err: cuteafd_core::expert_cache::ExpertSwapBoundaryError| err.to_string())
}

/// What every Qwen 3.8 Flash Next command needs to stand up the engine.
#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    /// Select a complete dense-core view; compact widths require an MC checkpoint.
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original")]
    pub core_view: cuteafd_loader_placement::plan::checkpoint::CoreView,
    /// Int8 prefill of a Qwen4 MoE MC quant: auto runs it for FITQ's dense core and for the routed
    /// experts of a FITQ package with int8 prefill programs; int8 refuses a package without them;
    /// exact prefills at 16 bits.
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// Int8 decode of a Qwen4 MoE FITQ 2.0 quant: int8 runs decode and verify steps on INT8 activations, in the dense
    /// core and in the routed experts, and is refused where the launch or its package can't. auto runs int8 where int8
    /// would start and 16 bits elsewhere; exact decodes at 16 bits.
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    /// Bounded rank-local decode/verify graph replay; off runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Bucket target graph rows on builds with matching live kernels. Auto selects qualified launches.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Checkpoint snapshot (coordinator weights, PLE table, config, tokenizer).
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Two RTX whole-layer attention owners, with optional Spark expert fallback.
    #[arg(long, env = "CUTEAFD_QWEN_SPLIT_DEVICE", conflicts_with_all = ["shared_only", "expert_window"])]
    pub split_device: Option<i32>,
    /// Pool-first expert onboarding on one or two RTX devices: auto, all
    /// (every routed-expert layer of the target model), or an exact N.
    #[arg(long = "rtx-expert-layers", value_parser = |text: &str| text.parse::<cuteafd_loader_placement::placement::OnboardSetting>())]
    pub onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>,
    /// Partial-layer expert cache swap boundary (`#1520` / `#1576`): `off` (default, v10 whole-layer
    /// placement), `static` (balanced static partial startup fill on Qwen4 MoE native FITQ 2.0
    /// 1xRTX + Sparks, overlapped with masked Spark decode waves; prefill stays unmasked on Sparks),
    /// or `on` (step-boundary lossless online expert swapping over `#1518` pull on 1xRTX + 1/2/4
    /// pure-TP Sparks with Option C3 pinned-map speculative drafting). Unknown values and non-FITQ2
    /// checkpoints fail closed.
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_expert_swap_boundary)]
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Diagnostic test-only byte cap on the `EXPERT_SWAP_BOUNDARY=static|on` partial expert cache arena.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_BUDGET_BYTES")]
    pub expert_static_budget_bytes: Option<u64>,
    /// Diagnostic test-only JSON map (`{"<layer_id>": [<expert_id>, ...]}`) supplying a per-layer
    /// expert preference permutation for `EXPERT_SWAP_BOUNDARY=static|on`.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_RANKING_JSON")]
    pub expert_static_ranking_json: Option<PathBuf>,
    /// Where `EXPERT_SWAP_BOUNDARY=on` saves the experts' decode use; from the server's `--usage-dir`.
    #[arg(skip)]
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
    /// Attention ownership; dual Qwen supports whole layers, not head shards.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto", value_parser = ["auto", "heads", "layers", "context"])]
    pub attention_placement: String,
    /// Run only the first N layers.
    #[arg(long)]
    pub layers: Option<usize>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// Tokens the K/V record pools hold across sequences (0: planner admission).
    #[arg(long, default_value_t = 32_768)]
    pub pool_tokens: usize,
    /// `GQA_KV_CACHE`: full-attention KV records (BF16 index keys in all formats).
    #[arg(long = "gqa-kv-cache", default_value_t = cuteafd_core::GqaRowServingLayout::Fp8,
        value_parser = parse_qwen4_kv_layout)]
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    /// Prefix mark count rule, resolved from the same actual stride as the arena.
    #[arg(skip)]
    pub planner_mark_rule: Option<crate::shared::prefix::MarkRule>,
    /// Resolve the serving host quota once the final pool and context are known.
    #[arg(skip)]
    pub planner_host_prefix: Option<(crate::shared::prefix::PrefixArgs, usize)>,
    /// Unpinned FITQ vision request and cache quota, resolved against live per-card samples.
    #[arg(skip)]
    pub fitq2_vision: Option<(cuteafd_loader_plan::plan::MediaMode, Option<u64>)>,
    /// Bundled encoder placement priced by the shared solver before local CUDA allocation.
    #[arg(skip)]
    pub serving_encoder: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    /// True only for explicit text-only serving intent. Golden defaults to text-only.
    #[arg(skip = true)]
    pub requested_vision_off: bool,
    /// Actual local encoder checkpoint weights, keyed by physical CUDA ordinal.
    #[arg(skip)]
    pub planner_media_weights: Option<(i32, cuteafd_loader_placement::placement::ResidentWeights)>,
    /// Resolved media embedding-cache quota (host), charged by the recipe.
    #[arg(skip)]
    pub planner_media_cache_bytes: u64,
    /// Sequences with GDN/PLE state (about 115 MiB each).
    #[arg(long, default_value_t = 8)]
    pub slots: usize,
    /// Per-unit rows; 0 selects the shared topology policy.
    #[arg(long, default_value_t = 0)]
    pub prefill_rows: usize,
    /// Units in flight; 0 selects the shared policy within executor capability.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=4))]
    pub prefill_waves: u8,
    /// Explicit per-unit rows for diagnostic cuts, including N=1.
    #[arg(long)]
    pub prefill_units: Option<usize>,
    /// Arithmetic-route policy for already-queued short prompt packing.
    #[arg(long, value_enum, default_value_t = crate::shared::prefill_packing::PackingMode::default())]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Hold the GDN and attention in/out projections (target and MTP layers)
    /// as E4M3 with FP32 128x128 block scales, quantized at load, INSTEAD of
    /// the checkpoint's BF16 (no BF16 copy stays resident): every step shape
    /// runs the `qwen4_*_w8_*` programs (decode: 16-row GEMV, W8A16 TMA above;
    /// prefill: W8A16, bitwise BF16 over the dequantized weights, or W8A8 with
    /// --fp8-prefill-w8a8). Default false: checkpoint BF16.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub fp8_decode: bool,
    /// With --fp8-decode: prefill programs quantize their activations too
    /// (E4M3 per row and 128-K block; the GDN in-projection stays W8A16).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, requires = "fp8_decode")]
    pub fp8_prefill_w8a8: bool,
    /// Scale rule of the FP8 copies made from BF16 weights at load: amax /
    /// 448, the smallest power of two >= it (pow2), or per block whichever of
    /// the two leaves the smaller error (best).
    #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Amax)]
    pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    /// Spark ranks in TP order (HOST:PORT,...) serving the routed experts.
    #[arg(long, conflicts_with_all = ["local_experts", "shared_only"])]
    pub peers: Option<String>,
    /// Internal launcher-only Spark ranks (HOST:PORT,...) serving Remote Engram PLE tables.
    /// Allowed with `--local-experts` (table-only Sparks) or identically equal in order to
    /// `--peers` (hybrid Sparks).
    #[arg(long, hide = true)]
    pub engram_peers: Option<String>,
    /// Where to place the PLE n-gram table: auto (Spark RemoteArena when Sparks fit), local
    /// (coordinator mmap), or spark (require Spark RemoteArena).
    #[arg(long, value_enum, default_value_t = crate::shared::cli::EngramPlacementArg::Auto)]
    pub engram_placement: crate::shared::cli::EngramPlacementArg,
    /// Warm mapped local PLE n-gram table into host page cache in the background after readiness.
    #[arg(long, default_value_t = false)]
    pub engram_warm: bool,
    /// Run the routed experts on this GPU: EXL3 checkpoints through the
    /// coordinator `exl3-qwen4-k45/rtx-tp1` package, FP8 ones through the TP1
    /// `fp8-qwen4` package. `--experts-snapshot` names another checkpoint for
    /// the experts.
    #[arg(long, conflicts_with = "shared_only")]
    pub local_experts: bool,
    /// No routed experts: the MoE output is the shared expert alone (plumbing tests).
    #[arg(long)]
    pub shared_only: bool,
    #[arg(long)]
    pub experts_snapshot: Option<PathBuf>,
    /// TP1 FP8 package directory (default `<libdir>/fp8/fp8-qwen4/tp1`).
    #[arg(long)]
    pub fp8_package: Option<PathBuf>,
    /// Diagnostic paging: keep only N local expert layers resident. By default
    /// all routed experts stay on the GPU; checkpoints that do not fit need Sparks.
    #[arg(long, requires = "local_experts")]
    pub expert_window: Option<usize>,
    /// GPU memory (GiB) kept free of local experts for step workspaces
    /// (logits alone are 4 GiB at 4096 rows).
    #[arg(long, default_value_t = 12)]
    pub expert_reserve_gib: usize,
    /// Native MTP drafts per step (0: no MTP). Loads the MTP layer (`mtp.*`,
    /// its experts local) and verifies up to this many drafts per sequence.
    #[arg(long, default_value_t = 0)]
    pub mtp: usize,
    /// Maximum decode/verify batch rows (`auto`, `64`, or `128`).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Numerical attention recipe rows; automatic uses the actually loaded MTP width.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS")]
    pub attention_plan_rows: Option<usize>,
    /// Hold lm_head as E4M3 with FP32 per-row x 128-K scales (quantized on the
    /// host at load) INSTEAD of BF16: the one head the target (prefill, verify,
    /// golden rows) and the MTP drafts share, every logits row through
    /// `qwen4_head_fp8` in 16-row spans. Default false: both share the BF16 head.
    #[arg(long, alias = "fp8-head", default_value_t = false, action = clap::ArgAction::Set)]
    pub mtp_fp8_head: bool,
    /// External DFlash2 drafter snapshot (Qwen4 MoE on one or two RTX coordinators, beside the
    /// head on the first); instead of native MTP.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Already validated in serve preflight (golden resolves it once at engine entry).
    #[arg(skip)]
    pub parsed_drafter: Option<cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter>,
    /// What every prefix mark holds of the drafter ([`Self::keep_rings`]); fixed before admission.
    #[arg(skip)]
    pub(super) mark_ring_bytes: u64,
    /// The drafter's context-ring storage.
    #[arg(long, default_value = "fp8", requires = "draft",
        value_parser = cuteafd_core::parse_single_kv::<cuteafd_core::GqaPlaneKvLayout>)]
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    #[command(flatten)]
    pub token_io: crate::shared::token_io::TokenIoArgs,
    /// Opt-in elastic VMM config propagated from `ServeArgs.api.sidecar` (`ELASTIC_VMM=off` default).
    #[arg(skip)]
    pub elastic_vmm_config: crate::shared::elastic_vmm::ElasticVmmConfig,
    /// Host cache placement propagated from `ServeArgs.prefix` for elastic VMM startup guards.
    #[arg(skip)]
    pub elastic_host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
}

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Directory with tokens.bin, optional layerNN.bin and logits.bin from
    /// python/reference/families/qwen4/golden.py, a published Flash Next fidelity set,
    /// or the sealed Qwen4 MoE generated-target pilot (reference.json and rows/).
    #[arg(long)]
    pub golden: PathBuf,
    /// Compare exact-row graphed decode/verify logits and persistent state byte
    /// for byte against ungraphed eager execution across short and long contexts.
    #[arg(long)]
    pub replay_check: bool,
    /// Compare speculative decode with plain decode of the same tokens bit for bit: logits and every committed plane, with
    /// 0 to 3 accepted drafts, 1 to 64 rows per step, without and with graphs.
    #[arg(long, conflicts_with = "replay_check")]
    pub spec_check: bool,
    /// Compare real packed and singleton target state/logits on 2..=8 members.
    #[arg(long)]
    pub packed_check: Option<usize>,
    /// One window from the published shared fidelity quick subset (otherwise all eight).
    #[arg(long, requires_all = ["nll", "save_logits"])]
    pub window: Option<String>,
    /// Prefill only the first N tokens, then feed the rest through decode
    /// steps of --step-rows rows (teacher-forced), comparing their rows.
    #[arg(long)]
    pub prefill: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub step_rows: usize,
    /// Feed each layer the golden output of the previous one (prefill only),
    /// so every layer's cosine measures that layer alone.
    #[arg(long)]
    pub teacher_force: bool,
    /// Score every prefill row's logits against the golden (mean NLL, top-1).
    #[arg(long)]
    pub nll: bool,
    /// Save engine logits even without a reference logits.bin: with --nll every prefill row,
    /// otherwise only decode/verify rows after --prefill N. Shared fidelity sets instead write
    /// scored Probe rows, per-window metrics and fidelity.json to a new directory.
    #[arg(long)]
    pub save_logits: Option<PathBuf>,
    /// After the comparison, time this many greedy single-row decode steps.
    #[arg(long, default_value_t = 0)]
    pub bench_decode: usize,
    /// Time this many more prefills of the golden prompt (up to --prefill-rows
    /// tokens) on fresh sequences, without layer downloads.
    #[arg(long, default_value_t = 0)]
    pub bench_prefill: usize,
    /// Prompt length of --bench-prefill (the golden tokens repeated), in
    /// chunks of the engine's prefill rows; default the golden prompt up to
    /// one chunk.
    #[arg(long)]
    pub bench_prefill_tokens: Option<usize>,
    /// With --step-rows k: verify each step speculatively and commit only
    /// this many of its rows (the next step starts after them), checking
    /// GDN/PLE verify-by-replay against the golden logits.
    #[arg(long)]
    pub spec_keep: Option<usize>,
    /// Compare the MTP layer (needs --mtp) with the torch reference in this
    /// directory (python/reference/families/qwen4/mtp.py), teacher forced on the
    /// golden target streams, then stop.
    #[arg(long)]
    pub mtp_oracle: Option<PathBuf>,
    /// Token I/O gate after the golden prompt, then stop: the resident
    /// embedding table against the shard, device against host greedy
    /// selection over this many decode steps, and device against host sampling.
    #[arg(long)]
    pub token_check: Option<usize>,
    /// Greedy-decode this many tokens after the golden prompt (--prefill N
    /// truncates it) plainly and with MTP speculation at depth --mtp; the
    /// emitted target IDs and full row hashes must match. Qwen4 MoE takes
    /// the sealed pilot prompt. Reports diagnostic acceptance and step costs.
    #[arg(long)]
    pub spec_decode: Option<usize>,
    /// Prefix-cache restore check at each token P (comma separated): prefill the first P tokens
    /// (of --prefill, default P + --resume-span), capture their snapshot (shared units, the
    /// copied tail unit, the GDN/PLE state mark), restore it into a second sequence, continue
    /// both (prefill in --prefill-chunk rows, then --resume-decode greedy steps) and compare
    /// every layer's rows, the logits, the paged rows, the state slot and the mark round trip
    /// byte for byte (a restore must be exact). Every P runs with every --prefill-chunk.
    #[arg(long, value_delimiter = ',')]
    pub resume_at: Vec<usize>,
    /// Prefill chunk rows of --resume-at, comma separated (default the engine's prefill rows).
    #[arg(long, value_delimiter = ',')]
    pub prefill_chunk: Vec<usize>,
    /// Tokens prefilled past P by --resume-at without --prefill.
    #[arg(long, default_value_t = 1000)]
    pub resume_span: usize,
    #[arg(long, default_value_t = 4)]
    pub resume_decode: usize,
    /// With --resume-at: prefill the second sequence cold on its own units instead of
    /// restoring it (the floor: what page placement alone changes).
    #[arg(long, hide = true)]
    pub resume_cold: bool,
    /// --resume-at attempts on fresh sequences per case (all must be byte-identical).
    #[arg(long, default_value_t = 1)]
    pub resume_repeat: usize,
    /// Multi-sequence 128-row verify + GDN/PLE commit + graphed replay parity oracle (32 x 4 = 128 rows).
    #[arg(long, requires_all = ["nll", "save_logits"])]
    pub wide_batch: bool,
    /// Golden-only diagnostic trial cap (`0 < cap <= 4 GiB` per coordinator rank, e.g. `4GiB`) for
    /// the `qwen4_moe` 1- or 2-RTX (0-Spark all-local or 1..=8-Spark remote/hybrid) whole-layer /
    /// FP8-GQA-KV / no-vision decode-graph census. MTP is off unless paired with --spec-check,
    /// --mtp 3, one RTX with Sparks, live buckets, 16 slots, max rows 16 and verify rows all.
    /// Charged once per coordinator rank
    /// pre-KV via the shared `QwenMoe` solver (Sparks capture no decode graphs and receive zero
    /// graph allowance); unavailable on `serve-qwen4` and `plan`, with no environment fallback.
    #[arg(long)]
    pub graph_census_trial_cap: Option<cuteafd_core::memory_policy::Size>,
    /// Absolute new path for ordered physical observer JSONL evidence during `--graph-census-trial-cap`
    /// (1-RTX writes `<path>`; 2-RTX derives `<stem>.rank0.jsonl` and `<stem>.rank1.jsonl`).
    #[arg(long, requires = "graph_census_trial_cap")]
    pub graph_census_jsonl: Option<PathBuf>,
    /// Maximum decode row count for the ordered graph census (`4..=16`, default `4`).
    #[arg(long, default_value_t = 4, requires = "graph_census_trial_cap")]
    pub graph_census_max_rows: usize,
    /// Target verify cases after decode, as widths or sequences x width (e.g. `2,8,9x4,16x4`).
    /// Each width is 1..=16, with at most 64 total rows per case. Use `all` alone for
    /// 2..=64 packed rows (16 slots), testing verify and requested decode counts at
    /// every admitted QSA stride, short and long. At 8192 context this needs a pool
    /// of at least 69,632 tokens (16 sequences of 17 allocation units each).
    #[arg(long, value_delimiter = ',', requires = "graph_census_trial_cap")]
    pub graph_census_verify_rows: Vec<String>,
    /// Drain and sample after each newly captured segment so single-capture deltas are isolated (`true`),
    /// or settle only at completed cycle boundaries (`false`, refusing single-capture aggregate attribution).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, requires = "graph_census_trial_cap")]
    pub graph_census_isolate_captures: bool,
}

/// Every engine startup refuses an external drafter it would not load: `--draft` drafts for
/// Qwen4 MoE on one or two RTX coordinators (beside the head on the first), with non-BMS or
/// BMS (`i4m`, `i8:i4m`, `i4mr`) target KV, instead of native MTP.
pub(super) fn check_draft_target(architecture: Qwen4Architecture, args: &EngineArgs) -> Result<()> {
    ensure!(args.draft.is_none() || architecture == Qwen4Architecture::Moe && args.mtp == 0,
        "--draft (DFlash2) needs Qwen4 MoE without --mtp");
    Ok(())
}

impl EngineArgs {
    /// Load and validate `#1576` `EXPERT_SWAP_BOUNDARY` options (refusing diagnostic overrides
    /// when `EXPERT_SWAP_BOUNDARY=off` and duplicate numeric keys in ranking JSON).
    pub fn expert_swap_options(
        &self,
    ) -> Result<cuteafd_loader_qwen4::families::qwen4::fitq2::Qwen4ExpertSwapOptions> {
        if !self.expert_swap_boundary.is_enabled() {
            ensure!(
                self.expert_static_budget_bytes.is_none()
                    && self.expert_static_ranking_json.is_none(),
                "--expert-static-budget-bytes and --expert-static-ranking-json require EXPERT_SWAP_BOUNDARY=static or on"
            );
            return Ok(Default::default());
        }
        let ranking = self
            .expert_static_ranking_json
            .as_deref()
            .map(cuteafd_loader_qwen4::families::qwen4::fitq2::load_expert_static_ranking)
            .transpose()?;
        Ok(cuteafd_loader_qwen4::families::qwen4::fitq2::Qwen4ExpertSwapOptions {
            boundary: self.expert_swap_boundary,
            budget_bytes: self.expert_static_budget_bytes,
            ranking,
            saved_use: self.saved_use.clone(),
        })
    }

    /// Active `#1521` KV-tiering mode for serving launches (`Off` on golden / direct engine runs).
    pub(super) fn kv_tier_mode(&self) -> crate::shared::kv_paging::KvTierMode {
        self.planner_host_prefix
            .as_ref()
            .map_or(crate::shared::kv_paging::KvTierMode::Off, |(prefix, _)| {
                prefix.kv_tier.into_mode()
            })
    }

    fn planned_mark_slots(&self, mark_bytes: u64) -> Result<u64> {
        ensure!(mark_bytes > 0, "Qwen prefix mark stride is empty");
        Ok(match self.planner_mark_rule {
            Some(rule) => cuteafd_core::prefix::mark_slots_with_host(rule.lanes as u64,
                rule.entries as u64, mark_bytes, rule.budget_bytes, rule.host),
            None => cuteafd_loader_qwen4::placement::families::qwen4::DEFAULT_MARK_SLOTS,
        })
    }

    /// Prefix marks hold the drafter's rings from here on, if there is a drafter.
    pub(super) fn keep_rings(&mut self) -> Result<()> {
        self.mark_ring_bytes = self.resolve_drafter()?.map_or(0, |drafter| drafter.config().ring_bytes(self.draft_kv_cache));
        Ok(())
    }

    /// The same object supplies the block size, owner sizing, programs and
    /// actual native load. A stale preflight descriptor fails closed.
    pub(super) fn resolve_drafter(&self) -> Result<Option<std::borrow::Cow<'_, cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter>>> {
        use cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter;
        use std::borrow::Cow;
        match (&self.draft, &self.parsed_drafter) {
            (None, None) => Ok(None),
            (Some(path), None) => Ok(Some(Cow::Owned(ParsedDrafter::read(path)?))),
            (Some(path), Some(parsed)) => {
                parsed.require_snapshot(path)?;
                Ok(Some(Cow::Borrowed(parsed)))
            }
            (None, Some(_)) => anyhow::bail!("Qwen4 DFlash2 preflight descriptor without --draft"),
        }
    }

    fn flash_decode_shape(&self, checkpoint: &Checkpoint, experts: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
        prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan, decode_rows: usize)
        -> cuteafd_loader_qwen4::families::qwen4::FlashDecodeShape {
        cuteafd_loader_qwen4::families::qwen4::FlashDecodeShape {
            local_exl3: self.local_experts && self.peers.is_none() && self.expert_window.is_none()
                && experts.is_some_and(|catalog| catalog.exl3().is_some()) && self.layers.is_none() && !self.shared_only
                && cuteafd_loader_qwen4::families::qwen4::FlashDecodeShape::has_qualified_ple(checkpoint),
            kv: self.kv_format, decode_rows: decode_rows as u64, prefill_rows: prefill.unit_rows, prefill_waves: prefill.waves,
            slots: self.slots as u64, mtp_depth: self.mtp,
            fp8_projections: self.fp8_decode, fp8_head: self.mtp_fp8_head,
        }
    }

    fn resolved_prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        self.resolved_prefill_for(Qwen4Architecture::FlashNext)
    }

    pub(super) fn resolved_prefill_for(&self, arch: Qwen4Architecture)
        -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        let ranks = self.peers.as_deref().map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
        let local = self.local_experts || (ranks == 0 && !self.shared_only);
        let limits = match arch {
            Qwen4Architecture::FlashNext => cuteafd_loader_qwen4::families::qwen4::prefill_limits(local),
            Qwen4Architecture::Moe => cuteafd_loader_qwen4::plan::families::qwen4_moe::prefill_limits(local),
        };
        let shape = prefill_shape(if local { 0 } else { ranks }, limits,
            PrefillOverrides {
                unit_rows: self.prefill_units.or((self.prefill_rows > 0).then_some(self.prefill_rows)).map(|r| r as u64),
                waves: (self.prefill_waves > 0).then_some(u64::from(self.prefill_waves)),
                span_rows: self.prefill_units.and_then(|_| (self.prefill_rows > 0).then_some(self.prefill_rows as u64)),
                reserve_rows: None,
            })?;
        ensure!(shape.waves == 1 || self.peers.is_some() || self.shared_only,
            "Qwen prefill units need Spark experts or shared-only diagnostics");
        cuteafd_bench::context::ResolvedSettings::prefill(shape)
            .value("prefill-rows", shape.span_rows).value("prefill-units", shape.unit_rows).publish();
        Ok(shape)
    }

    fn prefill_shape(&self) -> Result<Option<cuteafd_loader_placement::serving_capacity::PrefillShape>> {
        self.prefill_shape_for(Qwen4Architecture::FlashNext)
    }

    pub(super) fn prefill_shape_for(&self, arch: Qwen4Architecture)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::PrefillShape>> {
        let shape = self.resolved_prefill_for(arch)?;
        // Qwen4 MoE is a `units`-mode family (`family-keys.sh`): keep `run_prefill_units`
        // active even at `waves == 1` when `--prefill-units` is omitted, while keeping
        // FlashNext's single-wave monolithic path unchanged.
        Ok((matches!(arch, Qwen4Architecture::Moe) || self.prefill_units.is_some() || shape.waves > 1)
            .then_some(shape.units()))
    }

    /// Per-wave tables, PLE gathers and Spark workers never hold the whole span.
    fn prefill_wave_rows(&self) -> usize {
        self.prefill_wave_rows_for(Qwen4Architecture::FlashNext)
    }

    pub(super) fn prefill_wave_rows_for(&self, arch: Qwen4Architecture) -> usize {
        let family = arch.family_id();
        let decode = self.resolved_decode_rows_for(family, self.slots.max(1) as u64).unwrap_or(engine::DECODE_ROWS);
        self.prefill_units
            .or((self.prefill_rows > 0).then_some(self.prefill_rows))
            .or_else(|| self.resolved_prefill_for(arch).ok().and_then(|p| usize::try_from(p.unit_rows).ok()))
            .unwrap_or(4096)
            .max(decode)
    }

    pub(super) fn resolved_decode_rows(&self, concurrency: u64) -> Result<usize> {
        self.resolved_decode_rows_for(Qwen4Architecture::FlashNext.family_id(), concurrency)
    }

    pub(super) fn resolved_decode_rows_for(&self, family: &str, concurrency: u64) -> Result<usize> {
        let gpus = 1 + usize::from(self.split_device.is_some());
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows(
            family,
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: concurrency.max(1),
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length: (self.mtp > 0).then_some(self.mtp as u32),
            },
        )?;
        Ok(cuteafd_loader_qwen4::families::qwen4::decode_capacity(usize::try_from(rows)?))
    }

}

/// Validated CPU-side startup contract for `Qwen4Architecture::Moe` before any GPU allocation.
#[derive(Debug, Clone)]
pub(super) struct MoeStartupPlan {
    pub shape: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::Shape,
    pub encoder: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    pub decode_rows: usize,
    pub prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan,
    pub mtp: bool,
    pub devices: Vec<i32>,
}

/// Pure decision for which routed EXL3 capacity modules `with_moe_engine_media`
/// preloads inside `RuntimeInventory::measure(..., PreWeight)` so their CUDA driver
/// code residency is measured in the pre-weight sample with zero late module loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MoeExl3PreloadPlan {
    pub target_rows: Option<usize>,
    pub mtp_rows: Option<usize>,
}

impl MoeExl3PreloadPlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve(
        has_exl3_catalog: bool,
        sparks: usize,
        onboard: Option<usize>,
        allow_local_fallback: bool,
        mtp: bool,
        mtp_on_sparks: bool,
        plan_rows: usize,
        local_fallback_rows: Option<usize>,
    ) -> Self {
        if !has_exl3_catalog {
            return Self { target_rows: None, mtp_rows: None };
        }
        let max_rows = local_fallback_rows.map_or(plan_rows, |fb| plan_rows.max(fb));
        let target_rows = (sparks == 0 || onboard != Some(0) || allow_local_fallback)
            .then_some(max_rows);
        let mtp_rows = (mtp && !mtp_on_sparks).then_some(max_rows);
        Self { target_rows, mtp_rows }
    }
}

/// Validate MoE startup options and construct the exact `moe_plan::Shape` without touching CUDA.
pub(super) fn validate_moe_startup_args(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    mount_mode: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode,
) -> Result<MoeStartupPlan> {
    validate_moe_startup_args_for(args, cfg, mount_mode, MoeStartupMode::Public)
}

// This mode is not a CLI option, environment override, or serving capability.
// Only the explicitly ignored, private qualification harness can construct it.
#[derive(Clone, Copy)]
enum MoeStartupMode {
    Public,
    #[cfg(test)]
    EmbeddingQualification,
}

fn validate_moe_startup_args_for(
    args: &EngineArgs, cfg: &Qwen4Config,
    mount_mode: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode,
    mode: MoeStartupMode,
) -> Result<MoeStartupPlan> {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    use cuteafd_loader_placement::{placement::attention, placement::AttentionPlacement, placement::Onboard};
    use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan;
    ensure!(cfg.architecture == Qwen4Architecture::Moe, "expected Qwen4Architecture::Moe");
    let _ = args.expert_swap_options()?;
    ensure!(
        !args.expert_swap_boundary.is_enabled(),
        "qwen4_moe: EXPERT_SWAP_BOUNDARY={} requires a native FITQ 2.0 slot-ABI checkpoint \
         (FP8 and MC EXL3 checkpoints are not supported)",
        args.expert_swap_boundary
    );
    let mut devices = vec![args.device];
    if let Some(peer) = args.split_device {
        ensure!(peer != args.device, "Qwen4 MoE dual devices must differ");
        devices.push(peer);
    }
    let rtx = devices.len();
    let sparks = args.peers.as_deref().map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
    let allow_rht128_i4mr = moe_plan::is_public_rht128_i4mr(rtx, sparks, args.kv_format);
    if !allow_rht128_i4mr {
        cuteafd_core::require_p3d_row_serving(cfg.family_id(), args.kv_format, None)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let requested = attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
    let attention = match requested {
        None | Some(AttentionPlacement::Layers) => AttentionPlacement::Layers,
        Some(AttentionPlacement::Heads) => {
            cuteafd_loader_qwen4::families::qwen4::head_split::MoeLaunch {
                cfg,
                gpus: rtx,
                kv_format: args.kv_format,
                decode_rows: args.decode_rows.as_option().map_or(engine::DECODE_ROWS, |rows| rows as usize),
                original_core: args.core_view == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
                fitq2: false,
            }
            .check()?;
            AttentionPlacement::Heads
        }
        Some(other) => anyhow::bail!(
            "Qwen4 MoE does not support ATTENTION_PLACEMENT={other}; use auto, layers, or heads on 2 RTX"
        ),
    };
    ensure!(
        !args.shared_only && args.expert_window.is_none(),
        "Qwen4 MoE requires admitted resident/Spark routed experts; --shared-only and --expert-window are unsupported"
    );
    ensure!(
        args.layers.is_none_or(|n| n == cfg.layers),
        "Qwen4 MoE whole-engine startup requires all {} layers",
        cfg.layers
    );
    let embedding_home = moe_plan::embedding_home(
        args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Host);
    match mode {
        MoeStartupMode::Public => moe_plan::require_qualified_embedding(embedding_home)?,
        #[cfg(test)]
        MoeStartupMode::EmbeddingQualification => {
            host_embedding_qualification::require_controls(args)?;
        }
    }
    ensure!(
        !args.fp8_decode && !args.fp8_prefill_w8a8 && !args.mtp_fp8_head,
        "Qwen4 MoE core projections and shared lm_head are BF16-only; disable --fp8-decode / --mtp-fp8-head"
    );
    cuteafd_loader_placement::placement::executor_modes::QWEN4_MOE.check_attention(requested, rtx, rtx == 2)?;
    ensure!(
        sparks > 0 || args.local_experts,
        "Qwen4 MoE requires --peers (Spark ranks) or --local-experts for routed experts"
    );
    let encoder = match &args.serving_encoder {
        Some(enc) if enc.kind != EncoderKind::Off => Some(enc.clone()),
        _ => None,
    };
    if encoder.is_none() {
        ensure!(
            args.planner_media_weights.is_none() && args.planner_media_cache_bytes == 0,
            "Qwen4 MoE media weights/cache require a planned serving_encoder"
        );
    }
    if let Some(enc) = &encoder {
        cuteafd_loader_qwen4::placement::families::qwen4::encoder::validate_tower_home(enc, rtx, sparks)?;
    }
    let prefill = args.resolved_prefill_for(Qwen4Architecture::Moe)?;
    ensure!(
        (1..=4).contains(&prefill.waves)
            && (sparks > 0 || prefill.waves == 1)
            && cuteafd_loader_qwen4::plan::families::qwen4_moe::CAPACITIES
                .contains(&(u32::try_from(prefill.unit_rows).unwrap_or(0))),
        "Qwen4 MoE prefill {} x {} rows has no admitted slot (supported: 1 to 4 Spark waves or 1 local wave of 64, 128, 2048, 2752, or 4096 rows)",
        prefill.waves,
        prefill.unit_rows
    );
    let decode_rows = args.resolved_decode_rows_for(cfg.family_id(), args.slots.max(1) as u64)?;
    ensure!(
        decode_rows == engine::DECODE_ROWS,
        "Qwen4 MoE decode/verify capacity is {} rows (resolved {})",
        engine::DECODE_ROWS,
        decode_rows
    );
    let mtp = args.mtp > 0;
    if args.kv_format.bms_layout().is_some() {
        ensure!(args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
            "Qwen4 BMS live decode is unqualified");
        ensure!(!mtp, "Qwen4 MoE BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=dflash2 or off");
        ensure!(decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
            "{}", cuteafd_core::BmsError::DecodeRows(decode_rows));
    }
    let geometry = if attention == AttentionPlacement::Heads {
        cuteafd_loader_qwen4::serving_capacity::qwen_cache_geometry_heads_rows(
            cfg, cfg.layers, mtp, args.kv_format, decode_rows,
        )?
    } else {
        cuteafd_loader_qwen4::serving_capacity::qwen_cache_geometry_rows_for_moe_rht128(
            cfg, cfg.layers, mtp, args.kv_format, decode_rows, rtx, sparks,
        )?
    };
    let mark_bytes = geometry.ranks[0].retained_mark_bytes;
    let retained_marks = u32::try_from(args.planned_mark_slots(mark_bytes.checked_add(args.mark_ring_bytes).context("Qwen4 MoE prefix mark overflow")?)?)?;
    let host_cache_bytes = match &args.planner_host_prefix {
        Some((prefix, _)) if prefix.prefix_cache_entries == 0 || !prefix.host_cache_bytes.enabled() => Some(0),
        Some((prefix, _)) => match prefix.host_cache_bytes {
            crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
            crate::shared::prefix::HostBudget::Auto => None,
        },
        None => Some(0),
    };
    let onboard = match args.onboard.map(|s| s.resolve(cfg.layers)) {
        None | Some(Onboard::Auto) => None,
        Some(Onboard::Layers(count)) => Some(count),
    };
    let decode_reserve_chunk = args
        .planner_host_prefix
        .as_ref()
        .map_or(
            cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
            |(prefix, _)| prefix.reserve.kv_decode_reserve_chunk as u64,
        );
    ensure!(decode_reserve_chunk > 0, "--kv-decode-reserve-chunk must be positive");
    let limit = crate::shared::memory::budget::resident_weight_limit();
    let shape = moe_plan::Shape {
        embedding_home,
        attention,
        rtx,
        sparks,
        onboard,
        mtp,
        mtp_on_sparks: false,
        graphs: args.decode_graphs,
        live_core: args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On,
        prefill_rows: usize::try_from(prefill.unit_rows)?,
        prefill_waves: usize::try_from(prefill.waves)?,
        decode_rows,
        separate_prefill_slot: true,
        context_pin: (args.max_context > 0).then_some(args.max_context as u64),
        sequences: u32::try_from(args.slots.max(1)).unwrap_or(u32::MAX),
        retained_marks,
        mark_ring_bytes: args.mark_ring_bytes,
        pool_pin: (args.pool_tokens > 0).then_some(args.pool_tokens as u64),
        resident_weight_limit: (limit.0 > 0).then_some(limit.0),
        host_cache_bytes,
        mount_mode,
        kv_format: args.kv_format,
        decode_reserve_chunk,
    };
    Ok(MoeStartupPlan { shape, encoder, decode_rows, prefill, mtp, devices })
}

/// Mirror the planner's 2-pass remote/local decision rule at engine startup when `Auto` onboarding
/// is combined with Spark `--peers` and unset `--prefill-waves`: if the remote Spark pass fails
/// (under valid Spark memory policy) or local `1 x <=4096` matches/beats its search-phase KV pool,
/// adopt the local 1-wave pass instead of failing with all-local excluded.
pub(crate) fn admit_qwen_with_local_fallback<T, E>(
    remote_args: EngineArgs,
    local_args: Option<EngineArgs>,
    spark_caps: &[u64],
    mut run_pass: impl FnMut(&EngineArgs) -> std::result::Result<T, E>,
    solved_of: impl Fn(&T) -> &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<(EngineArgs, T)>
where
    E: std::fmt::Display,
{
    let Some(local_args) = local_args else {
        let out = run_pass(&remote_args).map_err(|e| anyhow::anyhow!("{e}"))?;
        return Ok((remote_args, out));
    };
    let remote = run_pass(&remote_args);
    if remote.is_err() && cuteafd_loader_plan::plan::layout::has_invalid_spark_policy_caps(spark_caps) {
        return Err(anyhow::anyhow!("{}", remote.err().unwrap()));
    }
    let local = run_pass(&local_args);
    match (remote, local) {
        (Err(_), Ok(local_out)) => Ok((local_args, local_out)),
        (Err(remote_err), Err(local_err)) => {
            anyhow::bail!("{remote_err}; local 1-wave fallback also failed: {local_err}")
        }
        (Ok(remote_out), Ok(local_out))
            if cuteafd_loader_plan::plan::layout::prefer_local_solved(
                solved_of(&local_out),
                solved_of(&remote_out),
            ) =>
        {
            Ok((local_args, local_out))
        }
        (Ok(remote_out), _) => Ok((remote_args, remote_out)),
    }
}

/// Core fallback helper for opening Qwen4 MoE's `ProgramKit` with local 1-wave fallback when
/// `Auto` onboarding + `--peers` + unset `--prefill-waves` runs on a kit lacking the SM121 Spark role.
fn resolve_moe_kit_with_local_fallback<T>(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    mount_mode: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode,
    mode: MoeStartupMode,
    has_fp8_moe: bool,
    allow_local_fallback: bool,
    mut open_kit: impl FnMut(bool) -> Result<T>,
) -> Result<(EngineArgs, MoeStartupPlan, T)> {
    let plan = validate_moe_startup_args_for(args, cfg, mount_mode, mode)?;
    match open_kit(plan.shape.sparks > 0 && has_fp8_moe) {
        Ok(opened) => Ok((args.clone(), plan, opened)),
        Err(remote_err)
            if allow_local_fallback
                && plan.shape.sparks > 0
                && has_fp8_moe
                && !plan.encoder.as_ref().is_some_and(|e| !e.spark_ranks().is_empty()) =>
        {
            let mut local_args = args.clone();
            local_args.engram_peers = args.engram_peers.clone().or_else(|| args.peers.clone());
            local_args.peers = None;
            local_args.local_experts = true;
            let local_plan = validate_moe_startup_args_for(&local_args, cfg, mount_mode, mode)?;
            match open_kit(false) {
                Ok(opened) => Ok((local_args, local_plan, opened)),
                Err(local_err) => anyhow::bail!(
                    "{remote_err:#}; local 1-wave fallback also failed: {local_err:#}"
                ),
            }
        }
        Err(err) => Err(err),
    }
}

/// Open Qwen4 MoE's sealed `ProgramKit` with the same local 1-wave fallback as the planner when
/// `Auto` onboarding + `--peers` + unset `--prefill-waves` runs on a kit lacking the SM121 Spark role.
#[allow(clippy::too_many_arguments)]
fn open_moe_kit_with_local_fallback(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    mount_mode: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode,
    mode: MoeStartupMode,
    kit: &cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::ProgramKit,
    has_fp8_moe: bool,
    native_lib: Option<&std::path::Path>,
    allow_local_fallback: bool,
) -> Result<(
    EngineArgs,
    MoeStartupPlan,
    cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::ExpertPrograms,
    cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::CorePrograms,
)> {
    let (chosen_args, chosen_plan, (expert, core)) = resolve_moe_kit_with_local_fallback(
        args, cfg, mount_mode, mode, has_fp8_moe, allow_local_fallback,
        |require_spark| kit.open_with_native_lib(require_spark, native_lib),
    )?;
    Ok((chosen_args, chosen_plan, expert, core))
}

/// The checkpoint and native library, opened on the calling thread.
pub struct Opened {
    pub checkpoint: Checkpoint,
    pub cfg: Qwen4Config,
    pub library: std::sync::Arc<NativeLibrary>,
    /// Complete routed headers for local ownership or exact Spark admission;
    /// bundled MTP experts remain coordinator-local with Spark peers.
    pub experts: Option<cuteafd_loader_placement::OfficialV41Catalog>,
    /// Qwen4 MoE routed sources: the validated publication inventory and its tensor offsets.
    pub moe: Option<std::sync::Arc<cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::ExpertSources>>,
    /// Native FITQ 2.0 Qwen4 MoE validated execution state (zero legacy `Exl3Catalog`).
    pub fitq2: Option<Box<fitq2_startup::OpenedFitq2>>,
}

/// Full loader owners, retained until the caller drains all streams.
struct MoeLoadedOwners<'a> {
    streams: Vec<std::rc::Rc<crate::shared::memory::device::Stream<'a>>>,
    embedding: crate::shared::token_io::TokenEmbedding<'a>,
    model_weights: weights::Qwen4Weights<'a>,
    ple: Option<ple::PleTable<'a>>,
    hybrid: engine::HybridExperts<'a>,
    _loader: weights::Qwen4Loader<'a>,
}

impl Opened {
    fn fp8(&self) -> Option<&Fp8ExpertTensors> {
        self.experts.as_ref().and_then(|c| c.fp8())
    }

    /// Whether Spark ranks take BF16 rows: always for Qwen4 MoE, whose ranks reply the
    /// BF16 combined sum; otherwise as the checkpoint's expert inputs require.
    pub(super) fn spark_bf16(&self) -> bool {
        self.cfg.architecture == Qwen4Architecture::Moe || self.checkpoint.spark_input_is_bf16()
    }
}

fn required_fp8_programs(args: &EngineArgs, decode_rows: usize) -> Vec<String> {
    let mut required = Vec::new();
    let decode_cap = if decode_rows <= engine::DECODE_ROWS { "m64" } else { "m128" };
    if args.fp8_decode {
        let suffix = args.kv_format.program_suffix();
        required.push(format!("qwen4_attn_post_c{suffix}"));
        for cap in [decode_cap, "m4096"] {
            required.extend([format!("qwen4_gdn_w8_{cap}"),
                format!("qwen4_attn_projection_w8_{cap}"), format!("qwen4_attn_o_w8_{cap}")]);
        }
    }
    if args.mtp_fp8_head { required.push("qwen4_head_fp8".into()); }
    required
}

fn attention_plan(args: &EngineArgs, loaded_mtp: bool)
    -> std::result::Result<cuteafd_core::coordinator_programs::AttentionReductionPlan,
        cuteafd_core::coordinator_programs::AttentionPlanError>
{
    let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
        engine::DECODE_ROWS, loaded_mtp.then_some(args.mtp), args.attention_plan_rows)?;
    cuteafd_bench::context::set_resolved("attention-plan-rows", &plan.rows().to_string());
    Ok(plan)
}

#[cfg(test)]
mod weight_representation_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        engine: EngineArgs,
    }

    #[test]
    fn every_engine_startup_refuses_a_drafter_it_would_not_load() {
        use Qwen4Architecture::{FlashNext, Moe};
        let plain = args(&[]).unwrap();
        assert!(check_draft_target(FlashNext, &plain).is_ok() && check_draft_target(Moe, &plain).is_ok());
        let draft = args(&["--draft", "/drafter"]).unwrap();
        assert!(check_draft_target(Moe, &draft).is_ok());
        // Two RTX owners keep the drafter beside the head on the first (#551), and BMS KV
        // (`i4m`, `i8:i4m`, `i4mr`) is accepted on 1x/2x RTX and RTX+Sparks (#788).
        for extra in [
            &["--split-device", "1"][..],
            &["--gqa-kv-cache", "i4m"][..],
            &["--gqa-kv-cache", "i8:i4m"][..],
            &["--gqa-kv-cache", "i4mr"][..],
            &["--split-device", "1", "--gqa-kv-cache", "i4mr"][..],
            &["--peers", "10.0.0.1:9870", "--gqa-kv-cache", "i4mr"][..],
        ] {
            let ok = args(&[&["--draft", "/drafter"][..], extra].concat()).unwrap();
            assert!(check_draft_target(Moe, &ok).is_ok(), "{extra:?}");
        }
        // Flash Next has no external drafter path: golden and probe commands refuse it too.
        assert!(check_draft_target(FlashNext, &draft).unwrap_err().to_string().contains("--draft"));
        let refused = args(&["--draft", "/drafter", "--mtp", "3"]).unwrap();
        assert!(check_draft_target(Moe, &refused).is_err());
    }

    #[test]
    fn dflash2_preflight_descriptor_is_reused_and_snapshot_mismatch_refused() -> Result<()> {
        let root = tempfile::tempdir()?;
        let config = root.path().join("config.json");
        std::fs::write(&config, include_bytes!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?;
        let mut launch = args(&["--draft", root.path().to_str().unwrap()])?;
        let parsed = launch.resolve_drafter()?.context("golden descriptor missing")?.into_owned();
        assert_eq!(parsed.config().block, 8);
        let names = cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::program_names(&parsed);
        launch.parsed_drafter = Some(parsed);
        // The worker must not reread the preflight config: if it did, even
        // program selection would now fail instead of keeping the validated value.
        std::fs::remove_file(&config)?;
        let worker = launch.clone();
        let descriptor = worker.resolve_drafter()?.context("worker descriptor missing")?;
        assert!(matches!(descriptor, std::borrow::Cow::Borrowed(_)));
        assert_eq!(cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::program_names(&descriptor), names);
        launch.draft = Some(root.path().join("another"));
        assert!(launch.resolve_drafter().is_err());
        launch.draft = None;
        assert!(launch.resolve_drafter().is_err());
        launch.parsed_drafter = None;
        assert!(launch.resolve_drafter()?.is_none());
        Ok(())
    }

    #[test]
    fn dflash2_mark_rule_prices_the_actual_stride_not_a_target_only_quotient() -> Result<()> {
        use crate::shared::prefix::MarkRule;
        use cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter;
        let mut launch = args(&[])?;
        let cfg = Qwen4Config::from_config(&serde_json::from_str(
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?)?;
        let stride = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry(
            &cfg, cfg.layers, false, cuteafd_core::GqaRowServingLayout::Fp8)?.mark_bytes;
        let parsed = ParsedDrafter::from_value(&serde_json::from_str(
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?)?;
        let ring = parsed.config().ring_bytes(cuteafd_core::GqaPlaneKvLayout::Fp8);
        assert_eq!(launch.planned_mark_slots(stride)?, cuteafd_loader_qwen4::placement::families::qwen4::DEFAULT_MARK_SLOTS);
        launch.planner_mark_rule = Some(MarkRule { lanes: 4, entries: 32, budget_bytes: 2048 << 20, host: false });
        assert_eq!(launch.planned_mark_slots(stride)?, 33);
        assert_eq!(launch.planned_mark_slots(stride + ring)?, 30);
        launch.planner_mark_rule.as_mut().unwrap().host = true;
        assert_eq!(launch.planned_mark_slots(stride)?, 2);
        assert_eq!(launch.planned_mark_slots(stride + ring)?, 2);
        launch.planner_mark_rule.as_mut().unwrap().entries = 0;
        assert_eq!(launch.planned_mark_slots(stride + ring)?, 0);
        assert!(launch.planned_mark_slots(0).is_err());
        Ok(())
    }

    fn args(extra: &[&str]) -> std::result::Result<EngineArgs, clap::Error> {
        Command::try_parse_from(["qwen", "--snapshot", "/missing/checkpoint", "--native-lib", "/missing/native.so"]
            .into_iter().chain(extra.iter().copied())).map(|c| c.engine)
    }

    #[test]
    fn compact_mtp_coordinator_does_not_require_original_weight_shards() -> Result<()> {
        use cuteafd_loader_qwen4::plan::testing::write_qwen4_moe_mc_snapshot_with_drafter;
        for (codebook, bits, core) in [("mcg", 4, "k8-compact"), ("mul1", 2, "k6-compact")] {
            let root = tempfile::tempdir()?;
            write_qwen4_moe_mc_snapshot_with_drafter(root.path(), codebook, bits);
            std::fs::remove_file(root.path().join("core.safetensors"))?;
            let mut launch = args(&["--core-view", core, "--mtp", "3"])?;
            launch.snapshot = root.path().to_owned();
            let cfg = Qwen4Config::read(root.path())?;
            let (_, checkpoint) = open_coordinator(&launch, &cfg)?;
            assert_eq!(checkpoint.core_view(), launch.core_view);
            let experts = checkpoint.tensors.iter().filter(|t|
                t.meta.name.starts_with("mtp.layers.0.mlp.experts.") && t.meta.name.ends_with(".trellis"));
            assert_eq!(experts.count(), 3 * cfg.experts);
        }
        Ok(())
    }

    /// Read every native MTP projection through the serving loader before CUDA upload.
    #[test]
    #[ignore = "requires CUTEAFD_QWEN4_MC_MTP with physical quantized compact draft weights"]
    fn installed_compact_mtp_draft_payloads_match_between_views() -> Result<()> {
        use sha2::{Digest, Sha256};
        let root = std::path::PathBuf::from(std::env::var_os("CUTEAFD_QWEN4_MC_MTP")
            .context("set CUTEAFD_QWEN4_MC_MTP")?);
        let cfg = Qwen4Config::read(&root)?;
        let mut reference = None;
        for core in ["k8-compact", "k6-compact"] {
            let mut launch = args(&["--local-experts", "--core-view", core, "--mtp", "3"])?;
            launch.snapshot = root.clone();
            let (view, checkpoint) = open_coordinator(&launch, &cfg)?;
            assert_eq!(checkpoint.core_view(), launch.core_view);
            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
                &view, cuteafd_loader_qwen4::FAMILIES)?;
            let shape = catalog.routed_experts();
            assert_eq!((shape.draft_stages, shape.draft_experts), (1, cfg.experts));
            let exl3 = catalog.exl3().context("missing EXL3 draft catalog")?;
            // Both TP1 and TP2 targets keep the unsplit native drafter on rank zero.
            let draft = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0)?;
            let (_, arena) = draft.device_arena_layout()?;
            let mut staging = vec![0; draft.staging_bytes()];
            let mut scratch = vec![0; draft.scratch_bytes(&catalog)?];
            let mut digest = Sha256::new();
            let mut bytes = 0;
            let mut projections = 0;
            for (i, load) in draft.loads.iter().enumerate() {
                assert!(load.tensor.starts_with("mtp.layers.0.mlp.experts."));
                projections += usize::from(load.tensor.ends_with(".trellis"));
                let n = draft.read_into(&catalog, i, &mut staging, &mut scratch)
                    .with_context(|| format!("{core} {}", load.tensor))?;
                assert_eq!(n, load.bytes);
                digest.update(load.tensor.as_bytes());
                digest.update(&staging[..n]);
                bytes += n;
            }
            assert_eq!(projections, 3 * cfg.experts);
            let hash = format!("{:x}", digest.finalize());
            println!("{core} projections={projections} bytes={bytes} arena={arena} sha256={hash}");
            let receipt = (bytes, arena, hash);
            assert_eq!(reference.get_or_insert_with(|| receipt.clone()), &receipt);
        }
        Ok(())
    }

    #[test]
    fn remote_catalog_keeps_complete_backbone_without_mtp() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(2, 4);
        write_snapshot(root.path(), &qwen4_config(2), &tensors, None);
        let mut args = args(&["--peers", "127.0.0.1:9870"])?;
        args.snapshot = root.path().to_owned();
        let catalog = expert_catalog(&args)?.context("remote routed catalog")?;
        assert_eq!(args.mtp, 0);
        assert_eq!(catalog.routed_experts().layers, 2);
        let manifest = catalog.exl3().context("EXL3 headers")?;
        for layer in 0..2 {
            assert!(manifest.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 3, 0)?
                .device_arena_layout()?.1 > 0);
        }
        Ok(())
    }

    #[test]
    fn prefill_units_validate_owner_slots_and_preserve_explicit_geometry() -> Result<()> {
        assert_eq!(args(&[])?.prefill_shape()?, None);
        for owners in [vec!["--local-experts"], vec!["--local-experts", "--split-device", "1"]] {
            let mut explicit = owners;
            explicit.extend(["--prefill-rows", "4096", "--prefill-waves", "1"]);
            let parsed = args(&explicit)?;
            assert_eq!(parsed.prefill_shape()?, None);
            assert_eq!(parsed.prefill_wave_rows(), 4096);
        }
        // Qwen4 MoE is a `units`-mode family: `--prefill-rows` + `--prefill-waves 1`
        // (passed by run-family.sh without `--prefill-units`) must keep `prefill_shape`
        // active so `prefill_device` routes through `run_prefill_units` instead of
        // silently falling back to monolithic `self.step()`, while FlashNext stays None.
        for (argv, expected_rows) in [
            (vec!["--local-experts", "--prefill-rows", "4096", "--prefill-waves", "1"], 4096u64),
            (vec!["--local-experts", "--split-device", "1", "--prefill-rows", "4096", "--prefill-waves", "1"], 4096u64),
            (vec!["--local-experts", "--prefill-rows", "128", "--prefill-waves", "1"], 128u64),
            (vec!["--peers", "127.0.0.1:9870", "--prefill-rows", "4096", "--prefill-waves", "1"], 4096u64),
            (vec!["--local-experts"], 4096u64),
        ] {
            let parsed = args(&argv)?;
            let moe_shape = parsed.prefill_shape_for(Qwen4Architecture::Moe)?
                .context("Qwen4 MoE must activate prefill_shape even at waves == 1")?;
            assert_eq!((moe_shape.unit_rows, moe_shape.waves), (expected_rows, 1), "{argv:?}");
            assert!(moe_shape.validate().is_ok(), "{argv:?}");
            if !argv.contains(&"--peers") {
                assert_eq!(parsed.prefill_shape_for(Qwen4Architecture::FlashNext)?, None, "{argv:?}");
            }
        }
        // Admitted host uploads must reconcile with runtime `future_host_workspaces`
        // across waves 1..=4 for both 1-RTX and 2-RTX (with and without MTP / Sparks).
        {
            use cuteafd_loader_qwen4::{placement::families::qwen4::host::HostMemory, placement::families::qwen4::host::UploadInputs, placement::families::qwen4::host::QwenHost, placement::families::qwen4::moe_plan::host_owners, placement::families::qwen4::moe_plan::MountMode, placement::families::qwen4::moe_plan::Shape};
            let hf: serde_json::Value = serde_json::from_str(include_str!(
                "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
            ))?;
            let cfg = Qwen4Config::from_moe_hf(&hf)?;
            let mapped = cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve(1, 0, 0, 0, 0)
                .admit_tables(1 << 30);
            let memory = HostMemory { total: 256 << 30, available: 220 << 30 };
            for (rtx, sparks, mtp, prefill_rows, prefill_waves) in [
                (1usize, 0usize, false, 128usize, 1usize),
                (1, 0, false, 4096, 1),
                (2, 0, false, 4096, 1),
                (2, 0, true, 4096, 1),
                (1, 4, true, 4096, 1),
                (2, 4, true, 4096, 1),
                (1, 6, false, 4096, 2),
                (1, 6, true, 2752, 3),
                (2, 6, true, 2752, 3),
                (1, 6, true, 2048, 4),
                (2, 4, false, 2048, 4),
            ] {
                let shape = Shape {
                    embedding_home: cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0),
                    attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                    rtx,
                    sparks,
                    onboard: Some(if sparks == 0 { cfg.layers } else { 0 }),
                    mtp,
                    mtp_on_sparks: false,
                    graphs: false,
                    live_core: false,
                    prefill_rows,
                    prefill_waves,
                    decode_rows: engine::DECODE_ROWS,
                    separate_prefill_slot: true,
                    context_pin: Some(32_768),
                    sequences: 4,
                    retained_marks: 4, mark_ring_bytes: 0,
                    pool_pin: Some(32_768),
                    resident_weight_limit: None,
                    host_cache_bytes: Some(0),
                    mount_mode: MountMode::PushGroup,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                    decode_reserve_chunk: cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
                };
                let host: QwenHost = host_owners(&cfg, &shape, &mapped, 0, memory, 32_768, sparks > 0)?;
                let pool_pages = 32_768usize / engine::UNIT_ROWS;
                let pages = pool_pages * engine::UNIT_PAGES;
                let mut tables = Vec::new();
                // The flags and formula WorkspaceFactory::create allocates every arena from, so
                // validate_admitted_host below proves actual capacity == census == admission.
                let flags = engine::HostUploadFlags::new(cfg.architecture, rtx, sparks > 0, mtp, false);
                for owner in 0..rtx {
                    for decode in [false, true] {
                        let rows = if decode { engine::DECODE_ROWS } else { prefill_rows };
                        let logits = if decode { engine::DECODE_ROWS } else { 1 };
                        let ws = flags.workspace(&cfg, rows, decode, pages, pool_pages,
                            if decode { 0 } else { prefill_waves }, logits)?;
                        if decode && rtx == 2 && sparks == 0 && !mtp {
                            // A two-owner pack refills each owner's decode page/pool tables (#340 D).
                            let packed = admission::HostWorkspaceBytes::new(&cfg, rows, true, pages, pool_pages,
                                0, false, false, false, logits, true)?;
                            let unpacked = admission::HostWorkspaceBytes::new(&cfg, rows, true, pages, pool_pages,
                                0, false, false, false, logits, false)?;
                            assert_eq!(ws.uploads, packed.uploads, "two-owner decode arena must hold one packed table refill");
                            assert!(ws.staging > unpacked.staging);
                        }
                        let kind = if decode { "decode" } else { "prefill" };
                        tables.push((format!("qwen4/owner-{owner}/{kind}/staging"), ws.staging));
                        tables.push((format!("qwen4/owner-{owner}/{kind}/pinned-logits"), ws.logits));
                    }
                }
                if mtp {
                    let span_rows = prefill_rows * prefill_waves;
                    let mtp_ws = admission::HostWorkspaceBytes::mtp(
                        &cfg, prefill_rows, pages, pool_pages, span_rows.div_ceil(prefill_rows),
                    )?;
                    tables.push(("qwen4/owner-0/mtp-prefill/staging".into(), mtp_ws.staging));
                    tables.push(("qwen4/owner-0/mtp-prefill/pinned-logits".into(), mtp_ws.logits));
                }
                engine::validate_admitted_host(&host, &tables, 0, pool_pages as u64)
                    .with_context(|| format!("rtx={rtx} sparks={sparks} mtp={mtp} prefill={prefill_waves}x{prefill_rows}"))?;
                // Sanity-check FlashNext UploadInputs::bounds_with_decode_rows stays waves-gated.
                let flash = UploadInputs { prefill_rows, waves: 1, spark: sparks > 0, mtp, ple_ids: false, packed_decode_tables: rtx == 1 };
                assert!(flash.bounds_with_decode_rows(&cfg, engine::DECODE_ROWS)?.1.is_none());
            }
        }
        for (rows, waves) in [(512, 1), (1024, 2), (2048, 2), (2752, 2), (4096, 2), (2048, 3), (2048, 4), (2752, 3)] {
            let rows_arg = rows.to_string();
            let waves_arg = waves.to_string();
            let parsed = args(&["--shared-only", "--prefill-units", &rows_arg, "--prefill-waves", &waves_arg])?;
            // This seam stops at admission inputs; graph mode resolves only after the
            // selected programs and graph cache are configured by the serve loop.
            let shape = crate::commands::bench::assert_resolved_family_seam("qwen4",
                &["max-context-tokens", "pool-tokens", "slots", "mtp", "rtx-expert-layers", "attention-plan-rows", "decode-rows",
                    "decode-graph-buckets"], || {
                    crate::commands::bench::fixture_prefix().resolve_entries(16);
                    let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
                    let inputs = admission::inputs(&parsed, &cfg, 48, false, false, None, Some((160, true)), 0)?;
                    Ok(inputs.prefill_shape)
                })?.unwrap();
            assert_eq!((shape.unit_rows, shape.waves), (rows, waves));
            assert_eq!(parsed.prefill_rows, 0);
        }
        for extra in [
            vec!["--prefill-waves", "2"],
            vec!["--shared-only", "--prefill-units", "511"],
            vec!["--shared-only", "--prefill-units", "8192"],
            vec!["--shared-only", "--prefill-units", "4096", "--prefill-waves", "3"],
            vec!["--shared-only", "--prefill-units", "2752", "--prefill-waves", "4"],
        ] {
            assert!(args(&extra)?.prefill_shape().is_err(), "{extra:?}");
        }
        let diagnostic = args(&["--shared-only", "--prefill-rows", "16384", "--prefill-units", "2752",
            "--prefill-waves", "2"])?;
        assert!(diagnostic.prefill_shape().is_err());
        let diagnostic = args(&["--shared-only", "--prefill-rows", "5504", "--prefill-units", "2752",
            "--prefill-waves", "2"])?;
        let shape = diagnostic.prefill_shape()?.unwrap();
        assert_eq!((shape.unit_rows, shape.waves, diagnostic.prefill_rows), (2752, 2, 5504));
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let admitted = admission::inputs(&diagnostic, &cfg, 48, false, false, None, Some((160, true)), 0)?;
        assert_eq!((admitted.prefill_shape, admitted.prefill_rows), (Some(shape), 5504));
        let shape = args(&["--peers", "localhost:9870", "--prefill-rows", "2048", "--prefill-waves", "2"])?.prefill_shape()?.unwrap();
        assert_eq!((shape.unit_rows, shape.slot_rows()), (2048, 4096));
        let mut parsed = args(&["--peers", "localhost:9870", "--prefill-waves", "2"])?;
        let shape = parsed.prefill_shape()?.unwrap();
        assert_eq!((shape.unit_rows, shape.slot_rows()), (4096, 8192));
        parsed.prefill_rows = shape.slot_rows() as usize;
        parsed.prefill_units = Some(shape.unit_rows as usize);
        assert_eq!(parsed.prefill_shape()?, Some(shape));
        assert_eq!(parsed.prefill_wave_rows(), 4096);
        let worker = admission::spark_model(cuteafd_loader_plan::plan::spark_executions::SparkBackend::Fp8,
            parsed.prefill_wave_rows(), shape.waves, engine::DECODE_ROWS, false)?;
        assert_eq!((worker.capacity(), worker.compiled_capacity()), (4096, 4096));
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let admission = admission::inputs(&parsed, &cfg, 48, false, false, None, Some((160, true)), 0)?;
        assert_eq!(admission.prefill_rows, 8192);
        assert_eq!(admission.prefill_shape, Some(shape));
        assert!(required_fp8_programs(&EngineArgs { fp8_decode: true, ..parsed }, engine::DECODE_ROWS)
            .iter().all(|name| !name.contains("m8192")));
        Ok(())
    }

    #[test]
    fn six_spark_prefill_charges_shared_token_table_depth() -> Result<()> {
        let mut parsed = args(&["--peers", "a:9870,b:9870,c:9870,d:9870,e:9870,f:9870"])?;
        let shape = parsed.resolved_prefill()?;
        assert_eq!((shape.unit_rows, shape.waves, shape.span_rows), (2752, 3, 8256));
        parsed.prefill_rows = shape.span_rows as usize;
        parsed.prefill_units = Some(shape.unit_rows as usize);
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let inputs = admission::inputs(&parsed, &cfg, 48, false, false, None, Some((160, true)), 0)?;
        assert_eq!(inputs.prefill_shape, Some(shape.units()));
        assert_eq!(inputs.prefill_rows, 8256);
        let staging = cuteafd_loader_io::formats::mapped_table::MappedStaging::new(
            2752 * cfg.ple_rows(), 3, 64 * cfg.ple_rows(), 160)?;
        assert_eq!(staging.slot_bytes().count(), 8);
        assert_eq!(staging.total_bytes, staging.slot_bytes().sum::<usize>() + staging.workspace_bytes);
        Ok(())
    }

    #[test]
    fn dual_selector_requires_resident_local_experts() {
        assert!(args(&["--split-device", "1"]).is_ok());
        assert!(args(&["--split-device", "1", "--peers", "localhost:1"]).is_ok());
        assert!(args(&["--local-experts", "--split-device", "1"]).is_ok());
        assert!(args(&["--local-experts", "--split-device", "1", "--expert-window", "1"]).is_err());
        assert!(args(&["--local-experts", "--split-device", "1", "--peers", "localhost:1"]).is_err());
        assert!(args(&[]).unwrap().split_device.is_none());
    }

    #[test]
    fn dual_selector_uses_shared_onboarding_and_environment_key() {
        use clap::CommandFactory;
        let command = Command::command();
        let selector = command.get_arguments().find(|arg| arg.get_id() == "split_device").unwrap();
        assert_eq!(selector.get_env(), Some(std::ffi::OsStr::new("CUTEAFD_QWEN_SPLIT_DEVICE")));
        assert!(args(&["--rtx-expert-layers", "all"]).is_ok());
        for policy in ["auto", "all", "0", "5"] {
            assert!(args(&["--local-experts", "--split-device", "1", "--rtx-expert-layers", policy]).is_ok());
        }
        for retired in ["max", "100%"] {
            assert!(args(&["--local-experts", "--split-device", "1", "--rtx-expert-layers", retired]).is_err());
        }
    }

    #[test]
    fn default_bf16_head_and_projections_require_explicit_fp8() {
        for extra in [&[][..], &["--mtp", "1"][..]] {
            let parsed = args(extra).unwrap();
            assert!(!parsed.fp8_decode && !parsed.mtp_fp8_head && !parsed.fp8_prefill_w8a8);
        }
        assert!(!args(&["--mtp-fp8-head", "false"]).unwrap().mtp_fp8_head);
        let parsed = args(&["--fp8-decode", "true", "--mtp-fp8-head", "true", "--fp8-prefill-w8a8", "true"]).unwrap();
        assert!(parsed.fp8_decode && parsed.mtp_fp8_head && parsed.fp8_prefill_w8a8);
        assert!(args(&["--fp8-head", "true"]).unwrap().mtp_fp8_head);
        // The W8A8 switch applies to FP8-only projections only.
        assert!(args(&["--fp8-prefill-w8a8", "true"]).is_err());
    }

    #[test]
    fn attention_plan_uses_loaded_mtp_and_validates_override() {
        for drafts in [1, 3, 63, 100] {
            let draft_arg = drafts.to_string();
            let parsed = args(&["--mtp", &draft_arg]).unwrap();
            let plain = attention_plan(&parsed, false).unwrap();
            assert_eq!(plain.rows(), 1);
            assert_eq!(plain.active_drafts(), None);
            let loaded = attention_plan(&parsed, true).unwrap();
            assert_eq!(loaded.rows(), (drafts + 1).min(engine::DECODE_ROWS));
            assert_eq!(loaded.active_drafts(), Some(drafts));
        }
        for rows in [1, 8, 64] {
            let row_arg = rows.to_string();
            let parsed = args(&["--mtp", "3", "--attention-plan-rows", &row_arg]).unwrap();
            for loaded in [false, true] {
                assert_eq!(attention_plan(&parsed, loaded).unwrap().rows(), rows);
            }
        }
        for row_arg in ["0", "65"] {
            let parsed = args(&["--attention-plan-rows", row_arg]).unwrap();
            assert!(attention_plan(&parsed, false).is_err());
        }
        assert!(args(&["--attention-plan-rows", "auto"]).is_err());
    }

    #[test]
    fn kv_cache_defaults_to_fp8_and_keeps_explicit_bf16() {
        use cuteafd_core::GqaRowServingLayout;
        assert_eq!(args(&[]).unwrap().kv_format, GqaRowServingLayout::Fp8);
        assert_eq!(args(&["--gqa-kv-cache", "bf16"]).unwrap().kv_format, GqaRowServingLayout::Bf16);
        assert_eq!(args(&["--gqa-kv-cache", "fp8"]).unwrap().kv_format, GqaRowServingLayout::Fp8);
        assert_eq!(args(&["--gqa-kv-cache", "fp8:fp8"]).unwrap().kv_format, GqaRowServingLayout::Fp8);
        for value in ["i8", "i8:i4", "i4"] {
            assert_eq!(args(&["--gqa-kv-cache", value]).unwrap().kv_format.to_string(), value);
        }
        for value in ["int8", "i4:i8", "fp8:bf16"] { assert!(args(&["--gqa-kv-cache", value]).is_err(), "{value}"); }
        assert!(args(&["--kv-cache", "bf16"]).is_err());
        assert!(args(&["--kv-format", "bf16"]).is_err());
    }

    #[test]
    fn required_fp8_producer_uses_selected_kv_format() {
        for format in ["bf16", "fp8"] {
            let parsed = args(&["--fp8-decode", "true", "--gqa-kv-cache", format]).unwrap();
            let suffix = if format == "fp8" { "_kv_fp8" } else { "" };
            for (decode_rows, decode_cap) in [(64usize, "m64"), (128, "m128")] {
                let required = required_fp8_programs(&parsed, decode_rows);
                let other = if format == "fp8" { "" } else { "_kv_fp8" };
                assert!(required.contains(&format!("qwen4_attn_post_c{suffix}")));
                assert!(!required.contains(&format!("qwen4_attn_post_c{other}")));
                for cap in [decode_cap.to_string(), "m4096".to_string()] {
                    assert!(required.contains(&format!("qwen4_attn_projection_w8_{cap}")));
                    assert!(required.contains(&format!("qwen4_gdn_w8_{cap}")));
                    assert!(required.contains(&format!("qwen4_attn_o_w8_{cap}")));
                }
            }
        }
    }

    #[test]
    fn fp8_requests_reach_the_checkpoint_instead_of_a_refusal() {
        for extra in [&["--fp8-decode", "true"][..], &["--mtp", "1", "--mtp-fp8-head", "true"][..]] {
            let error = open(&args(extra).unwrap()).err().unwrap().to_string();
            assert!(!error.contains("unsupported"), "{error}");
        }
    }

    #[test]
    fn moe_startup_prices_live_core_only_for_explicit_bucket_mode() -> Result<()> {
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
        let hf = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        for mode in ["auto", "off", "on"] {
            let args = args(&["--local-experts", "--prefill-rows", "64", "--decode-graph-buckets", mode])?;
            let plan = validate_moe_startup_args(&args, &cfg, MountMode::DirectMount)?;
            assert_eq!(plan.shape.live_core, mode == "on");
        }
        Ok(())
    }

    #[test]
    fn moe_startup_validation_and_vision_boundary_are_fail_closed() -> Result<()> {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_qwen4::{placement::families::qwen4::encoder, placement::families::qwen4::moe_plan::MountMode};
        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;

        // Positive 1: 1-RTX local text-only, DirectMount (default 1 x 4096, plus 64 / 2048 / 2752)
        let local1 = args(&["--local-experts", "--prefill-rows", "4096"])?;
        let plan1 = validate_moe_startup_args(&local1, &cfg, MountMode::DirectMount)?;
        assert_eq!((plan1.shape.rtx, plan1.shape.sparks, plan1.shape.prefill_rows, plan1.shape.prefill_waves, plan1.decode_rows), (1, 0, 4096, 1, 64));
        assert!(plan1.encoder.is_none() && !plan1.shape.mtp && plan1.shape.mount_mode == MountMode::DirectMount);
        assert!(plan1.shape.separate_prefill_slot);
        assert_eq!(plan1.shape.embedding_home, cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0));
        let narrow = args(&["--local-experts", "--prefill-rows", "64"])?;
        let narrow_plan = validate_moe_startup_args(&narrow, &cfg, MountMode::DirectMount)?;
        assert_eq!(narrow_plan.shape.prefill_rows, narrow_plan.decode_rows);
        assert_eq!(narrow_plan.shape.prefill_waves, 1);
        assert!(narrow_plan.shape.separate_prefill_slot, "equal rows still have two retained owners");
        for unit in ["2048", "2752"] {
            let local_u = args(&["--local-experts", "--prefill-rows", unit])?;
            let plan_u = validate_moe_startup_args(&local_u, &cfg, MountMode::DirectMount)?;
            assert_eq!((plan_u.shape.prefill_rows, plan_u.shape.prefill_waves), (unit.parse::<usize>()?, 1));
        }

        // Positive 2: 2-RTX + 4 Sparks + MTP + partial onboarding + 128 prefill (defaults to 3 waves), PushGroup
        let peers4 = "10.0.0.1:9870,10.0.0.2:9870,10.0.0.3:9870,10.0.0.4:9870";
        let hybrid2 = args(&[
            "--split-device", "1", "--peers", peers4,
            "--rtx-expert-layers", "10", "--mtp", "3", "--prefill-rows", "128",
        ])?;
        let plan2 = validate_moe_startup_args(&hybrid2, &cfg, MountMode::PushGroup)?;
        assert_eq!((plan2.shape.rtx, plan2.shape.sparks, plan2.shape.onboard, plan2.shape.prefill_rows, plan2.shape.prefill_waves), (2, 4, Some(10), 128, 3));
        assert!(plan2.mtp && plan2.shape.mtp && !plan2.shape.mtp_on_sparks);
        assert_eq!(plan2.shape.mount_mode, MountMode::PushGroup);
        assert_eq!(plan2.devices, vec![0, 1]);

        // Positive 3: 2-RTX local with explicit ATTENTION_PLACEMENT=layers passes startup
        // validation and reaches the one shared admission (2 RTX / 0 Sparks admits).
        let dual_local = args(&["--split-device", "1", "--local-experts", "--attention-placement", "layers", "--prefill-rows", "128"])?;
        let dual_plan = validate_moe_startup_args(&dual_local, &cfg, MountMode::DirectMount)?;
        assert_eq!((dual_plan.shape.rtx, dual_plan.shape.sparks), (2, 0));

        // Positive 4: Spark multi-wave default (3 x 2752) and explicit waves 1..=4 (4096 / 4096 / 2752 / 2048)
        let spark_default = args(&["--peers", peers4])?;
        let spark_default_plan = validate_moe_startup_args(&spark_default, &cfg, MountMode::PushGroup)?;
        assert_eq!((spark_default_plan.shape.prefill_rows, spark_default_plan.shape.prefill_waves, spark_default_plan.prefill.span_rows), (2752, 3, 8256));
        assert_eq!(spark_default.prefill_wave_rows_for(Qwen4Architecture::Moe), 2752);
        for (waves_arg, expected_unit, expected_waves, expected_span) in [
            ("1", 4096usize, 1usize, 4096u64),
            ("2", 4096, 2, 8192),
            ("3", 2752, 3, 8256),
            ("4", 2048, 4, 8192),
        ] {
            let spark_w = args(&["--peers", peers4, "--prefill-waves", waves_arg])?;
            let plan_w = validate_moe_startup_args(&spark_w, &cfg, MountMode::PushGroup)?;
            assert_eq!(
                (plan_w.shape.prefill_rows, plan_w.shape.prefill_waves, plan_w.prefill.span_rows),
                (expected_unit, expected_waves, expected_span),
            );
        }

        // Negative: BF16-only core/head flags, host embedding, non-layer attention, 1-GPU layers, shared-only, partial layers,
        // unsupported prefill unit, local multi-wave, reserve-exceeding Spark waves, no experts
        for bad in [
            &["--local-experts", "--fp8-decode", "true"][..],
            &["--local-experts", "--mtp", "1", "--mtp-fp8-head", "true"][..],
            &["--local-experts", "--embedding-placement", "host"][..],
            &["--local-experts", "--attention-placement", "heads"][..],
            &["--local-experts", "--attention-placement", "layers"][..],
            &["--split-device", "1", "--local-experts", "--attention-placement", "context"][..],
            &["--shared-only"][..],
            &["--local-experts", "--layers", "20"][..],
            &["--local-experts", "--prefill-rows", "512"][..],
            &["--local-experts", "--prefill-waves", "2"][..],
            &["--peers", peers4, "--prefill-rows", "512", "--prefill-waves", "2"][..],
            &["--peers", peers4, "--prefill-rows", "4096", "--prefill-waves", "3"][..],
            &[][..], // neither --peers nor --local-experts
        ] {
            let parsed = args(bad)?;
            assert!(
                validate_moe_startup_args(&parsed, &cfg, MountMode::DirectMount).is_err(),
                "expected refusal for {bad:?}"
            );
        }
        assert!(args(&["--peers", peers4, "--prefill-waves", "5"]).is_err());

        // Serving encoder contract: vision stays enabled even when MEDIA_CACHE_BYTES=0,
        // accepts valid RTX and nonzero Spark ranks, and refuses out-of-range/dangling media state.
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let mk_enc = |kind: EncoderKind, replicas: Vec<usize>| EncoderPlacement {
            kind, weights, scratch, replicas, reason: "test".into(), shortfall: 0,
        };
        let mut rtx0_zero_cache = local1.clone();
        rtx0_zero_cache.serving_encoder = Some(mk_enc(EncoderKind::Rtx { gpu: 0 }, vec![]));
        rtx0_zero_cache.planner_media_cache_bytes = 0;
        let vision_plan = validate_moe_startup_args(&rtx0_zero_cache, &cfg, MountMode::DirectMount)?;
        assert_eq!(vision_plan.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Rtx { gpu: 0 }));

        let mut bad_rtx1_on_single = local1.clone();
        bad_rtx1_on_single.serving_encoder = Some(mk_enc(EncoderKind::Rtx { gpu: 1 }, vec![]));
        assert!(validate_moe_startup_args(&bad_rtx1_on_single, &cfg, MountMode::DirectMount).is_err());

        let mut spark2_on_4 = spark_default.clone();
        spark2_on_4.serving_encoder = Some(mk_enc(EncoderKind::Spark { rank: 2 }, vec![]));
        spark2_on_4.planner_media_cache_bytes = 512 << 20;
        let spark_plan = validate_moe_startup_args(&spark2_on_4, &cfg, MountMode::PushGroup)?;
        assert_eq!(spark_plan.encoder.as_ref().map(|e| e.spark_ranks()), Some(vec![2]));

        let mut bad_spark_on_local = local1.clone();
        bad_spark_on_local.serving_encoder = Some(mk_enc(EncoderKind::Spark { rank: 0 }, vec![]));
        assert!(validate_moe_startup_args(&bad_spark_on_local, &cfg, MountMode::DirectMount).is_err());

        let mut bad_spark_oob = args(&["--peers", "10.0.0.1:9870,10.0.0.2:9870"])?;
        bad_spark_oob.serving_encoder = Some(mk_enc(EncoderKind::Spark { rank: 2 }, vec![]));
        assert!(validate_moe_startup_args(&bad_spark_oob, &cfg, MountMode::PushGroup).is_err());

        let mut dangling_cache = local1.clone();
        dangling_cache.planner_media_cache_bytes = 512 << 20;
        assert!(validate_moe_startup_args(&dangling_cache, &cfg, MountMode::DirectMount).is_err());

        // ExpertAdmission supports MoE onboard layers directly without a dense ExpertCandidate
        let admitted = admission::ExpertAdmission {
            placement: cuteafd_loader_placement::placement::Placement {
                pool_tokens: 32_768,
                pool_limits: cuteafd_loader_placement::placement::PoolLimits(vec![]),
                attention_placement: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                attention_by_kind: vec![],
                peer_row_bytes: 0,
                onboard_layers: 10,
                max_pool_tokens_no_onboard: None,
                layers: vec![],
                movables: vec![],
                expert_ranges: vec![],
                residual: vec![],
                hops: vec![],
                tp2: None,
                draft_experts: None,
                items: vec![],
            },
            candidate: None,
            moe_layers: Some((0..10).collect()),
            moe_experts: None,
            exl3_spark: None,
            spark_sessions: None,
            draft_budget: 0,
            host_headroom: 0,
        };
        admitted.validate_layers(&(0..10).collect::<Vec<_>>())?;
        assert!(admitted.validate_layers(&(0..9).collect::<Vec<_>>()).is_err());
        Ok(())
    }

    #[test]
    fn moe_startup_threads_all_five_kv_formats_and_retired_receipt_flags_are_gone() -> Result<()> {
        use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        for &kv in GqaRowServingLayout::ALL {
            let parsed = args(&["--local-experts", "--prefill-rows", "64", "--gqa-kv-cache", kv.label()])?;
            let plan = validate_moe_startup_args(&parsed, &cfg, MountMode::DirectMount)?;
            assert_eq!(plan.shape.kv_format, kv);
            assert_eq!(plan.shape.decode_rows, 64);
            assert_eq!(plan.decode_rows, 64);
        }
        // #788: i4m, i8:i4m, and rotated i4mr startup validation across 1x/2x RTX + Sparks + DFlash2.
        for (label, extra, mode, exp_rtx, exp_sparks) in [
            ("1rtx-0spark-i4mr-dflash2", &["--local-experts", "--prefill-rows", "4096", "--draft", "/drafter"][..], MountMode::DirectMount, 1usize, 0usize),
            ("2rtx-0spark-i4mr-dflash2", &["--local-experts", "--split-device", "1", "--prefill-rows", "4096", "--draft", "/drafter"][..], MountMode::DirectMount, 2, 0),
            ("1rtx-1spark-i4mr-dflash2", &["--peers", "10.0.0.1:9870", "--prefill-rows", "128", "--draft", "/drafter"][..], MountMode::PushGroup, 1, 1),
            ("2rtx-2spark-i4mr-dflash2", &["--split-device", "1", "--peers", "10.0.0.1:9870,10.0.0.2:9870", "--prefill-rows", "128", "--draft", "/drafter"][..], MountMode::PushGroup, 2, 2),
        ] {
            for kv in ["i4m", "i8:i4m", "i4mr"] {
                let mut argv = extra.to_vec();
                argv.extend(["--gqa-kv-cache", kv]);
                let parsed = args(&argv)?;
                check_draft_target(Qwen4Architecture::Moe, &parsed)?;
                let plan = validate_moe_startup_args(&parsed, &cfg, mode)?;
                assert_eq!((plan.shape.rtx, plan.shape.sparks, plan.decode_rows), (exp_rtx, exp_sparks, 64), "{label} {kv}");
            }
        }
        // Native MTP, DECODE_GRAPH_BUCKETS=on, and >8 Sparks stay fail-closed on BMS.
        let mtp_bms = args(&["--local-experts", "--gqa-kv-cache", "i4mr", "--mtp", "3"])?;
        assert!(validate_moe_startup_args(&mtp_bms, &cfg, MountMode::DirectMount).unwrap_err().to_string().contains("refuses native MTP"));
        let live_bms = args(&["--local-experts", "--gqa-kv-cache", "i4mr", "--decode-graph-buckets", "on"])?;
        assert!(validate_moe_startup_args(&live_bms, &cfg, MountMode::DirectMount).unwrap_err().to_string().contains("live decode is unqualified"));
        let nine_sparks = args(&["--peers", "10.0.0.1:9870,10.0.0.2:9870,10.0.0.3:9870,10.0.0.4:9870,10.0.0.5:9870,10.0.0.6:9870,10.0.0.7:9870,10.0.0.8:9870,10.0.0.9:9870", "--gqa-kv-cache", "i4mr"])?;
        assert!(validate_moe_startup_args(&nine_sparks, &cfg, MountMode::PushGroup).is_err());
        for retired in [&["--qwen4-moe-receipts", "/tmp/witness.json"][..],
            &["--qwen4-moe-preweight-observation", "/tmp/observation.json"][..],
            &["--qwen4-moe-probe-workspaces"][..], &["--qwen4-moe-probe-full-loader"][..]] {
            assert!(args(&[&["--local-experts"][..], retired].concat()).is_err(), "{retired:?}");
        }
        Ok(())
    }

    /// The MoE teardown requires sole ownership of each stream (`Rc::into_inner`); the
    /// engine owns its clones, so no other local clone may outlive the constructor (#328:
    /// a function-scoped `engine_ranks` failed every golden arm after its work finished).
    #[test]
    fn moe_engine_teardown_holds_no_stream_clone_past_the_engine() {
        let source = include_str!("mod.rs");
        // Leading newlines keep these patterns from matching this test's own literals.
        let body = source.split_once("\n    fn with_moe_engine_media<T>(").unwrap().1
            .split_once("\n    fn load_moe_owners<'a>(").unwrap().0;
        let (before, rest) = body.split_once("let mut engine = {").unwrap();
        let (scoped, after) = rest.split_once("\n        };").unwrap();
        assert!(scoped.contains("let engine_ranks") && scoped.contains("std::rc::Rc::clone(stream)"));
        for outside in [before, after] {
            assert!(!outside.contains("Rc::clone(stream") && !outside.contains("Rc::clone(&stream"));
        }
        let teardown = after.find("Rc::into_inner(stream)").unwrap();
        assert!(after.find("drop(engine);").unwrap() < teardown);
    }
}

fn expert_catalog(args: &EngineArgs) -> Result<Option<cuteafd_loader_placement::OfficialV41Catalog>> {
    if !args.local_experts && args.peers.is_none() { return Ok(None); }
    let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
    let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(source, cuteafd_loader_qwen4::FAMILIES)?;
    let _fam = {
        let _inv = catalog.inventory()?;
        cuteafd_loader_qwen4::FAMILIES.iter().copied().find(|f| f.detect(&_inv)).context("catalog family")?
    };
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, _fam, cuteafd_loader_plan::plan::spec::DraftOwnership::selected("qwen4",
        if args.mtp > 0 { "mtp" } else { "off" }))?;
    ensure!(catalog.fp8().is_some() || catalog.exl3().is_some(),
        "Qwen routed experts need FP8 or EXL3 headers; {} has neither", source.display());
    Ok(Some(catalog))
}

fn parse_qwen4_kv_layout(value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    {
        use cuteafd_core::{GqaKvFormat, GqaRowServingLayout, KvPrecision};
        let parsed = value.parse::<GqaKvFormat>().map_err(|e| e.to_string())?;
        if parsed == GqaKvFormat::uniform(KvPrecision::I4mr) {
            // Accepted syntactically here; `open()` and `validate_moe_startup_args_for()`
            // enforce `is_public_rht128_i4mr` (1..=2 RTX, 0..=8 Sparks on Qwen4 MoE) and
            // refuse FlashNext and out-of-range topologies fail-closed.
            return Ok(GqaRowServingLayout::I4mr);
        }
    }
    let layout = cuteafd_core::GqaRowServingLayout::parse_unrotated_bms(value).map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_row_serving("qwen4", layout, None).map_err(|e| e.to_string())?;
    Ok(layout)
}

// Compact MC deployments can omit the original BF16 core and MTP stacks.
// Bind both the coordinator and the routed catalog to the same selected view.
fn open_coordinator(args: &EngineArgs, cfg: &Qwen4Config) -> Result<(CheckpointView, Checkpoint)> {
    if cfg.architecture == Qwen4Architecture::FlashNext {
        ensure!(args.core_view == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            "CORE_VIEW={} is unsupported for {}", args.core_view.name(), cfg.family_id());
    }
    let view = CheckpointView::select(&args.snapshot, args.core_view)?;
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(
        cuteafd_loader_qwen4::FAMILIES, &view, args.local_experts, args.mtp > 0)?;
    Ok((view, checkpoint))
}

pub fn open(args: &EngineArgs) -> Result<Opened> {
    Ok(open_for(args, None)?.0)
}

fn open_for(
    args: &EngineArgs,
    native: Option<cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNativeFormat>,
) -> Result<(Opened, Option<cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNative>)> {
    let cfg = Qwen4Config::read(&args.snapshot)?;
    let rtx = 1 + usize::from(args.split_device.is_some());
    let sparks = args.peers.as_deref().map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
    let allow_rht128_i4mr = cfg.architecture == Qwen4Architecture::Moe
        && cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(rtx, sparks, args.kv_format);
    if !allow_rht128_i4mr {
        cuteafd_core::require_p3d_row_serving(cfg.family_id(), args.kv_format, None)?;
    }
    if args.kv_format.bms_layout().is_some() {
        ensure!(args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
            "Qwen4 BMS live decode is unqualified");
        ensure!(args.mtp == 0,
            "{} BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR={}",
            cfg.family_id(),
            if cfg.architecture == Qwen4Architecture::Moe { "dflash2 or off" } else { "off" });
        if let Some(rows) = args.decode_rows.as_option() {
            ensure!(usize::try_from(rows)? <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(usize::try_from(rows)?));
        }
    }
    if cfg.architecture == Qwen4Architecture::Moe {
        let view = CheckpointView::select(&args.snapshot, args.core_view)?;
        if cuteafd_loader_qwen4::families::qwen4::moe_fp8::Qwen4MoeFp8::publication(&view.config()?)?
            == cuteafd_loader_qwen4::families::qwen4::moe_fp8::Publication::Fitq2
        {
            cuteafd_bench::context::set_family(cfg.family_id());
            crate::cli::publish_core_view(&view);
            let mount_mode =
                match crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&args.snapshot)? {
                    crate::shared::experts::rtx::push::PushPolicy::Required => {
                        cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode::PushGroup
                    }
                    crate::shared::experts::rtx::push::PushPolicy::Mount => {
                        cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode::DirectMount
                    }
                };
            // Verify CLI, catalog, Option-C + fitq_abi == 1 program bank, #1061
            // staging plan, RTX routed preflight, and SparkAdmission::plan_fitq2 strictly
            // BEFORE loading NativeLibrary or touching any GPU (zero legacy Exl3Catalog).
            let (opened_fitq2, draft) =
                fitq2_startup::prepare_execution(args, &cfg, view, mount_mode, &[], native)?;
            let checkpoint = fitq2_startup::fitq2_exact_checkpoint(&opened_fitq2.view, cfg.layers)?;
            let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
            ensure!(
                geometry.hidden as usize == cfg.hidden
                    && geometry.experts as usize == cfg.experts
                    && geometry.topk as usize == cfg.topk
                    && geometry.intermediate as usize == cfg.moe_intermediate,
                "checkpoint experts do not match the {} geometry",
                cfg.family_id()
            );
            cuteafd_core::set_expert_geometry(geometry)
                .map_err(|g| anyhow::anyhow!("expert geometry already {g:?}"))?;
            // SAFETY: the library is the cuteafd native shim built for this engine.
            let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
            library.cuda_set_device(args.device)?;
            return Ok((Opened {
                checkpoint,
                cfg,
                library,
                experts: None,
                moe: None,
                fitq2: Some(Box::new(opened_fitq2)),
            }, draft));
        }
    }
    ensure!(native.is_none(), "native FITQ MTP requires a Qwen4 MoE FITQ 2.0 checkpoint");
    let _ = args.expert_swap_options()?;
    ensure!(
        !args.expert_swap_boundary.is_enabled(),
        "{}: EXPERT_SWAP_BOUNDARY={} requires a Qwen4 MoE native FITQ 2.0 slot-ABI checkpoint \
         (FlashNext, FP8, and MC EXL3 checkpoints are not supported)",
        cfg.family_id(),
        args.expert_swap_boundary
    );
    let (view, checkpoint) = open_coordinator(args, &cfg)?;
    cuteafd_bench::context::set_family(cfg.family_id());
    let (geometry, moe) = match cfg.architecture {
        Qwen4Architecture::FlashNext => {
            cfg.check_programs()?;
            (cuteafd_core::ExpertGeometry::QWEN4, None)
        }
        Qwen4Architecture::Moe => {
            crate::cli::publish_core_view(&view);
            match cuteafd_loader_qwen4::families::qwen4::moe_fp8::Qwen4MoeFp8::publication(&view.config()?)? {
                cuteafd_loader_qwen4::families::qwen4::moe_fp8::Publication::Fp8 => {
                    // The strict publication inventory: every header, extent and module exclusion.
                    let sources = cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::ExpertSources::open(
                        &args.snapshot)?;
                    ensure!(sources.inventory().geometry == cfg, "Qwen4 MoE inventory differs from its configuration");
                    (cuteafd_core::ExpertGeometry::QWEN4_MOE, Some(std::sync::Arc::new(sources)))
                }
                // MC EXL3 quants (#610): the routed experts are an EXL3 catalog on the shared
                // executor. CORE_VIEW=k8-compact / k6-compact hold the trellis keep-list, run by
                // the shared dense trellis programs between the compact-core stage programs;
                // fp8-compact converts the original BF16 keep-list to block FP8 at load and runs
                // it through the shared native FP8 programs between the same stages (#613).
                cuteafd_loader_qwen4::families::qwen4::moe_fp8::Publication::Exl3 => {
                    ensure!(args.mtp == 0 || matches!(args.core_view,
                        cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact |
                        cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact),
                        "Qwen4 MoE native MTP needs quantized MTP experts in a compact view; BF16 fused stacks require DFlash2 or off");
                    (cuteafd_core::ExpertGeometry::QWEN4_MOE, None)
                }
                cuteafd_loader_qwen4::families::qwen4::moe_fp8::Publication::Fitq2 => {
                    unreachable!("native FITQ 2.0 checkpoints return before HF/MC open_coordinator")
                }
            }
        }
    };
    // The expert geometry is process-wide and must be fixed before the native
    // library loads (its expert helpers size rows from it).
    ensure!(geometry.hidden as usize == cfg.hidden && geometry.experts as usize == cfg.experts
        && geometry.topk as usize == cfg.topk && geometry.intermediate as usize == cfg.moe_intermediate,
        "checkpoint experts do not match the {} geometry", cfg.family_id());
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("expert geometry already {g:?}"))?;
    // Official Qwen4 MoE routed experts are the unit-major qwen4moe:fp8 package, not a catalog
    // backend; an MC quant's EXL3 experts are always a local catalog.
    let experts = match cfg.architecture {
        Qwen4Architecture::FlashNext => expert_catalog(args)?,
        Qwen4Architecture::Moe if moe.is_some() => None,
        Qwen4Architecture::Moe => Some(cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            &view, cuteafd_loader_qwen4::FAMILIES)?),
    };
    let codebook = experts.as_ref().and_then(|catalog| catalog.exl3()).map(|exl3| exl3.codebook());
    args.fitq_prefill.check_selected(&args.snapshot, cfg.family_id(), codebook, view.declared_view())?;
    args.fitq_decode.check_checkpoint(&args.snapshot, cfg.family_id(), codebook)?;
    // SAFETY: the library is the cuteafd native shim built for this engine.
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
    library.cuda_set_device(args.device)?;
    Ok((Opened { checkpoint, cfg, library, experts, moe, fitq2: None }, None))
}

impl Opened {
    /// `ATTENTION_PLACEMENT=heads`: the first reason this launch can't run it, in `cuteafd plan`'s words.
    fn check_head_split(&self, args: &EngineArgs) -> Result<()> {
        use cuteafd_loader_qwen4::families::qwen4::head_split;
        head_split::Launch { cfg: &self.cfg, gpus: 2, kv_format: args.kv_format, decode_rows: args.resolved_decode_rows(args.slots.max(1) as u64)?,
            graph_buckets: args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On,
            exl3_on_rtx: args.peers.is_none() && self.experts.as_ref().is_some_and(|catalog| catalog.exl3().is_some()),
            representation: cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation { fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head },
            original_core: self.checkpoint.core_view() == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            dflash: args.draft.is_some() }.check()
    }

    /// Builds the engine and hands it to `body`.
    pub fn with_engine<T>(&self, args: &EngineArgs, body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>)
        -> Result<T> {
        self.with_engine_media(args, |_| Ok(Default::default()), body)
    }
    pub(super) fn with_engine_media<T>(&self, args: &EngineArgs,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>) -> Result<T> {
        check_draft_target(self.cfg.architecture, args)?;
        let _ = engram::validate_engram_cli(args)?;
        if self.cfg.architecture == Qwen4Architecture::Moe {
            return self.with_moe_engine_media(args, media, body);
        }
        // FlashNext has no int8 prefill, on one RTX or two: auto and exact are the same launch.
        cuteafd_bench::context::set_resolved_with_default("exl3-prefill", "exact", "exact");
        let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
        use cuteafd_loader_placement::placement::AttentionPlacement;
        // `auto` keeps whole layers.
        let heads = args.split_device.is_some() && requested == Some(AttentionPlacement::Heads);
        // The head split is checked below, on the launch it actually runs (with Sparks offered, the local fallback).
        if !heads {
            let selected = if args.split_device.is_some() {
                ensure!(requested.is_none() || requested == Some(AttentionPlacement::Layers),
                    "Qwen dual supports whole layers (layers) or the head split (heads)");
                Some(AttentionPlacement::Layers)
            } else { requested };
            cuteafd_loader_placement::placement::executor_modes::QWEN4.check_attention(selected,
                1 + usize::from(args.split_device.is_some()), args.split_device.is_some())?;
        }
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let raw_args = args.clone();
        let mut context_args = args.clone();
        let resolved = args.resolved_prefill()?;
        let prefill_shape = args.prefill_shape()?;
        context_args.prefill_rows = usize::try_from(resolved.span_rows)?;
        context_args.prefill_waves = u8::try_from(resolved.waves)?;
        if let Some(shape) = prefill_shape {
            context_args.prefill_units = Some(shape.unit_rows as usize);
        }
        context_args.max_context = crate::shared::context::checkpoint_context(
            &args.snapshot, &args.manifest, "qwen4", args.max_context)?;
        let auto_onboard = raw_args.onboard.map(|s| s.resolve(self.cfg.layers))
            .unwrap_or(cuteafd_loader_placement::placement::Onboard::Auto) == cuteafd_loader_placement::placement::Onboard::Auto;
        let local_fallback_args = (raw_args.prefill_waves == 0 && raw_args.peers.is_some()
            && !raw_args.shared_only && !raw_args.local_experts && auto_onboard
            && !raw_args.kv_tier_mode().uses_spark())
            .then(|| -> Result<EngineArgs> {
                let mut local = raw_args.clone();
                local.engram_peers = raw_args.engram_peers.clone().or_else(|| raw_args.peers.clone());
                local.peers = None;
                local.local_experts = true;
                let shape = local.resolved_prefill()?;
                let unit_shape = local.prefill_shape()?;
                local.prefill_rows = usize::try_from(shape.span_rows)?;
                local.prefill_waves = u8::try_from(shape.waves)?;
                local.prefill_units = unit_shape.map(|u| u.unit_rows as usize);
                local.max_context = context_args.max_context;
                Ok(local)
            })
            .transpose()?;
        let (context_args, local_fallback_args) = head_split_launch(heads, context_args, local_fallback_args);
        if heads { self.check_head_split(&context_args)?; }
        let args = &context_args;
        let context = cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context);
        if args.pool_tokens > 0 && (args.pool_tokens as u64) < context.required() {
            return Err(cuteafd_loader_placement::placement::PlacementError::RequestedBelowContext {
                requested: args.pool_tokens as u64, floor: context.required(),
            }.into());
        }
        if let Some(peer) = args.split_device {
            return self.with_dual_engine(args, local_fallback_args, peer,
                if heads { AttentionPlacement::Heads } else { AttentionPlacement::Layers }, cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context), || media(args), body);
        }
        let decode_rows = args.resolved_decode_rows(args.slots.max(1) as u64)?;
        if args.kv_format.bms_layout().is_some() {
            ensure!(args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
                "Qwen4 BMS live decode is unqualified");
            ensure!(decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(decode_rows));
        }
        cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
        let programs = self.library.programs()?.with_manifest(&args.manifest)?;
        programs.capacities().require_context(self.cfg.family_id(), args.max_context)?;
        let decode = args.flash_decode_shape(&self.checkpoint, self.experts.as_ref(), resolved, decode_rows);
        let live = decode.live(args.decode_graph_buckets.into(), args.decode_graphs,
            args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact, |name| programs.contains(name));
        let selected = |name: &str| cuteafd_loader_qwen4::families::qwen4::selected_program(name, args.kv_format, live);
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let with_mtp = args.mtp > 0 && layers == self.cfg.layers;
        let attention_plan = attention_plan(args, with_mtp)?;
        let programs = programs.with_attention_plan(attention_plan, selected)?;
        self::programs::validate_selected(&self.cfg, &programs, args.max_context, args.kv_format, selected)?;
        let required = required_fp8_programs(args, decode_rows);
        for name in &required {
            programs.spec(name).with_context(|| format!("--fp8-decode / --mtp-fp8-head need the FP8-only program \
                {name} (export_b12x_dsv4_aot.py qwen4 with the fork's fp8_only Qwen programs); rebuild the native \
                library or run with checkpoint BF16 (--fp8-decode false --mtp-fp8-head false)"))?;
        }
        // The family's own programs (`qwen4_*`), sampled as the runtime inventory: the image also carries
        // every other family's modules, which Qwen never launches.
        let device = self.library.cuda_get_device()?;
        let inventory = crate::shared::inventory::RuntimeInventory::measure(&self.library, &[device], crate::shared::inventory::InventoryPhase::PreWeight, |_| {
            let (loaded, skipped) = programs.load_matching(|name| selected(name))?;
            tracing::info!(loaded, skipped, "Qwen programs loaded");
            Ok(())
        })?;
        let mut manifest_json: Option<serde_json::Value> = std::fs::read(&args.manifest).ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        if let Some(manifest) = &mut manifest_json {
            cuteafd_loader_qwen4::families::qwen4::select_record_manifest(manifest, args.kv_format, live);
            if let Some(entries) = manifest["programs"].as_array_mut() {
                for entry in entries {
                    if !entry["name"].as_str().is_some_and(selected) { continue; }
                    if let Some(bytes) = cuteafd_core::coordinator_programs::attention_plan_scratch(
                        &entry["geometry"], attention_plan)? {
                        entry["scratch_bytes_at_capacity"]["scratch"] = bytes.into();
                    }
                }
            }
        }
        let (admitted_args, pool_tokens, mut admitted_host, admitted_experts, spark_kv_plan, spark_kv_deduct) = admission::preallocate(
            &self.library, args, local_fallback_args, &self.checkpoint,
            &self.cfg, self.experts.as_ref(), layers, with_mtp, manifest_json.as_ref(),
            cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context),
            &inventory,
            |cand_args, placement| {
                self.plan_flash_next_spark_kv_tier(
                    cand_args,
                    placement,
                    layers,
                    &vec![0usize; layers],
                    false,
                    decode_rows,
                )
            })?;
        let args = &admitted_args;
        let prefill_shape = args.prefill_shape()?;
        let mut engram_plan = self.resolve_flash_next_engram_plan(
            args,
            &admitted_experts.placement,
            layers,
            1,
            decode_rows,
            &mut admitted_host,
            admitted_experts.host_headroom,
            spark_kv_deduct,
        )?;
        let media = media(args)?;
        let stream_owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
            crate::shared::memory::device::Device { library: &self.library, id: device })?);
        let stream = stream_owner.raw;
        let started = Instant::now();
        let loader = weights::Qwen4Loader { library: &self.library, checkpoint: &self.checkpoint,
            fp8_decode: args.fp8_decode, fp8_scales: args.fp8_scales, stream,
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(&self.library)), arenas: None, half: None };
        let source = self.embed_source()?;
        cuteafd_bench::context::set_resolved("mtp", &if with_mtp { args.mtp.min(engine::DECODE_ROWS - 1) } else { 0 }.to_string());
        cuteafd_bench::context::set_rtx_expert_layers(admitted_experts.placement.onboard_layers);
        let admitted_target = admission::single_weights(args, &self.checkpoint, &self.cfg, layers, with_mtp)?;
        // The coordinator's dense records push in a group of this GPU alone when
        // the checkpoint is SparkNest's; records are planned from headers first,
        // and Required planning or delivery failures refuse startup.
        let push_policy = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&args.snapshot)?;
        let device = crate::shared::memory::device::Device { library: &self.library, id: self.library.cuda_get_device()? };
        let loader = loader.with_arenas(&self.cfg, &vec![0; layers], &[(device, stream)],
            with_mtp, args.mtp_fp8_head, args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu)?;
        let planned = push_policy.plan(|| {
            let load = std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::push(&self.library));
            let planning = weights::Qwen4Loader { dense: load.clone(), ..loader.clone() };
            let model = {
                let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                planning.model(&self.cfg, layers, with_mtp, args.mtp_fp8_head)?
            };
            let ((embedding, ()), mut records) = crate::shared::experts::rtx::dense::recording(||
                crate::shared::token_io::TokenEmbedding::load_with(&self.library, source.clone(), args.token_io.embed_placement,
                    || Ok(()), |name, bytes| loader.embedding_allocation(name, bytes)))?;
            records.extend(load.sink.as_ref().context("push sink")?.take_all());
            records.extend(media.clone());
            let (landed, operands, staged, steps, largest, finishes) = records.summary();
            tracing::info!(landed, operands, staged, steps, largest_step_bytes = largest, finishes,
                "Qwen coordinator dense records planned");
            let dense = crate::shared::experts::rtx::dense::plan_records(&args.snapshot, records.clone(), &[device], 0)?;
            let push = crate::shared::experts::rtx::push::CoordinatorPush::prepare_alone(
                &args.snapshot, None, 1, None)?;
            Ok((push, embedding, model, records, dense))
        }).context("Qwen coordinator dense push planning")?;
        let (embedding, model) = match planned {
            Some((push, embedding, model, records, dense)) => {
                let split = crate::shared::memory::load_timing::Split::start();
                let (pushed, ()) = push.receive_with(vec![device], None, 0, Some(Ok(dense)), || ());
                let pushed = push_policy.committed(pushed).context("Qwen coordinator dense push delivery")?;
                tracing::info!(pushed = pushed.is_some(), operands = records.operands.len(),
                    "Qwen coordinator dense operands landed");
                split.log("qwen4 dense push");
                (embedding, model)
            }
            None => crate::shared::token_io::TokenEmbedding::load_with(&self.library, source, args.token_io.embed_placement,
                || { let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                    loader.model(&self.cfg, layers, with_mtp, args.mtp_fp8_head) },
                |name, bytes| loader.embedding_allocation(name, bytes))?,
        };
        let resident = model.bytes();
        // One resident representation per selectable weight, as the plan accounts for it.
        let (projections, head) = model.check_single_residency(args.fp8_decode, args.mtp_fp8_head)?;
        let selection = cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation {
            fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head };
        let plan = cuteafd_loader_qwen4::families::qwen4::resident::resident_bytes(&self.cfg, layers, model.mtp.is_some(),
            selection);
        ensure!(projections == plan.projections && head == plan.head,
            "selectable weights hold {projections} + {head} B, the plan {} + {} B", plan.projections, plan.head);
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        tracing::info!(layers, gib = gib(resident), elapsed_ms = started.elapsed().as_millis() as u64,
            projections = if args.fp8_decode { "fp8-only" } else { "bf16" },
            head = if args.mtp_fp8_head { "fp8-only (shared)" } else { "bf16 (shared)" },
            projection_gib = gib(projections), head_gib = gib(head),
            checkpoint_bf16_gib = gib(plan.projections_bf16 + plan.head_bf16),
            "Qwen 3.8 Flash Next coordinator weights resident (one representation per weight)");
        weights::arena::probe(&self.library, &[device.id], &model, &embedding)?;
        use cuteafd_loader_placement::placement::ResidentWeights;
        // The physical backings actually retained (the arenas, with the device
        // embedding as a view of the target), not the per-tensor payload.
        let mut loaded_weights = ResidentWeights(weights::arena::retained_backing_bytes(&[device.id], &model, &embedding)?);
        if let Some(encoder) = &args.serving_encoder {
            if matches!(encoder.kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu: 0 }) {
                loaded_weights = loaded_weights.checked_add(ResidentWeights(encoder.weights))?;
            }
        } else if let Some((gpu, weights)) = args.planner_media_weights {
            if gpu == args.device { loaded_weights = loaded_weights.checked_add(weights)?; }
            else { weights.check(0, crate::shared::memory::budget::resident_weight_limit())?; }
        }
        ensure!(loaded_weights == admitted_target,
            "Qwen checkpoint weight owners differ from the pre-upload admission: {} != {} bytes",
            loaded_weights.0, admitted_target.0);
        loaded_weights.check(0, crate::shared::memory::budget::resident_weight_limit())?;
        let mut engram_outcome = crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
        let loaded_hybrid = if !args.shared_only && (self.experts.is_some() || self.moe.is_some()) {
            Some(self.load_hybrid_with_engram(
                args,
                &[device],
                &[stream],
                &[&programs],
                &admitted_experts,
                Some(&mut engram_plan),
                &mut engram_outcome,
            )?)
        } else {
            None
        };
        let engram_row_bytes = engram_plan.row_bytes as u64;
        let spark_session = engram::resolve_live_engram_outcome(
            &mut engram_plan,
            &mut admitted_host,
            &self.cfg,
            args.prefill_wave_rows() as u64,
            prefill_shape.map_or(1, |shape| shape.waves),
            engram_row_bytes,
            decode_rows,
            engram_outcome,
        )?;
        let ple_warm = args.engram_warm && spark_session.is_none();
        let ple = match self.cfg.ple_layers.first() {
            Some(&layer) if layer < layers => Some(ple::PleTable::load_with_options(
                &self.library,
                &self.checkpoint,
                &self.cfg,
                layer,
                args.prefill_wave_rows(),
                prefill_shape.map_or(1, |shape| shape.waves as usize),
                decode_rows,
                None,
                spark_session,
                ple_warm,
            )?),
            _ => None,
        };
        let max_context = crate::shared::context::pool_context(self.cfg.family_id(), cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context), pool_tokens)?;
        let pages = pool_tokens.div_ceil(engine::PAGE_ROWS);
        let elastic_setup = args.elastic_vmm_config.enabled.then(|| elastic::Qwen4ElasticSetup {
            library: std::sync::Arc::clone(&self.library),
            config: args.elastic_vmm_config,
            host_cache_placement: args.elastic_host_cache_placement,
        });
        let mut engine = engine::Qwen4Engine::new_with_decode_rows_dmabuf(&self.library, &programs, self.cfg.clone(), model, ple, std::rc::Rc::clone(&stream_owner),
            max_context, args.prefill_rows, prefill_shape, pages, args.slots, decode_rows, args.kv_format, embedding, elastic_setup, args.kv_tier_mode().uses_spark())?;
        if let Some(kv_plan) = spark_kv_plan {
            let peers = hybrid::parse_peers(args)?;
            let peer_count = peers.len();
            let spark_kv_units = kv_plan.runtime_capacity_units()?;
            engine.set_spark_kv_tier(
                crate::shared::prefix::SparkKvTierSpec {
                    library: std::sync::Arc::clone(&self.library),
                    peers,
                    per_rank_arena_bytes: usize::try_from(kv_plan.per_rank_arena_bytes)?,
                    gpu_ids: vec![device.id],
                    shared_ctx: None,
                    timeout: std::time::Duration::from_secs(30),
                },
                format!("1xRTX+{peer_count}xSpark"),
                spark_kv_units,
            );
        }
        engine.use_graphs = args.decode_graphs;
        engine.configure_buckets(args.decode_graph_buckets, live, None)?;
        engine.attention_plan = attention_plan;
        engine.spark_bf16 = self.spark_bf16();
        engine.w8a8_prefill = args.fp8_prefill_w8a8;
        if args.shared_only {
            engine.set_experts(engine::Experts::SharedOnly);
        } else if let Some(experts) = loaded_hybrid {
            engine.install_hybrid(experts, &admitted_experts.placement, cuteafd_loader_placement::placement::HopSpec {
                storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
                row_bytes: self.cfg.hc_width() as u64 * 2, rows: args.prefill_rows as u64,
                lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: cuteafd_loader_placement::placement::TerminalHome::AttentionOwner })?;
        }
        engine.configure_packing(args.prefill_packing)?;
        if let Some(budget) = args.l2.budget(&self.library, crate::shared::l2_prefetch::OTHER_DEFAULT)? {
            engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(&self.library, budget, &engine.decode_read_order())?);
        }
        engine.admitted_host = Some(admitted_host);
        engine.admit_host_memory(args)?;
        engine.prepare_prefill_units()?;
        // Weights and experts are resident: the load's pinned upload high-water
        // is transient (serving's small table uploads regrow only what they use).
        crate::shared::memory_report::release_load_staging(&self.library)?;
        let result = body(&engine);
        drop(engine);
        std::rc::Rc::into_inner(stream_owner).context("qwen4 lead stream still referenced")?.destroy()?;
        result
    }

    /// Sealed golden-only entry point for `qwen4_moe` graph-census trial runs.
    /// Never reachable from `serve-qwen4` or `cuteafd plan`.
    fn with_golden_graph_census_engine<T>(
        &self,
        args: &EngineArgs,
        trial_cap_bytes: u64,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            self.cfg.architecture == Qwen4Architecture::Moe,
            "golden graph-census trial engine is restricted to qwen4_moe"
        );
        self.with_moe_engine_media_with_trial_cap(args, |_| Ok(Default::default()), Some(trial_cap_bytes), body)
    }

    /// Shared-engine startup for `Qwen4Architecture::Moe`: validates the sealed union
    /// `ProgramKit`, runs the one shared `QwenMoe` admission over live pre-weight samples
    /// before allocating weights, arenas, KV, PLE or Spark links, and once admitted
    /// builds the 1- or 2-RTX engine with local Whole/TP2 experts, `MtpExperts::{Whole,Tp2}`,
    /// and Spark push-group workers.
    fn with_moe_engine_media<T>(&self, args: &EngineArgs,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>) -> Result<T> {
        self.with_moe_engine_media_with_trial_cap(args, media, None, body)
    }

    fn with_moe_engine_media_with_trial_cap<T>(&self, args: &EngineArgs,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        graph_census_trial_cap: Option<u64>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>) -> Result<T> {
        self.with_moe_engine_media_for(args, media, graph_census_trial_cap, MoeStartupMode::Public, body)
    }

    fn with_moe_engine_media_for<T>(&self, args: &EngineArgs,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        graph_census_trial_cap: Option<u64>,
        mode: MoeStartupMode,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>) -> Result<T> {
        if let Some(fitq2) = self.fitq2.as_deref() {
            // No public native draft until draft KV, host and program admission
            // and lossless qualification cover the complete FITQ startup.
            return self.with_fitq2_moe_engine_media(args, fitq2, None, media, graph_census_trial_cap, body);
        }
        use crate::shared::{
            experts::rtx::push::PushPolicy,
            memory::device::Device,
        };
        use cuteafd_loader_placement::{placement::planner::Baseline as PlanBaseline, placement::planner::Budget as PlanBudget, placement::planner::Location, placement::planner::Phase as PlanPhase};
        use cuteafd_loader_qwen4::{placement::families::qwen4::encoder, placement::families::qwen4::moe_plan, placement::families::qwen4::moe_plan::MountMode, placement::families::qwen4::moe_plan::ProgramKit, placement::families::qwen4::moe_plan::QwenMoe};
        let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
        let mount_mode = match push_policy {
            PushPolicy::Required => MountMode::PushGroup,
            PushPolicy::Mount => MountMode::DirectMount,
        };
        let raw_args = args.clone();
        let auto_onboard = matches!(
            raw_args.onboard.map(|s| s.resolve(self.cfg.layers)),
            None | Some(cuteafd_loader_placement::placement::Onboard::Auto)
        );
        let allow_local_fallback = raw_args.prefill_waves == 0
            && raw_args.peers.is_some()
            && !raw_args.local_experts
            && auto_onboard
            && graph_census_trial_cap.is_none()
            && !raw_args.kv_tier_mode().uses_spark();
        ensure!(self.moe.is_some() != self.experts.is_some(),
            "Qwen4 MoE needs exactly one routed source: official FP8 sets or an MC EXL3 catalog");

        // 1. Bind the sealed ProgramKit sidecar beside PROGRAMS.json to libcuteafd_native.so.
        let kit = ProgramKit::beside(&args.manifest).with_context(|| {
            format!(
                "Qwen4 MoE startup requires sealed ProgramKit sidecar at {}",
                args.manifest.with_file_name(ProgramKit::DIRECTORY).display()
            )
        })?;
        // MC EXL3 Spark ranks run the exl3-qwen4moe package, not the kit's FP8 Spark role (#614).
        let (startup_args, mut plan, expert_programs, core_programs) = open_moe_kit_with_local_fallback(
            args,
            &self.cfg,
            mount_mode,
            mode,
            &kit,
            self.moe.is_some(),
            Some(&args.native_lib),
            allow_local_fallback,
        )?;
        let args = &startup_args;
        let model = moe_plan::Model::open_view(&args.snapshot, args.core_view)?;
        let bucket_reason = if graph_census_trial_cap.is_none() {
            model.resolve_live_core(&mut plan.shape, args.decode_graph_buckets.into(),
                args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact,
                args.requested_vision_off && plan.encoder.is_none(), args.draft.is_some(),
                &expert_programs, &core_programs)?
        } else {
            // Golden trials are isolated diagnostic owners, never serving qualification.
            use crate::shared::decode_graph::BucketReason;
            if plan.shape.live_core { BucketReason::DiagnosticTrial } else { BucketReason::ExplicitOff }
        };
        let selected_core = model.selected_core_names(&plan.shape, &core_programs)?;
        let head_split_programs = if plan.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads {
            core_programs.require_head_split(plan.shape.kv_format, plan.shape.live_core)?;
            cuteafd_loader_qwen4::families::qwen4::head_split::programs_for(
                Qwen4Architecture::Moe,
                plan.shape.kv_format,
                plan.shape.live_core,
            )
        } else {
            Vec::new()
        };

        // 2. Resolve context, check floor, and measure pre-weight device residency.
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let mut context_args = args.clone();
        context_args.prefill_rows = usize::try_from(plan.prefill.span_rows)?;
        context_args.prefill_waves = u8::try_from(plan.prefill.waves)?;
        if args.prefill_units.is_some() || plan.prefill.waves > 1 {
            context_args.prefill_units = Some(usize::try_from(plan.prefill.unit_rows)?);
        }
        context_args.max_context = crate::shared::context::checkpoint_context(
            &args.snapshot, &args.manifest, "qwen4_moe", args.max_context,
        )?;
        let args = &context_args;
        let context = cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context);
        if args.pool_tokens > 0 && (args.pool_tokens as u64) < context.required() {
            return Err(cuteafd_loader_placement::placement::PlacementError::RequestedBelowContext {
                requested: args.pool_tokens as u64,
                floor: context.required(),
            }.into());
        }
        cuteafd_bench::context::set_resolved("decode-rows", &plan.decode_rows.to_string());
        cuteafd_bench::context::set_resolved(
            "mtp",
            &if plan.mtp { args.mtp.min(engine::DECODE_ROWS - 1) } else { 0 }.to_string(),
        );

        let devices: Vec<Device<'_>> = plan.devices.iter().map(|&id| Device { library: &self.library, id }).collect();
        let _entry = devices[0].enter()?;
        if devices.len() == 2 {
            for rank in 0..2 {
                devices[rank].run(|| self.library.cuda_enable_peer(devices[1 - rank].id))?;
            }
        }
        let selected = |name: &str| {
            selected_core.contains(name) || head_split_programs.iter().any(|half| half == name)
        };
        // An external drafter's projection programs load beside the target's verified core.
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter;
        // One parsed drafter config serves its programs here and its admitted owners below.
        let draft_config = args.resolve_drafter()?;
        let local_moe_fallback = (allow_local_fallback
            && plan.shape.sparks > 0
            && !plan.encoder.as_ref().is_some_and(|e| !e.spark_ranks().is_empty()))
            .then(|| -> Result<(EngineArgs, MoeStartupPlan)> {
                let mut local = raw_args.clone();
                local.engram_peers = raw_args.engram_peers.clone().or_else(|| raw_args.peers.clone());
                local.peers = None;
                local.local_experts = true;
                let mut local_plan = validate_moe_startup_args_for(&local, &self.cfg, mount_mode, mode)?;
                local_plan.shape.live_core = plan.shape.live_core;
                local.prefill_rows = usize::try_from(local_plan.prefill.span_rows)?;
                local.prefill_waves = u8::try_from(local_plan.prefill.waves)?;
                local.prefill_units = raw_args.prefill_units.map(|_| local_plan.prefill.unit_rows as usize);
                local.max_context = context_args.max_context;
                Ok((local, local_plan))
            })
            .transpose()?;
        let local_plan_fallback = local_moe_fallback.as_ref().map(|(_, p)| p.clone());
        let local_args_fallback = local_moe_fallback.map(|(a, _)| a);
        let draft_programs = draft_config.as_deref().map(MoeDrafter::program_names).unwrap_or_default();
        // An MC split view (compact #610, fp8-compact #613): preload its dense trellis or
        // native FP8 programs on every rank inside `PreWeight` so their CUDA driver code
        // residency is captured in the pre-weight sample with zero late module loads.
        let draft_rows = draft_config.as_deref().map(|config|
            moe_plan::draft_head_rows(config.config().block, plan.shape.sequences)).transpose()?;
        let rank_sms = devices.iter().map(|device| device.run(|| self.library.sm_count())).collect::<Result<Vec<_>>>()?;
        let compact = moe_plan::CompactCore::read(&model, &kit.manifest()?,
            args.fitq_prefill.core_prefill(), rank_sms, draft_rows, plan.shape.mtp)?;
        let mut compact_programs = compact.as_ref().map(|core| core.programs(&self.cfg, &plan.shape)).transpose()?
            .unwrap_or_default();
        if let (Some(core), Some(local_plan)) = (compact.as_ref(), local_plan_fallback.as_ref()) {
            for name in core.programs(&self.cfg, &local_plan.shape)? {
                if !compact_programs.contains(&name) {
                    compact_programs.push(name);
                }
            }
        }
        let compact_family = compact.as_ref().map_or("dense_trellis_k6", moe_plan::CompactCore::program_family);
        let plan_rows = usize::try_from(plan.prefill.unit_rows)?.max(plan.decode_rows);
        let fallback_rows = local_plan_fallback
            .as_ref()
            .map(|p| Ok::<_, anyhow::Error>(usize::try_from(p.prefill.unit_rows)?.max(p.decode_rows)))
            .transpose()?;
        let exl3_preload = MoeExl3PreloadPlan::resolve(
            self.experts.as_ref().and_then(|c| c.exl3()).is_some(),
            plan.shape.sparks,
            plan.shape.onboard,
            local_plan_fallback.is_some(),
            plan.mtp,
            plan.shape.mtp_on_sparks,
            plan_rows,
            fallback_rows,
        );
        let attn_plan = attention_plan(args, plan.mtp)?;
        let mut programs = Vec::with_capacity(devices.len());
        for &device in &devices {
            programs.push(device.run(|| {
                self.library
                    .programs()?
                    .with_manifest(&args.manifest)?
                    .with_attention_plan(attn_plan, selected)
            })?);
        }
        for program in &programs {
            program.capacities().require_context(self.cfg.family_id(), args.max_context)?;
            programs::validate_selected(&self.cfg, program, args.max_context, args.kv_format, |name| selected_core.contains(name))?;
            if plan.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads {
                programs::validate_head_split(&self.cfg, program, args.max_context, args.kv_format, plan.shape.live_core)?;
            }
            for name in &compact_programs {
                ensure!(
                    program.contains(name),
                    "Qwen4 MoE split-core program {name} missing from manifest"
                );
            }
        }
        let mut preloaded_exl3_ranks: Vec<Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'_>>>> =
            (0..devices.len()).map(|_| None).collect();
        let mut preloaded_exl3_mtp: Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'_>>> = None;
        let peer_id = plan.devices.get(1).copied();
        let inventory = crate::shared::inventory::RuntimeInventory::measure(
            &self.library,
            &plan.devices,
            crate::shared::inventory::InventoryPhase::PreWeight,
            |id| {
                let rank = usize::from(peer_id == Some(id));
                let (loaded, skipped) = programs[rank].load_matching(|name| selected(name)
                    || compact_programs.iter().any(|compact| compact == name)
                    || (rank == 0 && draft_programs.iter().any(|draft| draft == name)))?;
                tracing::info!(rank, loaded, skipped, "Qwen4 MoE programs loaded");
                if devices.len() == 2 {
                    self.library.peer_exchange_initialize()?;
                    self.library.peer_abort_initialize()?;
                    if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                        self.library.peer_diagnostic_initialize()?;
                    }
                }
                if let Some(catalog) = self.experts.as_ref().filter(|c| c.exl3().is_some()) {
                    use crate::shared::experts::{
                        exl3::execution::Exl3Prefill,
                        rtx::{exl3::Exl3Tp2, RtxSelectionPolicy},
                    };
                    if let Some(rows) = exl3_preload.target_rows {
                        let package = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(
                            catalog, Some(&args.manifest), devices.len(),
                        )?;
                        let prefill: Exl3Prefill =
                            cuteafd_loader_placement::placement::rtx_onboard::exl3_routed_prefill(
                                catalog, Some(&args.manifest), devices.len(), args.fitq_prefill,
                            )?.into();
                        let loaded_exl3 = if devices.len() == 1 {
                            Exl3Tp2::preload_whole_modules_with_prefill(
                                devices[rank], &package, rows, cuteafd_core::ExpertGeometry::QWEN4_MOE,
                                RtxSelectionPolicy::CanonicalDecode, prefill,
                            )?
                        } else {
                            Exl3Tp2::preload_tp2_modules_with_prefill(
                                devices[rank], &package, rows, cuteafd_core::ExpertGeometry::QWEN4_MOE,
                                RtxSelectionPolicy::CanonicalDecode, prefill,
                            )?
                        };
                        preloaded_exl3_ranks[rank] = Some(loaded_exl3);
                    }
                    if rank == 0 {
                        if let Some(rows) = exl3_preload.mtp_rows {
                            let package = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(
                                catalog, Some(&args.manifest), 1,
                            )?;
                            preloaded_exl3_mtp = Some(Exl3Tp2::preload_whole_modules_with_prefill(
                                devices[0], &package, rows, cuteafd_core::ExpertGeometry::QWEN4_MOE,
                                RtxSelectionPolicy::CanonicalDecode, Exl3Prefill::A16,
                            )?);
                        }
                    }
                }
                Ok(())
            },
        )?;
        let preloaded_exl3 = hybrid::PreloadedExl3 {
            ranks: preloaded_exl3_ranks,
            mtp: preloaded_exl3_mtp,
        };

        // 3. Build host/RTX/Spark budgets and run fail-closed QwenMoe admission BEFORE ANY allocation!
        let (host_total, host_avail) = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        let mut budgets = vec![PlanBudget {
            id: "host".into(),
            locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: host_total,
            logical_bytes: host_total,
            headroom: cuteafd_loader_placement::placement::reserve::host(host_total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR),
            baseline: PlanBaseline::Sampled {
                free: host_avail,
                phase: PlanPhase::Load,
                source: "measured coordinator host sample".into(),
            },
        }];
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        for (rank, device) in devices.iter().enumerate() {
            // RuntimeInventory reports effective CUDA budget; sample allocatable
            // physical capacity here and apply the logical cap exactly once.
            let (free, total) = device.run(|| self.library.cuda_allocatable_memory_info())?;
            budgets.push(PlanBudget {
                id: format!("rtx{rank}"),
                locations: vec![Location::coordinator(rank as u8)],
                physical_bytes: total as u64,
                logical_bytes: policy.gpu_cap_bytes(total as u64),
                headroom: cuteafd_loader_placement::placement::reserve::gpu(self.cfg.family_id()),
                baseline: PlanBaseline::Sampled {
                    free: free as u64,
                    phase: PlanPhase::Load,
                    source: format!("measured rtx{rank} allocatable pre-weight sample"),
                },
            });
        }
        let peer_list: Vec<String> = args
            .peers
            .as_deref()
            .map(|peers| peers.split(',').filter(|p| !p.is_empty()).map(str::to_owned).collect())
            .unwrap_or_default();
        // Shared live pre-weight Spark baseline; the worker sessions it saw bind
        // the later WorkerSelection. Any planned Spark vision rank(s) (including
        // nonzero ranks / replicas) reconcile through the exact shared `QwenEncoders`
        // owners and publish per-rank witnesses for two-interval reconciliation.
        let (mut spark_sessions, mut spark_witnesses) = if plan.shape.sparks > 0 {
            let preweight = crate::shared::placement::preweight::SparkPreweight::probe(
                &peer_list, std::time::Duration::from_secs(30),
            )?;
            let (spark_budgets, witnesses) = media::spark_budgets(
                &preweight, plan.shape.sparks, plan.encoder.as_ref(), policy.spark_cap,
            )?;
            budgets.extend(spark_budgets);
            (Some(preweight.sessions()), witnesses)
        } else {
            (None, Vec::new())
        };
        // Each RTX rank's own code: SM120, its loaded core set equal to its selected set,
        // and its pending modules as one loaded-code owner (as `dual.rs` charges them).
        let mut pending_code = Vec::with_capacity(devices.len());
        let mut census_owners = Vec::new();
        for (rank, device) in devices.iter().enumerate() {
            let info = self.library.cuda_device_info(device.id)?;
            ensure!(info.compute_capability_major == 12 && info.compute_capability_minor == 0,
                "Qwen4 MoE rank {rank} backing forecast requires SM120");
            let selected_programs = model.selected_programs(&plan.shape, &expert_programs, &core_programs, rank)?;
            ensure!(selected_programs.names.iter().all(|name| programs[rank].contains(name))
                && programs[rank].names().filter(|name| selected(name))
                    .all(|name| selected_programs.names.iter().any(|active| active == name)),
                "Qwen4 MoE rank {rank} selected core/routed code differs from its verified program set");
            let selected_programs = if rank == 0 && !draft_programs.is_empty() {
                for name in &draft_programs {
                    ensure!(programs[rank].contains(name),
                        "Qwen4 MoE DFlash2 needs coordinator program {name}; this program kit predates the drafter");
                }
                selected_programs.with_names(
                    &[cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeDrafter::PROGRAM_FAMILY],
                    draft_programs.iter().map(String::as_str))
            } else { selected_programs };
            let selected_programs = selected_programs.with_names(&[compact_family],
                compact_programs.iter().map(String::as_str));
            let pending = crate::shared::inventory::pending_code(&self.library, device.id, rank,
                devices.len() == 2, "qwen4moe", if self.moe.is_some() { "fp8" } else { "exl3" }, &selected_programs)?;
            pending_code.push(pending);
            if graph_census_trial_cap.is_some() {
                use sha2::{Digest, Sha256};
                let source_commit = cuteafd_core::build_identity().commit();
                ensure!(!plan.shape.live_core || (devices.len() == 1 && rank == 0 && source_commit.len() == 40
                    && source_commit.bytes().all(|b| b.is_ascii_hexdigit()) && cuteafd_core::build_identity().dirty() == "0"),
                    "Qwen4 MoE live graph census requires a clean source-stamped single-rank build");
                census_owners.push(graph_census::CensusOwner {
                    live_core: plan.shape.live_core,
                    source_commit,
                    coordinator: expert_programs.coordinator_identity().clone(),
                    core_receipt_sha256: core_programs.receipt_sha256().to_owned(),
                    checkpoint_config_sha256: format!("{:x}", Sha256::digest(std::fs::read(args.snapshot.join("config.json"))?)),
                    selected_programs: selected_programs.names,
                    pending_code_bytes: pending,
                    graph_owner_source: plan.shape.graph_owner_source(rank),
                    bucket_ladder: if plan.shape.live_core { cuteafd_loader_qwen4::families::qwen4::decode_graph_buckets(plan.decode_rows) } else { &[] },
                });
            }
        }
        let head = crate::shared::target_head::TargetHead::configured().blas_head(model.split_core().is_none());
        let encoders = if let Some(enc) = plan.encoder.clone() {
            encoder::QwenEncoders {
                candidates: vec![enc],
                media_cache: args.planner_media_cache_bytes,
                spark_budgets: Vec::new(),
            }
        } else {
            Default::default()
        };
        let spark_caps: Vec<u64> = budgets[1 + devices.len()..].iter().map(|b| b.physical_bytes).collect();
        let mc_experts = |catalog: &cuteafd_loader_placement::OfficialV41Catalog, args: &EngineArgs, shape: &moe_plan::Shape,
            request: cuteafd_loader_placement::plan::fitq_prefill::Request| -> Result<moe_plan::Exl3Experts> {
            moe_plan::Exl3Experts::read(catalog, Some(&args.manifest), self.cfg.layers, devices.len(),
                    shape.prefill_rows.max(shape.decode_rows), request)?
                .with_mtp(catalog, Some(&args.manifest), shape.mtp)?
                .with_sparks(catalog, Some(&args.manifest), shape.sparks, shape.prefill_rows, shape.prefill_waves,
                    shape.decode_rows, shape.mount_mode, request)
        };
        let base_plan = plan.clone();
        let moe_kv_tier_presolve = |cand_args: &EngineArgs, cand_plan: &MoeStartupPlan, cand_budgets: &[cuteafd_loader_placement::placement::planner::Budget]| -> Result<Option<cuteafd_core::prefix::KvTierHostVaultPlan>> {
            let mode = cand_args.kv_tier_mode();
            if !mode.is_enabled() {
                return Ok(None);
            }
            let Some((prefix, _)) = &cand_args.planner_host_prefix else {
                return Ok(None);
            };
            if prefix.prefix_cache_entries == 0 || !prefix.host_cache_bytes.enabled() {
                return Ok(None);
            }
            let host_total = cand_budgets[0].physical_bytes;
            let allow_rotated_i4mr = cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                cand_plan.shape.rtx,
                cand_plan.shape.sparks,
                cand_plan.shape.kv_format,
            );
            let mut host_geom = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_for_moe_rht128(
                &self.cfg,
                self.cfg.layers,
                cand_plan.shape.mtp,
                cand_plan.shape.kv_format,
                allow_rotated_i4mr,
            )?;
            host_geom.mark_bytes = host_geom
                .mark_bytes
                .checked_add(cand_plan.shape.mark_ring_bytes)
                .context("Qwen4 MoE KV_TIER host prefix mark overflow")?;
            let raw_quota = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_quota(
                host_geom,
                cand_plan.shape.host_cache_bytes,
                cand_plan.shape.context_pin.unwrap_or_else(|| model.max_context()),
                cand_plan.shape.sequences.into(),
                host_total,
            )?
            .0;
            if raw_quota == 0 {
                return Ok(None);
            }
            let explicit_host_budget = matches!(
                prefix.host_cache_bytes,
                crate::shared::prefix::HostBudget::Bytes(_)
            );
            let entries = prefix.mark_rule_with_host(cand_plan.shape.sequences as usize, true).entries as u64;
            let cand_spark_caps: Vec<u64> = cand_budgets[1 + devices.len()..]
                .iter()
                .map(|b| b.physical_bytes)
                .collect();
            Ok(Some(cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                mode.into_plan_mode(),
                raw_quota,
                explicit_host_budget,
                &cand_spark_caps,
                None,
                host_geom,
                entries,
                Some(prefix.prefix_cache_min_tokens as u64),
            )?))
        };
        let build_and_admit_with_engram = |cand_args: &EngineArgs, spark_engram: bool, kv_tier_host_override: Option<Option<cuteafd_core::prefix::KvTierHostVaultPlan>>| -> Result<(
            MoeStartupPlan,
            cuteafd_loader_placement::placement::planner::ResolvedPlan,
            moe_plan::MoeExecution,
        )> {
            let is_local = cand_args.peers.is_none() && base_plan.shape.sparks > 0;
            let cand_plan = if is_local {
                local_plan_fallback.clone().expect("local MoE plan")
            } else {
                base_plan.clone()
            };
            let cand_budgets = if is_local {
                budgets[..=devices.len()].to_vec()
            } else {
                budgets.clone()
            };
            let kv_tier_host = match kv_tier_host_override {
                Some(plan) => plan,
                None => moe_kv_tier_presolve(cand_args, &cand_plan, &cand_budgets)?,
            };
            let recipe = match mode {
                #[cfg(test)]
                MoeStartupMode::EmbeddingQualification if cand_plan.shape.graphs =>
                    QwenMoe::new_embedding_graph_trial(&model, &cand_plan.shape, cand_budgets,
                        &expert_programs, &core_programs, pending_code.clone(), head,
                        host_embedding_qualification::TRIAL_BYTES)?,
                _ => QwenMoe::new(&model, &cand_plan.shape, cand_budgets, &expert_programs,
                    &core_programs, pending_code.clone(), head)?,
            }
                .with_spark_engram(spark_engram)
                .with_dmabuf_kv(cand_args.kv_tier_mode().uses_spark())
                .with_kv_tier_host(kv_tier_host)
                .with_encoders(encoders.clone());
            // MC quants: price the shared EXL3 executor's owners from the installed exl3-qwen4moe package
            // (coordinators' onboarded prefix and, when Sparks are present, every Spark rank's routed suffix).
            let recipe = match &self.experts {
                Some(catalog) => recipe.with_exl3_experts(mc_experts(catalog, cand_args, &cand_plan.shape, cand_args.fitq_prefill)?)?,
                None if cand_plan.shape.sparks > 0 => recipe.with_fp8_spark_rings(crate::shared::placement::spark_rings(64 << 20)?),
                None => recipe,
            };
            let recipe = match &compact {
                Some(compact) => recipe.with_compact_core(compact.clone())?,
                None => recipe,
            };
            let recipe = match &draft_config {
                Some(config) => {
                    let sequences = usize::try_from(cand_plan.shape.sequences)?;
                    recipe.with_drafter(MoeDrafter::new(&self.cfg, config, sequences, sequences,
                        u64::try_from(self.library.sm_count()?)?, cand_args.draft_kv_cache)?)?
                }
                None => recipe,
            };
            let recipe = if let Some(cap) = graph_census_trial_cap {
                ensure!(
                    cand_args.core_view == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
                    "Qwen4 MoE golden graph-census trial mode requires original core view"
                );
                if cand_plan.shape.mtp {
                    recipe.with_golden_mtp_live_trial(cap)?
                } else {
                    recipe.with_golden_graph_census_trial_cap(cap)?
                }
            } else {
                recipe
            };
            let solved = recipe.admit()?;
            let exec = recipe.execution(&solved)?;
            Ok((cand_plan, solved, exec))
        };
        let (admitted_args, (admitted_plan, mut solved, mut exec)) = admit_qwen_with_local_fallback(
            context_args.clone(),
            local_args_fallback,
            &spark_caps,
            |cand_args| build_and_admit_with_engram(cand_args, false, None),
            |(_, solved, _)| solved,
        )?;
        let args = &admitted_args;
        let prior_spark_sessions = spark_sessions.clone();
        let prior_spark_sparks = plan.shape.sparks;
        if admitted_plan.shape.sparks == 0 && plan.shape.sparks > 0 {
            spark_sessions = None;
            spark_witnesses.clear();
        }
        plan = admitted_plan;
        let kv_tier_mode = args.kv_tier_mode();
        // KV-first Spark admission (`SPARK_ADMISSION_ORDER`): reserve `#1519` Spark KV vaults
        // before evaluating Spark Remote Engram so both never double-allocate Spark RAM.
        let mut spark_kv_plan = if kv_tier_mode.uses_spark() {
            ensure!(
                plan.shape.sparks > 0 && !peer_list.is_empty(),
                "Qwen4 MoE KV_TIER={} requires at least one Spark peer (#1521)",
                kv_tier_mode.label()
            );
            let comps = cuteafd_loader_qwen4::placement::families::qwen4::qwen4_spark_kv_components(
                &self.cfg,
                &exec.owners,
                plan.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
                args.kv_format,
            )?;
            Some(cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                &solved,
                plan.shape.sparks,
                engine::UNIT_ROWS as u16,
                &comps,
                None,
            )?)
        } else {
            None
        };
        let mut exact_moe_kv_tier_host = exec.host.kv_tier_host;
        let exact_moe_host_for = |cur_plan: &MoeStartupPlan,
                                  cur_exec: &moe_plan::MoeExecution,
                                  kv_plan: &cuteafd_core::remote_arena::SparkKvTierPlan|
         -> Result<Option<cuteafd_core::prefix::KvTierHostVaultPlan>> {
            let Some((prefix, _)) = &args.planner_host_prefix else {
                return Ok(None);
            };
            if prefix.prefix_cache_entries == 0
                || !prefix.host_cache_bytes.enabled()
                || cur_exec.host.prefix_quota == 0
            {
                return Ok(None);
            }
            let allow_rotated_i4mr = cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                cur_plan.shape.rtx,
                cur_plan.shape.sparks,
                cur_plan.shape.kv_format,
            );
            let mut host_geom = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_for_moe_rht128(
                &self.cfg,
                self.cfg.layers,
                cur_plan.shape.mtp,
                cur_plan.shape.kv_format,
                allow_rotated_i4mr,
            )?;
            host_geom.mark_bytes = host_geom
                .mark_bytes
                .checked_add(cur_plan.shape.mark_ring_bytes)
                .context("Qwen4 MoE KV_TIER exact host prefix mark overflow")?;
            let explicit_host_budget = matches!(
                prefix.host_cache_bytes,
                crate::shared::prefix::HostBudget::Bytes(_)
            );
            let entries = prefix
                .mark_rule_with_host(cur_plan.shape.sequences as usize, true)
                .entries as u64;
            Ok(Some(
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    kv_tier_mode.into_plan_mode(),
                    cur_exec.host.prefix_quota,
                    explicit_host_budget,
                    kv_plan.runtime_capacity_units()?,
                    host_geom,
                    entries,
                    Some(prefix.prefix_cache_min_tokens as u64),
                )?,
            ))
        };
        if kv_tier_mode.uses_spark() {
            let mut converged = false;
            for pass in 0..=3 {
                let kv_plan = spark_kv_plan
                    .as_ref()
                    .context("Qwen4 MoE Spark KV-tier admission missing Spark vault plan")?;
                let refined_host = exact_moe_host_for(&plan, &exec, kv_plan)?;
                if refined_host == exact_moe_kv_tier_host {
                    converged = true;
                    break;
                }
                if pass == 3 {
                    break;
                }
                exact_moe_kv_tier_host = refined_host;
                let (refined_plan, refined_solved, refined_exec) =
                    build_and_admit_with_engram(args, false, Some(exact_moe_kv_tier_host))?;
                plan = refined_plan;
                solved = refined_solved;
                exec = refined_exec;
                let comps = cuteafd_loader_qwen4::placement::families::qwen4::qwen4_spark_kv_components(
                    &self.cfg,
                    &exec.owners,
                    plan.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
                    args.kv_format,
                )?;
                spark_kv_plan = Some(cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                    &solved,
                    plan.shape.sparks,
                    engine::UNIT_ROWS as u16,
                    &comps,
                    None,
                )?);
            }
            ensure!(
                converged,
                "Qwen4 MoE KV_TIER={} host vault admission failed to converge within 3 refinement passes",
                kv_tier_mode.label()
            );
        }
        let validated_engram = engram::validate_engram_cli(args)?;
        let engram_mode = args.engram_placement.into_mode();
        let engram_needs_sparks = !self.cfg.ple_layers.is_empty()
            && !validated_engram.engram_peers.is_empty()
            && engram_mode != cuteafd_core::remote_arena::EngramPlacementMode::Local
            && !(engram_mode == cuteafd_core::remote_arena::EngramPlacementMode::Auto && args.engram_warm);
        let (mut engram_leftovers, engram_sessions, engram_probe_err) = if !engram_needs_sparks {
            (None, None, None)
        } else if plan.shape.sparks > 0 {
            (
                Some(engram::spark_leftovers_from_solved(&solved, plan.shape.sparks)),
                spark_sessions.clone(),
                None,
            )
        } else if prior_spark_sparks == validated_engram.engram_peers.len()
            && prior_spark_sessions.is_some()
            && budgets.len() == 1 + devices.len() + prior_spark_sparks
        {
            let leftovers: Vec<u64> = budgets[1 + devices.len()..]
                .iter()
                .map(|budget| budget.available().map_err(anyhow::Error::from))
                .collect::<Result<Vec<_>>>()?;
            (Some(leftovers), prior_spark_sessions, None)
        } else {
            match engram::probe_spark_leftovers(&validated_engram.engram_peers, plan.encoder.as_ref()) {
                Ok((leftovers, sessions)) => (Some(leftovers), Some(sessions), None),
                Err(err) => (None, None, Some(format!("{err:#}"))),
            }
        };
        if let (Some(kv_plan), Some(leftovers)) = (&spark_kv_plan, &mut engram_leftovers) {
            let kv_deduct = kv_plan
                .per_rank_arena_bytes
                .saturating_add(kv_plan.per_rank_registration_bytes)
                .saturating_add(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
            for leftover in leftovers.iter_mut() {
                *leftover = leftover.saturating_sub(kv_deduct);
            }
        }
        let mut engram_plan = engram::resolve_runtime_engram_plan(
            args,
            &self.checkpoint,
            &self.cfg,
            plan.devices.len(),
            engram_leftovers.as_deref(),
            engram_sessions,
            engram_probe_err.as_deref(),
        )?;
        let mut local_solved_fallback = None;
        if engram_plan.is_spark() {
            match build_and_admit_with_engram(args, true, Some(exact_moe_kv_tier_host)) {
                Ok((mut spark_engram_plan, mut spark_engram_solved, mut spark_engram_exec)) => {
                    let mut post_engram_kv_plan = spark_kv_plan.clone();
                    let mut post_engram_host = exact_moe_kv_tier_host;
                    if kv_tier_mode.uses_spark() {
                        let mut converged = false;
                        for pass in 0..=3 {
                            let comps = cuteafd_loader_qwen4::placement::families::qwen4::qwen4_spark_kv_components(
                                &self.cfg,
                                &spark_engram_exec.owners,
                                spark_engram_plan.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
                                args.kv_format,
                            )?;
                            let next_kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                                &spark_engram_solved,
                                spark_engram_plan.shape.sparks,
                                engine::UNIT_ROWS as u16,
                                &comps,
                                None,
                            )?;
                            let refined_host = exact_moe_host_for(&spark_engram_plan, &spark_engram_exec, &next_kv)?;
                            post_engram_kv_plan = Some(next_kv);
                            if refined_host == post_engram_host {
                                converged = true;
                                break;
                            }
                            if pass == 3 {
                                break;
                            }
                            post_engram_host = refined_host;
                            let (p2, s2, e2) =
                                build_and_admit_with_engram(args, true, Some(post_engram_host))?;
                            spark_engram_plan = p2;
                            spark_engram_solved = s2;
                            spark_engram_exec = e2;
                        }
                        ensure!(
                            converged,
                            "Qwen4 MoE KV_TIER={} post-Engram host vault admission failed to converge within 3 refinement passes",
                            kv_tier_mode.label()
                        );
                    }
                    local_solved_fallback = Some(solved);
                    plan = spark_engram_plan;
                    solved = spark_engram_solved;
                    exec = spark_engram_exec;
                    spark_kv_plan = post_engram_kv_plan;
                }
                Err(err) => match engram_plan.requested {
                    cuteafd_core::remote_arena::EngramPlacementMode::Auto => {
                        engram_plan.demote_auto_to_local(format!(
                            "coordinator host admission declined Spark Remote Engram ({err:#})"
                        ));
                    }
                    cuteafd_core::remote_arena::EngramPlacementMode::Spark => {
                        return Err(err).context("ENGRAM_PLACEMENT=spark coordinator host admission failed");
                    }
                    cuteafd_core::remote_arena::EngramPlacementMode::Local => {}
                },
            }
        }
        #[cfg(test)]
        if matches!(mode, MoeStartupMode::EmbeddingQualification) {
            host_embedding_qualification::verify_admitted(&plan, &solved, &exec)?;
        }
        ensure!(
            exec.encoder == plan.encoder,
            "Qwen4 MoE solved encoder {:?} differs from planned serving encoder {:?}",
            exec.encoder,
            plan.encoder
        );

        // Golden trials size graphs; only a served layout reports what is unmeasured.
        if graph_census_trial_cap.is_none() {
            for warning in (cuteafd_loader_qwen4::plan::families::qwen4_moe::measured::ServingCell {
                config: &self.checkpoint.config,
                core: args.core_view,
                rtx: plan.devices.len(),
                sparks: plan.shape.sparks,
                speculator: if draft_config.is_some() { "dflash2" } else if plan.mtp { "mtp" } else { "off" },
                kv: args.kv_format,
                fitq_prefill: args.fitq_prefill.fitq_core(),
                fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT,
                vision: plan.encoder.as_ref().is_some_and(|encoder| encoder.vision_on()),
            }).unmeasured_for_execution(&exec, args.fitq_prefill) {
                warning.emit();
            }
        }

        // What this layout's FITQ core and routed experts run; a package without int8 programs runs exact under auto.
        let (prefill, prefill_default) = cuteafd_loader_placement::plan::fitq_prefill::reported(args.fitq_prefill, |request| {
            let mut parts = Vec::new();
            if compact.as_ref().is_some_and(moe_plan::CompactCore::runs_fitq) { parts.push(("core", request.fitq_core())); }
            else if compact.as_ref().is_some_and(moe_plan::CompactCore::runs_mul1) { parts.push(("core", request.mul1_core())); }
            if let Some(catalog) = &self.experts {
                let experts = mc_experts(catalog, args, &plan.shape, request)?;
                if !exec.onboard_layers.is_empty() { parts.push(("rtx", experts.fitq_prefill)); }
                if !exec.exl3_spark.is_empty() {
                    parts.extend(experts.spark.iter().flat_map(|spark| spark.ranks.first()).map(|rank| ("sparks", rank.fitq_prefill)));
                }
            }
            Ok(parts)
        })?;
        cuteafd_bench::context::set_resolved_with_default("exl3-prefill", &prefill, &prefill_default);

        // 4. Post-admission allocation & shared-engine wiring.
        tracing::info!(
            ledger = %serde_json::to_string(&cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&solved))?,
            "Qwen4 MoE admitted phase ledger"
        );
        cuteafd_loader_placement::placement::reserve::log_plan(&solved, self.cfg.family_id());
        if let Some(layout) = admission::moe_drafter_report(plan.mtp, draft_config.is_some(), &plan.devices, &solved)? {
            crate::shared::draft::report::publish(layout);
        }
        admission::publish_reconciliation_for_family_with_witness(
            self.cfg.family_id(),
            args,
            &inventory.gpus,
            &solved,
            plan.shape.sparks,
            spark_sessions.as_deref(),
            &spark_witnesses,
            plan.encoder.as_ref(),
        )?;
        inventory.record(self.cfg.family_id(), &inventory.gpus.iter().map(|g| g.free_bytes).collect::<Vec<_>>());
        cuteafd_bench::context::ResolvedSettings::placement(&exec.placement).publish();
        cuteafd_bench::context::set_rtx_expert_layers(exec.onboard_layers.len());

        // Allocate the admitted local RTX vision tower (or bind the remote Spark handshake)
        // strictly AFTER whole-engine admission succeeds.
        let media = media(args)?;
        let was_spark_engram = engram_plan.is_spark();
        let MoeLoadedOwners { streams, embedding, model_weights, ple, hybrid, _loader } =
            self.load_moe_owners(args, &plan, push_policy, media, &devices, &programs,
                &mut exec, spark_sessions.as_deref(), &mut engram_plan, preloaded_exl3)?;
        if was_spark_engram && !engram_plan.is_spark() {
            if let Some(local_solved) = local_solved_fallback.take() {
                solved = local_solved;
                tracing::info!(
                    ledger = %serde_json::to_string(&cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&solved))?,
                    "Qwen4 MoE reconciled phase ledger after pre-commit Spark Remote Engram fallback to local"
                );
                cuteafd_loader_placement::placement::reserve::log_plan(&solved, self.cfg.family_id());
                admission::publish_reconciliation_for_family_with_witness(
                    self.cfg.family_id(),
                    args,
                    &inventory.gpus,
                    &solved,
                    plan.shape.sparks,
                    spark_sessions.as_deref(),
                    &spark_witnesses,
                    plan.encoder.as_ref(),
                )?;
            }
        }
        let pool = usize::try_from(exec.placement.pool_tokens)?;
        let max_context = crate::shared::context::pool_context(self.cfg.family_id(), context, pool)?;
        // The engine keeps its own stream clones; scope the constructor's rank list so
        // its clones are gone by the `Rc::into_inner` teardown below.
        let mut engine = {
            let engine_ranks: Vec<_> = devices
                .iter()
                .copied()
                .zip(programs.iter())
                .zip(streams.iter())
                .map(|((device, prog), stream)| (device, prog, std::rc::Rc::clone(stream)))
                .collect();
            let prefill_shape = args.prefill_shape_for(Qwen4Architecture::Moe)?;
            if args.elastic_vmm_config.enabled {
                let elastic_setup = elastic::Qwen4ElasticSetup {
                    library: std::sync::Arc::clone(&self.library),
                    config: args.elastic_vmm_config,
                    host_cache_placement: args.elastic_host_cache_placement,
                };
                engine::Qwen4Engine::new_placed_with_decode_rows_elastic(
                    &self.library,
                    self.cfg.clone(),
                    model_weights,
                    ple,
                    &exec.owners,
                    &engine_ranks,
                    max_context,
                    args.prefill_rows,
                    prefill_shape,
                    pool.div_ceil(engine::PAGE_ROWS),
                    args.slots,
                    plan.decode_rows,
                    args.kv_format,
                    embedding,
                    Some(elastic_setup),
                )?
            } else {
                engine::Qwen4Engine::new_placed_with_decode_rows_dmabuf(
                    &self.library,
                    self.cfg.clone(),
                    model_weights,
                    ple,
                    &exec.owners,
                    &engine_ranks,
                    max_context,
                    args.prefill_rows,
                    prefill_shape,
                    pool.div_ceil(engine::PAGE_ROWS),
                    args.slots,
                    plan.decode_rows,
                    args.kv_format,
                    embedding,
                    None,
                    kv_tier_mode.uses_spark(),
                )?
            }
        };
        if let Some(kv_plan) = spark_kv_plan {
            let peers = hybrid::parse_peers(args)?;
            let spark_kv_units = kv_plan.runtime_capacity_units()?;
            engine.set_spark_kv_tier(
                crate::shared::prefix::SparkKvTierSpec {
                    library: std::sync::Arc::clone(&self.library),
                    peers,
                    per_rank_arena_bytes: usize::try_from(kv_plan.per_rank_arena_bytes)?,
                    gpu_ids: plan.devices.clone(),
                    shared_ctx: None,
                    timeout: std::time::Duration::from_secs(30),
                },
                format!("{}xRTX+{}xSpark", plan.devices.len(), plan.shape.sparks),
                spark_kv_units,
            );
        }
        engine.use_graphs = args.decode_graphs;
        engine.moe_graph_reserves = Some(exec.graph_reserves);
        for warning in &exec.graph_reserve_warnings {
            warning.emit();
        }
        engine.configure_buckets(args.decode_graph_buckets, plan.shape.live_core, Some(bucket_reason))?;
        ensure!(engine.bucketed == plan.shape.live_core,
            "Qwen4 MoE graph route differs from its admitted owner; use --decode-graph-buckets off to re-admit exact rows");
        engine.census_owners = census_owners;
        engine.attention_plan = attn_plan;
        engine.spark_bf16 = true;
        engine.w8a8_prefill = false;
        let hop_rows = usize::try_from(plan.prefill.unit_rows)?.max(plan.decode_rows) as u64;
        engine.install_hybrid(
            hybrid,
            &exec.placement,
            cuteafd_loader_placement::placement::HopSpec {
                storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
                row_bytes: self.cfg.hc_width() as u64 * 2,
                rows: hop_rows,
                lanes: 1,
                entry_gpu: 0,
                head_gpu: 0,
                terminal: cuteafd_loader_placement::placement::TerminalHome::AttentionOwner,
            },
        )?;
        if let Some(budget) = args.l2.budget(&self.library, crate::shared::l2_prefetch::OTHER_DEFAULT)? {
            engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(
                &self.library,
                budget,
                &engine.decode_read_order(),
            )?);
        }
        engine.configure_packing(args.prefill_packing)?;
        engine.bind_compact_core(exec.compact.clone(), &compact_programs,
            &compact_programs, args.fitq_prefill.core_prefill())?;
        engine.log_input_rotations();
        engine.admitted_host = Some(exec.host);
        engine.mark_ring_bytes = usize::try_from(args.mark_ring_bytes)?;
        engine.admit_host_memory(args)?;
        engine.prepare_prefill_units()?;
        if let Some(snapshot) = args.draft.as_ref() {
            engine.install_dflash(dflash::Qwen4Dflash::load(&engine, snapshot, args.draft_kv_cache,
                draft_config.as_deref().context("missing admitted Qwen4 DFlash2 descriptor")?,
                usize::try_from(plan.shape.sequences)?)?)?;
        }
        crate::shared::memory_report::release_load_staging(&self.library)?;
        let result = body(&engine);
        if devices.len() == 2 {
            engine.drain_state()?;
        }
        drop(engine);
        for stream in streams {
            stream.drain()?;
            std::rc::Rc::into_inner(stream).context("qwen4_moe stream still referenced")?.destroy()?;
        }
        result
    }

    /// The one actual dense/embedding/PLE/expert load pipeline, called only
    /// after whole-engine admission.
    #[allow(clippy::too_many_arguments)]
    fn load_moe_owners<'a>(&'a self, args: &EngineArgs, plan: &MoeStartupPlan,
        push_policy: crate::shared::experts::rtx::push::PushPolicy,
        media: crate::shared::experts::rtx::dense::Records,
        devices: &[crate::shared::memory::device::Device<'a>],
        programs: &'a [cuteafd_ffi::programs::Programs<'a>],
        exec: &mut cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MoeExecution,
        spark_sessions: Option<&[u64]>,
        engram_plan: &mut engram::RuntimeEngramPlan,
        preloaded_exl3: hybrid::PreloadedExl3<'a>)
        -> Result<MoeLoadedOwners<'a>> {
        use crate::shared::{
            experts::rtx::push::{CoordinatorPush, PushPolicy},
            memory::device::{Device, Stream},
            token_io::EmbedPlacement,
        };
        use cuteafd_loader_placement::placement::planner::EmbeddingHome;
        let owners = &exec.owners;
        let placement = &exec.placement;
        let onboard_layers = &exec.onboard_layers;
        let admitted_experts = &exec.experts;
        ensure!(exec.embedding_home == plan.shape.embedding_home,
            "Qwen4 MoE embedding startup and admission homes disagree");
        let gpu_embedding = match exec.embedding_home {
            EmbeddingHome::Device(0) => true,
            EmbeddingHome::HostPinned => false,
            _ => anyhow::bail!("Qwen4 MoE embedding cannot live on a nonzero RTX rank"),
        };
        let embed_placement = if gpu_embedding { EmbedPlacement::Gpu } else { EmbedPlacement::Host };
        ensure!(args.token_io.embed_placement == embed_placement,
            "Qwen4 MoE embedding requested and admitted homes disagree");
        let streams = devices
            .iter()
            .map(|&device| Ok(std::rc::Rc::new(Stream::new(device)?)))
            .collect::<Result<Vec<_>>>()?;
        let rank_pairs: Vec<(Device<'_>, *mut std::ffi::c_void)> =
            devices.iter().copied().zip(streams.iter().map(|s| s.raw)).collect();
        let heads = placement.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Heads;
        let loader = weights::Qwen4Loader {
            library: &self.library,
            checkpoint: &self.checkpoint,
            fp8_decode: false,
            fp8_scales: args.fp8_scales,
            stream: streams[0].raw,
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(&self.library)),
            arenas: None, half: None,
        };
        let loader = if heads {
            ensure!(rank_pairs.len() == 2 && owners.is_empty(), "Qwen4 MoE head split requires two RTX ranks and empty layer owners");
            let pair = [rank_pairs[0], rank_pairs[1]];
            loader.with_head_split_arenas(&self.cfg, self.cfg.layers, &pair, plan.mtp, false, gpu_embedding)?
        } else {
            loader.with_arenas(&self.cfg, owners, &rank_pairs, plan.mtp, false, gpu_embedding)?
        };
        let load_model = |l: &weights::Qwen4Loader<'a>| -> Result<weights::Qwen4Weights<'a>> {
            if heads {
                l.model_heads(&self.cfg, self.cfg.layers, [rank_pairs[0], rank_pairs[1]], plan.mtp, false)
            } else {
                l.model_placed(&self.cfg, owners, &rank_pairs, plan.mtp, false)
            }
        };
        let started = Instant::now();
        let (embedding, model_weights) = match push_policy {
            PushPolicy::Required => {
                let load = std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::push(&self.library));
                let planning = weights::Qwen4Loader { dense: load.clone(), ..loader.clone() };
                let model_weights = {
                    let _scope = cuteafd_ffi::memory_ledger::scope("weights");
                    load_model(&planning)?
                };
                let ((embedding, ()), mut records) = crate::shared::experts::rtx::dense::recording(|| {
                    crate::shared::token_io::TokenEmbedding::load_with(
                        &self.library,
                        self.embed_source()?,
                        embed_placement,
                        || Ok(()),
                        |name, bytes| loader.embedding_allocation(name, bytes),
                    )
                })?;
                records.extend(load.sink.as_ref().context("push sink")?.take_all());
                records.extend(media);
                let planned_dense =
                    crate::shared::experts::rtx::dense::plan_records(&args.snapshot, records, &devices, 0);
                let push = CoordinatorPush::prepare_alone(&args.snapshot, None, devices.len(), None)
                    .map_err(crate::shared::experts::rtx::push::PushStartupError::Planning)?;
                let split = crate::shared::memory::load_timing::Split::start();
                let (pushed, ()) = push.receive_with(devices.to_vec(), None, 0, Some(planned_dense), || ());
                let pushed = push_policy.committed(pushed).context("Qwen4 MoE coordinator push delivery")?;
                tracing::info!(pushed = pushed.is_some(), "Qwen4 MoE coordinator dense operands landed");
                split.log("qwen4_moe dense push");
                (embedding, model_weights)
            }
            PushPolicy::Mount => {
                ensure!(
                    media.operands.is_empty() && media.steps.is_empty(),
                    "Qwen4 MoE media push records exist only under a push namespace"
                );
                crate::shared::token_io::TokenEmbedding::load_with(
                    &self.library,
                    self.embed_source()?,
                    embed_placement,
                    || {
                        let _scope = cuteafd_ffi::memory_ledger::scope("weights");
                        let _operation = cuteafd_ffi::memory_ledger::load_diagnostic::operation("core-direct-mount");
                        load_model(&loader)
                    },
                    |name, bytes| loader.embedding_allocation(name, bytes),
                )?
            }
        };
        ensure!(embedding.placement() == embed_placement,
            "Qwen4 MoE loaded embedding differs from admitted home");
        if gpu_embedding {
            embedding.validate_residency(devices[0].id, exec.embedding_bytes)?;
        } else {
            // Required-push commits pinned landings before this point; verify
            // every admitted RTX context's alias of that same one backing.
            embedding.verify_pinned_table(devices, exec.embedding_bytes, "qwen.host", "embedding")?;
            weights::arena::verify_moe_pinned_core_arenas(&plan.devices, &model_weights, &exec.core_arenas)?;
            #[cfg(test)]
            tracing::info!(bytes = exec.embedding_bytes, devices = ?plan.devices, push_policy = ?push_policy,
                "Qwen4 MoE qualification: pinned owner, portable aliases, committed landing and core arenas verified");
        }
        if exec.compact.is_some() {
            // MC split view: the trellis or block-FP8 keep-list in place of every BF16 projection
            // and head.
            model_weights.check_compact_residency()?;
        } else {
            let (projections, head) = model_weights.check_single_residency(false, false)?;
            let expected = cuteafd_loader_qwen4::families::qwen4::resident::resident_bytes(
                &self.cfg,
                self.cfg.layers,
                plan.mtp,
                cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation::default(),
            );
            let expected_projections = if heads {
                use cuteafd_loader_qwen4::families::qwen4::resident::resident_bytes;
                let projections = |cfg: &_, mtp| resident_bytes(cfg, self.cfg.layers, mtp, Default::default()).projections;
                2 * projections(&self.cfg.tp2_half()?, false) + projections(&self.cfg, plan.mtp) - projections(&self.cfg, false)
            } else {
                expected.projections
            };
            ensure!(
                projections == expected_projections && head == expected.head,
                "Qwen4 MoE selectable weight residency disagrees with admission"
            );
        }
        tracing::info!(
            layers = self.cfg.layers,
            elapsed_ms = started.elapsed().as_millis() as u64,
            compact = exec.compact.is_some(),
            "Qwen4 MoE coordinator weights resident"
        );
        weights::arena::probe(&self.library, &plan.devices, &model_weights, &embedding)?;
        let admitted_experts = admission::ExpertAdmission {
            placement: placement.clone(),
            // MC EXL3 owners bind through the shared executor's admitted candidate.
            candidate: exec.exl3.clone(),
            moe_layers: exec.exl3.is_none().then(|| onboard_layers.to_vec()),
            moe_experts: exec.exl3.is_none().then(|| admitted_experts.clone()),
            exl3_spark: (!exec.exl3_spark.is_empty()).then(|| exec.exl3_spark.clone()),
            spark_sessions: spark_sessions.map(|sessions| sessions.to_vec()),
            // An MC checkpoint's native MTP routed owner (arena plus workspace) on rank 0.
            draft_budget: exec.exl3_mtp.as_ref().map_or(Ok(0), |mtp| usize::try_from(mtp.budget))?,
            host_headroom: 0,
        };
        let raw_streams: Vec<_> = streams.iter().map(|s| s.raw).collect();
        let program_refs: Vec<_> = programs.iter().collect();
        let mut engram_outcome = crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
        let hybrid = self.load_hybrid_with_engram_and_modules(
            args,
            devices,
            &raw_streams,
            &program_refs,
            &admitted_experts,
            Some(engram_plan),
            &mut engram_outcome,
            preloaded_exl3,
        )?;
        let engram_row_bytes = engram_plan.row_bytes as u64;
        let spark_session = engram::resolve_live_engram_outcome(
            engram_plan,
            &mut exec.host,
            &self.cfg,
            plan.prefill.unit_rows,
            plan.prefill.waves,
            engram_row_bytes,
            plan.decode_rows,
            engram_outcome,
        )?;
        let ple_warm = args.engram_warm && spark_session.is_none();
        let ple = match self.cfg.ple_layers.first().copied().filter(|&layer| layer < self.cfg.layers) {
            Some(layer) => Some(devices[if heads { 0 } else { owners[layer] }].run(|| {
                ple::PleTable::load_with_options(
                    &self.library,
                    &self.checkpoint,
                    &self.cfg,
                    layer,
                    usize::try_from(plan.prefill.unit_rows)?,
                    plan.prefill.waves as usize,
                    plan.decode_rows,
                    Some(&exec.mapped_placement),
                    spark_session,
                    ple_warm,
                )
            })?),
            None => None,
        };
        Ok(MoeLoadedOwners { streams, embedding, model_weights, ple, hybrid, _loader: loader })
    }

    #[cfg(test)]
    fn qualify_fitq2_push(&self, args: &EngineArgs) -> Result<()> {
        let fitq2 = self.fitq2.as_deref().context("expected FITQ 2.0 checkpoint")?;
        self.with_fitq2_delivery::<_, true>(
            args, fitq2, None, |_| Ok(Default::default()), None,
            |engine| engine.prepare_serving_workspaces(),
        )
    }

    /// Live native FITQ 2.0 execution path for `Qwen4Architecture::Moe` (`#930` Part 3):
    /// ZERO legacy `Exl3Catalog`, verified C5/C6 (`fitq_abi == 1`) Option-C bank &
    /// `#1061` staging plan, live RTX/Spark memory admission (`solve_fitq2_memory_layout`),
    /// `#1061` dense core + exact coordinator mounting, `Exl3Tp2Weights::load_fitq2` for
    /// `1x`/`2x` RTX routed experts, and `SparkAdmission::plan_fitq2` for `1/2/4/8` Sparks
    /// (including EP2 x TP4 on 8 Sparks).
    fn with_fitq2_moe_engine_media<T>(
        &self,
        args: &EngineArgs,
        fitq2: &fitq2_startup::OpenedFitq2,
        draft: Option<&weights::fitq2_mtp::DraftExecution<'_>>,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        graph_census_trial_cap: Option<u64>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>,
    ) -> Result<T> {
        self.with_fitq2_delivery::<T, false>(
            args, fitq2, draft, media, graph_census_trial_cap, body,
        )
    }

    // The true specialization is only instantiated by the ignored device test.
    fn with_fitq2_delivery<T, const QUALIFY_TP2_PUSH: bool>(
        &self,
        args: &EngineArgs,
        fitq2: &fitq2_startup::OpenedFitq2,
        draft: Option<&weights::fitq2_mtp::DraftExecution<'_>>,
        media: impl FnOnce(&EngineArgs) -> Result<crate::shared::experts::rtx::dense::Records>,
        graph_census_trial_cap: Option<u64>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>,
    ) -> Result<T> {
        use crate::shared::{
            experts::rtx::push::PushPolicy,
            memory::device::{Device, Stream},
            token_io::EmbedPlacement,
        };
        use cuteafd_loader_placement::{
            placement::{
                plan_hops, AttentionPlacement, ExpertHome as ExecExpertHome, FfnMode, HopSpec,
                HopStorage, LayerAssignment, LayerMode, Placement, PoolLimits, TerminalHome,
            },
            plan::fitq_prefill::{CorePrecision, Policy},
        };
        use cuteafd_loader_qwen4::{
            families::qwen4::fitq2::{
                expert_swap_unqualified_warning, validate_qwen4_expert_swap,
                verify_program_bank_with_draft_and_swap, Fitq2DraftAdmission,
                Fitq2ExternalDraftBank, Fitq2LiveSparkSample, Qwen4Fitq2MemoryTable,
                Qwen4Fitq2StagingPlan,
            },
            placement::families::qwen4::moe_plan::{MoeDrafter, MountMode},
        };

        ensure!(
            self.experts.is_none() && self.moe.is_none(),
            "Qwen4 MoE native FITQ 2.0 path must run without legacy Exl3Catalog or FP8 ExpertSources"
        );
        ensure!(
            graph_census_trial_cap.is_none(),
            "Qwen4 MoE native FITQ 2.0 does not support --graph-census-trial-cap"
        );
        check_draft_target(self.cfg.architecture, args)?;
        ensure!(
            !(args.draft.is_some() && draft.is_some()),
            "Qwen4 MoE native FITQ 2.0 cannot combine external --draft (DFlash2) with native MTP"
        );
        ensure!(
            args.token_io.embed_placement == EmbedPlacement::Gpu,
            "Qwen4 MoE native FITQ 2.0 keeps embed_tokens on coordinator GPU 0"
        );
        ensure!(
            args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
            "Qwen4 MoE native FITQ 2.0 trellis core requires exact-row decode graphs"
        );
        ensure!(
            args.engram_placement.into_mode() != cuteafd_core::remote_arena::EngramPlacementMode::Spark,
            "Qwen4 MoE native FITQ 2.0 does not enable Spark Remote Engram (use local or auto engram placement)"
        );

        let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
        let mount_mode = match push_policy {
            PushPolicy::Required => MountMode::PushGroup,
            PushPolicy::Mount => MountMode::DirectMount,
        };
        let kv_tier_mode = args.kv_tier_mode();
        if kv_tier_mode.is_enabled() {
            ensure!(
                draft.is_none() && args.mtp == 0,
                "Qwen4 MoE native FITQ 2.0 KV_TIER={} does not support native MTP (set SPECULATOR=off or dflash2; #1521)",
                kv_tier_mode.label()
            );
            ensure!(
                !args.elastic_vmm_config.enabled,
                "Qwen4 MoE native FITQ 2.0 KV_TIER={} cannot combine with ELASTIC_VMM=on (#1521)",
                kv_tier_mode.label()
            );
        }
        let (catalog, topology) = fitq2_startup::validate_execution(
            args, &self.cfg, &fitq2.view, mount_mode, draft.is_some(),
        )?;
        if kv_tier_mode.uses_spark() {
            ensure!(
                topology.has_spark_layers() && topology.spark_ranks > 0,
                "Qwen4 MoE native FITQ 2.0 KV_TIER={} requires active Spark expert ranks (got {}; use KV_TIER=host-ddr5 or KV_TIER=off; #1521)",
                kv_tier_mode.label(),
                topology.spark_ranks
            );
        }
        fitq2_startup::check_tower_home(args, &topology)?;
        let topology = topology.with_decode(&catalog, fitq2.topology.decode)?;
        if QUALIFY_TP2_PUSH {
            fitq2_weights::dense_push::validate_qualification(&topology, draft.is_some() || args.draft.is_some())?;
        }
        let mut device_ids = vec![args.device];
        if let Some(peer) = args.split_device {
            device_ids.push(peer);
        }
        ensure!(
            device_ids.len() == topology.rtx_ranks,
            "Qwen4 MoE FITQ 2.0 device count ({}) != topology.rtx_ranks ({})",
            device_ids.len(),
            topology.rtx_ranks
        );
        let devices: Vec<Device<'_>> = device_ids
            .iter()
            .map(|&id| Device {
                library: &self.library,
                id,
            })
            .collect();
        let _entry = devices[0].enter()?;
        if devices.len() == 2 {
            for rank in 0..2 {
                devices[rank].run(|| self.library.cuda_enable_peer(devices[1 - rank].id))?;
            }
        }

        // 1. Verify SM120, query real SM counts, and re-verify bank + #1061 staging + memory table
        //    strictly BEFORE any GPU weight mount or Spark admission.
        let mut rank_sms = Vec::with_capacity(devices.len());
        for (rank, &device) in devices.iter().enumerate() {
            let info = self.library.cuda_device_info(device.id)?;
            ensure!(
                info.compute_capability_major == 12 && info.compute_capability_minor == 0,
                "Qwen4 MoE native FITQ 2.0 RTX rank {rank} requires SM120"
            );
            rank_sms.push(device.run(|| self.library.sm_count())?);
        }
        let external_draft_config = args.resolve_drafter()?;
        let sequences = args.slots.max(1);
        let external_drafter = external_draft_config
            .as_deref()
            .map(|parsed| {
                MoeDrafter::check_tap_successors(&self.cfg, parsed.config())?;
                MoeDrafter::new(
                    &self.cfg,
                    parsed,
                    sequences,
                    sequences,
                    u64::try_from(rank_sms[0])?,
                    args.draft_kv_cache,
                )
            })
            .transpose()?;
        let external_bank = external_draft_config.as_deref().map(|parsed| Fitq2ExternalDraftBank {
            parsed,
            sequences,
        });
        let swap = args.expert_swap_options()?;
        validate_qwen4_expert_swap(
            &catalog,
            &topology,
            None,
            draft.is_some() || args.draft.is_some(),
            &swap,
        )?;
        let mut bank = verify_program_bank_with_draft_and_swap(
            &catalog,
            &topology,
            &args.manifest,
            args.fitq_prefill,
            fitq2.spark_reply,
            &rank_sms,
            external_bank,
            swap.boundary.is_enabled(),
        )?;
        if swap.boundary.is_enabled() {
            validate_qwen4_expert_swap(
                &catalog,
                &topology,
                Some(bank.tile_order),
                draft.is_some() || args.draft.is_some(),
                &swap,
            )?;
        }
        let draft_rows = topology.bound_rows();
        let draft_experts = draft.map(|d| d.placement(&self.cfg, &fitq2.view, draft_rows)).transpose()?;
        let draft_programs = if let Some(d) = draft {
            d.native().admit_programs(&mut bank, &topology, &rank_sms, &args.manifest)?
        } else {
            bank.draft_programs.clone()
        };
        let split_feedback = draft.is_some_and(|d| d.native().split_feedback());
        let staging = Qwen4Fitq2StagingPlan::build(
            &fitq2.view,
            &catalog,
            &topology,
            None,
            bank.resolved_prefill,
            bank.tile_order,
        )?;
        staging.verify_binding(&fitq2.view, &catalog, &topology, &bank)?;
        let mut table = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topology,
            None,
            args.fitq_prefill,
            Some(&args.manifest),
            fitq2.spark_reply,
        )?;
        if QUALIFY_TP2_PUSH {
            // Replace the offline push estimate with the selected suffix's packed
            // signs and peak pinned allocation before solving live memory.
            use crate::shared::memory::push_fitq2::RoutedPush;
            ensure!(table.spark_ranks.len() == staging.spark_routed.len(), "FITQ push rank count changed");
            for (rank, (memory, plans)) in table.spark_ranks.iter_mut().zip(&staging.spark_routed).enumerate() {
                let layers = plans.iter().map(|(_, layer)| layer).collect::<Vec<_>>();
                let routed = RoutedPush::new(&layers, u32::try_from(rank)?)?;
                // The table rounds each layer to 2 MiB. The worker packs one rank arena.
                ensure!(routed.device_bytes() <= memory.weight_arena.bytes(), "FITQ Spark push exceeds admitted arena");
                memory.load_staging_bytes = u64::try_from(routed.spark_pinned_peak()?
                    .checked_add(routed.tail_bytes()).context("FITQ Spark push staging overflow")?)?;
            }
        }
        staging.verify_memory_table_parity(&catalog, &table)?;
        let live_fitq2 = fitq2_startup::OpenedFitq2 {
            view: fitq2.view.clone(),
            catalog,
            topology,
            bank,
            staging,
            spark_reply: fitq2.spark_reply,
        };

        // 2. Resolve context/prefill shape and load verified `qwen4moe_*` coordinator programs.
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let prefill = args.resolved_prefill_for(Qwen4Architecture::Moe)?;
        let mut context_args = args.clone();
        context_args.prefill_rows = usize::try_from(prefill.span_rows)?;
        context_args.prefill_waves = u8::try_from(prefill.waves)?;
        if args.prefill_units.is_some() || prefill.waves > 1 {
            context_args.prefill_units = Some(usize::try_from(prefill.unit_rows)?);
        }
        context_args.max_context = crate::shared::context::checkpoint_context(
            &args.snapshot,
            &args.manifest,
            "qwen4_moe",
            args.max_context,
        )?;
        let args = &context_args;
        let context = cuteafd_loader_placement::placement::planner::Context::resolve(
            args.max_context as u64,
            requested_context,
        );
        if args.pool_tokens > 0 && (args.pool_tokens as u64) < context.required() {
            return Err(
                cuteafd_loader_placement::placement::PlacementError::RequestedBelowContext {
                    requested: args.pool_tokens as u64,
                    floor: context.required(),
                }
                .into(),
            );
        }
        cuteafd_bench::context::set_resolved(
            "decode-rows",
            &live_fitq2.topology.decode_rows.to_string(),
        );
        cuteafd_bench::context::set_resolved("mtp", &args.mtp.to_string());

        let attn_plan = attention_plan(args, draft.is_some())?;
        let selected = |rank: usize, name: &str| {
            !name.ends_with("_live") && programs::selected(Qwen4Architecture::Moe, name, args.kv_format)
                && (name != "qwen4moe_mtp_norm" || rank == 0 && split_feedback)
        };
        let mut programs = Vec::with_capacity(devices.len());
        for (rank, &device) in devices.iter().enumerate() {
            programs.push(device.run(|| {
                self.library
                    .programs()?
                    .with_manifest(&args.manifest)?
                    .with_attention_plan(attn_plan, |name| selected(rank, name))
            })?);
        }
        for (rank, program) in programs.iter().enumerate() {
            if rank == 0 {
                if split_feedback { program.spec("qwen4moe_mtp_norm")?; }
                for name in &draft_programs { program.spec(name)?; }
            }
            program
                .capacities()
                .require_context(self.cfg.family_id(), args.max_context)?;
            programs::validate_selected(&self.cfg, program, args.max_context, args.kv_format, |name| selected(rank, name))?;
            for stage_name in &live_fitq2.bank.compact_stage_programs {
                ensure!(
                    program.contains(stage_name),
                    "Qwen4 MoE native FITQ 2.0 rank {rank} missing compact-core stage program {stage_name}"
                );
            }
            for dense_name in &live_fitq2.bank.dense_core_programs {
                ensure!(
                    program.contains(dense_name),
                    "Qwen4 MoE native FITQ 2.0 rank {rank} missing dense-core program {dense_name}"
                );
            }
        }
        // Preflight RTX routed packages BEFORE `PreWeight` (pure manifest validation, zero GPU
        // allocations) so routed EXL3 capacity modules and dense-core trellis programs preload
        // inside `PreWeight` and are measured in the pre-weight sample with zero late module loads.
        let rtx_preflight = fitq2_startup::preflight_admitted_rtx(
            &live_fitq2, &table, &args.manifest, &device_ids,
        )?;
        let mut preloaded_rtx_exl3: Vec<Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'_>>>> =
            (0..devices.len()).map(|_| None).collect();
        let mut preloaded_mtp_exl3: Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'_>>> = None;
        let peer_id = device_ids.get(1).copied();
        let inventory = crate::shared::inventory::RuntimeInventory::measure(
            &self.library,
            &device_ids,
            crate::shared::inventory::InventoryPhase::PreWeight,
            |id| {
                let rank = usize::from(peer_id == Some(id));
                let (loaded, skipped) = programs[rank].load_matching(|name| {
                    selected(rank, name)
                        || live_fitq2.bank.dense_core_programs.iter().any(|p| p == name)
                        || (rank == 0 && draft_programs.iter().any(|p| p == name))
                })?;
                tracing::info!(rank, loaded, skipped, "Qwen4 MoE native FITQ 2.0 programs loaded");
                if devices.len() == 2 {
                    self.library.peer_exchange_initialize()?;
                    self.library.peer_abort_initialize()?;
                    if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                        self.library.peer_diagnostic_initialize()?;
                    }
                }
                if let Some(plan) = rtx_preflight.get(rank) {
                    preloaded_rtx_exl3[rank] = Some(
                        crate::shared::experts::rtx::exl3::fitq2::preload_fitq2_modules(
                            devices[rank],
                            cuteafd_core::ExpertGeometry::QWEN4_MOE,
                            plan.package()?,
                            live_fitq2.topology.rtx_ranks,
                            live_fitq2.topology.bound_rows(),
                            live_fitq2.topology.routed_programs(live_fitq2.catalog.routed, live_fitq2.bank.resolved_prefill.rtx_routed),
                            live_fitq2.bank.tile_order,
                        )?,
                    );
                } else if rank == 0 && swap.boundary.is_enabled() {
                    // `verify_program_bank_with_draft_and_swap` above already verified that this
                    // `rtx-tp1` package exists when `EXPERT_SWAP_BOUNDARY` is enabled. Preloading
                    // MUST happen here inside `PreWeight` (before `admit_fitq2_live_memory_with_swap`)
                    // so `inventory` measures the module bytes with zero late loads; if live VRAM
                    // or host admission later falls back to whole-layer `Off`, `load_fitq2_hybrid`
                    // drops these preloaded modules unused.
                    let pkg_root = cuteafd_loader_plan::plan::fitq_bank::package_root_beside(
                        &args.manifest,
                        &live_fitq2.catalog.package_name(),
                    )?;
                    let part0 = live_fitq2
                        .topology
                        .rtx_partition(&live_fitq2.catalog.geometry, 0)?;
                    preloaded_rtx_exl3[0] = Some(
                        crate::shared::experts::rtx::exl3::fitq2::preload_fitq2_modules(
                            devices[0],
                            cuteafd_core::ExpertGeometry::QWEN4_MOE,
                            &pkg_root.join(&part0.layout_name),
                            1,
                            live_fitq2.topology.decode_rows,
                            live_fitq2
                                .topology
                                .routed_programs(live_fitq2.catalog.routed, Policy::Exact),
                            live_fitq2.bank.tile_order,
                        )?,
                    );
                }
                if rank == 0 {
                    if let Some(draft) = draft {
                        preloaded_mtp_exl3 = Some(draft.preload_modules(devices[0])?);
                    }
                }
                Ok(())
            },
        )?;

        // 3. Sample live post-program-load RTX VRAM & Spark workers, solve full FITQ 2.0 memory
        //    admission (accounting for already-resident startup bytes without double-charging),
        //    and preflight RTX routed + SparkAdmission::plan_fitq2 BEFORE any GPU weight mount.
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        let rtx_live_samples = fitq2_startup::sample_fitq2_rtx_live_memory(&devices, &inventory)?;
        let (spark_live_samples, mut spark_avail_budgets, spark_sessions, spark_witnesses) =
            if live_fitq2.topology.has_spark_layers() {
                let peer_list: Vec<String> = args
                    .peers
                    .as_deref()
                    .map(|peers| {
                        peers
                            .split(',')
                            .filter(|p| !p.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                ensure!(
                    peer_list.len() == live_fitq2.topology.spark_ranks,
                    "Qwen4 MoE FITQ 2.0 Spark peer count ({}) != topology.spark_ranks ({})",
                    peer_list.len(),
                    live_fitq2.topology.spark_ranks
                );
                let preweight = crate::shared::placement::preweight::SparkPreweight::probe(
                    &peer_list,
                    std::time::Duration::from_secs(30),
                )?;
                let (spark_budgets, witnesses) = media::spark_budgets(
                    &preweight, live_fitq2.topology.spark_ranks, args.serving_encoder.as_ref(), policy.spark_cap,
                )?;
                let live_samples: Vec<Fitq2LiveSparkSample> = spark_budgets
                    .iter()
                    .map(|b| match b.baseline {
                        cuteafd_loader_placement::placement::planner::Baseline::Sampled {
                            free,
                            ..
                        } => Ok(Fitq2LiveSparkSample {
                            free_bytes: free,
                            total_bytes: b.physical_bytes,
                        }),
                        _ => anyhow::bail!(
                            "Qwen4 MoE FITQ 2.0 Spark rank budget {} lacks a live Sampled baseline",
                            b.id
                        ),
                    })
                    .collect::<Result<Vec<_>>>()?;
                // The joint solve needs pre-media free memory. Expert admission
                // alone gets only the remainder after all resident media owners.
                let avail: Vec<usize> = spark_budgets
                    .iter()
                    .zip(&witnesses)
                    .map(|(budget, witness)| {
                        usize::try_from(media::expert_budget(budget, witness)?)
                            .context("Qwen4 MoE FITQ 2.0 Spark budget overflow")
                    })
                    .collect::<Result<Vec<_>>>()?;
                (Some(live_samples), avail, Some(preweight.sessions()), witnesses)
            } else {
                (None, Vec::new(), None, Vec::new())
            };

        let draft_memory = draft.map(|d| -> Result<_> {
            Ok(cuteafd_loader_qwen4::families::qwen4::fitq2::Fitq2DraftMemory {
                plan: d.native(),
                workspace: d.workspace(),
                prefill_scratch: engine::fitq2_mtp_scratch(
                    &programs[0], live_fitq2.topology.decode_rows, args.kv_format,
                )?,
            })
        }).transpose()?;
        let draft_admission = match (draft_memory, external_drafter.as_ref()) {
            (Some(_), Some(_)) => anyhow::bail!(
                "Qwen4 MoE native FITQ 2.0 cannot combine external DFlash2 with native MTP"
            ),
            (Some(mtp), None) => Some(Fitq2DraftAdmission::NativeMtp(mtp)),
            (None, Some(drafter)) => Some(Fitq2DraftAdmission::ExternalDflash(drafter)),
            (None, None) => None,
        };
        let mut admit_args = args.clone();
        admit_args.max_context = usize::try_from(context.required())?;
        let (mut memory_layout, mut encoder, mut partial_expert_cache) =
            fitq2_startup::admit_fitq2_live_memory_with_swap(
                &admit_args,
                &live_fitq2,
                &table,
                &rtx_live_samples,
                spark_live_samples.as_deref(),
                draft_admission,
            )?;
        let apply_vision_context = |base: &EngineArgs, enc: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>| -> Result<EngineArgs> {
            let mut next = base.clone();
            next.serving_encoder = enc;
            if let Some((_, requested)) = next.fitq2_vision.take() {
                if next.serving_encoder.is_some() {
                    let (prefix, _) = next
                        .planner_host_prefix
                        .as_mut()
                        .context("FITQ vision needs serving prefix settings")?;
                    let (resolved, bytes) = prefix.with_media_headroom(requested)?;
                    *prefix = resolved;
                    next.planner_media_cache_bytes = bytes as u64;
                }
            }
            Ok(next)
        };
        let host_draft = match (draft, external_drafter.as_ref()) {
            (Some(mtp), None) => Some(fitq2_startup::Fitq2HostDraft::NativeMtp(mtp)),
            (None, Some(drafter)) => Some(fitq2_startup::Fitq2HostDraft::ExternalDflash(drafter)),
            (None, None) => None,
            (Some(_), Some(_)) => anyhow::bail!(
                "Qwen4 MoE native FITQ 2.0 cannot combine external DFlash2 with native MTP"
            ),
        };
        // Private hardware qualification only. Keep public startup unchanged
        // until transport parity and measured host peaks are verified (#1224).
        let startup_push = if QUALIFY_TP2_PUSH {
            Some(fitq2_weights::dense_push::StartupPush::plan(&live_fitq2)?)
        } else {
            None
        };
        let mut resolved_args = apply_vision_context(&context_args, encoder.clone())?;
        let extract_fitq2_spark_kv =
            |layout: &cuteafd_core::memory_layout::MemoryLayout,
             cand_args: &EngineArgs|
             -> Result<Option<(u64, u64)>> {
                if !kv_tier_mode.uses_spark() {
                    return Ok(None);
                }
                let mut per_rank: Option<u64> = None;
                for dev in layout
                    .devices
                    .iter()
                    .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
                {
                    let arena: u64 = dev
                        .items
                        .iter()
                        .filter(|item| {
                            item.group == cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_KV
                        })
                        .map(|item| item.bytes)
                        .sum();
                    ensure!(
                        arena > 0,
                        "Qwen4 MoE native FITQ 2.0 KV_TIER={} Spark rank {} missing admitted {} reservation (#1521)",
                        kv_tier_mode.label(),
                        dev.index,
                        cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_KV
                    );
                    if let Some(prev) = per_rank {
                        ensure!(
                            prev == arena,
                            "Qwen4 MoE native FITQ 2.0 KV_TIER={} Spark rank {} vault size ({arena}) differs from rank 0 ({prev})",
                            kv_tier_mode.label(),
                            dev.index
                        );
                    } else {
                        per_rank = Some(arena);
                    }
                }
                let per_rank_arena_bytes = per_rank.context(
                    "Qwen4 MoE native FITQ 2.0 KV_TIER Spark vault missing Spark devices",
                )?;
                let owners = live_fitq2.topology.layer_owners(None)?;
                let comps =
                    cuteafd_loader_qwen4::placement::families::qwen4::qwen4_spark_kv_components(
                        &self.cfg,
                        &owners,
                        false,
                        cand_args.kv_format,
                    )?;
                let spark_kv_units = cuteafd_core::remote_arena::spark_kv_tier_capacity_units(
                    per_rank_arena_bytes,
                    live_fitq2.topology.spark_ranks,
                    &comps,
                )?;
                Ok(Some((per_rank_arena_bytes, spark_kv_units)))
            };
        let mut fitq2_spark_kv = extract_fitq2_spark_kv(&memory_layout, &resolved_args)?;
        let mut pool = usize::try_from(
            memory_layout
                .devices
                .first()
                .context("FITQ 2.0 solved memory layout missing RTX rank 0")?
                .kv_tokens,
        )?;
        let mut max_context =
            crate::shared::context::pool_context(self.cfg.family_id(), context, pool)?;
        let admitted_host = match fitq2_startup::admit_fitq2_host_memory_with_swap(
            &resolved_args,
            &self.cfg,
            &self.checkpoint,
            &live_fitq2,
            pool,
            max_context,
            host_draft,
            startup_push.as_ref(),
            partial_expert_cache.as_ref(),
            fitq2_spark_kv.map(|(_, units)| units),
        ) {
            Ok(admitted) => admitted,
            Err(err)
                if partial_expert_cache.is_some()
                    && cuteafd_loader_qwen4::families::qwen4::fitq2::is_capacity_shortfall(&err) =>
            {
                tracing::warn!(
                    boundary = %swap.boundary,
                    error = %format!("{err:#}"),
                    "Qwen4 MoE FITQ 2.0 coordinator host admission could not fit partial/online expert cache staging; falling back to whole-layer placement"
                );
                let mut off_admit_args = admit_args.clone();
                off_admit_args.expert_swap_boundary =
                    cuteafd_core::expert_cache::ExpertSwapBoundary::Off;
                off_admit_args.expert_static_budget_bytes = None;
                off_admit_args.expert_static_ranking_json = None;
                let (off_layout, off_encoder, _) =
                    fitq2_startup::admit_fitq2_live_memory_with_swap(
                        &off_admit_args,
                        &live_fitq2,
                        &table,
                        &rtx_live_samples,
                        spark_live_samples.as_deref(),
                        draft_admission,
                    )?;
                memory_layout = off_layout;
                encoder = off_encoder;
                partial_expert_cache = None;
                resolved_args = apply_vision_context(&context_args, encoder.clone())?;
                fitq2_spark_kv = extract_fitq2_spark_kv(&memory_layout, &resolved_args)?;
                pool = usize::try_from(
                    memory_layout
                        .devices
                        .first()
                        .context("FITQ 2.0 whole-layer fallback layout missing RTX rank 0")?
                        .kv_tokens,
                )?;
                max_context =
                    crate::shared::context::pool_context(self.cfg.family_id(), context, pool)?;
                fitq2_startup::admit_fitq2_host_memory_with_swap(
                    &resolved_args,
                    &self.cfg,
                    &self.checkpoint,
                    &live_fitq2,
                    pool,
                    max_context,
                    host_draft,
                    startup_push.as_ref(),
                    None,
                    fitq2_spark_kv.map(|(_, units)| units),
                )?
            }
            Err(err) => return Err(err),
        };
        context_args = resolved_args;
        let args = &context_args;
        if let Some(online) = partial_expert_cache.as_ref().and_then(|c| c.online.as_ref()) {
            let reserve_online = usize::try_from(
                online
                    .sizing
                    .spark_export_arena_bytes
                    .checked_add(online.sizing.spark_export_reg_bytes)
                    .context("Qwen4 MoE FITQ 2.0 online Spark export byte overflow")?,
            )
            .context("Qwen4 MoE FITQ 2.0 online Spark export budget overflow")?;
            for (rank, budget) in spark_avail_budgets.iter_mut().enumerate() {
                *budget = budget.checked_sub(reserve_online).with_context(|| {
                    format!(
                        "Qwen4 MoE FITQ 2.0 Spark rank {rank} available budget ({budget} B) \
                         cannot cover online expert export allocation ({reserve_online} B)"
                    )
                })?;
            }
        }

        let spark_admission = if live_fitq2.topology.has_spark_layers() {
            let admission = fitq2_startup::plan_fitq2_spark_admissions(
                &live_fitq2.view,
                &live_fitq2.catalog,
                &live_fitq2.topology,
                &live_fitq2.bank,
                &live_fitq2.staging,
                &args.manifest,
                &spark_avail_budgets,
            )?;
            let sessions = spark_sessions
                .as_deref()
                .context("Qwen4 MoE FITQ 2.0 Spark admission missing probed worker sessions")?;
            Some(admission.with_expected_worker_sessions(sessions)?)
        } else {
            None
        };

        let mut reported_parts = vec![("core", live_fitq2.bank.resolved_prefill.core)];
        if live_fitq2.topology.onboard_layers > 0 {
            reported_parts.push(("rtx", live_fitq2.bank.resolved_prefill.rtx_routed));
        }
        if let Some(spark_pol) = live_fitq2.bank.resolved_prefill.spark_routed {
            reported_parts.push(("sparks", spark_pol));
        }
        let reported_value = reported_parts
            .iter()
            .map(|(role, pol)| format!("{role}={pol}"))
            .collect::<Vec<_>>()
            .join(",");
        cuteafd_bench::context::set_resolved_with_default(
            "exl3-prefill",
            &reported_value,
            &reported_value,
        );
        let decode = live_fitq2.topology.decode.to_string();
        cuteafd_bench::context::set_resolved_with_default("exl3-decode", &decode, &decode);
        cuteafd_bench::context::set_rtx_expert_layers(live_fitq2.topology.onboard_layers);
        let active_spark_world = if live_fitq2.topology.has_spark_layers() {
            live_fitq2.topology.spark_ranks
        } else {
            0
        };
        let onboard_layers = vec![(0..live_fitq2.topology.onboard_layers).collect::<Vec<_>>(); devices.len()];
        let prefill_shape = cuteafd_loader_placement::placement::planner::PrefillShape {
            rows: u64::try_from(live_fitq2.topology.prefill_rows)?,
            waves: u64::try_from(live_fitq2.topology.prefill_waves)?,
        };
        for warning in (cuteafd_loader_qwen4::plan::families::qwen4_moe::measured::ServingCell {
            config: &self.checkpoint.config,
            core: args.core_view,
            rtx: devices.len(),
            sparks: active_spark_world,
            speculator: if external_drafter.is_some() {
                "dflash2"
            } else if draft.is_some() {
                "mtp"
            } else {
                "off"
            },
            kv: args.kv_format,
            fitq_prefill: live_fitq2.bank.resolved_prefill.core,
            fitq_decode: live_fitq2.topology.decode,
            vision: args.serving_encoder.as_ref().is_some_and(|encoder| encoder.vision_on()),
        })
        .unmeasured()
        {
            warning.emit();
        }
        let drafting = external_drafter.is_some() || draft.is_some();
        if let Some(cache) = partial_expert_cache.as_ref() {
            if let Some(warning) =
                expert_swap_unqualified_warning(cache.plan.boundary, active_spark_world, drafting)
            {
                warning.emit();
            }
        }
        if let Some(warning) = cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
            "qwen4_moe",
            live_fitq2.catalog.geometry.moe_intermediate,
            active_spark_world,
        ) {
            warning.emit();
        }
        if let Some(drafter) = draft_admission {
            crate::shared::draft::report::publish(admission::fitq2_drafter_report(
                &device_ids,
                &memory_layout,
                drafter,
                &live_fitq2.bank.core_charges,
            )?);
        }
        admission::publish_allocating_reconciliation_for_family_with_witness(
            self.cfg.family_id(),
            args,
            &inventory.gpus,
            &memory_layout,
            &policy,
            max_context,
            prefill_shape,
            &onboard_layers,
            active_spark_world,
            spark_sessions.as_deref(),
            &spark_witnesses,
            args.serving_encoder.as_ref(),
        )?;
        inventory.record(
            self.cfg.family_id(),
            &inventory.gpus.iter().map(|g| g.free_bytes).collect::<Vec<_>>(),
        );

        // The weights of this start are mounted. Only the tower can bring push records, which land in a group of their own.
        let media_records = media(args)?;
        if !media_records.operands.is_empty() || !media_records.steps.is_empty() {
            crate::shared::experts::rtx::push::load_alone_with_records(&args.snapshot, &devices, media_records, || Ok(()))?;
        }

        // 4. Post-admission allocation: streams, preplanned dense/exact arenas, #1061 core mount,
        //    RTX Exl3Tp2Weights::load_fitq2, SparkAdmission::plan_fitq2, and Qwen4Engine setup.
        let owners = live_fitq2.topology.layer_owners(None)?;
        let hop_rows = live_fitq2.topology.bound_rows() as u64;
        let hop_spec = HopSpec {
            storage: HopStorage::ReceiveSlots,
            row_bytes: self.cfg.hc_width() as u64 * 2,
            rows: hop_rows,
            lanes: 1,
            entry_gpu: 0,
            head_gpu: 0,
            terminal: TerminalHome::AttentionOwner,
        };
        let layer_modes: Vec<LayerMode> = owners
            .iter()
            .map(|&gpu| LayerMode::Whole {
                gpu: gpu as u8,
                ffn: FfnMode::Owner,
            })
            .collect();
        let hops = if devices.len() == 2 {
            plan_hops(&layer_modes, &hop_spec)?
        } else {
            Vec::new()
        };
        let placement = Placement {
            pool_tokens: pool as u64,
            pool_limits: PoolLimits(Vec::new()),
            attention_placement: AttentionPlacement::Layers,
            attention_by_kind: Vec::new(),
            peer_row_bytes: 0,
            onboard_layers: live_fitq2.topology.onboard_layers,
            max_pool_tokens_no_onboard: None,
            layers: (0..self.cfg.layers)
                .map(|layer| LayerAssignment {
                    mode: layer_modes[layer],
                    experts: if layer < live_fitq2.topology.onboard_layers {
                        if devices.len() == 2 {
                            ExecExpertHome::RtxTp2
                        } else {
                            ExecExpertHome::RtxWhole { gpu: 0 }
                        }
                    } else {
                        ExecExpertHome::Spark
                    },
                })
                .collect(),
            movables: draft.iter().map(|_| (cuteafd_loader_placement::placement::MovableId::Drafter, 0)).collect(),
            expert_ranges: Vec::new(),
            residual: Vec::new(),
            hops,
            tp2: None,
            draft_experts,
            items: Vec::new(),
        };
        cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();

        let streams = devices
            .iter()
            .map(|&device| Ok(std::rc::Rc::new(Stream::new(device)?)))
            .collect::<Result<Vec<_>>>()?;
        let started = Instant::now();
        let core_arenas;
        let (mut mounted, source) = if let Some(push) = startup_push {
            let admission = spark_admission.context("FITQ TP2 push requires Spark admission")?;
            let peers = hybrid::parse_peers(args)?;
            let delivered = push.deliver(admission.admission, &peers, &devices, &live_fitq2, &rtx_preflight)?;
            (delivered.core, hybrid::Fitq2Source::Committed(delivered.routed))
        } else {
            core_arenas = fitq2_weights::Qwen4Fitq2CoreArenas::allocate(
                &devices, &live_fitq2.view, &self.cfg, &live_fitq2.staging, &owners, true,
            )?;
            let core = fitq2_weights::mount_fitq2_core_and_exact(
                &self.library, &devices, &core_arenas, &live_fitq2.view,
                &self.cfg, &live_fitq2.staging, &owners, self.embed_source()?,
            )?;
            (core, hybrid::Fitq2Source::Mount(spark_admission))
        };
        tracing::info!(
            layers = self.cfg.layers,
            elapsed_ms = started.elapsed().as_millis() as u64,
            push = QUALIFY_TP2_PUSH,
            admitted_host_staging_bytes = admitted_host.load_staging_peak_bytes,
            dense_peak_bytes = mounted.dense_peak_transient_bytes,
            exact_peak_bytes = mounted.exact_peak_transient_bytes,
            "Qwen4 MoE native FITQ 2.0 dense core and exact weights resident"
        );
        weights::arena::probe(
            &self.library,
            &device_ids,
            &mounted.model_weights,
            &mounted.embedding,
        )?;

        let raw_streams: Vec<_> = streams.iter().map(|s| s.raw).collect();
        let mut hybrid = self.load_fitq2_hybrid(
            args,
            &live_fitq2,
            &devices,
            &raw_streams,
            &rtx_preflight,
            source,
            preloaded_rtx_exl3,
            partial_expert_cache.as_ref(),
        )?;
        if let Some(draft) = draft {
            draft.mount(devices[0], raw_streams[0])?.install_with_modules(
                &mut mounted.model_weights, &mut hybrid, devices[0], draft_rows, preloaded_mtp_exl3,
            )?;
        }
        let ple = match self
            .cfg
            .ple_layers
            .first()
            .copied()
            .filter(|&layer| layer < self.cfg.layers)
        {
            Some(layer) => Some(devices[owners[layer]].run(|| {
                ple::PleTable::load_with_options(
                    &self.library,
                    &self.checkpoint,
                    &self.cfg,
                    layer,
                    live_fitq2.topology.prefill_rows,
                    live_fitq2.topology.prefill_waves,
                    live_fitq2.topology.decode_rows,
                    admitted_host.mapped_placement.as_ref(),
                    None,
                    args.engram_warm,
                )
            })?),
            None => None,
        };

        let graph_key = cuteafd_loader_qwen4::serving_capacity::QwenGraphShapeKey::resolve(
            devices.len(),
            live_fitq2.topology.has_spark_layers(),
        );
        let split_cut = (devices.len() == 2).then_some(self.cfg.layers / 2);
        let graph_reserves = (0..devices.len())
            .map(|rank| {
                if args.decode_graphs {
                    cuteafd_loader_qwen4::serving_capacity::qwen4_moe_resolve_reserve_for_cut(
                        graph_key,
                        rank,
                        split_cut,
                    )
                    .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 graph reserve: {e}"))
                } else {
                    Ok(cuteafd_loader_placement::placement::graph_reserve::disabled(rank))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut engine = {
            let engine_ranks: Vec<_> = devices
                .iter()
                .copied()
                .zip(programs.iter())
                .zip(streams.iter())
                .map(|((device, prog), stream)| (device, prog, std::rc::Rc::clone(stream)))
                .collect();
            let prefill_shape = args.prefill_shape_for(Qwen4Architecture::Moe)?;
            let elastic_setup = args.elastic_vmm_config.enabled.then(|| elastic::Qwen4ElasticSetup {
                library: std::sync::Arc::clone(&self.library),
                config: args.elastic_vmm_config,
                host_cache_placement: args.elastic_host_cache_placement,
            });
            engine::Qwen4Engine::new_placed_with_decode_rows_dmabuf(
                &self.library,
                self.cfg.clone(),
                mounted.model_weights,
                ple,
                &owners,
                &engine_ranks,
                max_context,
                args.prefill_rows,
                prefill_shape,
                pool.div_ceil(engine::PAGE_ROWS),
                sequences,
                live_fitq2.topology.decode_rows,
                args.kv_format,
                mounted.embedding,
                elastic_setup,
                kv_tier_mode.uses_spark(),
            )?
        };
        if let Some((per_rank_arena_bytes, spark_kv_units)) = fitq2_spark_kv {
            let peers = hybrid::parse_peers(args)?;
            engine.set_spark_kv_tier(
                crate::shared::prefix::SparkKvTierSpec {
                    library: std::sync::Arc::clone(&self.library),
                    peers,
                    per_rank_arena_bytes: usize::try_from(per_rank_arena_bytes)?,
                    gpu_ids: device_ids.clone(),
                    shared_ctx: None,
                    timeout: std::time::Duration::from_secs(30),
                },
                format!("{}xRTX+{}xSpark", device_ids.len(), active_spark_world),
                spark_kv_units,
            );
        }
        engine.use_graphs = args.decode_graphs;
        engine.moe_graph_reserves = Some(graph_reserves);
        engine.configure_buckets(args.decode_graph_buckets, false, None)?;
        ensure!(
            !engine.bucketed,
            "Qwen4 MoE native FITQ 2.0 trellis core requires exact-row decode graphs"
        );
        engine.attention_plan = attn_plan;
        engine.spark_bf16 = true;
        engine.w8a8_prefill = false;
        engine.install_hybrid(hybrid, &placement, hop_spec)?;
        if let Some(budget) = args
            .l2
            .budget(&self.library, crate::shared::l2_prefetch::OTHER_DEFAULT)?
        {
            engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(
                &self.library,
                budget,
                &engine.decode_read_order(),
            )?);
        }
        engine.configure_packing(args.prefill_packing)?;
        engine.bind_compact_core(
            Some(live_fitq2.bank.core_charges.clone()),
            &live_fitq2.bank.dense_core_programs,
            &draft_programs,
            CorePrecision {
                fitq: live_fitq2.bank.resolved_prefill.core,
                mul1: Policy::Exact,
                fitq_decode: live_fitq2.topology.decode.core,
            },
        )?;
        engine.log_input_rotations();
        engine.admitted_host = Some(admitted_host.host);
        engine.mark_ring_bytes = usize::try_from(args.mark_ring_bytes)?;
        engine.admit_host_memory(args)?;
        engine.prepare_prefill_units()?;
        if let Some(snapshot) = args.draft.as_ref() {
            let parsed = external_draft_config
                .as_deref()
                .context("missing admitted Qwen4 FITQ 2.0 DFlash2 descriptor")?;
            let dflash = devices[0].run(|| {
                dflash::Qwen4Dflash::load(&engine, snapshot, args.draft_kv_cache, parsed, sequences)
            })?;
            engine.install_dflash(dflash)?;
        }
        crate::shared::memory_report::release_load_staging(&self.library)?;
        let result = body(&engine);
        if devices.len() == 2 {
            engine.drain_state()?;
        }
        drop(engine);
        for stream in streams {
            stream.drain()?;
            std::rc::Rc::into_inner(stream)
                .context("qwen4_moe fitq2 stream still referenced")?
                .destroy()?;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_flash_next_engram_plan(
        &self,
        args: &EngineArgs,
        placement: &cuteafd_loader_placement::placement::Placement,
        layers: usize,
        rtx_gpus: usize,
        decode_rows: usize,
        host: &mut cuteafd_loader_qwen4::placement::families::qwen4::QwenHost,
        host_headroom: u64,
        spark_kv_deduct_bytes: u64,
    ) -> Result<engram::RuntimeEngramPlan> {
        let validated = engram::validate_engram_cli(args)?;
        let requested = args.engram_placement.into_mode();
        let has_ple = self.cfg.ple_layers.first().is_some_and(|&layer| layer < layers);
        if !has_ple
            || requested == cuteafd_core::remote_arena::EngramPlacementMode::Local
            || validated.engram_peers.is_empty()
            || (requested == cuteafd_core::remote_arena::EngramPlacementMode::Auto && args.engram_warm)
        {
            return engram::resolve_runtime_engram_plan(
                args,
                &self.checkpoint,
                &self.cfg,
                rtx_gpus,
                None,
                None,
                None,
            );
        }
        let (mut leftovers, sessions) = match engram::probe_spark_leftovers(
            &validated.engram_peers,
            args.serving_encoder.as_ref(),
        ) {
            Ok(probed) => probed,
            Err(err) => {
                let reason = format!("{err:#}");
                return engram::resolve_runtime_engram_plan(
                    args,
                    &self.checkpoint,
                    &self.cfg,
                    rtx_gpus,
                    None,
                    None,
                    Some(&reason),
                );
            }
        };
        let remote: Vec<usize> = placement
            .layers
            .iter()
            .enumerate()
            .filter_map(|(layer, assignment)| {
                (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark)
                    .then_some(layer)
            })
            .collect();
        if !remote.is_empty() {
            if let Some(catalog) = self.experts.as_ref() {
                let rtx_layers: Vec<usize> = placement
                    .layers
                    .iter()
                    .enumerate()
                    .filter_map(|(layer, assignment)| {
                        (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark)
                            .then_some(layer)
                    })
                    .collect();
                let working = cuteafd_loader_placement::placement::SparkWorkingSet {
                    rtx_layers,
                    spark_layers: remote,
                    spark_ranks: validated.engram_peers.len(),
                    prefill_lanes: 1,
                };
                let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
                let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
                let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                    source,
                    cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
                )?;
                let admission = crate::shared::placement::SparkAdmission::plan_view(
                    &view,
                    cuteafd_core::ExpertGeometry::QWEN4,
                    Some(catalog),
                    &working,
                    validated.engram_peers.len(),
                    admission::spark_model(
                        backend,
                        args.prefill_wave_rows(),
                        args.resolved_prefill()?.waves,
                        decode_rows,
                        self.spark_bf16(),
                    )?,
                )?;
                for (leftover, used) in leftovers.iter_mut().zip(admission.planned_rank_bytes()) {
                    *leftover = leftover.saturating_sub(used);
                }
            }
        }
        for leftover in &mut leftovers {
            *leftover = leftover.saturating_sub(spark_kv_deduct_bytes);
        }
        let mut plan = engram::resolve_runtime_engram_plan(
            args,
            &self.checkpoint,
            &self.cfg,
            rtx_gpus,
            Some(&leftovers),
            Some(sessions),
            None,
        )?;
        let engram_row_bytes = plan.row_bytes as u64;
        engram::upgrade_host_for_spark_engram(
            &mut plan,
            host,
            host_headroom,
            &self.cfg,
            args.prefill_wave_rows() as u64,
            args.resolved_prefill()?.waves,
            engram_row_bytes,
            decode_rows,
        )?;
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_flash_next_spark_kv_tier(
        &self,
        args: &EngineArgs,
        placement: &cuteafd_loader_placement::placement::Placement,
        layers: usize,
        owners: &[usize],
        heads: bool,
        decode_rows: usize,
    ) -> Result<(Option<cuteafd_core::remote_arena::SparkKvTierPlan>, u64)> {
        let mode = args.kv_tier_mode();
        if !mode.uses_spark() {
            return Ok((None, 0));
        }
        let peers = hybrid::parse_peers(args)?;
        ensure!(
            !peers.is_empty(),
            "Qwen4 KV_TIER={} requires at least one Spark peer (--peers; #1521)",
            mode.label()
        );
        let (mut leftovers, _sessions) = engram::probe_spark_leftovers(&peers, args.serving_encoder.as_ref())?;
        let remote: Vec<usize> = placement
            .layers
            .iter()
            .enumerate()
            .filter_map(|(layer, assignment)| {
                (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark)
                    .then_some(layer)
            })
            .collect();
        if !remote.is_empty() {
            if let Some(catalog) = self.experts.as_ref() {
                let rtx_layers: Vec<usize> = placement
                    .layers
                    .iter()
                    .enumerate()
                    .filter_map(|(layer, assignment)| {
                        (assignment.experts != cuteafd_loader_placement::placement::ExpertHome::Spark)
                            .then_some(layer)
                    })
                    .collect();
                let working = cuteafd_loader_placement::placement::SparkWorkingSet {
                    rtx_layers,
                    spark_layers: remote,
                    spark_ranks: peers.len(),
                    prefill_lanes: 1,
                };
                let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
                let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
                let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                    source,
                    cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
                )?;
                let admission = crate::shared::placement::SparkAdmission::plan_view(
                    &view,
                    cuteafd_core::ExpertGeometry::QWEN4,
                    Some(catalog),
                    &working,
                    peers.len(),
                    admission::spark_model(
                        backend,
                        args.prefill_wave_rows(),
                        args.resolved_prefill()?.waves,
                        decode_rows,
                        self.spark_bf16(),
                    )?,
                )?;
                for (leftover, used) in leftovers.iter_mut().zip(admission.planned_rank_bytes()) {
                    *leftover = leftover.saturating_sub(used);
                }
            }
        }
        for leftover in &mut leftovers {
            *leftover = leftover
                .saturating_sub(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
        }
        let comps = cuteafd_loader_qwen4::placement::families::qwen4::qwen4_spark_kv_components(
            &self.cfg,
            &owners[..layers.min(owners.len())],
            heads,
            args.kv_format,
        )?;
        let target_units = cuteafd_core::memory_policy::MemoryPolicy::current()
            .kv_target
            .filter(|&t| t > 0)
            .map(|t| t.div_ceil(engine::UNIT_ROWS as u64));
        let kv_plan = cuteafd_core::remote_arena::plan_spark_kv_tier_vaults(
            &leftovers,
            target_units,
            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
            engine::UNIT_ROWS as u16,
            &comps,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 Spark KV-tier vault admission declined fail-closed: {e}"))?;
        let deduct = kv_plan
            .per_rank_arena_bytes
            .saturating_add(kv_plan.per_rank_registration_bytes)
            .saturating_add(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
        Ok((Some(kv_plan), deduct))
    }

    fn local_mtp_experts<'s>(&'s self, args: &EngineArgs, layer: usize,
        stream: *mut std::ffi::c_void, budget: usize) -> Result<engine::MtpExperts<'s>> {
        let catalog = self.experts.as_ref().context("--mtp needs the local draft expert catalog")?;
        let started = Instant::now();
        let mtp = if catalog.exl3().is_some() {
            let experts = crate::shared::experts::exl3::local::LocalExperts::load(&self.library,
                &args.native_lib, catalog, 1, &[], args.prefill_wave_rows(), budget, stream,
                crate::shared::experts::exl3::execution::Exl3Prefill::A16)?
                .context("coordinator-local MTP needs exl3-qwen4-k45/rtx-tp1/m* packages")?;
            ensure!(experts.layers().is_empty() && experts.stages() == 1,
                "local draft executor must keep exactly the MTP expert layer, no backbone layers");
            engine::MtpExperts::Exl3(std::cell::RefCell::new(experts))
        } else {
            let tensors = catalog.fp8().context("coordinator-local MTP needs FP8, NVFP4 or EXL3 experts")?;
            let draft = tensors.for_layer(layer)?;
            let directory = crate::shared::experts::fp8::package_directory(&args.native_lib, 1, draft.format());
            let experts = crate::shared::experts::fp8::Fp8Experts::load(&self.library, &draft, &directory,
                &[layer], 1, 0, args.prefill_wave_rows(), budget)?;
            ensure!(!experts.wire_input(), "coordinator-local MTP FP8 package must take BF16 rows");
            engine::MtpExperts::Fp8(experts)
        };
        tracing::info!(layer, elapsed_ms = started.elapsed().as_millis() as u64,
            "Qwen full-width MTP experts resident on head owner");
        Ok(mtp)
    }
}

impl Opened {
    /// The checkpoint's `embed_tokens` (BF16 [vocab, hidden]).
    fn embed_source(&self) -> Result<crate::shared::token_io::EmbedSource> {
        let name = format!("{}embed_tokens.weight", weights::PREFIX);
        let at = self.checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(&name))
            .map_err(|_| anyhow::anyhow!("checkpoint has no {name}"))?;
        let tensor = &self.checkpoint.tensors[at];
        crate::shared::token_io::EmbedSource::new(&self.checkpoint.snapshot, &tensor.shard, &tensor.meta, self.cfg.hidden)
    }
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}

fn similarity(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE), diff.sqrt() / nb.sqrt().max(f64::MIN_POSITIVE))
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || golden(args)).await?
}

fn golden(mut args: GoldenArgs) -> Result<()> {
    if args.graph_census_trial_cap.is_some() {
        use sha2::{Digest, Sha256};
        let cfg = Qwen4Config::read(&args.engine.snapshot)?;
        let req = graph_census::validate_moe_graph_census_args(&args, &cfg)?;
        let token_path = args.golden.join("tokens.bin");
        let bytes = std::fs::read(&token_path)
            .with_context(|| format!("read Qwen4 MoE graph census fixture {}", token_path.display()))?;
        ensure!(
            !bytes.is_empty() && bytes.len().is_multiple_of(4),
            "invalid graph-census token payload in {}",
            token_path.display()
        );
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(
            tokens.len() >= graph_census::MIN_CENSUS_TOKENS,
            "Qwen4 MoE graph census fixture {} has {} tokens, need at least {}",
            token_path.display(),
            tokens.len(),
            graph_census::MIN_CENSUS_TOKENS
        );
        let fixture_sha256 = format!("{:x}", Sha256::digest(&bytes));
        let opened = open(&args.engine)?;
        return opened.with_golden_graph_census_engine(&args.engine, req.trial_cap_bytes, |engine| {
            crate::shared::golden_kv::emit(&engine.golden_kv_records(), opened.cfg.vocab_size)?;
            graph_census::run(engine, &tokens, &fixture_sha256, &req).map(|_| ())
        });
    }
    if let Some(members) = args.packed_check {
        ensure!((2..=8).contains(&members), "--packed-check needs 2..=8 members");
        args.engine.slots = args.engine.slots.max(2 * members);
    }
    ensure!(args.step_rows > 0, "Qwen golden --step-rows must be nonzero");
    let architecture = Qwen4Config::read(&args.engine.snapshot)?.architecture;
    let published = args.golden.join("manifest.json").try_exists()?;
    ensure!(!published || architecture == Qwen4Architecture::FlashNext,
        "published Flash Next fidelity cannot score Qwen4 MoE; use its sealed generated-target pilot");
    let moe_pilot = architecture == Qwen4Architecture::Moe && args.golden.join("reference.json").try_exists()?;
    ensure!(args.mtp_oracle.is_none() || architecture == Qwen4Architecture::FlashNext,
        "independent Qwen4 MoE draft oracle unavailable; use the target reference and native MTP LosslessSet");
    ensure!(architecture != Qwen4Architecture::Moe || args.spec_decode.is_none() || moe_pilot,
        "Qwen4 MoE spec-decode requires the sealed official target reference.json");
    if moe_pilot {
        ensure!(args.packed_check.is_none() && !args.wide_batch && !args.replay_check && !args.spec_check
            && args.prefill.is_none() && !args.teacher_force && args.spec_keep.is_none() && args.token_check.is_none()
            && args.resume_at.is_empty() && args.bench_prefill == 0 && args.bench_decode == 0,
            "the Qwen4 MoE pilot supports generated target scoring or spec-decode");
        ensure!(args.spec_decode.is_none() || (!args.nll && args.save_logits.is_none() && args.window.is_none()),
            "spec-decode and generated target scoring are separate diagnostic runs");
    }
    let moe_reference = if moe_pilot { Some(mtp_golden::moe_target(&args.golden, &args.engine.snapshot)?) } else { None };
    let windows = if published && args.packed_check.is_some() {
        Some(fidelity_windows(&args.golden, None,
            args.engine.prefill_packing == crate::shared::prefill_packing::PackingMode::Unrestricted)?)
    } else if let Some(reference) = moe_reference.as_ref().filter(|_| args.spec_decode.is_none()) {
        ensure!(args.nll && args.save_logits.is_some(), "Qwen4 MoE target scoring needs --nll --save-logits DIR");
        let window = reference.windows.first().context("missing official Qwen4 MoE pilot window")?;
        ensure!(args.window.as_ref().is_none_or(|id| id == &window.id), "unknown Qwen4 MoE pilot window");
        Some(vec![window.clone()])
    } else if published {
        ensure!(args.nll && args.save_logits.is_some(), "shared Qwen fidelity needs --nll --save-logits DIR");
        ensure!(args.prefill.is_none() && !args.teacher_force && args.spec_keep.is_none()
            && args.mtp_oracle.is_none() && args.token_check.is_none() && args.spec_decode.is_none()
            && args.resume_at.is_empty() && args.bench_prefill == 0 && args.bench_decode == 0,
            "shared Qwen fidelity cannot be combined with legacy golden diagnostics");
        let output = args.save_logits.as_deref().unwrap();
        ensure!(!output.try_exists()? && output.parent().is_some_and(std::path::Path::is_dir),
            "Qwen fidelity output needs an existing parent and a new directory");
        Some(fidelity_windows(&args.golden, args.window.as_deref(), false)?)
    } else {
        ensure!(args.window.is_none(), "--window needs a published shared fidelity set");
        None
    };
    let mut args = args;
    if args.wide_batch {
        args.engine.slots = args.engine.slots.max(32);
    }
    // The resume check compares the drafter's rings too.
    if !args.resume_at.is_empty() { args.engine.keep_rings()?; }
    let opened = open(&args.engine)?;
    opened.with_engine(&args.engine, |engine| {
        crate::shared::golden_kv::emit(&engine.golden_kv_records(), opened.cfg.vocab_size)?;
        if args.replay_check || args.spec_check {
            let bytes = std::fs::read(args.golden.join("tokens.bin"))?;
            ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "invalid token payload");
            let tokens: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            engine.prepare_serving_workspaces()?;
            let reserves = engine.configure_graph_cache()?;
            ensure!(args.spec_check || reserves.iter().any(|&bytes| bytes > 0), "replay-check needs a nonzero graph reserve");
            engine.warm_decode_graphs(args.engine.slots, args.engine.mtp > 0)?;
            if args.spec_check { engine.check_speculation(&tokens, true)?; } else { engine.check_decode_graphs(&tokens)?; }
            return Ok(());
        }
        if let Some(members) = args.packed_check {
            let tokens = if let Some(windows) = &windows {
                windows.first().context("packed check needs a fidelity window")?.tokens.clone()
            } else {
                let bytes = std::fs::read(args.golden.join("tokens.bin"))?;
                ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "invalid packed-check token payload");
                bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>()
            };
            packed_check(engine, &tokens, members, args.engine.prefill_packing)?;
            if args.engine.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact {
                engine.configure_packing(crate::shared::prefill_packing::PackingMode::Unrestricted)?;
                packed_decode_interleave(engine, &tokens)?;
            }
            if args.engine.prefill_packing == crate::shared::prefill_packing::PackingMode::Unrestricted {
                let windows = windows.as_ref().context("unrestricted packed check needs the sealed official reference")?;
                let first = args.window.as_deref().unwrap_or(&windows.first().context("empty packed reference")?.id);
                let selected = crate::shared::qwen::packed_check::reference_windows(windows, first, members, true)?;
                let precision = cuteafd_bench::fidelity_precision::resolve("qwen-packed-check", Some(&args.engine.snapshot),
                    &serde_json::json!([]), "Qwen/Qwen3.8-Flash-Next", None)?;
                let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &engine.cfg);
                let placements = selected.iter().map(|w| allocator.admit(w.tokens.len())).collect::<Result<Vec<_>>>()?;
                let controls = selected.iter().map(|w| allocator.admit(w.tokens.len())).collect::<Result<Vec<_>>>()?;
                crate::shared::qwen::packed_check::reference::<_, speculate::MtpSeq>(engine.library, &selected, placements, controls,
                    engine.packed_limits().context("packed Qwen requires an admitted packing topology")?, engine.weights.mtp.is_some(), &precision,
                    |s| {
                        let head = engine.prefill_device(s.placement, s.tokens, None, None, 1)?.context("reference check needs head")?;
                        let logits = head.row_host(engine.library, 0)?;
                        if s.neural { speculate::prefill_chunk(engine, s.placement, s.start, s.tokens, s.next, s.draft)?; }
                        Ok(logits)
                    }, |s, callback| engine.prefill_packed(s, callback))?;
            }
            return Ok(());
        }
        if let Some(windows) = &windows {
            if args.wide_batch { return score_wide_batch(&args, &opened, engine, windows); }
            return score_fidelity(&args, &opened, engine, windows, moe_reference.as_ref());
        }
        if let Some(dir) = &args.mtp_oracle {
            return mtp_golden::mtp_oracle(&args, &opened, engine, dir);
        }
        if let Some(count) = args.spec_decode {
            return mtp_golden::spec_decode(&args, &opened, engine, count, args.engine.mtp, moe_reference.as_ref());
        }
        if let Some(steps) = args.token_check {
            return token_check(&args, &opened, engine, steps);
        }
        if !args.resume_at.is_empty() {
            return resume(&args, engine);
        }
        golden_run(&args, &opened, engine)
    })
}

fn packed_check(engine: &engine::Qwen4Engine<'_>, tokens: &[u32], members: usize,
    mode: crate::shared::prefill_packing::PackingMode) -> Result<()> {
    let prompts = crate::shared::qwen::packed_check::prompts(tokens, members)?;
    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &engine.cfg);
    let mut admit = || prompts.iter().map(|p| allocator.admit(p.len() + 1)).collect::<Result<Vec<_>>>();
    let packed = admit()?;
    let alone = admit()?;
    let limits = engine.packed_limits().context("packed Qwen requires an admitted packing topology")?;
    crate::shared::qwen::packed_check::check::<_, speculate::MtpSeq>(engine.library, &prompts, packed, alone,
        limits, engine.weights.mtp.is_some(), mode == crate::shared::prefill_packing::PackingMode::Exact, |s| {
            let head = engine.prefill_device(s.placement, s.tokens, None, None, 1)?.context("packed check needs full model head")?;
            let logits = head.row_host(engine.library, 0)?;
            if s.neural { speculate::prefill_chunk(engine, s.placement, s.start, s.tokens, s.next, s.draft)?; }
            Ok(logits)
        }, |sequences, callback| engine.prefill_packed(sequences, callback),
        |p| prefix::packed_state(engine, p))
}

/// Overwrite the captured decode tables with packed metadata twice, compare
/// logits and durable state against the same decode steps between singleton prefills.
fn packed_decode_interleave(engine: &engine::Qwen4Engine<'_>, tokens: &[u32]) -> Result<()> {
    use crate::shared::qwen::scheduler::PrefillSeq;
    use crate::shared::decode_graph::device::{snapshots, Cycle};
    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &engine.cfg);
    // Match the singleton arithmetic routes in this diagnostic separately from
    // Exact serving's fail-closed singleton fallback. Both arms are above the
    // 24-row PLE threshold and below the 80-row EXL3 threshold (#890).
    const ROWS: usize = 29;
    const TOKENS: usize = 2 * (ROWS + 1) + 1;
    let mut admit = || Ok::<_, anyhow::Error>([allocator.admit(TOKENS)?, allocator.admit(TOKENS)?]);
    let (mut packed, mut single) = (admit()?, admit()?);
    let mut packed_draft = [speculate::MtpSeq::default(), speculate::MtpSeq::default()];
    let mut single_draft = packed_draft.clone();
    let neural = engine.weights.mtp.is_some();
    let input: [[u32; TOKENS]; 2] = std::array::from_fn(|i| std::array::from_fn(|j| tokens[(i * 97 + j) % tokens.len()]));
    let equal = |a: &[f32], b: &[f32]| a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits()));
    engine.prepare_serving_workspaces()?;
    let reserve = engine.configure_graph_cache()?;
    ensure!(reserve.iter().any(|&bytes| bytes > 0), "packed/decode golden needs a nonzero graph reserve");
    engine.warm_decode_graphs(2, false)?;
    let graph_hits = || snapshots().iter().filter_map(|s| s.cycles.get(&Cycle::Decode)).map(|c| c.hits).sum::<u64>();
    for start in [0, ROWS + 1] {
        let end = start + ROWS;
        let mut logits = [Vec::new(), Vec::new()];
        let mut batch = packed.iter_mut().zip(&mut packed_draft).zip(&input).map(|((placement, draft), ids)|
            PrefillSeq { placement, tokens: &ids[start..end], start, next: Some(ids[end]), draft, neural }).collect::<Vec<_>>();
        for outcome in engine.prefill_packed(&mut batch, &mut |i, head| {
            logits[i] = head.row_host(engine.library, 0)?;
            Ok(Ok(()))
        })? { outcome?; }
        drop(batch);
        // First decode the packed arm, without another prefill in between.
        let decode = |placement: &mut engine::Qwen4Placement, draft: &mut speculate::MtpSeq, ids: &[u32]| -> Result<_> {
            let head = engine.verify_device(&mut [(placement, &ids[end..end + 1])], false)?
                .context("packed/decode golden head")?;
            let logits = head.row_host(engine.library, 0)?;
            if neural { speculate::prefill_chunk(engine, placement, end, &ids[end..end + 1], Some(ids[end + 1]), draft)?; }
            Ok(logits)
        };
        let before = graph_hits();
        // Table row zero still names member 0. Decode member 1 first so a
        // missing rewrite cannot accidentally read the right table on replay.
        // With lazy exact-row capture, member 1 captures on iteration 0 and
        // member 0 replays it; on iteration 1 both replay cached graphs.
        let second = decode(&mut packed[1], &mut packed_draft[1], &input[1])?;
        let first_decoded = decode(&mut packed[0], &mut packed_draft[0], &input[0])?;
        ensure!(graph_hits() > before, "packed/decode golden did not replay decode graph at row {end}");
        let decoded = [first_decoded, second];
        for i in [1, 0] {
            let ids = &input[i];
            let head = engine.prefill_device(&mut single[i], &ids[start..end], None, None, 1)?
                .context("packed/decode singleton head")?.row_host(engine.library, 0)?;
            ensure!(equal(&logits[i], &head), "packed/decode prefill logits differ at {start}, member {i}");
            if neural { speculate::prefill_chunk(engine, &single[i], start, &ids[start..end], Some(ids[end]), &mut single_draft[i])?; }
            let control = decode(&mut single[i], &mut single_draft[i], ids)?;
            ensure!(equal(&decoded[i], &control) && prefix::packed_state(engine, &packed[i])? == prefix::packed_state(engine, &single[i])?,
                "packed/decode logits or state differ at {end}, member {i}");
        }
    }
    println!("packed/decode/packed: target and MTP state and logits byte-identical, decode graph hits {}", graph_hits());
    Ok(())
}

/// `--resume-at P,..`: [`prefix::resume_check`] for every P and every --prefill-chunk.
fn resume(args: &GoldenArgs, engine: &engine::Qwen4Engine<'_>) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let chunks = if args.prefill_chunk.is_empty() { vec![engine.prefill_rows] } else { args.prefill_chunk.clone() };
    let cases: Vec<prefix::ResumeCase> = chunks.iter().flat_map(|&chunk| args.resume_at.iter().map(move |&at| (at, chunk)))
        .map(|(at, chunk)| prefix::ResumeCase { at, n: args.prefill.unwrap_or(at + args.resume_span).min(tokens.len()),
            chunk })
        .collect();
    let passed = prefix::resume_check(engine, &tokens, &cases, args.resume_decode, args.resume_cold, args.resume_repeat)?;
    ensure!(passed, "a restored sequence differs from the straight one (see above)");
    println!("resume check: all {} cases byte-identical", cases.len());
    Ok(())
}

/// Mean NLL of `logits` rows against the next tokens, and top-1 agreements.
fn score(logits: &[f32], golden: &[f32], tokens: &[u32], first: usize, vocab: usize) -> (usize, usize, usize, f64, usize) {
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    let (mut agree, mut next_ok, mut golden_next, mut nll, mut scored) = (0, 0, 0, 0f64, 0);
    for (r, ours) in logits.chunks_exact(vocab).enumerate() {
        let theirs = &golden[(first + r) * vocab..][..vocab];
        agree += usize::from(argmax(ours) == argmax(theirs));
        if let Some(&next) = tokens.get(first + r + 1) {
            next_ok += usize::from(argmax(ours) == next as usize);
            golden_next += usize::from(argmax(theirs) == next as usize);
            let top = ours.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = ours.iter().map(|&l| (l as f64 - top).exp()).sum();
            nll += top + sum.ln() - ours[next as usize] as f64;
            scored += 1;
        }
    }
    (agree, next_ok, golden_next, nll, scored)
}

fn fidelity_windows(root: &std::path::Path, selected: Option<&str>, packed: bool) -> Result<Vec<cuteafd_bench::reference::Window>> {
    use cuteafd_bench::fidelity_dataset;
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(root.join("manifest.json"))?;
    ensure!(format!("{:x}", Sha256::digest(&bytes)) == fidelity_dataset::QWEN_MANIFEST_SHA256,
        "Qwen fidelity manifest differs from immutable publication");
    let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(manifest["config"] == fidelity_dataset::QWEN_CONFIG && manifest["vocab"] == 248320,
        "Qwen fidelity config/vocabulary differs");
    let reference = fidelity_dataset::load(root, &manifest)?;
    // Packed qualification needs long genuine generations from the full panel;
    // ordinary fidelity cards retain their immutable quick subset.
    let mut windows = if packed { reference.windows.clone() } else { fidelity_dataset::quick_windows(&reference)? };
    if let Some(id) = selected {
        windows.retain(|window| window.id == id);
        ensure!(windows.len() == 1, "Qwen fidelity window must belong to the sealed quick subset");
    }
    ensure!(windows.iter().all(|window| window.media.is_empty() && window.tokens.len() <= 16384
        && window.score_from > 0 && window.score_from < window.tokens.len()),
        "Qwen fidelity requires text-only bounded causal windows");
    Ok(windows)
}

fn fidelity_chunks(tokens: usize, capacity: usize) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!((2..=16384).contains(&tokens) && capacity > 0, "Qwen fidelity causal window/chunk extent differs");
    let count = tokens - 1;
    Ok((0..count).step_by(capacity).map(|first| first..(first + capacity).min(count)).collect())
}

fn score_fidelity(args: &GoldenArgs, opened: &Opened, engine: &engine::Qwen4Engine<'_>,
    windows: &[cuteafd_bench::reference::Window], moe_reference: Option<&cuteafd_bench::reference::Reference>) -> Result<()> {
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_bench::{fidelity_dataset, fidelity_rows, reference::Fidelity};
    ensure!(engine.weights.layers.len() == opened.cfg.layers && opened.cfg.vocab_size == 248320,
        "Qwen fidelity needs every target layer and the published vocabulary");
    let started = Instant::now();
    let moe = moe_reference.is_some();
    let rows = if moe { Some(mtp_golden::moe_rows(&args.golden, windows)?) } else { None };
    let (label, revision, digest, kind) = if moe {
        ("private-qwen4-moe-generated-pilot", mtp_golden::MOE_SNAPSHOT, mtp_golden::MOE_REFERENCE_SHA256, "full-vocabulary")
    } else {
        (fidelity_dataset::QWEN_CONFIG, fidelity_dataset::QWEN_REVISION, fidelity_dataset::QWEN_MANIFEST_SHA256, "top1024+tail")
    };
    let root = args.save_logits.as_deref().context("shared Qwen fidelity requires --save-logits")?;
    std::fs::create_dir(root).context("Qwen fidelity output must be a new directory with an existing parent")?;
    let provenance = serde_json::json!({"prefill_rows":engine.prefill_rows,
        "prefill_shape":engine.prefill_shape.map(|shape| serde_json::json!({"unit_rows":shape.unit_rows,"waves":shape.waves})),
        "kv_cache":args.engine.kv_format.to_string(), "kv_records":engine.golden_kv_records(), "fp8_decode":args.engine.fp8_decode,
        "fp8_prefill_w8a8":args.engine.fp8_prefill_w8a8});
    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &opened.cfg);
    let mut records = Vec::new();
    let vocab = opened.cfg.vocab_size;
    for window in windows {
        let mut placement = allocator.admit(window.tokens.len() - 1)?;
        let dump = root.join(&window.id);
        let probe = Probe::new(ProbeSpec { cold: true, no_speculation: true,
            prompt_ids: Some(window.tokens.clone()), score_from: Some(window.score_from),
            score_positions: Some(window.positions.iter().map(|p| p.pos).collect()), top_k: 32,
            want: window.want(), dump_rows: Some(dump.clone()), ..Default::default() });
        probe.admitted(if moe { "qwen4_moe" } else { "qwen4" }, &window.tokens, 0);
        probe.selected_score_path("prefill");
        probe.provenance(provenance.clone());
        let consumer = Some(probe.clone());
        for chunk in fidelity_chunks(window.tokens.len(), engine.prefill_rows)? {
            engine.prefill_consumer(&mut placement, &window.tokens[chunk.clone()], None, None, chunk.len(),
                crate::shared::probe::ScoringRows { consumer: &consumer, position: chunk.start + 1 })?
                .context("Qwen fidelity needs all target logits")?;
            probe.scored_prefill_chunk(chunk.start + 1, chunk.len());
        }
        let record = probe.record();
        ensure!(record.error.is_none(), "Qwen fidelity row dump failed: {:?}", record.error);
        let mut score = window.score(&record.rows);
        ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(),
            "Qwen fidelity did not cover every finite scored row");
        if let Some(rows) = &rows {
            fidelity_rows::score(&args.golden.join("rows"), rows, window, &dump, &mut score)?;
        } else {
            fidelity_rows::score_compact(vocab, window, &dump, &mut score)?;
        }
        println!("Qwen window {}: rows={} top-1={:.4}% mean NLL={:.8} mean KL({kind})={:.8}",
            window.id, score.positions, score.top1 * 100.0, score.nll, score.kl);
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(format!("{}.json", window.id)))?;
        serde_json::to_writer(file, &serde_json::json!({"probe":record,"score":score}))?;
        records.extend(score.records);
        engine.drain_state()?;
        allocator.release(placement);
    }
    let score = Fidelity::from_records(records);
    println!("Qwen prefill logits: rows={} top-1 agreement {:.4}% | mean NLL engine {:.8} | mean KL({kind}) {:.8}",
        score.positions, score.top1 * 100.0, score.nll, score.kl);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("fidelity.json"))?;
    if let Some(reference) = moe_reference {
        use cuteafd_bench::fidelity::{Run, verdict};
        let precision = cuteafd_bench::fidelity_precision::resolve(&reference.checkpoint,
            Some(&args.engine.snapshot), &provenance, &reference.checkpoint, None)?;
        let run = Run {
            schema: "cuteafd.fidelity.run/2".into(), arm: "qwen4-golden".into(), family: Some("qwen4_moe".into()),
            checkpoint: reference.checkpoint.clone(), set_sha256: reference.set_sha256.clone(), reference_sha256: digest.into(),
            tier: "private-pilot".into(), path_shape: "prefill-shaped".into(), kl_kind: kind.into(), verify_rows: None,
            dataset: Some(serde_json::json!({"config": label, "snapshot_revision": revision, "qualification": "private-pilot"})),
            reference_selection: None, standard_balance: None, engine: "qwen4_moe".into(), settings: provenance,
            seconds: started.elapsed().as_secs_f64(), score, floor_top1: reference.expect.top1_min,
            floor_kl: reference.expect.kl_max, precision: Some(precision), tripwire_expect: reference.expect.tripwires.clone(),
        };
        let decision = verdict(&run);
        serde_json::to_writer(file, &serde_json::json!({"run":run,"verdict":decision}))?;
        ensure!(decision.pass, "Qwen4 MoE generated-target pilot failed: {:?}", decision.reasons);
        return Ok(());
    }
    serde_json::to_writer(file, &serde_json::json!({"schema":"cuteafd.qwen4.golden/1",
        "reference_config":label,"reference_revision":revision,"reference_manifest_sha256":digest,
        "path_shape":"prefill-shaped","kl_kind":kind,"provenance":provenance,"score":score}))?;
    Ok(())
}

/// Whether a step's second graphed run replayed each of the `captured` graphs of its first
/// run once and captured none itself.
fn replayed_every_capture(captured: u64, second_captures: u64, second_replays: u64) -> bool {
    captured > 0 && second_captures == 0 && second_replays == captured
}

/// Multi-sequence 128-row verify + GDN/PLE commit + graphed replay oracle.
/// Runs 32 independent sequences (4 verify tokens each = 128 rows) solo (1x4),
/// batched 32x4 eager, and batched 32x4 graphed (capture + replay), committing
/// varied kept counts (1..=4) via `qwen4_gdn_commit_m128` + `qwen4_ple_commit_m128`
/// and verifying post-commit follow-up decode parity against solo.
fn score_wide_batch(args: &GoldenArgs, opened: &Opened, engine: &engine::Qwen4Engine<'_>,
    windows: &[cuteafd_bench::reference::Window]) -> Result<()> {
    use crate::shared::decode_graph::device::{snapshots, Cycle};
    ensure!(engine.decode_rows == 128, "Qwen4 --wide-batch requires --decode-rows 128 (got {})", engine.decode_rows);
    ensure!(engine.slots >= 32, "Qwen4 --wide-batch requires at least 32 slots (got {})", engine.slots);
    ensure!(!windows.is_empty(), "Qwen4 --wide-batch needs at least one fidelity window");
    let root = args.save_logits.as_deref().context("--wide-batch requires --save-logits")?;
    std::fs::create_dir(root).context("Qwen4 wide-batch output must be a new directory")?;
    let vocab = opened.cfg.vocab_size;

    const SEQS: usize = 32;
    const VERIFY: usize = 4;
    const TOTAL_ROWS: usize = SEQS * VERIFY;
    struct Sample { prefix: Vec<u32>, verify: Vec<u32>, kept: usize, followup: u32 }
    let mut samples = Vec::with_capacity(SEQS);
    for idx in 0..SEQS {
        let win = &windows[idx % windows.len()];
        let prefix_len = 24 + (idx * 5) % 40;
        let offset = (idx / windows.len()) * 80;
        ensure!(offset + prefix_len + VERIFY + 1 <= win.tokens.len(), "Qwen4 --wide-batch window too short");
        let prefix = win.tokens[offset..offset + prefix_len].to_vec();
        let verify = win.tokens[offset + prefix_len..offset + prefix_len + VERIFY].to_vec();
        let kept = (idx % VERIFY) + 1;
        let followup = win.tokens[offset + prefix_len + kept];
        samples.push(Sample { prefix, verify, kept, followup });
    }

    let argmax = |row: &[f32]| -> usize {
        row.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i).unwrap_or(0)
    };
    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (x as f64, y as f64);
            dot += xd * yd; na += xd * xd; nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };
    let compare_rows = |a: &[Vec<f32>], b: &[Vec<f32>]| -> (usize, usize, f32, f64) {
        let (mut bit_eq, mut top1_eq, mut max_abs, mut min_cos) = (0usize, 0usize, 0.0f32, 1.0f64);
        for (ra, rb) in a.iter().zip(b.iter()) {
            let mut exact = true;
            for (&x, &y) in ra.iter().zip(rb.iter()) {
                if x.to_bits() != y.to_bits() { exact = false; }
                let diff = (x - y).abs();
                if diff > max_abs { max_abs = diff; }
            }
            if exact { bit_eq += 1; }
            if argmax(ra) == argmax(rb) { top1_eq += 1; }
            let c = cosine(ra, rb);
            if c < min_cos { min_cos = c; }
        }
        (bit_eq, top1_eq, max_abs, min_cos)
    };

    engine.prepare_serving_workspaces()?;
    let reserve = engine.configure_graph_cache()?;
    ensure!(reserve.iter().any(|&bytes| bytes > 0), "Qwen4 --wide-batch needs a nonzero graph reserve");
    engine.enable_lazy_graphs_for_golden()?;
    // A capture is counted once its step has completed and a poll has seen that, so settle
    // the submitted step first: the difference is then that step's alone.
    let graph_counters = || -> Result<(u64, u64)> {
        engine.drain_state()?;
        engine.poll_graph_cycles()?;
        let snaps = snapshots();
        ensure!(snaps.iter().all(|s| s.pending_capture == 0), "Qwen4 --wide-batch graph captures not settled");
        let sum = |f: fn(&crate::shared::decode_graph::device::Counters) -> u64| -> u64 {
            snaps.iter().flat_map(|s| [Cycle::Verify, Cycle::Decode].into_iter().filter_map(|c| s.cycles.get(&c))).map(f).sum()
        };
        Ok((sum(|c| c.captures), sum(|c| c.hits)))
    };

    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &opened.cfg);

    // 1. Solo reference: each sequence individually (4-row verify + partial commit + 1-row follow-up).
    let mut solo_verify: Vec<Vec<f32>> = Vec::with_capacity(TOTAL_ROWS);
    let mut solo_followup: Vec<Vec<f32>> = Vec::with_capacity(SEQS);
    for sample in &samples {
        let mut p = allocator.admit(sample.prefix.len() + VERIFY + 1)?;
        engine.prefill_device(&mut p, &sample.prefix, None, None, 1)?;
        let start = p.len;
        let history = p.history.clone();
        let logits = engine.verify_device_ungraphed(&mut [(&mut p, &sample.verify)], true)?
            .context("Qwen4 solo verify logits")?;
        let values = logits.to_host(engine.library)?;
        ensure!(values.len() == VERIFY * vocab, "Qwen4 solo verify logits shape");
        for row in values.chunks_exact(vocab) { solo_verify.push(row.to_vec()); }
        engine.commit(&[(p.slot, 0, sample.kept)])?;
        engine.rewind(&mut p, start, history, &sample.verify[..sample.kept]);
        let follow = engine.verify_device_ungraphed(&mut [(&mut p, &[sample.followup])], false)?
            .context("Qwen4 solo follow-up logits")?;
        let follow_vals = follow.to_host(engine.library)?;
        ensure!(follow_vals.len() == vocab, "Qwen4 solo follow-up logits shape");
        solo_followup.push(follow_vals);
        engine.drain_state()?;
        allocator.release(p);
    }

    // Helper: run all 32 sequences together as one 128-row verify + 32-slot commit + per-slot 1-row follow-up.
    let mut run_batched = |graphed: bool| -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, u64, u64)> {
        let mut placements = Vec::with_capacity(SEQS);
        for sample in &samples {
            let mut p = allocator.admit(sample.prefix.len() + VERIFY + 1)?;
            engine.prefill_device(&mut p, &sample.prefix, None, None, 1)?;
            placements.push(p);
        }
        let starts: Vec<usize> = placements.iter().map(|p| p.len).collect();
        let histories: Vec<_> = placements.iter().map(|p| p.history.clone()).collect();
        let (caps_before, hits_before) = graph_counters()?;
        let logits = {
            let mut batch: Vec<(&mut engine::Qwen4Placement, &[u32])> = placements.iter_mut()
                .zip(&samples).map(|(p, s)| (p, s.verify.as_slice())).collect();
            if graphed {
                engine.verify_device(&mut batch, true)?.context("Qwen4 wide-batch graphed verify logits")?
            } else {
                engine.verify_device_ungraphed(&mut batch, true)?.context("Qwen4 wide-batch eager verify logits")?
            }
        };
        let values = logits.to_host(engine.library)?;
        let (caps_after, hits_after) = graph_counters()?;
        ensure!(values.len() == TOTAL_ROWS * vocab, "Qwen4 wide-batch verify logits shape");
        let verify_rows: Vec<Vec<f32>> = values.chunks_exact(vocab).map(|r| r.to_vec()).collect();
        let accepted: Vec<(i32, usize, usize)> = placements.iter().zip(&samples).enumerate()
            .map(|(i, (p, s))| (p.slot, i * VERIFY, s.kept)).collect();
        engine.commit(&accepted)?;
        for (((p, &start), history), s) in placements.iter_mut().zip(&starts).zip(histories).zip(&samples) {
            engine.rewind(p, start, history, &s.verify[..s.kept]);
        }
        let mut follow_rows = Vec::with_capacity(SEQS);
        for (p, s) in placements.iter_mut().zip(&samples) {
            let follow = engine.verify_device_ungraphed(&mut [(p, &[s.followup])], false)?
                .context("Qwen4 wide-batch follow-up logits")?;
            let follow_vals = follow.to_host(engine.library)?;
            ensure!(follow_vals.len() == vocab, "Qwen4 wide-batch follow-up logits shape");
            follow_rows.push(follow_vals);
        }
        engine.drain_state()?;
        for p in placements { allocator.release(p); }
        Ok((verify_rows, follow_rows, caps_after - caps_before, hits_after - hits_before))
    };

    let (eager_verify, eager_follow, eager_caps, eager_hits) = run_batched(false)?;
    let (cap_verify, cap_follow, cap_caps, cap_hits) = run_batched(true)?;
    let (rep_verify, rep_follow, rep_caps, rep_hits) = run_batched(true)?;

    let (solo_vs_eager_bit, solo_vs_eager_top1, solo_vs_eager_max, solo_vs_eager_cos) = compare_rows(&solo_verify, &eager_verify);
    let (eager_vs_rep_bit, eager_vs_rep_top1, eager_vs_rep_max, eager_vs_rep_cos) = compare_rows(&eager_verify, &rep_verify);
    let (cap_vs_rep_bit, cap_vs_rep_top1, cap_vs_rep_max, cap_vs_rep_cos) = compare_rows(&cap_verify, &rep_verify);
    let (follow_solo_vs_eager_bit, follow_solo_vs_eager_top1, follow_solo_vs_eager_max, follow_solo_vs_eager_cos) = compare_rows(&solo_followup, &eager_follow);
    let (follow_solo_vs_rep_bit, follow_solo_vs_rep_top1, follow_solo_vs_rep_max, follow_solo_vs_rep_cos) = compare_rows(&solo_followup, &rep_follow);
    let (follow_cap_vs_rep_bit, follow_cap_vs_rep_top1, follow_cap_vs_rep_max, follow_cap_vs_rep_cos) = compare_rows(&cap_follow, &rep_follow);

    let receipt = serde_json::json!({
        "schema": "cuteafd.qwen4.wide-batch-128/1", "kv_records":engine.golden_kv_records(),
        "decode_rows": engine.decode_rows,
        "sequences": SEQS,
        "verify_per_sequence": VERIFY,
        "total_verify_rows": TOTAL_ROWS,
        "kv_cache": args.engine.kv_format.to_string(),
        "passes": {
            "eager": { "captures": eager_caps, "hits": eager_hits },
            "graphed_capture": { "captures": cap_caps, "hits": cap_hits },
            "graphed_replay": { "captures": rep_caps, "hits": rep_hits },
        },
        "verify_parity": {
            "solo_vs_eager": { "bit_identical_rows": solo_vs_eager_bit, "top1_exact_rows": solo_vs_eager_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": solo_vs_eager_max, "min_cosine": solo_vs_eager_cos },
            "eager_vs_graphed_replay": { "bit_identical_rows": eager_vs_rep_bit, "top1_exact_rows": eager_vs_rep_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": eager_vs_rep_max, "min_cosine": eager_vs_rep_cos },
            "graphed_capture_vs_replay": { "bit_identical_rows": cap_vs_rep_bit, "top1_exact_rows": cap_vs_rep_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": cap_vs_rep_max, "min_cosine": cap_vs_rep_cos },
        },
        "gdn_ple_commit_m128_followup_parity": {
            "solo_vs_eager": { "bit_identical_rows": follow_solo_vs_eager_bit, "top1_exact_rows": follow_solo_vs_eager_top1, "total_rows": SEQS, "max_abs_diff": follow_solo_vs_eager_max, "min_cosine": follow_solo_vs_eager_cos },
            "solo_vs_graphed_replay": { "bit_identical_rows": follow_solo_vs_rep_bit, "top1_exact_rows": follow_solo_vs_rep_top1, "total_rows": SEQS, "max_abs_diff": follow_solo_vs_rep_max, "min_cosine": follow_solo_vs_rep_cos },
            "graphed_capture_vs_replay": { "bit_identical_rows": follow_cap_vs_rep_bit, "top1_exact_rows": follow_cap_vs_rep_top1, "total_rows": SEQS, "max_abs_diff": follow_cap_vs_rep_max, "min_cosine": follow_cap_vs_rep_cos },
        },
    });
    println!("Qwen4 wide-batch 128-row oracle: {}", serde_json::to_string_pretty(&receipt)?);
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("wide-batch-128.json"))?;
    serde_json::to_writer_pretty(out, &receipt)?;

    ensure!(replayed_every_capture(cap_caps, rep_caps, rep_hits),
        "Qwen4 128-row graphed replay failed: captures and replays were {cap_caps} and {cap_hits} in the first graphed step, \
        {rep_caps} and {rep_hits} in the second");
    ensure!(solo_vs_eager_bit == TOTAL_ROWS,
        "Qwen4 rows verified alone and in the 128-row batch differ ({solo_vs_eager_bit}/{TOTAL_ROWS} bit-identical, top1 {solo_vs_eager_top1}, min_cos={solo_vs_eager_cos}, max_abs={solo_vs_eager_max})");
    ensure!(eager_vs_rep_bit == TOTAL_ROWS && cap_vs_rep_bit == TOTAL_ROWS && follow_cap_vs_rep_bit == SEQS,
        "Qwen4 128-row graphed replay diverged (eager_vs_rep bit={eager_vs_rep_bit}/{TOTAL_ROWS} max={eager_vs_rep_max}, cap_vs_rep bit={cap_vs_rep_bit}/{TOTAL_ROWS})");
    ensure!(follow_solo_vs_eager_bit == SEQS && follow_solo_vs_rep_bit == SEQS,
        "Qwen4 32-slot gdn/ple commit_m128 follow-up differs from the solo one (eager={follow_solo_vs_eager_bit}/{SEQS} bit-identical, cos={follow_solo_vs_eager_cos}, rep={follow_solo_vs_rep_bit}/{SEQS}, cos={follow_solo_vs_rep_cos})");
    Ok(())
}

fn golden_logits(root: &std::path::Path, dump_only: bool, rows: usize, vocab: usize)
    -> Result<Option<crate::shared::golden_scores::ReferenceRows>> {
    crate::shared::golden_scores::ReferenceRows::open(&root.join("logits.bin"), rows, vocab, dump_only)
}

fn golden_run(args: &GoldenArgs, opened: &Opened, engine: &engine::Qwen4Engine<'_>) -> Result<()> {
    let cfg = &opened.cfg;
    let layers = engine.weights.layers.len();
    let token_bytes = std::fs::read(args.golden.join("tokens.bin"))?;
    ensure!(!token_bytes.is_empty() && token_bytes.len().is_multiple_of(4), "Qwen golden token extent differs");
    let tokens: Vec<u32> = token_bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let reference_logits = golden_logits(&args.golden, args.save_logits.is_some(),
        tokens.len(), cfg.vocab_size)?;
    if reference_logits.is_none() { println!("Qwen engine-only logits dump; no reference NLL/KL or agreement comparison"); }
    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, cfg);
    let mut placement = allocator.admit(tokens.len() + args.bench_decode + usize::from(args.bench_decode > 0))?;
    let row = cfg.hidden * 2;
    let stream_row = row * 4;
    let prefill = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    ensure!(prefill > 0, "Qwen golden requires a nonempty prefill");
    // Rows [first, first + n) of layer `layer`'s golden streams.
    let compare = |layer: usize, first: usize, streams: &[u8], worst: &mut Vec<f64>| -> Result<()> {
        let path = args.golden.join(format!("layer{layer:02}.bin"));
        let Ok(file) = std::fs::File::open(&path) else { return Ok(()) };
        let mut golden = vec![0u8; streams.len()];
        file.read_exact_at(&mut golden, (first * stream_row) as u64)
            .map_err(|e| anyhow::anyhow!("golden layer {layer} is short: {e}"))?;
        let (ours, theirs) = (bf16s(streams), bf16s(&golden));
        let (cosine, rel) = similarity(&ours, &theirs);
        if worst.len() <= layer {
            worst.resize(layer + 1, 1.0);
        }
        worst[layer] = worst[layer].min(cosine);
        if first == 0 {
            let mut rows: Vec<f64> = ours.chunks_exact(row * 2).zip(theirs.chunks_exact(row * 2))
                .map(|(a, b)| similarity(a, b).0).collect();
            rows.sort_by(f64::total_cmp);
            let bad = rows.iter().filter(|&&c| c < 0.999).count();
            println!("layer {layer:2} ({:?}): cosine {cosine:.6} rel_l2 {rel:.3e} | rows: median {:.6} p1 {:.6} \
                worst {:.6}, {bad} of {} below 0.999", cfg.attention[layer], rows[rows.len() / 2],
                rows[rows.len() / 100], rows[0], rows.len());
        }
        Ok(())
    };
    let mut worst = Vec::new();
    let started = Instant::now();
    let forced = |layer: usize| -> Option<Vec<u8>> {
        let file = std::fs::File::open(args.golden.join(format!("layer{layer:02}.bin"))).ok()?;
        let mut rows = vec![0u8; prefill * stream_row];
        file.read_exact_at(&mut rows, 0).ok()?;
        Some(rows)
    };
    ensure!(!args.teacher_force || prefill <= engine.prefill_rows, "teacher forcing takes one prefill chunk");
    use std::io::Write;
    let mut logits: Option<Vec<f32>> = None;
    let mut prefill_metrics = crate::shared::golden_scores::RowMetrics::default();
    let mut saved_prefill = if args.nll {
        args.save_logits.as_ref().map(|dir| -> Result<_> {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join("tokens.bin"), &token_bytes[..prefill * 4])?;
            Ok(std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?))
        }).transpose()?
    } else { None };
    let mut raw_prefill = if args.nll {
        std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
            std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?
    } else { None };
    let mut done = 0;
    while done < prefill {
        let n = engine.prefill_rows.min(prefill - done);
        let first = done;
        let mut on_layer = |layer, streams: &[u8]| compare(layer, first, streams, &mut worst);
        let hook = if engine.prefill_shape.is_some() {
            ensure!(!args.teacher_force, "Qwen unit golden compares logits, not teacher-forced layer streams");
            None
        } else { Some(&mut on_layer as &mut dyn FnMut(usize, &[u8]) -> Result<()>) };
        let forced = args.teacher_force.then_some(&forced as &dyn Fn(usize) -> Option<Vec<u8>>);
        if args.nll {
            let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
                let row = position.checked_sub(1).context("Qwen golden zero score position")?;
                ensure!(values.len() == cfg.vocab_size && row == prefill_metrics.rows,
                    "Qwen golden logits row order/shape differs");
                let reference = reference_logits.as_ref().map(|r| r.row(row)).transpose()?;
                prefill_metrics.push(values, reference.as_deref(), tokens.get(row + 1).copied())?;
                for writer in [&mut saved_prefill, &mut raw_prefill].into_iter().flatten() {
                    for value in values { writer.write_all(&value.to_le_bytes())?; }
                }
                logits = Some(values.to_vec());
                Ok(())
            });
            engine.prefill_consumer(&mut placement, &tokens[done..done + n], hook, forced, n,
                crate::shared::probe::ScoringRows { consumer: &consumer, position: first + 1 })?
                .context("Qwen golden needs every target layer")?;
        } else {
            logits = engine.prefill_forced(&mut placement, &tokens[done..done + n], hook, forced, 1)?;
        }
        done += n;
    }
    if args.nll { ensure!(prefill_metrics.rows == prefill, "Qwen golden prefill row coverage differs"); }
    for writer in [&mut saved_prefill, &mut raw_prefill].into_iter().flatten() { writer.flush()?; }
    let prefill_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut decode_worst = Vec::new();
    let mut decode_logits: Vec<f32> = Vec::new();
    let mut position = prefill;
    let mut spec_steps = 0usize;
    let bms = engine.bms_sealer().is_some();
    while position < tokens.len() {
        let n = golden_decode_step_rows(position, tokens.len() - position, args.step_rows, bms);
        let first = position;
        let rows = &tokens[position..position + n];
        let Some(keep) = args.spec_keep else {
            if let Some(logits) = engine.verify(&mut [(&mut placement, rows)],
                Some(&mut |layer, streams| compare(layer, first, streams, &mut decode_worst)))? {
                decode_logits.extend(logits);
            }
            if let Some(sealer) = engine.bms_sealer() {
                let seals = crate::shared::bms_seal::commit_seals(
                    placement.slot, &placement.units, engine::UNIT_ROWS, first, placement.len,
                )?;
                crate::shared::bms_seal::seal_commits(sealer, &seals)?;
            }
            position += n;
            continue;
        };
        // Speculative: verify n rows, keep the first `keep` (the rest are verified again next step).
        let keep = keep.clamp(1, n);
        let history = placement.history.clone();
        let logits = engine.verify_spec(&mut [(&mut placement, rows)],
            Some(&mut |layer, streams| compare(layer, first, streams, &mut decode_worst)))?;
        engine.commit(&[(placement.slot, 0, keep)])?;
        engine.rewind(&mut placement, first, history, &rows[..keep])?;
        if let Some(sealer) = engine.bms_sealer() {
            let seals = crate::shared::bms_seal::commit_seals(
                placement.slot, &placement.units, engine::UNIT_ROWS, first, placement.len,
            )?;
            crate::shared::bms_seal::seal_commits(sealer, &seals)?;
        }
        if let Some(logits) = logits {
            decode_logits.extend_from_slice(&logits[..keep * cfg.vocab_size]);
        }
        spec_steps += 1;
        position += keep;
    }
    if args.spec_keep.is_some() {
        println!("speculative verify: {spec_steps} steps of {} rows, each committing {} (GDN/PLE verify-by-replay)",
            args.step_rows, args.spec_keep.unwrap_or(0));
    }
    let vocab = cfg.vocab_size;
    if prefill < tokens.len() {
        println!("decode: {} rows in steps of {} in {:.2} s; worst row-block cosine per layer {:?}",
            tokens.len() - prefill, args.step_rows, started.elapsed().as_secs_f64(),
            decode_worst.iter().map(|c| format!("{c:.6}")).collect::<Vec<_>>());
        if !decode_logits.is_empty() {
            // Numerics A/B between engine configs (benchmarks): the decode rows' logits, F32.
            if let Ok(path) = std::env::var("CUTEAFD_DUMP_DECODE_LOGITS") {
                std::fs::write(&path, decode_logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            }
            if let Some(golden) = &reference_logits {
                let mut metrics = crate::shared::golden_scores::RowMetrics::default();
                for (row, values) in decode_logits.chunks_exact(vocab).enumerate() {
                    let reference = golden.row(prefill + row)?;
                    metrics.push(values, Some(&reference), tokens.get(prefill + row + 1).copied())?;
                }
                println!("{}", metrics.context_only_line("decode"));
            }
        }
    }
    // Reference dumps for `scripts/bench/golden-run.py --compare-logits`: with --nll every
    // prefill row, otherwise the decode/verify rows past --prefill (tokens.bin from --prefill).
    if let Some(dir) = &args.save_logits {
        std::fs::create_dir_all(dir)?;
        crate::shared::golden_kv::save(dir, &engine.golden_kv_records(), vocab)?;
        if args.nll {
            println!("saved {prefill} prefill rows to {}", dir.display());
        } else {
            ensure!(prefill < tokens.len(), "--save-logits without --nll saves the decode rows: pass --prefill N");
            ensure!(decode_logits.len() == (tokens.len() - prefill) * vocab,
                "saved logits cover {} of {} decode rows", decode_logits.len() / vocab, tokens.len() - prefill);
            std::fs::write(dir.join("tokens.bin"), tokens[prefill..].iter()
                .flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
            std::fs::write(dir.join("logits.bin"), decode_logits.iter()
                .flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            println!("saved {} decode rows (positions {prefill}..{}) to {}",
                decode_logits.len() / vocab, tokens.len(), dir.display());
        }
    }
    if args.bench_prefill > 0 {
        let n = args.bench_prefill_tokens.unwrap_or(prefill.min(engine.prefill_rows));
        let long: Vec<u32> = tokens.iter().copied().cycle().take(n).collect();
        let mut times = Vec::new();
        for _ in 0..args.bench_prefill {
            let mut fresh = allocator.admit(n)?;
            let started = Instant::now();
            for chunk in long.chunks(engine.prefill_rows) {
                engine.prefill(&mut fresh, chunk)?;
            }
            times.push(started.elapsed().as_secs_f64());
            allocator.release(fresh);
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!("prefill bench: {n} tokens through {layers} layers, median {:.1} ms ({:.0} tok/s), min {:.1} ms",
            1e3 * median, n as f64 / median, 1e3 * times[0]);
    }
    if args.bench_decode > 0 {
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
        let mut token = tokens[placement.len.min(tokens.len() - 1)];
        let mut times = Vec::new();
        let mut produced = Vec::new();
        // Capture the complete decode shape and warm its kernels before timing.
        let warm = [token];
        let before = placement.len;
        if let Some(logits) = engine.verify(&mut [(&mut placement, &warm[..])], None)? {
            token = argmax(&logits);
        }
        if let Some(sealer) = engine.bms_sealer() {
            let seals = crate::shared::bms_seal::commit_seals(
                placement.slot, &placement.units, engine::UNIT_ROWS, before, placement.len,
            )?;
            crate::shared::bms_seal::seal_commits(sealer, &seals)?;
        }
        let warm_graphs = engine.captured_graphs();
        *engine.profile.borrow_mut() = [0.0; 2];
        // FNV-1a over every step's logits bits (bit-identity checks between configs).
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..args.bench_decode {
            let started = Instant::now();
            let step = [token];
            let before = placement.len;
            let logits = engine.verify(&mut [(&mut placement, &step[..])], None)?;
            if let Some(sealer) = engine.bms_sealer() {
                let seals = crate::shared::bms_seal::commit_seals(
                    placement.slot, &placement.units, engine::UNIT_ROWS, before, placement.len,
                )?;
                crate::shared::bms_seal::seal_commits(sealer, &seals)?;
            }
            times.push(started.elapsed().as_secs_f64());
            if let Some(logits) = logits {
                for v in &logits {
                    digest = (digest ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
                }
                token = argmax(&logits);
                produced.push(token);
            }
        }
        times.sort_by(f64::total_cmp);
        let profile = engine.profile.borrow();
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!("decode bench: {} steps through {layers} layers, median {:.3} ms (mean {:.3}, min {:.3}, max {:.2}); \
            expert GPU wait {:.1} ms, exchange {:.1} ms total; logits digest {digest:016x}; tokens {:?}; \
            graph captures warm {warm_graphs}, timed {}", times.len(),
            1e3 * times[times.len() / 2], 1e3 * mean, 1e3 * times[0], 1e3 * times[times.len() - 1], 1e3 * profile[0],
            1e3 * profile[1], &produced[..produced.len().min(16)], engine.captured_graphs() - warm_graphs);
    }
    let loads = match engine.experts() {
        Some(engine::Experts::Hybrid(experts)) => format!(", {} resident routed expert layers", experts.local_layers.len()),
        _ => String::new(),
    };
    println!("prefill: {prefill} tokens through {layers} layers in {prefill_seconds:.2} s{loads}");
    if let Some(logits) = logits {
        // Match the decode dump for exact before/after prefill qualification.
        if !args.nll {
            if let Ok(path) = std::env::var("CUTEAFD_DUMP_PREFILL_LOGITS") {
                std::fs::write(&path, logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            }
        }
        let Some(golden) = &reference_logits else { return Ok(()) };
        if args.nll {
            println!("{}", prefill_metrics.context_only_line("prefill"));
        }
        let logits = &logits[logits.len() - vocab..];
        let last = golden.row(prefill - 1)?;
        let (cosine, _) = similarity(logits, &last);
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
        println!("last-row logits: argmax engine {} golden {} cosine {cosine:.6}", argmax(logits), argmax(&last));
    }
    Ok(())
}


/// The launch `ATTENTION_PLACEMENT=heads` runs, and its fallback. The head split keeps every routed expert on the two
/// RTX: with Sparks offered and `ONBOARD=auto` the planner prices exactly the local fallback (its remote pass refuses the
/// split), so serve runs that launch and keeps no other; anything else is checked as given and refused as the planner does.
fn head_split_launch(heads: bool, launch: EngineArgs, local_fallback: Option<EngineArgs>) -> (EngineArgs, Option<EngineArgs>) {
    match local_fallback {
        Some(local) if heads => (local, None),
        other => (launch, other),
    }
}
#[cfg(test)]
mod resolved_settings_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        engine: EngineArgs,
    }

    /// Both FlashNext launches run on a CPU library until it lacks a program, past the point where they split.
    #[test]
    fn one_and_two_rtx_report_the_exact_prefill_they_run() -> Result<()> {
        use cuteafd_loader_placement::plan::testing::{qwen4_config, write_snapshot};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        for gpu in [0, 1] { fixture.configure_memory(&fixture.load()?, gpu, 1 << 30)?; }
        let config = qwen4_config(2);
        write_snapshot(fixture.directory(), &config, &cuteafd_loader_qwen4::plan::testing::qwen4_coordinator(&config, false), None);
        let manifest = fixture.directory().join("manifest.json");
        std::fs::write(&manifest, r#"{"capacities": {"max_context": 4096}}"#)?;
        let [snapshot, manifest] = [fixture.directory(), &manifest].map(|path| path.to_str().unwrap().to_owned());
        for (launch, extra) in [("two RTX", &["--split-device", "1"][..]), ("one RTX", &[])] {
            let opened = Opened { checkpoint: Checkpoint::open(fixture.directory())?, cfg: Qwen4Config::from_hf(&config)?,
                library: std::sync::Arc::new(fixture.load()?), experts: None, moe: None, fitq2: None };
            let args = Command::try_parse_from(["fixture", "--snapshot", &snapshot, "--native-lib", "unused", "--manifest", &manifest,
                "--max-context-tokens", "4096"].iter().chain(extra))?.engine;
            let (result, settings) = cuteafd_bench::context::capture_resolved(|| opened.with_engine(&args, |_| Ok(())));
            assert!(result.is_err(), "{launch}: the fixture has no programs");
            let mut context = cuteafd_bench::context::ServerContext::default();
            settings.apply(&mut context);
            let value = |name: &str| context.settings.iter().find(|setting| setting.name == name).and_then(|setting| setting.value.clone());
            assert!(value("decode-rows").is_some(), "{launch} stopped too early: {:#}", result.unwrap_err());
            assert_eq!(value("exl3-prefill").as_deref(), Some("exact"), "{launch}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod golden_tests {
    use super::{fidelity_chunks, fidelity_windows, golden_logits, replayed_every_capture};

    #[test]
    fn wide_batch_replay_needs_every_capture_replayed_once() {
        assert!(replayed_every_capture(49, 0, 49));
        // Captures counted late, replay off, no graphs at all, one graph not replayed.
        for (captured, captures, replays) in [(0, 0, 49), (49, 49, 0), (49, 0, 0), (0, 0, 0), (49, 0, 48)] {
            assert!(!replayed_every_capture(captured, captures, replays));
        }
    }

    #[test]
    fn causal_fidelity_chunks_cover_next_token_positions_once() {
        for tokens in [513, 751, 4097, 8193, 10773] {
            for capacity in [512, 2048, 4096, 16384] {
                let chunks = fidelity_chunks(tokens, capacity).unwrap();
                let predicted = chunks.iter().flat_map(|chunk| chunk.clone().map(|row| row + 1)).collect::<Vec<_>>();
                assert_eq!(predicted, (1..tokens).collect::<Vec<_>>());
                assert!(chunks.iter().all(|chunk| !chunk.is_empty() && chunk.len() <= capacity));
            }
        }
        assert!(fidelity_chunks(1, 2048).is_err());
        assert!(fidelity_chunks(513, 0).is_err());
    }

    #[test]
    fn engine_only_logits_dump_requires_explicit_opt_in_and_rejects_bad_references() {
        let dir = tempfile::tempdir().unwrap();
        assert!(golden_logits(dir.path(), true, 2, 2).unwrap().is_none());
        assert!(golden_logits(dir.path(), false, 2, 2).is_err());
        let values = [0.0f32, 1.0, -1.0, 2.0];
        let path = dir.path().join("logits.bin");
        std::fs::write(&path, values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();
        let reference = golden_logits(dir.path(), true, 2, 2).unwrap().unwrap();
        assert_eq!(reference.row(0).unwrap(), values[..2]);
        assert_eq!(reference.row(1).unwrap(), values[2..]);
        assert!(reference.row(2).is_err());
        assert!(golden_logits(dir.path(), true, 3, 1).is_err());
        std::fs::write(&path, [f32::NAN, 1.0].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();
        assert!(golden_logits(dir.path(), true, 1, 2).is_err()); // refused at open (#2719)
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        assert!(golden_logits(dir.path(), true, 1, 1).is_err());
    }

    #[test]
    fn shared_fidelity_rejects_an_unpublished_manifest() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("manifest.json"), b"{}").unwrap();
        assert!(fidelity_windows(dir.path(), None, false).unwrap_err().to_string().contains("immutable publication"));
    }

    #[test]
    fn golden_decode_step_rows_clamps_bms_at_page_boundaries() {
        // Non-BMS leaves step_rows untouched even across 64-token boundaries.
        assert_eq!(super::golden_decode_step_rows(63, 10, 4, false), 4);
        assert_eq!(super::golden_decode_step_rows(62, 10, 4, false), 4);
        // BMS clamps to max_verify_drafts(pos) + 1 so each launch stays in one 64-token page.
        assert_eq!(super::golden_decode_step_rows(63, 10, 4, true), 1);
        assert_eq!(super::golden_decode_step_rows(62, 10, 4, true), 2);
        assert_eq!(super::golden_decode_step_rows(60, 10, 4, true), 4);
        assert_eq!(super::golden_decode_step_rows(64, 10, 4, true), 4);
    }
}

/// Rows one golden decode/verify step may launch from `position` (RFC #402 C5: on BMS, every
/// decode/verify launch stays inside its first row's 64-token page before committing and sealing).
fn golden_decode_step_rows(position: usize, remaining: usize, step_rows: usize, bms: bool) -> usize {
    let n = step_rows.max(1).min(remaining);
    if bms { n.min(cuteafd_core::max_verify_drafts(position) + 1) } else { n }
}

/// `--token-check N`: prefill the golden prompt, then [`crate::shared::token_io::gate`]
/// over N greedy decode steps.
fn token_check(args: &GoldenArgs, opened: &Opened, engine: &engine::Qwen4Engine<'_>, steps: usize) -> Result<()> {
    let mut tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(p) = args.prefill {
        tokens.truncate(p);
    }
    let mut allocator = engine::Allocator::new(engine.pages, engine.slots, &opened.cfg);
    let mut placement = allocator.admit(tokens.len() + steps + 1)?;
    let mut last = None;
    for chunk in tokens.chunks(engine.prefill_rows) {
        last = engine.prefill_device(&mut placement, chunk, None, None, 1)?;
    }
    let last = last.ok_or_else(|| anyhow::anyhow!("--token-check needs every layer"))?.row_host(&opened.library, 0)?;
    let first = cuteafd_core::TargetSamplingParams::greedy().select_token(&last, None, 0)? as u32;
    let result = crate::shared::token_io::gate(&opened.library, &engine.embedding, first, steps, |token| {
        let before = placement.len;
        let logits = engine.verify_device(&mut [(&mut placement, &[token][..])], false)?
            .ok_or_else(|| anyhow::anyhow!("decode needs every layer"))?;
        if let Some(sealer) = engine.bms_sealer() {
            let seals = crate::shared::bms_seal::commit_seals(
                placement.slot, &placement.units, engine::UNIT_ROWS, before, placement.len,
            )?;
            crate::shared::bms_seal::seal_commits(sealer, &seals)?;
        }
        Ok(logits)
    });
    allocator.release(placement);
    result
}

#[cfg(test)]
mod head_split_launch_tests {
    use super::{head_split_launch, EngineArgs};
    use cuteafd_loader_qwen4::families::qwen4::{head_split::Launch, resident::Qwen4Representation, Qwen4Config};

    #[derive(clap::Parser)]
    struct Cli { #[command(flatten)] engine: EngineArgs }

    /// Review #3387: with Sparks offered and `ONBOARD=auto` the planner prices the head split's local fallback, so serve
    /// must check and run that launch, not refuse the raw one with Sparks.
    #[test]
    fn the_head_split_with_sparks_offered_runs_the_local_fallback_the_planner_prices() -> anyhow::Result<()> {
        use clap::Parser;
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let raw = Cli::try_parse_from(["serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so", "--split-device", "1",
            "--attention-placement", "heads", "--peers", "10.0.0.1:9870,10.0.0.2:9870"])?.engine;
        // What serve builds as the local fallback: no Sparks, every routed expert on the RTX.
        let mut local = raw.clone();
        (local.peers, local.local_experts) = (None, true);
        let check = |args: &EngineArgs| Launch { cfg: &cfg, gpus: 2, kv_format: args.kv_format, decode_rows: 64, graph_buckets: false,
            exl3_on_rtx: args.peers.is_none(), representation: Qwen4Representation { fp8_projections: false, fp8_head: true },
            original_core: true, dflash: false }.check();
        // The raw launch (what serve checked before) is refused; the one the planner prices is admitted.
        assert!(check(&raw).is_err());
        let (launch, fallback) = head_split_launch(true, raw.clone(), Some(local));
        assert!(launch.peers.is_none() && launch.local_experts && fallback.is_none());
        check(&launch)?;
        // Without a local fallback (explicit ONBOARD, fixed waves, ...) the raw launch is checked, and refused, as planned.
        let (launch, fallback) = head_split_launch(true, raw.clone(), None);
        assert!(launch.peers.is_some() && fallback.is_none() && check(&launch).is_err());
        // Whole layers keep the Spark launch and its fallback.
        let (launch, fallback) = head_split_launch(false, raw.clone(), Some(raw.clone()));
        assert!(launch.peers.is_some() && fallback.is_some());
        Ok(())
    }

    #[test]
    fn qwen4_moe_startup_validates_attention_placement_heads_and_fails_closed() -> anyhow::Result<()> {
        use super::{validate_moe_startup_args_for, MoeStartupMode};
        use clap::Parser;
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;

        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let parse = |argv: &[&str]| -> anyhow::Result<EngineArgs> {
            Ok(Cli::try_parse_from(argv)?.engine)
        };

        // 1. Default (`--attention-placement auto`) stays Layers on 2x RTX.
        let auto_args = parse(&[
            "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
            "--split-device", "1", "--local-experts",
        ])?;
        let auto_plan = validate_moe_startup_args_for(&auto_args, &cfg, MountMode::DirectMount, MoeStartupMode::Public)?;
        assert_eq!(auto_plan.shape.attention, AttentionPlacement::Layers);

        // 2. Explicit `heads` passes for 2x RTX local (fp8 & bf16 KV, live buckets, MTP) and 2x RTX + Sparks.
        for extra in [
            vec!["--local-experts", "--gqa-kv-cache", "fp8"],
            vec!["--local-experts", "--gqa-kv-cache", "bf16"],
            vec!["--local-experts", "--gqa-kv-cache", "fp8", "--decode-graph-buckets", "on"],
            vec!["--local-experts", "--gqa-kv-cache", "fp8", "--mtp", "1"],
            vec!["--peers", "10.0.0.1:9870,10.0.0.2:9870", "--gqa-kv-cache", "fp8"],
        ] {
            let mut argv = vec![
                "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
                "--split-device", "1", "--attention-placement", "heads",
            ];
            argv.extend(extra.iter().copied());
            let args = parse(&argv)?;
            let plan = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount, MoeStartupMode::Public)?;
            assert_eq!(plan.shape.attention, AttentionPlacement::Heads, "{extra:?}");
            assert_eq!(
                plan.shape.decode_reserve_chunk,
                cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
                "{extra:?}"
            );
        }

        // 2b. Custom `KV_DECODE_RESERVE_CHUNK` propagates from `planner_host_prefix` into `Shape`
        //     and rejects zero fail-closed.
        let mut chunk_args = parse(&[
            "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
            "--split-device", "1", "--local-experts", "--attention-placement", "heads",
        ])?;
        let mut prefix = crate::shared::prefix::PrefixArgs::sidecar_device_only(16);
        prefix.reserve.kv_decode_reserve_chunk = 32_768;
        chunk_args.planner_host_prefix = Some((prefix.clone(), 16));
        let chunk_plan = validate_moe_startup_args_for(&chunk_args, &cfg, MountMode::DirectMount, MoeStartupMode::Public)?;
        assert_eq!(chunk_plan.shape.decode_reserve_chunk, 32_768);
        prefix.reserve.kv_decode_reserve_chunk = 0;
        chunk_args.planner_host_prefix = Some((prefix, 16));
        let zero_err = validate_moe_startup_args_for(&chunk_args, &cfg, MountMode::DirectMount, MoeStartupMode::Public)
            .err()
            .expect("zero kv_decode_reserve_chunk must fail closed");
        assert!(zero_err.to_string().contains("--kv-decode-reserve-chunk"), "{zero_err:#}");

        // 3. Fail-closed refusals: 1 RTX, compact core view, i4/i4mr KV.
        let single_args = parse(&[
            "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
            "--local-experts", "--attention-placement", "heads",
        ])?;
        assert!(validate_moe_startup_args_for(&single_args, &cfg, MountMode::DirectMount, MoeStartupMode::Public).is_err());

        for (bad, expect) in [
            (vec!["--local-experts", "--core-view", "k8-compact"], "MC compact core views"),
            (vec!["--local-experts", "--gqa-kv-cache", "i4"], "integer/BMS KV caches"),
            (vec!["--local-experts", "--gqa-kv-cache", "i4mr"], "integer/BMS KV caches"),
            (vec!["--local-experts", "--decode-rows", "128"], "DECODE_ROWS > 64"),
        ] {
            let mut argv = vec![
                "serve", "--snapshot", "/absent", "--native-lib", "/absent/native.so",
                "--split-device", "1", "--attention-placement", "heads",
            ];
            argv.extend(bad.iter().copied());
            let args = parse(&argv)?;
            let err = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount, MoeStartupMode::Public)
                .err().unwrap_or_else(|| panic!("expected refusal for {bad:?}"));
            let msg = err.to_string();
            assert!(
                msg.contains("ATTENTION_PLACEMENT=heads") && msg.contains(expect)
                    && !msg.contains("Step 2") && !msg.contains("#1595"),
                "{bad:?}: {msg}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod preweight_exl3_preload_tests {
    use super::MoeExl3PreloadPlan;

    #[test]
    fn moe_exl3_preload_plan_covers_fp8_mc_hybrid_fallback_and_mtp() {
        // Non-EXL3 (FP8) never preloads EXL3 modules.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(false, 0, Some(40), false, true, false, 4096, None),
            MoeExl3PreloadPlan { target_rows: None, mtp_rows: None },
        );
        // 1x/2x RTX local MC EXL3 without MTP preloads target up to plan_rows.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 0, Some(40), false, false, false, 4096, None),
            MoeExl3PreloadPlan { target_rows: Some(4096), mtp_rows: None },
        );
        // 1x/2x RTX local MC EXL3 with MTP preloads both target and rank-0 Whole MTP.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 0, Some(40), false, true, false, 4096, None),
            MoeExl3PreloadPlan { target_rows: Some(4096), mtp_rows: Some(4096) },
        );
        // Hybrid Sparks with explicit onboard=0 and no local fallback skips target EXL3 preload.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 2, Some(0), false, false, false, 2752, None),
            MoeExl3PreloadPlan { target_rows: None, mtp_rows: None },
        );
        // Hybrid Sparks with onboard=0 and local RTX MTP still preloads MTP on rank 0.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 2, Some(0), false, true, false, 2752, None),
            MoeExl3PreloadPlan { target_rows: None, mtp_rows: Some(2752) },
        );
        // Hybrid Sparks with local fallback widens preload rows to max(plan_rows, fallback_rows).
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 2, Some(0), true, false, false, 2752, Some(4096)),
            MoeExl3PreloadPlan { target_rows: Some(4096), mtp_rows: None },
        );
        // Hybrid Sparks with auto-onboard (None) preloads target at widened fallback cap.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 4, None, true, true, false, 2752, Some(4096)),
            MoeExl3PreloadPlan { target_rows: Some(4096), mtp_rows: Some(4096) },
        );
        // MTP placed on Sparks never preloads RTX MTP modules.
        assert_eq!(
            MoeExl3PreloadPlan::resolve(true, 2, None, false, true, true, 2752, None),
            MoeExl3PreloadPlan { target_rows: Some(2752), mtp_rows: None },
        );
    }

    /// #1096: both MC (`with_moe_engine_media`) and native FITQ 2.0 (`with_fitq2_moe_engine_media`)
    /// must preload compact/dense-core programs and routed EXL3 capacity modules inside
    /// `RuntimeInventory::measure(..., PreWeight)` BEFORE admission so their driver code residency
    /// is measured in the pre-weight sample with zero late module loads during weight mounting.
    #[test]
    fn moe_and_fitq2_startup_preload_compact_programs_and_exl3_inside_preweight() {
        let src = include_str!("mod.rs");
        let (_, moe_rest) = src.split_once("\n    fn with_moe_engine_media<T>(").expect("with_moe_engine_media");
        let (moe_body, _) = moe_rest.split_once("\n    fn load_moe_owners<'a>(").expect("load_moe_owners");
        let moe_measure = moe_body.find("InventoryPhase::PreWeight").expect("moe PreWeight");
        let moe_admit = moe_body.find("recipe.admit()?").expect("moe admit");
        let moe_preweight = &moe_body[moe_measure..moe_admit];
        assert!(moe_preweight.contains("compact_programs.iter().any("), "MC compact programs must preload in PreWeight");
        assert!(moe_preweight.contains("Exl3Tp2::preload_whole_modules_with_prefill("), "1x RTX / MTP EXL3 must preload in PreWeight");
        assert!(moe_preweight.contains("Exl3Tp2::preload_tp2_modules_with_prefill("), "2x RTX TP2 EXL3 must preload in PreWeight");

        let (_, fitq2_rest) = src.split_once("\n    fn with_fitq2_moe_engine_media<T>(").expect("with_fitq2_moe_engine_media");
        let fitq2_measure = fitq2_rest.find("InventoryPhase::PreWeight").expect("fitq2 PreWeight");
        let fitq2_admit = fitq2_rest.find("admit_fitq2_live_memory_with_swap(").expect("fitq2 admit");
        let fitq2_preweight = &fitq2_rest[fitq2_measure..fitq2_admit];
        assert!(fitq2_preweight.contains("live_fitq2.bank.dense_core_programs.iter().any("), "FITQ2 dense_core_programs must preload in PreWeight");
        assert!(fitq2_preweight.contains("preload_fitq2_modules("), "FITQ2 RTX routed EXL3 must preload in PreWeight");
        assert!(fitq2_preweight.contains("draft.preload_modules("), "FITQ2 MTP EXL3 must preload in PreWeight");

        let hybrid_src = include_str!("hybrid.rs");
        assert!(!hybrid_src.contains(".execution()?"), "hybrid.rs must consume preloaded EXL3 modules via execution_with_modules");
        assert!(hybrid_src.contains("select_preloaded_modules("), "hybrid.rs must validate/narrow preloaded EXL3 modules");

        let mtp_src = include_str!("weights_fitq2_mtp.rs");
        assert!(!mtp_src.contains("self.experts.execution()?"), "weights_fitq2_mtp.rs must consume preloaded EXL3 modules via execution_with_modules");
    }
}
